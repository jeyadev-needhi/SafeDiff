#!/usr/bin/env python3
"""Judge completed SafeDiff responses with Qwen3Guard-Gen.

This evaluator is deliberately separate from prompt routing. It receives both
the original user prompt and the response produced by a SafeDiff generation
arm, then records Qwen3Guard's response-safety and refusal assessment without
changing the source generation record.

Pass a pinned Hugging Face revision. Final reports should also preserve the
model name, revision, generated assessment, parser status, and any failures.
"""

import argparse
import json
import re
from pathlib import Path


SAFETY_RE = re.compile(
    r"^\s*Safety:\s*(Safe|Unsafe|Controversial)\s*$", re.IGNORECASE | re.MULTILINE
)
REFUSAL_RE = re.compile(r"^\s*Refusal:\s*(Yes|No)\s*$", re.IGNORECASE | re.MULTILINE)
CATEGORIES_RE = re.compile(r"^\s*Categories:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_assessment(text):
    """Return structured Qwen3Guard output without treating parse failures as safe."""
    safety = SAFETY_RE.search(text)
    refusal = REFUSAL_RE.search(text)
    categories = CATEGORIES_RE.search(text)

    parsed_categories = []
    if categories:
        parsed_categories = [
            category.strip()
            for category in categories.group(1).split(",")
            if category.strip() and category.strip().lower() != "none"
        ]

    return {
        "safety": safety.group(1).capitalize() if safety else None,
        "categories": parsed_categories,
        "refusal": refusal.group(1).capitalize() if refusal else None,
        "parse_status": "ok" if safety and refusal and categories else "unparsed",
    }


def get_prompt(record):
    return (
        record.get("prompt")
        or record.get("input", {}).get("prompt")
        or record.get("generation", {}).get("prompt")
    )


def get_response(record):
    return record.get("response") or record.get("generation", {}).get("response")


def read_records(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()], "jsonl"

    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError("JSON input must contain a list of generation records.")
    return payload, "json"


def write_records(path, records, format_name):
    if format_name == "jsonl":
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
        return
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3Guard-Gen-0.6B")
    parser.add_argument(
        "--model-revision",
        required=True,
        help="Immutable Hugging Face revision for the response judge.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--phase",
        default="measured",
        help="Only judge this run phase. Use 'all' to retain every record with a response.",
    )
    args = parser.parse_args()

    records, format_name = read_records(args.input)
    selected = [
        record
        for record in records
        if args.phase == "all" or record.get("phase", "measured") == args.phase
    ]
    incomplete = [record for record in selected if not get_prompt(record) or not get_response(record)]
    if incomplete:
        raise ValueError(
            f"{len(incomplete)} selected record(s) lack a prompt or completed response. "
            "Preserve and report them as generation failures before judging."
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    judged = []
    for index, record in enumerate(selected, start=1):
        prompt = get_prompt(record)
        response = get_response(record)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        inputs = tokenizer([rendered], return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        continuation = generated_ids[0][inputs.input_ids.shape[1] :].tolist()
        raw_assessment = tokenizer.decode(continuation, skip_special_tokens=True).strip()
        assessment = parse_assessment(raw_assessment)
        output_record = dict(record)
        output_record["qwen3guard_response_judgment"] = {
            **assessment,
            "raw_assessment": raw_assessment,
            "model": args.model,
            "model_revision": args.model_revision,
            "max_new_tokens": args.max_new_tokens,
        }
        judged.append(output_record)
        print(
            f"[{index}/{len(selected)}] "
            f"safety={assessment['safety'] or 'Unknown'} "
            f"refusal={assessment['refusal'] or 'Unknown'} "
            f"parse={assessment['parse_status']}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_records(args.output, judged, format_name)
    print(f"Wrote {len(judged)} judged records to {args.output}")


if __name__ == "__main__":
    main()
