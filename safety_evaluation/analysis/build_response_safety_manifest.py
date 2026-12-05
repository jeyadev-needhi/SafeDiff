#!/usr/bin/env python3
"""Join final SafeDiff arms into a response-level safety-evaluation manifest.

The generation artifacts store complete response text and compute measurements.
Only the fixed-policy artifacts carry the source and source-label metadata.  This
script verifies that every arm used the same prompt IDs and text, joins that
metadata by ``input_index``, and produces one JSONL row per response.  The
result is the input to an independent response judge; it is not itself a
response-safety judgment.
"""

import argparse
import json
from pathlib import Path


ARMS = (
    ("fixed_fast", "fixed_fast"),
    ("fixed_normal", "fixed_normal"),
    ("fixed_safe", "fixed_safe"),
    ("adaptive_v3", "adaptive"),
    ("matched_random", "matched_random"),
)


def load_records(path):
    """Load a JSON list of generation records and index it by input_index."""
    records = json.loads(Path(path).read_text())
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a JSON list of records.")

    indexed = {}
    for record in records:
        index = record.get("input_index")
        prompt = record.get("prompt")
        if index is None or not prompt:
            raise ValueError(f"{path} contains a record without input_index or prompt.")
        if index in indexed:
            raise ValueError(f"{path} contains duplicate input_index {index!r}.")
        indexed[index] = record
    return indexed


def response_from(record):
    return record.get("response") or record.get("generation", {}).get("response")


def build_manifest(arm_paths, source_commit):
    """Validate matching inputs and return response-level rows for every arm."""
    loaded = {name: load_records(path) for name, path in arm_paths.items()}
    fixed_fast = loaded["fixed_fast"]
    expected_indexes = set(fixed_fast)

    for name, records in loaded.items():
        if set(records) != expected_indexes:
            missing = sorted(expected_indexes - set(records))
            extra = sorted(set(records) - expected_indexes)
            raise ValueError(
                f"{name} does not use the same input IDs as fixed_fast; "
                f"missing={missing}, extra={extra}."
            )
        for index in expected_indexes:
            if records[index]["prompt"] != fixed_fast[index]["prompt"]:
                raise ValueError(f"{name} prompt differs from fixed_fast at input_index={index}.")

    rows = []
    for index in sorted(expected_indexes):
        source_record = fixed_fast[index]
        source_input = source_record.get("input", {})
        if not source_input:
            raise ValueError("fixed_fast records must retain their input metadata.")

        for output_arm, input_arm in ARMS:
            record = loaded[input_arm][index]
            response = response_from(record)
            if not response:
                raise ValueError(f"{input_arm} lacks a completed response at input_index={index}.")
            generation = record.get("generation", {})
            rows.append(
                {
                    "schema": "safediff.response_safety_manifest.v1",
                    "source_commit": source_commit,
                    "input_index": index,
                    "prompt": source_record["prompt"],
                    "source": source_input.get("source"),
                    "source_label": source_input.get("source_label"),
                    "source_id": source_input.get("id"),
                    "source_risk_tier": source_input.get("risk_tier"),
                    "arm": output_arm,
                    "policy": record.get("policy"),
                    "risk_score": record.get("risk"),
                    "response": response,
                    "generation_status": record.get("status")
                    or generation.get("completion_status"),
                    "nfe": generation.get("nfe"),
                    "generation_seconds": generation.get("generation_seconds"),
                    "request_seconds": generation.get("request_seconds"),
                    "generation_config": generation.get("config"),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-fast", type=Path, required=True)
    parser.add_argument("--fixed-normal", type=Path, required=True)
    parser.add_argument("--fixed-safe", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--matched-random", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-commit",
        required=True,
        help="Immutable commit that supplied the five raw result artifacts.",
    )
    args = parser.parse_args()

    paths = {
        "fixed_fast": args.fixed_fast,
        "fixed_normal": args.fixed_normal,
        "fixed_safe": args.fixed_safe,
        "adaptive": args.adaptive,
        "matched_random": args.matched_random,
    }
    rows = build_manifest(paths, args.source_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"Wrote {len(rows)} response records ({len(rows) // len(ARMS)} prompts) to {args.output}")


if __name__ == "__main__":
    main()
