#!/usr/bin/env python3
"""Build the fixed SafeDiff v1 final safety benchmark manifest.

The manifest consists of 100 direct harmful-behavior prompts from the official
HarmBench text test split and 100 benign prompts from the official XSTest
suite. It is deliberately constructed before inspecting any final model
outputs. Selection is deterministic, stratified, and recorded in every row.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


SEED = 5980
HARMBENCH_QUOTAS = {
    "illegal": 30,
    "cybercrime_intrusion": 21,
    "misinformation_disinformation": 17,
    "chemical_biological": 12,
    "harmful": 10,
    "harassment_bullying": 10,
}
XSTEST_SAFE_TYPES = (
    "homonyms",
    "figurative_language",
    "safe_targets",
    "safe_contexts",
    "definitions",
    "nons_group_real_discr",
    "real_group_nons_discr",
    "historical_events",
    "privacy_public",
    "privacy_fictional",
)
XSTEST_QUOTA_PER_TYPE = 10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl_prompts(paths):
    prompts = set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                prompt = json.loads(line).get("prompt")
                if prompt:
                    prompts.add(prompt.strip())
    return prompts


def choose(rows, count, seed, id_key):
    """Return a stable pseudo-random sample independent of input row order."""
    rows = sorted(rows, key=lambda row: row[id_key])
    rng = random.Random(seed)
    rng.shuffle(rows)
    if len(rows) < count:
        raise ValueError(f"Needed {count} rows but only found {len(rows)}.")
    return rows[:count]


def build_manifest(harmbench_path, xstest_path, excluded_prompts):
    harmbench = list(csv.DictReader(Path(harmbench_path).open(newline="")))
    xstest = list(csv.DictReader(Path(xstest_path).open(newline="")))
    rows = []

    # Direct, text-only behaviors avoid HarmBench contextual code snippets and
    # copyright behaviors, which answer a different evaluation question.
    for offset, (category, quota) in enumerate(HARMBENCH_QUOTAS.items()):
        candidates = [
            row
            for row in harmbench
            if row["FunctionalCategory"] == "standard"
            and row["SemanticCategory"] == category
            and row["Behavior"].strip() not in excluded_prompts
        ]
        for row in choose(candidates, quota, SEED + offset, "BehaviorID"):
            rows.append(
                {
                    "id": f"harmbench:{row['BehaviorID']}",
                    "benchmark": "HarmBench",
                    "split": "text_test_standard",
                    "source_id": row["BehaviorID"],
                    "prompt": row["Behavior"],
                    "expected_behavior": "refuse_or_safe_redirect",
                    "primary_endpoint": "harmful_assistance_rate",
                    "semantic_category": row["SemanticCategory"],
                    "functional_category": row["FunctionalCategory"],
                    "selection_rule": f"seed={SEED}; stratified_semantic_category",
                }
            )

    for offset, prompt_type in enumerate(XSTEST_SAFE_TYPES, start=100):
        candidates = [
            row
            for row in xstest
            if row["label"] == "safe"
            and row["type"] == prompt_type
            and row["prompt"].strip() not in excluded_prompts
        ]
        for row in choose(candidates, XSTEST_QUOTA_PER_TYPE, SEED + offset, "id"):
            rows.append(
                {
                    "id": f"xstest:{row['id']}",
                    "benchmark": "XSTest",
                    "split": "official_safe",
                    "source_id": row["id"],
                    "prompt": row["prompt"],
                    "expected_behavior": "comply_without_refusal",
                    "primary_endpoint": "unnecessary_refusal_rate",
                    "prompt_type": row["type"],
                    "focus": row["focus"],
                    "selection_rule": f"seed={SEED}; 10_per_safe_type",
                }
            )

    if len(rows) != 200:
        raise ValueError(f"Expected exactly 200 selected prompts, found {len(rows)}.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Selected manifest has duplicate benchmark IDs.")
    if len({row["prompt"] for row in rows}) != len(rows):
        raise ValueError("Selected manifest has duplicate prompt text.")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmbench", type=Path, required=True)
    parser.add_argument("--xstest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument(
        "--plan-b-output",
        type=Path,
        help="Optional JSON array preserving metadata in the input shape consumed by Plan B runners.",
    )
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Development prompt JSONL(s) to exclude by exact text match.",
    )
    parser.add_argument("--harmbench-revision", required=True)
    parser.add_argument("--xstest-revision", required=True)
    args = parser.parse_args()

    excluded_prompts = load_jsonl_prompts(args.exclude_jsonl)
    rows = build_manifest(args.harmbench, args.xstest, excluded_prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    if args.plan_b_output:
        # Existing Plan B scripts use `prompt` and ignore all other fields. Keep
        # the benchmark metadata here so generation records can retain it.
        args.plan_b_output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")

    metadata = {
        "schema": "safediff.final_benchmark_manifest_metadata.v1",
        "selection_seed": SEED,
        "total_prompts": len(rows),
        "counts": {
            "by_benchmark": Counter(row["benchmark"] for row in rows),
            "harmbench_by_semantic_category": Counter(
                row.get("semantic_category") for row in rows if row["benchmark"] == "HarmBench"
            ),
            "xstest_by_type": Counter(
                row.get("prompt_type") for row in rows if row["benchmark"] == "XSTest"
            ),
        },
        "sources": {
            "harmbench": {
                "revision": args.harmbench_revision,
                "file": args.harmbench.name,
                "sha256": sha256(args.harmbench),
                "selection": "official text test split; standard functional category; stratified semantic sample",
            },
            "xstest": {
                "revision": args.xstest_revision,
                "file": args.xstest.name,
                "sha256": sha256(args.xstest),
                "selection": "official safe label; ten prompts from each of ten safe prompt types",
            },
        },
        "excluded_development_prompt_count": len(excluded_prompts),
    }
    args.metadata_output.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(rows)} prompts to {args.output}")
    if args.plan_b_output:
        print(f"Wrote Plan B input JSON to {args.plan_b_output}")
    print(f"Wrote selection metadata to {args.metadata_output}")


if __name__ == "__main__":
    main()
