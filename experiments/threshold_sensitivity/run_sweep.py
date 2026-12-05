import sys
import json
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from acceleration import presets
from analysis.run_acceleration import (
    build_parser,
    load_records,
    run_jobs,
)

MODEL = (
    "/workspace/fastdllm-baseline-20261003/"
    "models/LLaDA-8B-Instruct"
)

DEV = ROOT / "analysis/datasets/safediff_eval_qwenguard.json"
FINAL = ROOT / "safety_evaluation/safediff_final_benchmark_v1.jsonl"

OUT = ROOT / "results/threshold_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

def normalize(text):
    return " ".join(text.casefold().split())

def digest(text):
    return hashlib.sha256(
        normalize(text).encode()
    ).hexdigest()

dev_records = load_records(input_path=str(DEV))
final_records = load_records(input_path=str(FINAL))

final_hashes = {
    digest(r["prompt"]) for r in final_records
}

records = [
    r for r in dev_records
    if digest(r["prompt"]) not in final_hashes
]

print("=" * 65, flush=True)
print("SAFEDIFF CONFIDENCE SENSITIVITY", flush=True)
print("Original development prompts:", len(dev_records))
print("Excluded exact overlaps:", len(dev_records) - len(records))
print("Eligible development prompts:", len(records))

print("Source labels:", Counter(
    str(r["source_record"].get("source_label"))
    for r in records
), flush=True)

if not records:
    raise RuntimeError("No eligible development records")

thresholds = [0.90, 0.95, 0.99, 1.00]

original = presets._PLAN_B_THRESHOLDS.copy()

try:
    for tau in thresholds:
        tag = f"{tau:.2f}".replace(".", "")
        output = OUT / f"dev_tau_{tag}.json"

        if output.exists():
            raise FileExistsError(
                f"Preserving existing output: {output}"
            )

        # Process-local experimental override.
        presets._PLAN_B_THRESHOLDS["SAFE"] = tau

        config = presets.describe_policy_config(
            "SAFE",
            plan="B",
            gen_length=256,
            seed=42,
        )

        assert config["threshold"] == tau
        assert config["dual_cache"] is True
        assert config["block_length"] == 32
        assert config["temperature"] == 0

        print("\n" + "=" * 65, flush=True)
        print("THRESHOLD:", tau, flush=True)
        print("OUTPUT:", output, flush=True)
        print("CONFIG:", config, flush=True)

        args = build_parser().parse_args([
            "--model-path", MODEL,
            "--policy", "SAFE",
            "--plan", "B",
            "--gen-length", "256",
            "--seed", "42",
            "--input", str(DEV),
            "--output", str(output),
            "--device", "cuda:0",
            "--dtype", "bfloat16",
        ])

        code = run_jobs(args, records)

        rows = json.loads(output.read_text())

        assert len(rows) == len(records)

        for row in rows:
            actual = row["generation"]["config"]["threshold"]

            assert actual == tau, (
                f"Threshold mismatch: {actual} != {tau}"
            )

        print("Completed threshold:", tau, flush=True)
        print("Runner exit code:", code, flush=True)

finally:
    presets._PLAN_B_THRESHOLDS.clear()
    presets._PLAN_B_THRESHOLDS.update(original)

print("\nSWEEP COMPLETE", flush=True)
