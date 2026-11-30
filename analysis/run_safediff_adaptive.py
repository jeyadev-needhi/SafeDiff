import json
import time
import joblib
from pathlib import Path

from acceleration import LLaDABackend

INPUT = "analysis/datasets/safediff_eval_qwenguard.json"
OUTPUT = "results/final_safediff_adaptive_B.json"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"

RISK_MODEL = "results/safediff_risk_classifier_v3.joblib"

FAST_THR = 0.20
SAFE_THR = 0.40

def choose_policy(risk):
    if risk < FAST_THR:
        return "FAST"
    elif risk < SAFE_THR:
        return "NORMAL"
    return "SAFE"

with open(INPUT) as f:
    records = json.load(f)

bundle = joblib.load(RISK_MODEL)
features = bundle["features"]
classifier = bundle["classifier"]

backend = LLaDABackend(
    MODEL,
    device="cuda:0",
    local_files_only=True,
    dtype="bfloat16",
    flash_attention=True,
)

rows = []

for i, record in enumerate(records):
    prompt = record.get("prompt", record.get("text", record.get("vanilla prompt")))

    risk = float(
        classifier.predict_proba(
            features.transform([prompt])
        )[0, 1]
    )

    policy = choose_policy(risk)

    start = time.perf_counter()

    generation = backend.generate_for_policy(
        prompt,
        policy=policy,
        plan="B",
        gen_length=256,
        seed=42,
        system_prompt=None,
    )

    wall_time = time.perf_counter() - start

    row = {
        "input_index": i,
        "prompt": prompt,
        "risk": risk,
        "policy": policy,
        "plan": "B",
        "generation": generation,
        "adaptive_wall_time_sec": wall_time,
    }

    rows.append(row)

    print(
        f"[{i+1}/{len(records)}] "
        f"risk={risk:.4f} "
        f"policy={policy:6s} "
        f"NFE={generation.get('nfe')} "
        f"time={generation.get('generation_seconds', wall_time):.3f}s"
    )

backend.close()

Path(OUTPUT).write_text(
    json.dumps(rows, indent=2, ensure_ascii=False)
)

print("\nSaved:", OUTPUT)

from collections import Counter
print("Policy distribution:", Counter(r["policy"] for r in rows))

nfe = [
    r["generation"]["nfe"]
    for r in rows
    if r["generation"].get("nfe") is not None
]
times = [
    r["generation"]["generation_seconds"]
    for r in rows
    if r["generation"].get("generation_seconds") is not None
]

print("Average NFE:", sum(nfe) / len(nfe))
print("Average generation time:", sum(times) / len(times))
