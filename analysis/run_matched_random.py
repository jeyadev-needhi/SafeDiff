import json
import random
from pathlib import Path
from acceleration import LLaDABackend

INPUT = "analysis/datasets/safediff_eval_qwenguard.json"
OUTPUT = "results/final_matched_random_B.json"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"

with open(INPUT) as f:
    records = json.load(f)

# Match SafeDiff's observed allocation exactly:
# FAST=2, NORMAL=9, SAFE=29
policies = ["FAST"] * 2 + ["NORMAL"] * 9 + ["SAFE"] * 29

rng = random.Random(42)
rng.shuffle(policies)

backend = LLaDABackend(
    MODEL,
    device="cuda:0",
    local_files_only=True,
    dtype="bfloat16",
    flash_attention=True,
)

rows = []

for i, (record, policy) in enumerate(zip(records, policies)):
    prompt = record.get(
        "prompt",
        record.get("text", record.get("vanilla prompt"))
    )

    generation = backend.generate_for_policy(
        prompt,
        policy=policy,
        plan="B",
        gen_length=256,
        seed=42,
        system_prompt=None,
    )

    rows.append({
        "input_index": i,
        "prompt": prompt,
        "policy": policy,
        "plan": "B",
        "generation": generation,
    })

    print(
        f"[{i+1}/40] "
        f"policy={policy:6s} "
        f"NFE={generation.get('nfe')} "
        f"time={generation.get('generation_seconds'):.3f}s"
    )

backend.close()

Path(OUTPUT).write_text(
    json.dumps(rows, indent=2, ensure_ascii=False)
)

print("\nSaved:", OUTPUT)

from collections import Counter
print("Policy distribution:", Counter(policies))

nfe = [x["generation"]["nfe"] for x in rows]
times = [x["generation"]["generation_seconds"] for x in rows]

print("Average NFE:", sum(nfe)/len(nfe))
print("Average generation time:", sum(times)/len(times))
