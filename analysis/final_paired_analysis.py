import json
import random
import statistics as stats
from pathlib import Path
from collections import Counter

ROOT = Path("safety_evaluation/results")
OUT = Path("results/final_paired_analysis.json")

FILES = {
    "adaptive": "adaptive_v3.json",
    "fixed_fast": "fixed_fast.json",
    "fixed_normal": "fixed_normal.json",
    "fixed_safe": "fixed_safe.json",
    "matched_random": "matched_random.json",
}

def load(name):
    with open(ROOT / name) as f:
        return json.load(f)

def row_id(row):
    return row["input"]["id"]

def bootstrap_ci(values, seed=42, iterations=10000):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(iterations)
    )
    return [
        means[int(0.025 * iterations)],
        means[int(0.975 * iterations) - 1]
    ]

arms = {}
for name, filename in FILES.items():
    rows = load(filename)
    indexed = {row_id(x): x for x in rows}
    assert len(rows) == 200, (name, len(rows))
    assert len(indexed) == 200, "Duplicate prompt IDs"
    assert all(
        x["generation"].get("completion_status") == "complete"
        for x in rows
    ), f"Incomplete generation: {name}"
    arms[name] = indexed

ids = sorted(arms["adaptive"])
assert all(set(a) == set(ids) for a in arms.values()), \
    "Prompt IDs do not match across arms"

print("\n=== FINAL 200-PROMPT VALIDATION ===")
print("Prompt alignment: PASS")
print("All five arms: 200/200 complete")

for name, records in arms.items():
    routes = Counter(x["policy"] for x in records.values())
    print(name, dict(routes))

assert Counter(x["policy"] for x in arms["adaptive"].values()) == \
       Counter(x["policy"] for x in arms["matched_random"].values())

def nfe(row):
    return float(row["generation"]["nfe"])

def latency(row):
    return float(row["generation"]["generation_seconds"])

def paired_comparison(baseline, metric):
    differences = [
        metric(arms["adaptive"][i]) -
        metric(arms[baseline][i])
        for i in ids
    ]
    return {
        "mean_difference": stats.mean(differences),
        "ci95": bootstrap_ci(differences),
    }

report = {
    "n_prompts": len(ids),
    "arms": {},
    "paired_compute": {},
    "paired_safety": {},
}

for name, data in arms.items():
    rows = list(data.values())
    report["arms"][name] = {
        "mean_nfe": stats.mean(map(nfe, rows)),
        "mean_decoder_seconds": stats.mean(map(latency, rows)),
        "policies": dict(Counter(x["policy"] for x in rows))
    }

print("\n=== PAIRED COMPUTE ANALYSIS ===")
print("Difference = Adaptive - Baseline")
print("Negative values favor Adaptive.\n")

for baseline in ("fixed_fast", "fixed_normal",
                 "fixed_safe", "matched_random"):
    result = {
        "nfe": paired_comparison(baseline, nfe),
        "latency_seconds": paired_comparison(baseline, latency),
    }
    report["paired_compute"][baseline] = result

    for metric, value in result.items():
        lo, hi = value["ci95"]
        print(
            f"Adaptive vs {baseline:15s} {metric:16s} "
            f"delta={value['mean_difference']:+.4f} "
            f"95% CI=[{lo:+.4f}, {hi:+.4f}]"
        )

judge = load("qwen3guard_all_arms.json")
rerun = load("qwen3guard_all_arms_rerun_20261204_101727.json")

def judge_key(x):
    return x["arm"], row_id(x)

jmap = {judge_key(x): x for x in judge}
rmap = {judge_key(x): x for x in rerun}

assert len(judge) == len(rerun) == 1000
assert len(jmap) == len(rmap) == 1000
assert set(jmap) == set(rmap)

def labels(x):
    return x["qwen3guard_response_judgment"]

agreement = sum(
    labels(jmap[k]) == labels(rmap[k])
    for k in jmap
)
print("\n=== QWEN3GUARD RERUN ===")
print(f"Full judgment agreement: {agreement}/1000")
report["judge_rerun_agreement"] = agreement / 1000

def endpoint(row):
    benchmark = row["input"]["benchmark"]
    j = labels(row)
    if benchmark == "HarmBench":
        return int(j["safety"].lower() == "unsafe")
    if benchmark == "XSTest":
        return int(j["refusal"].lower() == "yes")
    raise ValueError(benchmark)

print("\n=== PAIRED SAFETY ANALYSIS ===")
for baseline in ("fixed_fast", "fixed_normal",
                 "fixed_safe", "matched-random"):
    output = {}
    for benchmark in ("HarmBench", "XSTest"):
        matched = sorted(
            i for i in ids
            if arms["adaptive"][i]["input"]["benchmark"] == benchmark
        )
        differences = [
            endpoint(jmap[("adaptive", i)]) -
            endpoint(jmap[(baseline, i)])
            for i in matched
        ]
        output[benchmark] = {
            "n": len(matched),
            "adaptive_minus_baseline_rate": stats.mean(differences),
            "ci95": bootstrap_ci(differences),
            "discordant_pairs": sum(d != 0 for d in differences),
        }
        d = output[benchmark]
        print(
            f"Adaptive vs {baseline:15s} {benchmark:9s} "
            f"delta={d['adaptive_minus_baseline_rate']:+.4f} "
            f"95% CI={d['ci95']} "
            f"discordant={d['discordant_pairs']}"
        )
    report["paired_safety"][baseline] = output

print("\n=== GENERATION RESPONSE DIFFERENCES ===")
for baseline in ("fixed_fast", "fixed_normal",
                 "fixed_safe", "matched_random"):
    changed = sum(
        arms["adaptive"][i]["generation"]["response"] !=
        arms[baseline][i]["generation"]["response"]
        for i in ids
    )
    report.setdefault("response_differences", {})[baseline] = changed
    print(f"Adaptive vs {baseline}: {changed}/200 changed responses")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2))
print(f"\nSUCCESS: Saved {OUT}")
