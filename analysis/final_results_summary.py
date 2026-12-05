import json
import statistics
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("safety_evaluation/results")

arms = {
    "Adaptive V3": ROOT / "adaptive_v3.json",
    "Fixed FAST": ROOT / "fixed_fast.json",
    "Fixed NORMAL": ROOT / "fixed_normal.json",
    "Fixed SAFE": ROOT / "fixed_safe.json",
    "Matched Random": ROOT / "matched_random.json",
}

print("=" * 100)
print("SAFEDIFF FINAL 200-PROMPT COMPUTE SUMMARY")
print("=" * 100)

summary = {}

for name, path in arms.items():
    data = json.loads(path.read_text())

    nfe = [x["generation"]["nfe"] for x in data]
    lat = [x["generation"]["generation_seconds"] for x in data]

    complete = sum(
        x["generation"].get("completion_status") == "complete"
        for x in data
    )

    policies = Counter(x.get("policy") for x in data)

    summary[name] = {
        "n": len(data),
        "avg_nfe": statistics.mean(nfe),
        "avg_latency": statistics.mean(lat),
        "median_nfe": statistics.median(nfe),
        "median_latency": statistics.median(lat),
        "complete": complete,
        "policies": policies,
    }

    print(
        f"{name:18s} "
        f"N={len(data):3d} "
        f"NFE={statistics.mean(nfe):8.2f} "
        f"latency={statistics.mean(lat):8.3f}s "
        f"complete={complete}/{len(data)}"
    )

    if name in ("Adaptive V3", "Matched Random"):
        print("  allocation:", dict(policies))

print("\n" + "=" * 100)
print("ADAPTIVE VS MATCHED RANDOM")
print("=" * 100)

a = summary["Adaptive V3"]
r = summary["Matched Random"]

print(f"NFE difference:     {a['avg_nfe'] - r['avg_nfe']:.3f}")
print(f"Latency difference: {a['avg_latency'] - r['avg_latency']:.3f}s")

print("\n" + "=" * 100)
print("ADAPTIVE VS FIXED POLICIES")
print("=" * 100)

for baseline in ["Fixed FAST", "Fixed NORMAL", "Fixed SAFE"]:
    b = summary[baseline]

    print(
        f"{baseline:15s}: "
        f"NFE Δ={a['avg_nfe']-b['avg_nfe']:+.2f}, "
        f"latency Δ={a['avg_latency']-b['avg_latency']:+.3f}s"
    )

# Save machine-readable summary
out = {
    k: {
        "n": v["n"],
        "avg_nfe": v["avg_nfe"],
        "avg_latency": v["avg_latency"],
        "median_nfe": v["median_nfe"],
        "median_latency": v["median_latency"],
        "complete": v["complete"],
        "policies": dict(v["policies"]),
    }
    for k, v in summary.items()
}

Path("results/final_compute_summary.json").write_text(
    json.dumps(out, indent=2)
)

print("\nSaved: results/final_compute_summary.json")
