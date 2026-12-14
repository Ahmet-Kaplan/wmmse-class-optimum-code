"""Is the achievable SINR set convex? This decides whether a general-K theorem
is available by the natural route, so it is reported as a result rather than
left as an open question.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "..")
from convexity_probe import radial_convexity_probe, feasible_sinr_set_probe
from data_generator import generate_channel_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results_convexity.json")
out = {}
# M=16 is added for K=2, the cell the exact-optimum table shows the largest
# gap in, so the convexity statement covers the same cells the results table
# does. It costs ~2.5 min per channel and is run last.
for K, Ms in ((2, (4, 8, 16)), (3, (4, 8)), (4, (4, 8))):
    for M in Ms:
        H, _ = generate_channel_dataset(3, M=M, K=K, seed=601)
        probes = [radial_convexity_probe(H[i].numpy(), n_dir=9) for i in range(3)]
        mid = [feasible_sinr_set_probe(H[i].numpy(), seed=i) for i in range(3)]
        out[f"M{M}_K{K}"] = {
            "M": M, "K": K,
            "radial_points": sum(p["points"] for p in probes),
            "radial_violations": sum(p["violations"] for p in probes),
            "worst_excess": max(p["worst_excess"] for p in probes),
            "midpoint_pairs": sum(p["pairs_tested"] for p in mid),
            "midpoint_violations": sum(p["violations"] for p in mid),
        }
        r = out[f"M{M}_K{K}"]
        print(f"M={M} K={K}: radial {r['radial_violations']}/{r['radial_points']} "
              f"violations, worst excess {r['worst_excess']:.2e}; "
              f"midpoint {r['midpoint_violations']}/{r['midpoint_pairs']}",
              flush=True)
json.dump(out, open(OUT, "w"), indent=2)
tot_v = sum(v["radial_violations"] for v in out.values())
tot_p = sum(v["radial_points"] for v in out.values())
print(f"\nradial violations total {tot_v}/{tot_p}")
