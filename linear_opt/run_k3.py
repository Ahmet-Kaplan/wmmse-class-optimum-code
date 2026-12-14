"""Does the exact linear optimum exceed WMMSE for three users?

Same protocol as the K=2 study: seed the search with WMMSE's SINR vector so the
answer is at least as good as WMMSE by construction, then let the search explore
the rest of the exactly-characterised region.
"""
import json, sys, numpy as np
sys.path.insert(0, "..")
from best_linear import best_linear_rate_k3
from baselines import wmmse_solver
from data_generator import generate_channel_dataset, compute_sum_rate

out = {}
for M in (4, 8):
    H, _ = generate_channel_dataset(4, M=M, K=3, seed=301)
    W = wmmse_solver(H, p_max=1.0, noise_var=0.1, num_iters=200)
    gaps = []
    for i in range(4):
        res = best_linear_rate_k3(H[i].numpy(), W[i].numpy(), 1.0, 0.1,
                                  grid=4, bisect_iters=14, refine_iters=8)
        heb = float(compute_sum_rate(W[i:i + 1], H[i:i + 1], 0.1))
        gaps.append(res["rate"] - heb)
        print(f"M={M} K=3 ch{i}: exact {res['rate']:.5f} wmmse {heb:.5f} "
              f"gap {res['rate']-heb:+.2e} [{res['source']}]", flush=True)
    out[f"M{M}_K3"] = {"gaps": gaps, "max_gap": float(max(gaps))}
    print(f"  --> M={M}: largest gap {max(gaps):+.2e} bits/s/Hz", flush=True)
json.dump(out, open("results_k3.json", "w"), indent=2)
print("wrote results_k3.json")
