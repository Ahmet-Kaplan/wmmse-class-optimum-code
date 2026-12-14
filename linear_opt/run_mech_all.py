import json, sys
import numpy as np
import torch
sys.path.insert(0, '..')
from baselines import wmmse_step, zero_forcing_beamforming
from best_linear import achieved_sinrs
from data_generator import generate_channel_dataset, compute_sum_rate

R_RESTARTS, RESTART_ITERS, DEEP_ITERS = 20, 500, 2000
N_MAP = {(4,3): 4, (4,4): 5}
SIGMA = 0.1

def run_wmmse(H_one, W0, sigma, iters):
    W = W0
    for _ in range(iters):
        W = wmmse_step(W, H_one, noise_var=sigma, p_max=1.0)
    return W

recs = {}
for f in ('results_strengthened_m4.json',):
    recs.update(json.load(open(f)))
out = {}
for M, K, seed, ch in [(4,3,42,0),(4,3,789,1),(4,4,1111,2),(4,4,123,2)]:
    H, _ = generate_channel_dataset(N_MAP[(M,K)], M=M, K=K, seed=seed)
    H_one = H[ch:ch+1]
    W_deep = run_wmmse(H_one, zero_forcing_beamforming(H_one, p_max=1.0), SIGMA, DEEP_ITERS)
    r_deep = float(compute_sum_rate(W_deep, H_one, SIGMA))
    g_deep = [float(x) for x in achieved_sinrs(H[ch].numpy(), W_deep[0].numpy(), SIGMA)]
    r_ms, g_ms = r_deep, g_deep
    gen = torch.Generator().manual_seed(104729*seed+ch)
    for _ in range(R_RESTARTS):
        W0 = torch.randn(1, M, K, dtype=H_one.dtype, generator=gen)/np.sqrt(M)
        Wr = run_wmmse(H_one, W0, SIGMA, RESTART_ITERS)
        r_r = float(compute_sum_rate(Wr, H_one, SIGMA))
        if r_r > r_ms:
            r_ms, g_ms = r_r, [float(x) for x in achieved_sinrs(H[ch].numpy(), Wr[0].numpy(), SIGMA)]
    rec = recs[f'M{M}_K{K}_s{seed}_c{ch}']
    assert abs(r_deep-rec['wmmse_deep'])<1e-9 and abs(r_ms-rec['wmmse_best_restart'])<1e-9, (M,K,seed,ch)
    out[f'M{M}_K{K}_s{seed}_c{ch}'] = {'wmmse_deep_rate': r_deep, 'wmmse_deep_sinrs': g_deep,
        'opt_rate': max(r_deep,r_ms), 'opt_sinrs': g_ms, 'gap': max(r_deep,r_ms)-r_deep}
    print(f'({M},{K}) s{seed} c{ch}: deep {[round(v,4) for v in g_deep]}')
    print(f'             opt  {[round(v,4) for v in g_ms]}  gap={max(r_deep,r_ms)-r_deep:.4f}')
json.dump(out, open('results_mech_all.json','w'), indent=1)
print('ok')
