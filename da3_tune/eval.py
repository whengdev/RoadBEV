"""Evaluate zero-shot or tuned DA3-BASE on the 371 RSRD test frames; gridding/scales as vggt_eval/run_da3_rsrd.py, metrics as score_all.py."""
import os, json, argparse, numpy as np, torch
from multiprocessing import Pool
from da3_tune.common import *
from da3_tune.model import *
ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True, choices=['M', 'S', 'SU', 'T', 'ST']); ap.add_argument('--ckpt', default=''); ap.add_argument('--name', required=True)
ap.add_argument('--split', default='test'); ap.add_argument('--eb', type=int, default=16); a = ap.parse_args()
c = load_cache(a.split); N = len(c['time']); dev = 'cuda'
net = load_da3(dev); asis = None
if a.ckpt:
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); net.load_state_dict(ck['net']); asis = float(np.exp(ck['log_s'])); print('ckpt epoch', ck['epoch'], 'scale', asis)
NB = dict(np.load(f'{OUT}/cache_{a.split}_nb{SUF}.npz')) if a.mode in ('T', 'ST') else None
net.eval(); Dp = []
with torch.no_grad():
    for j in range(0, N, a.eb):
        s = np.arange(j, min(j + a.eb, N)); x = prep(c['left'][s], c['right'][s], 'M' if a.mode == 'M' else 'S', dev, views=views_for(a.mode, c, NB, s))
        ext, ixt = stereo_cams(c['K'][s], c['B'][s], dev) if a.mode == 'S' else (None, None)
        Dp.append(net_depth(net, x, ext, ixt).cpu().numpy().astype(np.float64))
Dp = np.concatenate(Dp); GD = c['depth']; KK = c['K']; RC = c['Rcv']; TT = c['time']
def one(i):
    d = Dp[i]; gd = GD[i].astype(np.float32) / 256.; ys, xs = np.nonzero(gd > 0)
    pu = np.clip((xs * W / 960.).astype(int), 0, W - 1); pv_ = np.clip((ys * H / 540.).astype(int), 0, H - 1)
    pvert = (rays_net(KK[i]) * d.ravel()).T @ RC[i].T
    sc = {'oracle': float(np.median(gd[ys, xs] / np.maximum(d[pv_, pu], 1e-6))), 'height': float(height_scale(pvert))}
    if asis is not None: sc['asis'] = asis
    g, gm = load_gt(a.split, str(TT[i])); maps = {}; rows = {}
    for kn, sv in sc.items():
        maps[kn] = elev(pvert * sv) if np.isfinite(sv) else np.full((NZ, NX), np.nan, np.float32); rows[kn] = frame_metrics(maps[kn], g, gm)
    return sc, maps, rows
with Pool(48) as p: R = p.map(one, range(N), chunksize=2)
res = {}
for kn in R[0][0]:
    rows = [r[2][kn] for r in R if r[2][kn] is not None]
    if not rows: print(a.name, kn, 'no valid frames'); continue
    res[kn] = summarize(rows)
    res[kn]['scale_over_oracle_median'] = float(np.median([r[0][kn] / r[0]['oracle'] for r in R])); res[kn]['scale_over_oracle_std'] = float(np.std([r[0][kn] / r[0]['oracle'] for r in R]))
    print(a.name, kn, {k: round(v, 3) for k, v in res[kn].items()}, flush=True)
json.dump(res, open(f'{OUT}/metrics_{a.name}.json', 'w'), indent=1)
json.dump({str(TT[i]): {kn: (float(R[i][2][kn][0]) if R[i][2][kn] else None) for kn in R[i][0]} for i in range(N)}, open(f'{OUT}/perframe_abs_{a.name}.json', 'w'))
np.savez_compressed(f'{OUT}/maps_{a.name}.npz', time=TT, **{kn: np.stack([r[1][kn] for r in R]) for kn in R[0][0]})
