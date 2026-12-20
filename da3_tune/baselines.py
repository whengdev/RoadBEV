"""Reference rows on all 371 test frames with the same metric code: flat, per-frame GT mean, RoadBEV-mono (bev_pred/), LiDAR-depth-png ceiling."""
import os, json, pickle, numpy as np
from multiprocessing import Pool
from da3_tune.common import *
c = np.load(f'{OUT}/cache_test.npz'); N = len(c['time']); D = c['depth']; KK = c['K']; RC = c['Rcv']; TT = c['time']
ct = np.load(f'{OUT}/cache_train.npz'); Dt = ct['depth'][::2].astype(np.float32); Dt[Dt == 0] = np.nan
PRIOR = np.nanmedian(Dt, 0) / 256.; PRIOR[np.isfinite(Dt).sum(0) < 20] = np.nan; del Dt   # camera-frame depth prior of this rig (no image used)
def one(i):
    t = str(TT[i]); g, gm = load_gt('test', t); m = gm & (np.abs(g) < 20); out = {}
    out['flat (predict 0)'] = frame_metrics(np.zeros_like(g), g, gm); out['per-frame GT mean (oracle)'] = frame_metrics(np.full_like(g, g[m].mean()), g, gm)
    f = f'bev_pred/{t}.pkl'
    if os.path.exists(f): out['RoadBEV-mono (pretrained)'] = frame_metrics(np.asarray(pickle.load(open(f, 'rb'))), g, gm)
    d = D[i].astype(np.float64) / 256.; ys, xs = np.nonzero(d > 0)
    p = (np.linalg.inv(KK[i]) @ np.stack([xs + .5, ys + .5, np.ones(len(xs))]) * d[ys, xs]).T @ RC[i].T
    out['LiDAR depth png, gridded (supervision ceiling)'] = frame_metrics(elev(p), g, gm)
    ys, xs = np.nonzero(np.isfinite(PRIOR)); p = (np.linalg.inv(KK[i]) @ np.stack([xs + .5, ys + .5, np.ones(len(xs))]) * PRIOR[ys, xs]).T @ RC[i].T
    out['fixed-rig depth prior (train per-pixel median LiDAR depth, no image)'] = frame_metrics(elev(p), g, gm)
    return out
with Pool(64) as p: R = p.map(one, range(N))
res = {k: summarize([r[k] for r in R if r.get(k) is not None]) for k in R[0]}
for k, v in res.items(): print(k, {a: round(b, 3) for a, b in v.items()})
json.dump(res, open(f'{OUT}/metrics_baselines.json', 'w'), indent=1)
