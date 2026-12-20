"""Sanity: LiDAR depth png -> points -> levelled -> gridded elevation vs preprocessed GT map, for pixel-centre offset 0 / 0.5."""
import numpy as np
from da3_tune.common import *
for split in ('test', 'train'):
    c = np.load(f'{OUT}/cache_{split}.npz'); idx = np.arange(0, len(c['time']), 12)
    D = c['depth']; print(split, 'valid px/frame', np.mean([(D[i] > 0).sum() for i in idx]), 'depth range', np.percentile(D[idx][D[idx] > 0] / 256., [1, 50, 99]))
    for off in (0.0, 0.5):
        rows = []
        for i in idx:
            d = D[i].astype(np.float64) / 256.; ys, xs = np.nonzero(d > 0); K = c['K'][i]
            p = (np.linalg.inv(K) @ np.stack([xs + off, ys + off, np.ones(len(xs))]) * d[ys, xs]).T @ c['Rcv'][i].T
            g, gm = load_gt(split, str(c['time'][i])); r = frame_metrics(elev(p), g, gm)
            if r: rows.append(r)
        print(split, 'off', off, {k: round(v, 3) for k, v in summarize(rows).items()}, flush=True)
