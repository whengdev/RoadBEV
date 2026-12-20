"""Temporal neighbours exactly as vggt_eval/run_da3_rsrd.py: up to 5 nearest-in-time left frames of the same drive within 1.2 s.
Also the right images of the first 4 neighbours (for the stereo+temporal variant). Missing neighbours are padded by repeating the last available one (nbn = true count)."""
import os, numpy as np
from concurrent.futures import ThreadPoolExecutor
from da3_tune.common import *
sec = lambda t: int(t[8:10]) * 3600 + int(t[10:12]) * 60 + float(t[12:])
for split, training in (('train', True), ('test', False)):
    ds = get_ds(training); names_cache = {}
    def one(i):
        s = ds.data_all[i]; t = s['time']; base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
        if base not in names_cache: names_cache[base] = sorted(x[:-4] for x in os.listdir(base + '/left_half'))
        nb = sorted([x for x in names_cache[base] if x != t and abs(sec(x) - sec(t)) <= 1.2], key=lambda x: abs(sec(x) - sec(t)))[:5]
        n = len(nb); nb = (nb + [nb[-1] if nb else t] * 5)[:5]
        return np.stack([load(f'{base}/left_half/{x}.jpg') for x in nb]), (np.stack([load(f'{base}/right_half/{x}.jpg') for x in nb[:4]]) if not SUF else np.zeros(1, np.uint8)), n
    with ThreadPoolExecutor(48) as ex: r = list(ex.map(one, range(len(ds))))
    nbn = np.array([x[2] for x in r]); print(split, len(r), 'neighbour-count histogram', np.bincount(nbn, minlength=6), flush=True)
    np.savez(f'{OUT}/cache_{split}_nb{SUF}.npz', nbL=np.stack([x[0] for x in r]), nbR=np.stack([x[1] for x in r]), nbn=nbn)
