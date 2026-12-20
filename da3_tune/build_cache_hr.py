"""Extra: 952x532 images only (depth / calib reused from the base cache). Run with DA3_RES=952."""
import os, numpy as np
from concurrent.futures import ThreadPoolExecutor
from da3_tune.common import *
assert RES == 952
for split, training in (('train', True), ('test', False)):
    ds = get_ds(training)
    def one(i):
        s = ds.data_all[i]; t = s['time']; base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
        return load(f'{base}/left_half/{t}.jpg'), load(f'{base}/right_half/{t}.jpg')
    with ThreadPoolExecutor(32) as ex: r = list(ex.map(one, range(len(ds))))
    np.savez(f'{OUT}/cache_{split}{SUF}.npz', left=np.stack([x[0] for x in r]), right=np.stack([x[1] for x in r])); print(split, len(r), flush=True)
