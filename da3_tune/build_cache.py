"""Cache resized stereo images, raw LiDAR depth png, K, B, R_cam2vert for train+test (read-only on the dataset)."""
import os, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from da3_tune.common import *
for split, training in (('train', True), ('test', False)):
    ds = get_ds(training)
    def one(i):
        s = ds.data_all[i]; t = s['time']; calib = ds.get_lidar2cam(t)
        base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
        d = cv2.imread(f'{base}/depth_half/{t}.png', cv2.IMREAD_UNCHANGED); assert d.shape == (FH, FW) and d.dtype == np.uint16, (d.shape, d.dtype)
        return load(f'{base}/left_half/{t}.jpg'), load(f'{base}/right_half/{t}.jpg'), d, calib['K'].astype(np.float64), float(calib['B']), cam2vert(ds, s, calib), t, s['path']
    with ThreadPoolExecutor(32) as ex: r = list(ex.map(one, range(len(ds))))
    np.savez(f'{OUT}/cache_{split}.npz', left=np.stack([x[0] for x in r]), right=np.stack([x[1] for x in r]), depth=np.stack([x[2] for x in r]),
             K=np.stack([x[3] for x in r]), B=np.array([x[4] for x in r]), Rcv=np.stack([x[5] for x in r]), time=np.array([x[6] for x in r]), path=np.array([x[7] for x in r]))
    print(split, len(r), flush=True)
