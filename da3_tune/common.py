"""Shared geometry / data / metric helpers for the DA3 RSRD fine-tune experiment.
Conventions copied from utils/dataset.py, vggt_eval/run_da3_rsrd.py and vggt_eval/score_all.py."""
import os, sys, pickle, numpy as np, cv2
from scipy.interpolate import griddata
sys.path.insert(0, os.getcwd())
from utils.dataset import RSRD
OUT = '/data/dc-projects/roadbev_repro/da3_tune_out'
RES = int(os.environ.get('DA3_RES', 504)); W, H = {504: (504, 280), 952: (952, 532)}[RES]   # network input (same as run_da3_rsrd.py RES)
SUF = '' if RES == 504 else f'_{RES}'
FW, FH = 960, 540        # half-res image / LiDAR depth png size
_ds = {}
def get_ds(training):
    if training not in _ds: _ds[training] = RSRD(training=training, stereo=False, down_scale=4)
    return _ds[training]
ds0 = get_ds(False)
centers = ds0.map_centers.numpy(); NZ, NX = ds0.num_grids_z, ds0.num_grids_x
x0, x1, z0, z1 = float(ds0.roi_x[0]), float(ds0.roi_x[1]), float(ds0.roi_z[0]), float(ds0.roi_z[1])
BASE_H = ds0.base_height
def load(path): return cv2.resize(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
def cam2vert(ds, sample, calib):
    R_cur2enu = ds.get_RT_lidar(sample)
    pitch, roll, _ = ds.matrix2euler(calib['R'] @ np.linalg.inv(R_cur2enu)); pitch -= 1.5708
    RX = np.array([[1, 0, 0], [0, np.cos(pitch), np.sin(pitch)], [0, -np.sin(pitch), np.cos(pitch)]])
    RZ = np.array([[np.cos(roll), np.sin(roll), 0], [-np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return RX @ RZ
def elev(pv):
    m = (pv[:, 0] > x0 - .3) & (pv[:, 0] < x1 + .3) & (pv[:, 2] > z0 - .5) & (pv[:, 2] < z1 + .8)
    if m.sum() < 50: return np.full((NZ, NX), np.nan, np.float32)
    return griddata(pv[m][:, [0, 2]], (BASE_H - pv[m][:, 1]) * 100, centers, method='linear').reshape(NZ, NX).astype(np.float32)
def height_scale(pv):
    m = np.ones(len(pv), bool)
    for _ in range(6):
        if not np.isfinite(np.median(pv[m, 1])) or np.median(pv[m, 1]) <= 0: return np.nan
        s = BASE_H / np.median(pv[m, 1]); q = pv * s
        m2 = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        if m2.sum() < 50: break
        m = m2
    return s
def K_net(K960):
    K = K960.astype(np.float64).copy(); K[0] *= W / float(FW); K[1] *= H / float(FH); return K
def rays_net(K960):
    K = K_net(K960); uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    return np.linalg.inv(K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(W * H)])
def detrend(e, zz, xx):
    A = np.stack([zz, xx, np.ones_like(zz)], 1); return e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
def frame_metrics(p, g, gm):
    """score_all.py row: abs, rmse, >0.5%, mean offset, offset-removed abs, plane-removed abs, relief corr, coverage"""
    gm = gm & (np.abs(g) < 20); zz, xx = np.indices(g.shape).astype(float)
    m = gm & np.isfinite(p)
    if m.sum() < 100: return None
    e = p[m] - g[m]; a = np.abs(e); pd, gd = detrend(p[m], zz[m], xx[m]), detrend(g[m], zz[m], xx[m])
    r = np.corrcoef(pd, gd)[0, 1] if pd.std() > 1e-6 else np.nan
    return [a.mean(), np.sqrt((e ** 2).mean()), (a > .5).mean() * 100, e.mean(), np.abs(e - e.mean()).mean(), np.abs(pd - gd).mean(), r, m.sum() / gm.sum()]
def summarize(rows):
    a = np.array(rows, dtype=np.float64)
    return dict(frames=len(a), abs=a[:, 0].mean(), rmse=a[:, 1].mean(), gt05=a[:, 2].mean(), off_mean=a[:, 3].mean(), off_std=a[:, 3].std(),
                abs_off=a[:, 4].mean(), abs_plane=a[:, 5].mean(), corr=float(np.nanmedian(a[:, 6])), cover=a[:, 7].mean())
def load_gt(split, t):
    g, gm = pickle.load(open(f'/data/dc-projects/roadbev_repro/data/preprocessed_dl/{split}/{t}.pkl', 'rb'))
    return g.numpy(), gm.numpy()
def load_cache(split):
    c = dict(np.load(f'{OUT}/cache_{split}.npz'))
    if SUF: c.update(np.load(f'{OUT}/cache_{split}{SUF}.npz'))   # higher-res images; depth/calib shared
    return c
