"""Depth Anything 3 (the four Apache-2.0 checkpoints) on the RoadBEV RSRD test split, zero-shot.
Same protocol as the VGGT runs: true intrinsics, IMU levelling, scale from the 1.1 m camera-height prior
(or from LiDAR depth = 'oracle'), reference-view depth gridded to the 164x64 elevation map."""
import sys, os, pickle, argparse, json, logging
import numpy as np, torch, cv2
from scipy.interpolate import griddata
sys.path.insert(0, os.getcwd())
from depth_anything_3.api import DepthAnything3
from utils.dataset import RSRD
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/dc-projects/roadbev_repro/vggt_out'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out + '/da3s_maps', exist_ok=True); si, sn = map(int, args.shard.split('/'))
ds = RSRD(training=False, stereo=False, down_scale=4)
centers = ds.map_centers.numpy(); NZ, NX = ds.num_grids_z, ds.num_grids_x
x0, x1, z0, z1 = float(ds.roi_x[0]), float(ds.roi_x[1]), float(ds.roi_z[0]), float(ds.roi_z[1])
sec = lambda t: int(t[8:10]) * 3600 + int(t[10:12]) * 60 + float(t[12:])
MODELS = {'small': 'DA3-SMALL', 'base': 'DA3-BASE'}
M = {k: DepthAnything3.from_pretrained('depth-anything/' + v).to('cuda').eval() for k, v in MODELS.items()}
RES = {504: (504, 280)}
for _m in M.values(): _m._align_to_input_extrinsics_intrinsics = lambda ex, ix, pred, flag=True: pred   # 2-view Umeyama is degenerate; scale by the baseline ourselves
def load(path, W, H): return cv2.resize(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
def cam2vert(sample, calib):
    R_cur2enu = ds.get_RT_lidar(sample)
    pitch, roll, _ = ds.matrix2euler(calib['R'] @ np.linalg.inv(R_cur2enu)); pitch -= 1.5708
    RX = np.array([[1, 0, 0], [0, np.cos(pitch), np.sin(pitch)], [0, -np.sin(pitch), np.cos(pitch)]])
    RZ = np.array([[np.cos(roll), np.sin(roll), 0], [-np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return RX @ RZ
def elev(pv):
    m = (pv[:, 0] > x0 - .3) & (pv[:, 0] < x1 + .3) & (pv[:, 2] > z0 - .5) & (pv[:, 2] < z1 + .8)
    if m.sum() < 50: return np.full((NZ, NX), np.nan, np.float32)
    return griddata(pv[m][:, [0, 2]], (ds.base_height - pv[m][:, 1]) * 100, centers, method='linear').reshape(NZ, NX).astype(np.float32)
def height_scale(pv):
    m = np.ones(len(pv), bool)
    for _ in range(6):
        if not np.isfinite(np.median(pv[m, 1])) or np.median(pv[m, 1]) <= 0: return np.nan
        s = ds.base_height / np.median(pv[m, 1]); q = pv * s
        m2 = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        if m2.sum() < 50: break
        m = m2
    return s
idx = [i for i in range(len(ds)) if i % sn == si]
if args.limit: idx = idx[:args.limit]
rec = []
for n_done, i in enumerate(idx):
    s = ds.data_all[i]; t = s['time']; calib = ds.get_lidar2cam(t)
    base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:]); Rcv = cam2vert(s, calib)
    names = sorted(x[:-4] for x in os.listdir(base + '/left_half'))
    nb = sorted([x for x in names if x != t and abs(sec(x) - sec(t)) <= 1.2], key=lambda x: abs(sec(x) - sec(t)))[:5]
    gd = cv2.imread(f'{base}/depth_half/{t}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.; ys, xs = np.nonzero(gd > 0)
    out = {}; info = {'time': t, 'nb': len(nb)}
    for res, (W, H) in RES.items():
        K = calib['K'].astype(np.float64).copy(); K[0] *= W / 960.; K[1] *= H / 540.
        uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
        rays = np.linalg.inv(K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(W * H)])
        pu = np.clip((xs * W / 960.).astype(int), 0, W - 1); pv_ = np.clip((ys * H / 540.).astype(int), 0, H - 1)
        ref = load(f'{base}/left_half/{t}.jpg', W, H)
        refR = load(f'{base}/right_half/{t}.jpg', W, H); Bm = float(calib['B'])
        E = np.tile(np.eye(4), (2, 1, 1)); E[1, 0, 3] = -Bm; Ks = np.tile(K, (2, 1, 1))
        runs = [('S_posed', mk, [ref, refR], True) for mk in M] + [('S_unposed', mk, [ref, refR], False) for mk in M]
        if len(nb) >= 2:
            seq = [ref, refR]
            for x in nb[:4]: seq += [load(f'{base}/left_half/{x}.jpg', W, H), load(f'{base}/right_half/{x}.jpg', W, H)]
            runs += [('ST_unposed', mk, seq, False) for mk in M]
        for tag0, mk, imgs, posed in runs:
            tag = f'{mk}_{tag0}'
            with torch.no_grad():
                p = M[mk].inference(imgs, extrinsics=E.copy(), intrinsics=Ks.copy(), process_res=res, ref_view_strategy='first') if posed else M[mk].inference(imgs, process_res=res, ref_view_strategy='first')
            d = np.asarray(p.depth[0], dtype=np.float64); assert d.shape == (H, W), (d.shape, H, W)
            pvert = (rays * d.ravel()).T @ Rcv.T
            sc = {'oracle': float(np.median(gd[ys, xs] / np.maximum(d[pv_, pu], 1e-6))), 'height': float(height_scale(pvert))}
            if True:
                ex = np.asarray(p.extrinsics, dtype=np.float64); C = [-(e[:3, :3].T @ e[:3, 3]) for e in ex]
                sc['base'] = float(Bm / max(np.linalg.norm(C[1] - C[0]), 1e-9))
            for kn, sv in sc.items():
                out[f'DA3_{tag}_{kn}'] = elev(pvert * sv) if np.isfinite(sv) else np.full((NZ, NX), np.nan, np.float32)
            info[tag] = sc
    np.savez_compressed(f'{args.out}/da3s_maps/{t}.npz', **out); rec.append(info)
    if n_done % 10 == 0: print('PROGRESS', n_done, len(idx), json.dumps(info)[:300], flush=True)
json.dump(rec, open(f'{args.out}/da3s_info_{si}.json', 'w'))
