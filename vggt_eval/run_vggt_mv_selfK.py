"""Multi-frame VGGT on the RoadBEV RSRD test split.
For each test frame: reference left image + nearest-in-time left images from the same drive (within 1.2 s).
Configs: T6  = 6 left frames;  T5S = 5 timestamps x (left,right) = 10 images.
Scales:  height (1.1 m camera-height prior), gps (RTK displacement between frames), oracle (LiDAR depth).
Surfaces: ref (reference-view depth only) and fused (all views' depth, in the reference camera frame).
"""
import sys, os, pickle, argparse, json, glob
import numpy as np, torch, cv2
from scipy.interpolate import griddata
from scipy.stats import binned_statistic_2d
sys.path.insert(0, os.getcwd()); sys.path.insert(1, '/data/dc-projects/roadbev_repro/third_party/vggt')
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from utils.dataset import RSRD

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/dc-projects/roadbev_repro/vggt_out'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out + '/mvk_maps', exist_ok=True); si, sn = map(int, args.shard.split('/'))
ds = RSRD(training=False, stereo=False, down_scale=4)
W, H = 518, 294; dev = 'cuda'
model = VGGT.from_pretrained('facebook/VGGT-1B').to(dev).eval()
centers = ds.map_centers.numpy(); NZ, NX = ds.num_grids_z, ds.num_grids_x; res = 0.03
x0, x1, z0, z1 = float(ds.roi_x[0]), float(ds.roi_x[1]), float(ds.roi_z[0]), float(ds.roi_z[1])
allinfo = {}
for f in glob.glob('/data/dc-projects/roadbev_repro/data/info/rsrd_dense_train/*'):
    s = pickle.load(open(f, 'rb')); allinfo[s['time']] = s
sec = lambda t: int(t[8:10]) * 3600 + int(t[10:12]) * 60 + float(t[12:])

def load(path):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255.
def cam2vert(sample, calib):
    R_cur2enu = ds.get_RT_lidar(sample)
    pitch, roll, _ = ds.matrix2euler(calib['R'] @ np.linalg.inv(R_cur2enu)); pitch -= 1.5708
    RX = np.array([[1, 0, 0], [0, np.cos(pitch), np.sin(pitch)], [0, -np.sin(pitch), np.cos(pitch)]])
    RZ = np.array([[np.cos(roll), np.sin(roll), 0], [-np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return RX @ RZ
def roi(pv, mx=.3, mz0=.5, mz1=.8): return (pv[:, 0] > x0 - mx) & (pv[:, 0] < x1 + mx) & (pv[:, 2] > z0 - mz0) & (pv[:, 2] < z1 + mz1)
def elev_ref(pv):
    m = roi(pv)
    if m.sum() < 50: return np.full((NZ, NX), np.nan, np.float32)
    return griddata(pv[m][:, [0, 2]], (ds.base_height - pv[m][:, 1]) * 100, centers, method='linear').reshape(NZ, NX).astype(np.float32)
def elev_fused(pv):
    m = roi(pv, 0, 0, 0)
    if m.sum() < 50: return np.full((NZ, NX), np.nan, np.float32), 0.
    q = pv[m]; e = (ds.base_height - q[:, 1]) * 100
    st = binned_statistic_2d(q[:, 2], q[:, 0], e, 'median', bins=[NZ, NX], range=[[z0, z1], [x0, x1]]).statistic[::-1].astype(np.float32)
    ok = np.isfinite(st); cov = ok.mean()
    if cov < 1 and ok.sum() > 50:
        c = centers.reshape(NZ, NX, 2); st[~ok] = griddata(c[ok], st[ok], c[~ok], method='nearest')
    return st, float(cov)
def height_scale(pv):
    m = np.ones(len(pv), bool)
    for _ in range(6):
        s = ds.base_height / np.median(pv[m, 1]); q = pv * s
        m2 = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        if m2.sum() < 50: break
        m = m2
    return s
@torch.no_grad()
def infer(imgs):
    x = torch.stack(imgs)[None].to(dev)
    with torch.autocast('cuda', dtype=torch.bfloat16): p = model(x)
    extr, intr = pose_encoding_to_extri_intri(p['pose_enc'].float(), (H, W))
    return p['depth'][0, :, :, :, 0].float().cpu().numpy(), extr[0].cpu().numpy().astype(np.float64), intr[0].cpu().numpy().astype(np.float64), p['world_points'][0].float().cpu().numpy().reshape(-1, 3).astype(np.float64)

uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); rec = []
idx = [i for i in range(len(ds)) if i % sn == si]
if args.limit: idx = idx[:args.limit]
for n_done, i in enumerate(idx):
    s = ds.data_all[i]; t = s['time']; calib = ds.get_lidar2cam(t)
    base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
    K = calib['K'].astype(np.float64).copy(); K[0] *= W / 960.; K[1] *= H / 540.
    rays = np.linalg.inv(K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(W * H)]); Rcv = cam2vert(s, calib)
    names = sorted(x[:-4] for x in os.listdir(base + '/left_half'))
    nb = sorted([x for x in names if x != t and abs(sec(x) - sec(t)) <= 1.2], key=lambda x: abs(sec(x) - sec(t)))
    gd = cv2.imread(f'{base}/depth_half/{t}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.
    ys, xs = np.nonzero(gd > 0); pu = np.clip((xs * W / 960.).astype(int), 0, W - 1); pv_ = np.clip((ys * H / 540.).astype(int), 0, H - 1)
    out = {}; info = {'time': t, 'n_neighbors_avail': len(nb)}
    for cfg, k, stereo in (('T6', 5, False),):
        fr = [t] + nb[:k]
        if len(fr) < 3: continue
        imgs = [load(f'{base}/left_half/{x}.jpg') for x in fr]
        if stereo: imgs += [load(f'{base}/right_half/{x}.jpg') for x in fr]
        d, extr, intr, wp = infer(imgs)
        pix = np.stack([uu.ravel(), vv.ravel(), np.ones(W * H)])
        Rw = extr[:, :3, :3]; tw = extr[:, :3, 3]; C = -np.einsum('nji,nj->ni', Rw, tw)       # camera centres in ref-camera frame
        C = C - C[0]; R0 = Rw[0]
        pts_ref = (np.linalg.inv(intr[0]) @ pix * d[0].ravel()).T
        allp = [((np.linalg.inv(intr[j]) @ pix * d[j].ravel()).T - tw[j]) @ Rw[j] for j in range(len(imgs))]          # world = R^T (p - t)
        allp = (np.concatenate(allp) - (-(R0.T @ tw[0]))) @ R0.T                              # into ref-camera frame (identity in practice)
        vref, vall = pts_ref @ Rcv.T, allp @ Rcv.T; vpm = wp @ Rcv.T
        sc = {'oracle': float(np.median(gd[ys, xs] / np.maximum(d[0][pv_, pu], 1e-6))), 'height': float(height_scale(vref))}
        # RTK scale: displacement of each temporal neighbour that has pose info
        num = den = 0.
        for j, x in enumerate(fr[1:], 1):
            if x in allinfo:
                a = allinfo[x]; g = ds.lla_to_enu(a['lat'], a['lon'], a['alt'] / 1000, s['lat'], s['lon'], s['alt'] / 1000)
                num += np.linalg.norm(g) * np.linalg.norm(C[j]); den += np.linalg.norm(C[j]) ** 2
        if den > 0: sc['gps'] = float(num / den)
        if stereo: sc['base'] = float(calib['B'] / max(np.median([np.linalg.norm(C[len(fr) + j] - C[j]) for j in range(len(fr))]), 1e-9))
        info[cfg] = {'frames': len(fr), 'dt_max': float(max(abs(sec(x) - sec(t)) for x in fr)), 'scales': sc}
        info[cfg]['fx_pred'] = float(intr[0][0, 0]); info[cfg]['fx_gt'] = float(K[0, 0])
        for kname, sv in sc.items():
            out[f'{cfg}K_ref_{kname}'] = elev_ref(vref * sv)
            out[f'{cfg}K_pmap_{kname}'], _ = elev_fused(vpm * sv)
            out[f'{cfg}K_fused_{kname}'], cov = elev_fused(vall * sv); info[cfg][f'fused_cov_{kname}'] = cov
    np.savez_compressed(f'{args.out}/mvk_maps/{t}.npz', **out); rec.append(info)
    if n_done % 10 == 0: print(n_done, len(idx), json.dumps(info)[:400], flush=True)
json.dump(rec, open(f'{args.out}/mvk_info_{si}.json', 'w'))
