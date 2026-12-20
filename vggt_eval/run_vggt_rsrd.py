"""Run VGGT on the RoadBEV RSRD test split and score elevation maps against the LiDAR GT.
Run from the RoadBEV repo root. Variants:
  mono_height : single left image, scale fixed by the 1.1 m camera-height prior (no GT used)
  mono_oracle : single left image, scale = median(GT lidar depth / predicted depth)  (uses GT)
  stereo_base : left+right pair, scale fixed by the known stereo baseline (no GT used)
  stereo_oracle: left+right pair, depth of left view, oracle scale
"""
import sys, os, pickle, argparse, json
import numpy as np, torch, cv2
from scipy.interpolate import griddata
sys.path.insert(0, os.getcwd()); sys.path.insert(1, '/data/dc-projects/roadbev_repro/third_party/vggt')
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from utils.dataset import RSRD

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/dc-projects/roadbev_repro/vggt_out'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out + '/maps', exist_ok=True)
ds = RSRD(training=False, stereo=False, down_scale=4)
W, H = 518, 294                     # VGGT input (width 518, height rounded to a multiple of 14)
dev = 'cuda'
model = VGGT.from_pretrained('facebook/VGGT-1B').to(dev).eval()
centers = ds.map_centers.numpy()    # [Z*X, 2] (x, z), row 0 = far
NZ, NX = ds.num_grids_z, ds.num_grids_x
x0, x1, z0, z1 = float(ds.roi_x[0]), float(ds.roi_x[1]), float(ds.roi_z[0]), float(ds.roi_z[1])

def load(path):
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im).permute(2, 0, 1).float() / 255.

def cam2vert(sample, calib):
    R_cur2enu = ds.get_RT_lidar(sample)
    pitch, roll, _ = ds.matrix2euler(calib['R'] @ np.linalg.inv(R_cur2enu)); pitch -= 1.5708
    RX = np.array([[1, 0, 0], [0, np.cos(pitch), np.sin(pitch)], [0, -np.sin(pitch), np.cos(pitch)]])
    RZ = np.array([[np.cos(roll), np.sin(roll), 0], [-np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return RX @ RZ

def elev_map(pv):
    """pv: [N,3] metric points in the vertical camera frame -> [NZ,NX] elevation in cm (nan where no support)"""
    m = (pv[:, 0] > x0 - .3) & (pv[:, 0] < x1 + .3) & (pv[:, 2] > z0 - .5) & (pv[:, 2] < z1 + .8)
    if m.sum() < 50: return np.full((NZ, NX), np.nan, np.float32)
    e = griddata(pv[m][:, [0, 2]], (ds.base_height - pv[m][:, 1]) * 100, centers, method='linear')
    return e.reshape(NZ, NX).astype(np.float32)

def height_scale(pv):
    s = 1.0
    m = np.ones(len(pv), bool)
    for _ in range(6):
        s = ds.base_height / np.median(pv[m, 1])
        q = pv * s
        m2 = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        if m2.sum() < 50: break
        m = m2
    return s

@torch.no_grad()
def infer(imgs):
    x = torch.stack(imgs)[None].to(dev)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p = model(x)
    extr, intr = pose_encoding_to_extri_intri(p['pose_enc'].float(), (H, W))
    return p['depth'][0, :, :, :, 0].float().cpu().numpy(), p['depth_conf'][0].float().cpu().numpy(), extr[0].cpu().numpy(), intr[0].cpu().numpy()

uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
rec = []
n = len(ds) if not args.limit else args.limit
for i in range(n):
    s = ds.data_all[i]; t = s['time']; calib = ds.get_lidar2cam(t)
    base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
    K = calib['K'].astype(np.float64).copy(); K[0] *= W / 960.; K[1] *= H / 540.
    Kinv = np.linalg.inv(K); Rcv = cam2vert(s, calib)
    rays = (Kinv @ np.stack([uu.ravel(), vv.ravel(), np.ones(W * H)]))          # [3, HW], z = 1
    L, R = load(f'{base}/left_half/{t}.jpg'), load(f'{base}/right_half/{t}.jpg')
    # GT lidar depth (png, metres*256) sampled at VGGT resolution, for the oracle scale only
    gd = cv2.imread(f'{base}/depth_half/{t}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.
    ys, xs = np.nonzero(gd > 0)
    pu = np.clip((xs * W / 960.).astype(int), 0, W - 1); pv_ = np.clip((ys * H / 540.).astype(int), 0, H - 1)
    out = {}; info = {'time': t}
    for name, imgs in (('mono', [L]), ('stereo', [L, R])):
        d, conf, extr, intr = infer(imgs)
        d0 = d[0]
        pts = (rays * d0.ravel()).T                                             # unit-less camera-frame points
        pvert = pts @ Rcv.T
        s_or = float(np.median(gd[ys, xs] / np.maximum(d0[pv_, pu], 1e-6)))
        info[f'{name}_fx_pred'] = float(intr[0][0, 0]); info['fx_gt'] = float(K[0, 0])
        out[f'{name}_oracle'] = elev_map(pvert * s_or); info[f'{name}_s_oracle'] = s_or
        if name == 'mono':
            sh = height_scale(pvert); out['mono_height'] = elev_map(pvert * sh); info['mono_s_height'] = float(sh)
        else:
            C2 = -extr[1][:3, :3].T @ extr[1][:3, 3]
            sb = float(calib['B'] / max(np.linalg.norm(C2), 1e-9)); out['stereo_base'] = elev_map(pvert * sb)
            info['stereo_s_base'] = sb; info['stereo_C2_dir'] = (C2 / max(np.linalg.norm(C2), 1e-9)).tolist()
    np.savez_compressed(f'{args.out}/maps/{t}.npz', **out)
    rec.append(info)
    if i % 25 == 0: print(i, n, info, flush=True)
json.dump(rec, open(args.out + '/info.json', 'w'))
