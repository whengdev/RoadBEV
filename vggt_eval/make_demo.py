"""Build a small static gallery: per test frame, the input image with the evaluated road patch outlined,
LiDAR ground truth, RoadBEV-mono, VGGT single-frame and VGGT multi-frame elevation maps, and their error maps."""
import sys, os, pickle, json, argparse, html
import numpy as np, cv2, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.getcwd()); from utils.dataset import RSRD
ap = argparse.ArgumentParser(); ap.add_argument('--mv', default='T6_fused_height'); ap.add_argument('--n', type=int, default=24); ap.add_argument('--per', default='per_frame_abs_err.json')
ap.add_argument('--out', default='/data/dc-projects/roadbev_repro/demo'); a = ap.parse_args()
O = '/data/dc-projects/roadbev_repro/vggt_out'; GT = '/data/dc-projects/roadbev_repro/data/preprocessed_dl/test'
ds = RSRD(training=False, stereo=False, down_scale=1)
DIV = LinearSegmentedColormap.from_list('div', ['#1f5fa8', '#8fb4dc', '#f3f3f1', '#e6a08a', '#b5341f']); DIV.set_bad('#b9b9b4')
SEQ = LinearSegmentedColormap.from_list('seq', ['#dbe8f6', '#a9c4e6', '#4f86c6', '#1f4e8c', '#0c2646']); SEQ.set_bad('#b9b9b4')
cols = [('LiDAR', None), ('RoadBEV stereo', 'RoadBEV-stereo (pretrained)'), ('RoadBEV mono', 'RoadBEV-mono (pretrained)'), ('VGGT 6 fr.', 'T6_ref_height'), ('DA3 Base 6 fr.', 'DA3_base_6F_504_height')]
KEYS = [k for _, k in cols if k]
per = json.load(open(O + '/' + a.per))
ok = [i for i in range(len(ds)) if all(k in per.get(ds.data_all[i]['time'], {}) for k in KEYS)]
pick = [ok[int(round(j))] for j in np.linspace(0, len(ok) - 1, a.n)]
def roi_outline(i):
    s = ds.data_all[i]; calib = ds.get_lidar2cam(s['time'])
    R_cur2enu = ds.get_RT_lidar(s); p, r, _ = ds.matrix2euler(calib['R'] @ np.linalg.inv(R_cur2enu)); p -= 1.5708
    RX = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]]); RZ = np.array([[np.cos(r), np.sin(r), 0], [-np.sin(r), np.cos(r), 0], [0, 0, 1]])
    Rv2c = np.linalg.inv(RX @ RZ); x0, x1, z0, z1 = [float(v) for v in (*ds.roi_x, *ds.roi_z)]
    edge = [(x, z0) for x in np.linspace(x0, x1, 20)] + [(x1, z) for z in np.linspace(z0, z1, 20)] + [(x, z1) for x in np.linspace(x1, x0, 20)] + [(x0, z) for z in np.linspace(z1, z0, 20)]
    P = np.array([[x, ds.base_height, z] for x, z in edge]).T; uv = calib['K'] @ (Rv2c @ P); return (uv[:2] / uv[2]).T
rows = []
for i in pick:
    s = ds.data_all[i]; t = s['time']; base = os.path.join(ds.data_path, s['path'][s['path'].find('/') + 1:])
    g, gm = pickle.load(open(f'{GT}/{t}.pkl', 'rb')); g = g.numpy(); gm = gm.numpy() & (np.abs(g) < 20)
    v2 = np.load(f'{O}/mv_maps/{t}.npz'); v3 = np.load(f'{O}/da3_maps/{t}.npz')
    P = {'RoadBEV-mono (pretrained)': np.asarray(pickle.load(open(f'bev_pred/{t}.pkl', 'rb'))), 'RoadBEV-stereo (pretrained)': np.asarray(pickle.load(open(f'bev_pred_stereo/{t}.pkl', 'rb'))), 'T6_ref_height': v2['T6_ref_height'], **{k: v3[k] for k in KEYS if k.startswith('DA3')}}
    lo, hi = np.percentile(g[gm], [1, 99]); lo, hi = lo - 1.5, hi + 1.5
    img = cv2.cvtColor(cv2.imread(f'{base}/left_half/{t}.jpg'), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(15, 4.9), dpi=110, facecolor='white')
    gs = fig.add_gridspec(2, 10, width_ratios=[6.6, .35, 1, 1, 1, 1, 1, .02, .16, .05], height_ratios=[1, 1], wspace=.18, hspace=.16, left=.01, right=.965, top=.93, bottom=.04)
    ax = fig.add_subplot(gs[:, 0]); ax.imshow(img); o = roi_outline(i); ax.plot(o[:, 0], o[:, 1], color='#ffd21f', lw=1.6); ax.set_xlim(0, 960); ax.set_ylim(540, 0); ax.axis('off')
    ax.set_title(f'{t}   outlined: evaluated patch, 1.9 m wide, 2.2 to 7.1 m ahead', fontsize=9, loc='left', color='#222')
    for c, (lab, key) in enumerate(cols):
        ax = fig.add_subplot(gs[0, 2 + c]); m = np.where(gm, g, np.nan) if key is None else P[key]
        im1 = ax.imshow(m, cmap=SEQ, vmin=lo, vmax=hi, aspect='auto', interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab, fontsize=7.8, color='#222'); ax.set_facecolor('#eeeeec')
        if c == 0:
            ax.set_ylabel('distance ahead, m', fontsize=8, color='#444'); ax.set_yticks([0, 163]); ax.set_yticklabels(['7.1', '2.2'], fontsize=7)
        if key is not None:
            ax = fig.add_subplot(gs[1, 2 + c]); e = np.where(gm, P[key] - g, np.nan)
            im2 = ax.imshow(e, cmap=DIV, vmin=-6, vmax=6, aspect='auto', interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor('#eeeeec')
            ax.set_title(f'MAE {per[t][key]:.2f} cm', fontsize=8.5, color='#222')
            if c == 1: ax.set_ylabel('prediction minus LiDAR', fontsize=8, color='#444')
    cb = fig.colorbar(im1, cax=fig.add_subplot(gs[0, 8]), extend='both'); cb.set_label('elevation, cm vs reference plane', fontsize=8); cb.ax.tick_params(labelsize=7)
    cb = fig.colorbar(im2, cax=fig.add_subplot(gs[1, 8]), extend='both'); cb.set_label('error, cm', fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(f'{a.out}/frame_{t}.jpg', pil_kwargs={'quality': 86}); plt.close(fig)
    rows.append((t, s['path'].split('/')[-1], per[t]))
json.dump({'keys': KEYS, 'rows': rows}, open(a.out + '/frames.json', 'w')); print(len(rows), 'frames ->', a.out)
