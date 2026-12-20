import os, pickle, json, glob, numpy as np
O = '/data/dc-projects/roadbev_repro/vggt_out'; GT = '/data/dc-projects/roadbev_repro/data/preprocessed_dl/test'
def detrend(e, zz, xx):
    A = np.stack([zz, xx, np.ones_like(zz)], 1); return e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
acc = {}; per = {}
for f in sorted(glob.glob(O + '/maps/*.npz')):
    t = os.path.basename(f)[:-4]
    if os.environ.get('SUBSET') and not os.path.exists(f'{O}/da3_maps/{t}.npz', f'{O}/da3s_maps/{t}.npz'): continue
    g, gm = pickle.load(open(f'{GT}/{t}.pkl', 'rb')); g = g.numpy(); gm = gm.numpy() & (np.abs(g) < 20)
    preds = {'RoadBEV-mono (pretrained)': np.asarray(pickle.load(open(f'bev_pred/{t}.pkl', 'rb'))), 'RoadBEV-stereo (pretrained)': np.asarray(pickle.load(open(f'bev_pred_stereo/{t}.pkl', 'rb'))), 'flat (predict 0)': np.zeros_like(g), 'per-frame GT mean (oracle)': np.full_like(g, g[gm].mean())}
    for src in (f, f'{O}/mv_maps/{t}.npz', f'{O}/mvk_maps/{t}.npz', f'{O}/da3_maps/{t}.npz', f'{O}/da3s_maps/{t}.npz'):
        if os.path.exists(src):
            try: v = np.load(src); v.files
            except Exception: continue
            preds.update({('1F_' + k if src == f else k): v[k] for k in v.files})
    zz, xx = np.indices(g.shape).astype(float)
    for k, p in preds.items():
        m = gm & np.isfinite(p)
        if m.sum() < 100: continue
        e = p[m] - g[m]; a = np.abs(e); pd, gd = detrend(p[m], zz[m], xx[m]), detrend(g[m], zz[m], xx[m])
        r = np.corrcoef(pd, gd)[0, 1] if pd.std() > 1e-6 else np.nan
        acc.setdefault(k, []).append([a.mean(), np.sqrt((e ** 2).mean()), (a > .5).mean() * 100, e.mean(), np.abs(e - e.mean()).mean(), np.abs(pd - gd).mean(), r, m.sum() / gm.sum()])
        per.setdefault(t, {})[k] = float(a.mean())
print('| predictor | frames | abs err cm | RMSE cm | >0.5cm % | mean offset cm | abs err, offset removed | abs err, plane removed | relief corr (median) |\n|---|---|---|---|---|---|---|---|---|')
for k in acc:
    a = np.array(acc[k]); print(f'| {k} | {len(a)} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.1f} | {a[:,3].mean():+.2f} ± {a[:,3].std():.2f} | {a[:,4].mean():.3f} | {a[:,5].mean():.3f} | {np.nanmedian(a[:,6]):.2f} |')
json.dump(per, open(O + ('/per_frame_abs_err_partial.json' if os.environ.get('SUBSET') else '/per_frame_abs_err.json'), 'w'))
I = sum((json.load(open(f)) for f in glob.glob(O + '/mv_info_*.json')), [])
if I:
    for cfg in ('T6', 'T5S'):
        J = [d[cfg] for d in I if cfg in d]; o = np.array([d['scales']['oracle'] for d in J])
        print(f'\n{cfg}: {len(J)} frames, views used median {np.median([d["frames"] for d in J])}, <6 views: {sum(d["frames"] < (6 if cfg=="T6" else 5) for d in J)}')
        for s in ('height', 'gps', 'base'):
            r = np.array([d['scales'][s] / d['scales']['oracle'] for d in J if s in d['scales']])
            if len(r): print(f'  scale {s} / oracle: n={len(r)} median {np.median(r):.4f} std {r.std():.4f}')
