import sys, os, pickle, json, glob, numpy as np, torch
O = '/data/dc-projects/roadbev_repro/vggt_out'; GT = '/data/dc-projects/roadbev_repro/data/preprocessed_dl/test'
def detrend(e, zz, xx):
    A = np.stack([zz, xx, np.ones_like(zz)], 1); return e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
names = ['RoadBEV-mono (pretrained)', 'flat (predict 0)', 'per-frame GT mean (oracle)', 'mono_height', 'mono_oracle', 'stereo_base', 'stereo_oracle']
acc = {k: [] for k in names}; cov = {k: [] for k in names}
for f in sorted(glob.glob(O + '/maps/*.npz')):
    t = os.path.basename(f)[:-4]
    g, gm = pickle.load(open(f'{GT}/{t}.pkl', 'rb')); g = g.numpy(); gm = gm.numpy() & (np.abs(g) < 20)
    v = np.load(f); preds = {k: v[k] for k in v.files}
    preds['RoadBEV-mono (pretrained)'] = np.asarray(pickle.load(open(f'bev_pred/{t}.pkl', 'rb')))
    preds['flat (predict 0)'] = np.zeros_like(g); preds['per-frame GT mean (oracle)'] = np.full_like(g, g[gm].mean())
    zz, xx = np.nonzero(np.ones_like(g, bool)); zz = zz.reshape(g.shape).astype(float); xx = xx.reshape(g.shape).astype(float)
    for k in names:
        p = preds[k]; m = gm & np.isfinite(p); cov[k].append(m.sum() / gm.sum())
        if m.sum() < 100: continue
        e = p[m] - g[m]; a = np.abs(e)
        pd, gd = detrend(p[m], zz[m], xx[m]), detrend(g[m], zz[m], xx[m])
        r = np.corrcoef(pd, gd)[0, 1] if pd.std() > 1e-6 else np.nan
        acc[k].append([a.mean(), np.sqrt((e ** 2).mean()), (a > .5).mean() * 100, e.mean(), np.abs(e - e.mean()).mean(), np.abs(pd - gd).mean(), r])
print('| predictor | frames | GT cells covered % | abs err cm | RMSE cm | >0.5cm % | mean offset cm | abs err after removing per-frame offset | abs err after removing plane | relief corr (median) |\n|---|---|---|---|---|---|---|---|---|---|')
for k in names:
    a = np.array(acc[k]); print(f'| {k} | {len(a)} | {100*np.mean(cov[k]):.1f} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.1f} | {a[:,3].mean():+.2f} ± {a[:,3].std():.2f} | {a[:,4].mean():.3f} | {a[:,5].mean():.3f} | {np.nanmedian(a[:,6]):.2f} |')
I = json.load(open(O + '/info.json')); A = lambda k: np.array([d[k] for d in I])
print('\nscale ratios vs oracle (median, std): height prior', np.median(A('mono_s_height')/A('mono_s_oracle')).round(4), (A('mono_s_height')/A('mono_s_oracle')).std().round(4), '| stereo baseline', np.median(A('stereo_s_base')/A('stereo_s_oracle')).round(4), (A('stereo_s_base')/A('stereo_s_oracle')).std().round(4))
print('predicted fx / true fx: mono', np.median(A('mono_fx_pred')/A('fx_gt')).round(3), 'stereo', np.median(A('stereo_fx_pred')/A('fx_gt')).round(3))
