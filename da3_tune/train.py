"""Fine-tune DA3-BASE on RSRD train (LiDAR depth of the left view) to metric depth for this rig.
mode M = left image only; S = left+right with known-rig pose conditioning; SU = left+right unposed."""
import os, sys, json, time, argparse, numpy as np, torch
from da3_tune.common import OUT, SUF, load_cache
from da3_tune.model import *
ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['M', 'S', 'SU', 'T', 'ST']); ap.add_argument('--epochs', type=int, default=16); ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--lr_bb', type=float, default=1e-5); ap.add_argument('--lr_head', type=float, default=1e-4); ap.add_argument('--w_log', type=float, default=10.)
ap.add_argument('--w_relief', type=float, default=0.); ap.add_argument('--select', default='height', choices=['height', 'relief']); ap.add_argument('--accum', type=int, default=1); ap.add_argument('--split_seed', type=int, default=0); ap.add_argument('--freeze_bb', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--tag', default='')
a = ap.parse_args(); tag = a.mode + SUF + a.tag
torch.manual_seed(a.seed); np.random.seed(a.seed); gen = torch.Generator().manual_seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
logf = open(f'{OUT}/train_{tag}.log', 'a')
def log(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()
log('ARGS', json.dumps(vars(a)))
c = load_cache('train'); L, Rr, D, K, Bm, Rcv, paths = c['left'], c['right'], c['depth'], c['K'], c['B'], c['Rcv'], c['path']
NB = dict(np.load(f'{OUT}/cache_train_nb{SUF}.npz')) if a.mode in ('T', 'ST') else None
# hold out ~10% of train frames by whole drive sequence (seeded)
seqs = sorted(set(paths)); rs = np.random.RandomState(a.split_seed); rs.shuffle(seqs); val_seqs = []; n = 0
for s in seqs:   # greedy: take shuffled sequences that keep the hold-out <= 12% of frames, stop once >= 9%
    k = int((paths == s).sum())
    if n >= 0.09 * len(paths): break
    if n + k <= 0.12 * len(paths): val_seqs.append(s); n += k
is_val = np.isin(paths, val_seqs); tr_idx = np.nonzero(~is_val)[0]; va_idx = np.nonzero(is_val)[0]
if a.smoke: tr_idx, va_idx = tr_idx[:a.smoke], va_idx[:a.smoke]
log('SPLIT train', len(tr_idx), 'held-out', len(va_idx), 'held-out seqs', val_seqs)
net = load_da3(dev)
def fwd(idx, train):
    idx = np.asarray(idx); x = prep(L[idx], Rr[idx], 'M' if a.mode == 'M' else 'S', dev, jitter=train, gen=gen, views=views_for(a.mode, c, NB, idx))
    ext, ixt = stereo_cams(K[idx], Bm[idx], dev) if a.mode == 'S' else (None, None)
    return net_depth(net, x, ext, ixt)
# global scale init = median zero-shot oracle scale (median LiDAR/pred ratio per frame) on 32 train frames
net.eval(); r = []
with torch.no_grad():
    for i in tr_idx[np.linspace(0, len(tr_idx) - 1, min(32, len(tr_idx))).astype(int)]:
        gd, valid = gt_geometry(D[[i]], K[[i]], Rcv[[i]], dev)[:2]
        d = F.interpolate(fwd([i], False)[:, None], size=gd.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        r.append((gd[valid] / d[valid].clamp(min=1e-6)).median().item())
log('SCALE_INIT median', float(np.median(r)), 'min', min(r), 'max', max(r))
log_s = torch.nn.Parameter(torch.tensor(float(np.log(np.median(r))), device=dev))
for p in net.parameters(): p.requires_grad_(False)
bb = list(net.backbone.parameters()) + (list(net.cam_enc.parameters()) if a.mode == 'S' else []); hd = list(net.head.parameters())
if a.freeze_bb: bb = []   # head-only tuning (backbone and cam_enc frozen)
for p in bb + hd: p.requires_grad_(True)     # cam_dec (unused here) stays frozen; cam_enc only trained in posed-stereo mode
opt = torch.optim.AdamW(([{'params': bb, 'lr': a.lr_bb}] if bb else []) + [{'params': hd + [log_s], 'lr': a.lr_head}], weight_decay=0.01)
steps_ep = len(tr_idx) // a.bs; total = steps_ep * a.epochs // a.accum; warm = steps_ep // a.accum
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1., s / total))))
VB = 16 if a.accum == 1 else a.bs
def validate():
    net.eval(); hs = []; ls = []; ho = []; rr = []
    with torch.no_grad():
        for j in range(0, len(va_idx), VB):
            idx = va_idx[j:j + VB]; g = gt_geometry(D[idx], K[idx], Rcv[idx], dev); p = fwd(idx, False)
            _, l, hf, rf = losses(p, log_s, *g); hs += hf.tolist(); rr += rf.tolist(); ls.append(l.item() * len(idx))
            # same with per-frame oracle (median) scale, to separate scale error from shape error
            d = F.interpolate(p[:, None], size=g[0].shape[-2:], mode='bilinear', align_corners=False)[:, 0]
            so = torch.stack([(g[0][k][g[1][k]] / d[k][g[1][k]]).median() for k in range(len(idx))])
            ho += losses(p * so[:, None, None], torch.zeros((), device=dev), *g)[2].tolist()
    return float(np.mean(hs)), float(np.sum(ls) / len(va_idx)), float(np.mean(ho)), float(np.mean(rr))
v = validate(); log(f'EPOCH 0 (zero-shot, init scale) val_height_cm {v[0]:.4f} val_logd {v[1]:.5f} val_height_oracle_scale_cm {v[2]:.4f} val_relief_cm {v[3]:.4f}')
best = (1e9, -1); t0 = time.time(); step = 0
for ep in range(1, a.epochs + 1):
    net.train(); opt.zero_grad(set_to_none=True); perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).numpy()]; acc = []
    for j in range(steps_ep):
        idx = np.sort(perm[j * a.bs:(j + 1) * a.bs]); g = gt_geometry(D[idx], K[idx], Rcv[idx], dev)
        h, l, _, rf = losses(fwd(idx, True), log_s, *g); loss = h + a.w_log * l + a.w_relief * rf.mean()
        if not torch.isfinite(loss): log('NONFINITE loss at step', step); sys.exit(1)
        (loss / a.accum).backward()
        if (j + 1) % a.accum == 0: torch.nn.utils.clip_grad_norm_(bb + hd, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        acc.append([h.item(), l.item(), rf.mean().item()])
    m = np.mean(acc, 0); v = validate()
    log(f'EPOCH {ep} train_height_cm {m[0]:.4f} train_logd {m[1]:.5f} val_height_cm {v[0]:.4f} val_logd {v[1]:.5f} val_height_oracle_scale_cm {v[2]:.4f} train_relief_cm {m[2]:.4f} val_relief_cm {v[3]:.4f} scale {log_s.exp().item():.5f} elapsed_s {time.time() - t0:.0f}')
    ck = {'net': net.state_dict(), 'log_s': log_s.item(), 'epoch': ep, 'val_height_cm': v[0], 'args': vars(a), 'val_seqs': [str(s) for s in val_seqs]}
    sel = v[0] if a.select == 'height' else v[3]
    if sel < best[0] and not a.smoke: best = (sel, ep); torch.save(ck, f'{OUT}/ckpt_{tag}_best.pt')
if not a.smoke: torch.save(ck, f'{OUT}/ckpt_{tag}_final.pt')
log(f'DONE best_epoch {best[1]} best_val_{a.select}_cm {best[0]:.4f} train_time_s {time.time() - t0:.0f}')
