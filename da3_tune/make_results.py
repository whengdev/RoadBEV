"""Collect metrics_*.json into one markdown table (stdout)."""
import json, os, glob, re, numpy as np
from da3_tune.common import OUT
def row(label, m): return f"| {label} | {m['frames']} | {m['abs']:.2f} | {m['rmse']:.2f} | {m['gt05']:.1f} | {m['off_mean']:+.2f} ± {m['off_std']:.2f} | {m['abs_off']:.2f} | {m['abs_plane']:.3f} | {m['corr']:.2f} |"
HDR = '| predictor | frames | abs err cm | RMSE cm | >0.5cm % | mean offset cm (± std over frames) | abs err, offset removed | abs err, plane removed | relief corr (median) |\n|---|---|---|---|---|---|---|---|---|'
def L(name):
    f = f'{OUT}/metrics_{name}.json'; return json.load(open(f)) if os.path.exists(f) else None
def ep(tag):
    f = f'{OUT}/train_{tag}.log'
    if not os.path.exists(f): return ''
    s = open(f).read(); m = re.search(r'DONE best_epoch (\d+)', s); return m.group(1) if m else '?'
print('### Reference rows (recomputed here on all 371 test frames with the same metric code)\n'); print(HDR)
b = L('baselines')
for k, v in b.items(): print(row(k, v))
def block(title, items, scales):
    print(f'\n### {title}\n'); print(HDR)
    for label, name in items:
        m = L(name)
        if m is None: print(f'| {label} | not run |'); continue
        for sc in scales:
            if sc in m: print(row(f'{label} [{sc}]', m[sc]))
DESC = {'M': 'tuned M (left only)', 'S': 'tuned S (stereo pair, posed)', 'SU': 'tuned S (stereo pair, unposed)', 'T': 'tuned T (6 temporal left frames, unposed)', 'ST': 'tuned ST (L+R at 3 timestamps, unposed)',
        'M_rel': 'M + relief loss (w=5)', 'S_rel': 'S posed + relief loss (w=5)', 'M_headonly': 'M, backbone frozen (head only)', 'S_e32': 'S posed, 32 epochs', 'M_s1': 'M, seed 1', 'S_s1': 'S posed, seed 1', 'T_s1': 'T, seed 1', 'T_e32': 'T, 32 epochs', 'T_rel': 'T + relief loss (w=5)',
        'M_952': 'M at 952x532', 'M_952_rel': 'M at 952x532 + relief loss', 'S_952_rel': 'S posed at 952x532 + relief loss', 'T_952': 'T at 952x532 (micro-batch 2 x accum 4)'}
def two(tag): return [(f'{DESC[tag]}, selected epoch {ep(tag)}', f'tuned_{tag}_best'), (f'{DESC[tag]}, final epoch', f'tuned_{tag}_final')]
main = [('zero-shot M (left only)', 'zs_M')] + two('M') + [('zero-shot S (posed stereo)', 'zs_S'), ('zero-shot S (unposed stereo)', 'zs_SU')] + two('S') + two('SU') \
     + [('zero-shot T (6 temporal frames)', 'zs_T')] + two('T') + [('zero-shot ST (L+R x 3 timestamps)', 'zs_ST')] + two('ST')
block("Main experiment, 504x280: 'asis' (tuned metric output) and 'height' (1.1 m camera-height prior) scales", main, ['asis', 'height'])
block("Main experiment, 504x280: 'oracle' scale (per-frame median ratio to LiDAR depth; uses GT)", main, ['oracle'])
ext = sum([two(t) for t in ('M_s1', 'S_s1', 'T_s1', 'S_e32', 'T_e32', 'M_headonly', 'M_rel', 'S_rel', 'T_rel', 'M_952', 'M_952_rel', 'S_952_rel', 'T_952')], []) + [('zero-shot M 952x532', 'zs_M_952'), ('zero-shot S posed 952x532', 'zs_S_952'), ('zero-shot T 952x532', 'zs_T_952')]
block('Extra runs (one change vs the named 504 baseline unless stated)', ext, ['asis', 'height', 'oracle'])
# paired per-frame differences of abs err (mean ± standard error over the 371 frames)
def pf(name, sc):
    f = f'{OUT}/perframe_abs_{name}.json'
    return {t: v[sc] for t, v in json.load(open(f)).items() if v.get(sc) is not None} if os.path.exists(f) else None
print('\n### Paired per-frame abs-err differences (A minus B, cm; mean ± s.e.m. over frames, frames are temporally correlated so s.e.m. is optimistic)\n')
for (a, sa), (b_, sb) in [(('tuned_M_final', 'asis'), ('zs_M', 'height')), (('tuned_S_final', 'asis'), ('tuned_M_final', 'asis')), (('tuned_S_best', 'asis'), ('tuned_M_best', 'asis')), (('tuned_S_final', 'asis'), ('tuned_SU_final', 'asis')), (('tuned_S_final', 'oracle'), ('tuned_M_final', 'oracle')), (('tuned_T_final', 'asis'), ('tuned_M_final', 'asis')), (('tuned_T_final', 'asis'), ('zs_T', 'height')), (('tuned_T_final', 'oracle'), ('zs_T', 'oracle')), (('tuned_M_s1_final', 'asis'), ('tuned_M_final', 'asis')), (('tuned_S_s1_final', 'asis'), ('tuned_S_final', 'asis')), (('tuned_T_s1_final', 'asis'), ('tuned_T_final', 'asis'))]:
    A, B = pf(a, sa), pf(b_, sb)
    if A and B:
        d = np.array([A[t] - B[t] for t in A if t in B]); print(f'- {a}[{sa}] - {b_}[{sb}]: {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f} (n={len(d)})')
