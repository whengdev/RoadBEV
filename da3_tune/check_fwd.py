"""Check my differentiable forward reproduces DepthAnything3.inference depth (mono + unposed stereo) on a few test frames."""
import numpy as np, torch
from depth_anything_3.api import DepthAnything3
from da3_tune.common import *
from da3_tune.model import *
c = np.load(f'{OUT}/cache_test.npz'); api = DepthAnything3.from_pretrained('depth-anything/DA3-BASE').to('cuda').eval()
for i in (0, 100, 300):
    for mode in ('M', 'SU'):
        imgs = [c['left'][i]] + ([c['right'][i]] if mode == 'SU' else [])
        with torch.no_grad():
            p = api.inference(imgs, process_res=504, ref_view_strategy='first'); mine = net_depth(api.model, prep(c['left'][i:i+1], c['right'][i:i+1], 'M' if mode == 'M' else 'S', 'cuda'))[0].cpu().numpy()
        r = mine / p.depth[0]; print(i, mode, 'ratio mine/api median %.5f p1 %.5f p99 %.5f' % (np.median(r), np.percentile(r, 1), np.percentile(r, 99)), flush=True)
