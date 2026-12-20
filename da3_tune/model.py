"""Differentiable DA3 forward (backbone + depth head only; camera decoder skipped) + data/loss helpers."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from depth_anything_3.api import DepthAnything3
from da3_tune.common import W, H, FW, FH, x0, x1, z0, z1, BASE_H
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
PIX_OFF = 0.5   # pixel-centre offset of the LiDAR depth png (see check_geom.py)
def load_da3(dev):
    return DepthAnything3.from_pretrained('depth-anything/DA3-BASE').model.to(dev)
def prep(left_u8, right_u8, mode, dev, jitter=False, gen=None, views=None):
    """uint8 [B,H,W,3] -> normalised [B,S,3,H,W]"""
    v = views if views is not None else ([left_u8] if mode == 'M' else [left_u8, right_u8])
    x = torch.stack([torch.as_tensor(a) for a in v], 1).to(dev).permute(0, 1, 4, 2, 3).float() / 255.
    if jitter:   # photometric only, identical for both views of a pair -> geometry untouched
        B = x.shape[0]; r = lambda lo, hi: (torch.rand(B, 1, 1, 1, 1, generator=gen) * (hi - lo) + lo).to(dev)
        m = x.mean((1, 2, 3, 4), keepdim=True)
        x = ((x - m) * r(.8, 1.2) + m) * r(.8, 1.2); x = x.clamp(0, 1) ** r(.8, 1.25)
    return (x - MEAN.to(dev)) / STD.to(dev)
def stereo_cams(K960, Bm, dev):
    """Known rig as DA3 pose conditioning, normalised exactly like DepthAnything3._normalize_extrinsics for a 2-view call:
    w2c, view0 = identity, translation / clamp(torch.median([0, B]) = 0, min=0.1)  ->  t_right = [-B/0.1, 0, 0]."""
    n = len(Bm); ext = torch.eye(4).repeat(n, 2, 1, 1); ext[:, 1, 0, 3] = -torch.as_tensor(Bm).float() / 0.1
    K = torch.as_tensor(K960).float().clone(); K[:, 0] *= W / float(FW); K[:, 1] *= H / float(FH)
    return ext.to(dev), K[:, None].repeat(1, 2, 1, 1).to(dev)
def net_depth(net, x, ext=None, ixt=None, amp=True):
    """x [B,S,3,H,W] -> raw (un-scaled) depth of the reference (first) view [B,H,W], float32, differentiable."""
    cam_token = None
    if ext is not None:
        with torch.autocast(device_type=x.device.type, enabled=False): cam_token = net.cam_enc(ext, ixt, x.shape[-2:])
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp and x.device.type == 'cuda'):
        feats, _ = net.backbone(x, cam_token=cam_token, export_feat_layers=[], ref_view_strategy='first')
    feats = [tuple(t.float() for t in f) if isinstance(f, (tuple, list)) else f.float() for f in feats]
    with torch.autocast(device_type=x.device.type, enabled=False):
        out = net.head(feats, x.shape[-2], x.shape[-1], patch_start_idx=0)
    return out['depth'][:, 0].float()
def gt_geometry(depth_u16, K960, Rcv, dev):
    """LiDAR png -> gt depth [B,FH,FW] (m), valid mask, ROI mask, and c = d(y_vert)/d(depth) per pixel."""
    gd = torch.as_tensor(depth_u16.astype(np.float32) / 256.).to(dev); K = torch.as_tensor(K960).float().to(dev); R = torch.as_tensor(Rcv).float().to(dev)
    u = (torch.arange(FW, device=dev) + PIX_OFF)[None, None, :]; v = (torch.arange(FH, device=dev) + PIX_OFF)[None, :, None]
    rx = (u - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]; ry = (v - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
    rx, ry = rx.expand(-1, FH, -1), ry.expand(-1, -1, FW)
    comp = lambda j: R[:, j, 0, None, None] * rx + R[:, j, 1, None, None] * ry + R[:, j, 2, None, None]
    cx, cy, cz = comp(0), comp(1), comp(2); valid = gd > 0
    X, Y, Z = gd * cx, gd * cy, gd * cz
    roi = valid & (X > x0 - .3) & (X < x1 + .3) & (Z > z0 - .5) & (Z < z1 + .8) & ((BASE_H - Y).abs() < .3)
    return gd, valid, roi, cy, X, Z
def losses(pred_lr, log_s, gd, valid, roi, cy, X, Z):
    """pred_lr raw depth [B,H,W]. Returns height-L1 (cm, ROI pixels, per-frame mean), log-depth L1 (all valid px), per-frame height err,
    and per-frame 'relief' err = mean |signed height err - its best-fit plane over (x,z)| on ROI pixels (pixel-level analogue of the plane-removed metric)."""
    d = F.interpolate(pred_lr[:, None], size=(FH, FW), mode='bilinear', align_corners=False)[:, 0] * log_s.exp()
    es = (d - gd) * cy * 100.; eh = es.abs(); n = roi.sum((1, 2)).clamp(min=1)
    hf = (eh * roi).sum((1, 2)) / n
    el = (torch.log(d.clamp(min=1e-3)) - torch.log(gd.clamp(min=1e-3))).abs()
    lf = (el * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    w = roi.double().flatten(1); A = torch.stack([X.flatten(1), Z.flatten(1) - 4.6, torch.ones_like(X).flatten(1)], -1).double() * w[..., None]
    b = (es.double().flatten(1) * w)[..., None]; AtA = A.transpose(1, 2) @ A + 1e-6 * torch.eye(3, device=A.device, dtype=A.dtype)
    coef = torch.linalg.solve(AtA, A.transpose(1, 2) @ b); rf = ((b - A @ coef)[..., 0].abs().sum(1) / n).float()
    return hf.mean(), lf.mean(), hf, rf
def views_for(mode, c, nb, idx):
    """View lists (reference left view first). T: left + 5 temporal left neighbours (as run_da3_rsrd.py base_6F).
    ST: left, right, then left+right of the 2 nearest timestamps (6 views, unposed). Others: None (handled by prep)."""
    if mode == 'T': return [c['left'][idx]] + [nb['nbL'][idx, k] for k in range(5)]
    if mode == 'ST': return [c['left'][idx], c['right'][idx], nb['nbL'][idx, 0], nb['nbR'][idx, 0], nb['nbL'][idx, 1], nb['nbR'][idx, 1]]
    return None
