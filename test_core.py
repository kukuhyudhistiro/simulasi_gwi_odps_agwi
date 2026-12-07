import sys, time
import numpy as np, cv2
sys.path.insert(0, "/home/user/dash")
sys.path.insert(0, "/home/user/kukuhyudhistiro/gwi-odps/revision_dsp")
sys.path.insert(0, "/home/user/kukuhyudhistiro/localgradientactivity-/scripts")
import core as C
from rev import preproc as RP, methods as RM, nms as RN, normalize as RNo, evaluate as RE
import methods_v2 as M2
from skimage.morphology._skeletonize import G123_LUT, G123P_LUT
from skimage.morphology import thin as skthin
assert (C._LUT1 == G123_LUT).all() and (C._LUT2 == G123P_LUT).all(); print("LUT ok")

rng = np.random.default_rng(1)
# synthetic test image
H, W = 161, 241
img = np.full((H, W), 120.0)
yy, xx = np.mgrid[0:H, 0:W]
img[(xx - 80) ** 2 + (yy - 70) ** 2 < 40 ** 2] = 200
img[(xx > 150) & (yy > 30) & (yy < 130)] = 50
img += rng.normal(0, 8, img.shape)
rgb = np.stack([img, img * 0.9, img * 1.1], -1).clip(0, 255).astype(np.uint8)

# preprocessing
a = RP.preprocess(rgb, "he"); b, _ = C.preprocess(rgb, "pil"); print("HE pil maxdiff", np.abs(a - b).max())
g = C.to_gray_u8(rgb); print("HE cv2 maxdiff", np.abs(cv2.equalizeHist(g).astype(int) - C.he_cv2(g)).max())

# Paper 1 GWi / GWC / ODPS
for border in ("constant", "reflect"):
    cb = {"constant": "zero", "reflect": "reflect101"}[border]
    spec = {"family": "gwi", "k": 9, "lam": 9, "N": 8, "nms": {"d": 4.5, "mode": "nearest"}}
    ref, ridx = RM.compute(a, spec, border=border, nms_outside="zero", need_idx=True)
    resp = C.gabor_responses(a, 9, 9, border=cb); mag, idx = C.pool(resp)
    mine = C.odps(mag, idx, 8, 4.5, "nearest", "zero")
    print(border, "GWi+ODPS maxdiff", np.abs(ref - mine).max(), "idx mismatch", (idx != ridx).sum())
    gwi_ref, _ = RM.compute(a, {"family": "gwi", "k": 9, "lam": 9}, border=border)
    print(border, "GWi maxdiff", np.abs(gwi_ref - mag.astype(np.float32)).max())
    for dc in ("raw", "zero"):
        r2, _ = RM.compute(a, {"family": "gwc", "k": 9, "lam": 9, "dc": dc}, border=border)
        m2, _ = C.pool(C.gabor_responses(a, 9, 9, part="complex", dc=dc, border=cb))
        print(border, "GWC", dc, "maxdiff", np.abs(r2 - m2.astype(np.float32)).max())
# bilinear / reflect outside
spec = {"family": "gwi", "k": 9, "lam": 9, "N": 8, "nms": {"d": 4.5, "mode": "bilinear", "outside": "reflect"}}
ref, _ = RM.compute(a, spec, border="constant", need_idx=True)
mine = C.odps(mag * 0 + C.pool(C.gabor_responses(a, 9, 9))[0], C.pool(C.gabor_responses(a, 9, 9))[1], 8, 4.5, "bilinear", "reflect")
print("ODPS bilinear/reflect: kept-pixel mismatch", ((ref > 0) != (mine > 0)).sum(), "of", (ref > 0).sum())
n1 = RNo.normalize(ref, "minmax_image", None, False); n2 = C.normalize(ref); print("normalize maxdiff", np.abs(n1 - n2).max())

# Paper 2
gf, gu8 = M2.preprocess.__wrapped__(None) if hasattr(M2.preprocess, "__wrapped__") else (None, None)
gf = cv2.equalizeHist(g).astype(np.float64) / 255.0
mine_gf, _ = C.preprocess(rgb, "cv2"); print("P2 preprocess maxdiff", np.abs(gf - mine_gf).max())
rho_ref = M2.estimate_density_sobel(gf); rho = C.rho_sobel(gf); print("rho maxdiff", np.abs(rho_ref - rho).max())
p = dict(C.AGWI_DEFAULT)
t = time.time(); ref_mag, _ = M2.run_agwi(gf); t1 = time.time() - t
t = time.time(); my_mag, *_ = C.agwi(gf, p); t2 = time.time() - t
print("A-GWi rel maxdiff", np.abs(ref_mag - my_mag).max() / ref_mag.max(), "numba %.2fs numpy %.2fs" % (t1, t2))
P = M2.AGWiParams(adapt_freq=False, adapt_scale=False, f_static=0.05, sigma_static=0.1873906 / 0.05)
ref_s, _ = M2.run_agwi(gf, P)
q = dict(p, adapt_freq=False, adapt_scale=False, f_static=0.05, sigma_static=0.1873906 / 0.05)
my_s, *_ = C.agwi(gf, q); print("static fmin rel maxdiff", np.abs(ref_s - my_s).max() / ref_s.max())
for mode in ("cdf", "shuffle"):
    r1, _ = M2.run_agwi(gf, rho_transform_mode=mode); r2, *_ = C.agwi(gf, dict(p, rho_mode=mode))
    print(mode, "rel maxdiff", np.abs(r1 - r2).max() / r1.max())
r1, _ = M2.run_agwi(gf, M2.AGWiParams(l2_normalize=True, sigma_relation="octave")); r2, *_ = C.agwi(gf, dict(p, l2=True, sigma_rel="octave"))
print("l2+octave rel maxdiff", np.abs(r1 - r2).max() / r1.max())
# kernel L2 norm at fmin / fmax (paper: 3.010 and 0.030)
for f in (0.05, 0.45):
    kk = C.agwi_kernel(f, C.SIGMA_COEF["paper"] / f); print("f0", f, "L2 norm", round(float(np.linalg.norm(kk)), 3), "mass in 7x7", round(C.envelope_mass_in_window(C.SIGMA_COEF['paper'] / f), 3))

# evaluation vs rev/evaluate
gt = np.zeros((H, W), bool)
gt[1:, :] |= (img[1:] > 160) != (img[:-1] > 160)
gt[:, 1:] |= (img[:, 1:] < 80) != (img[:, :-1] < 80)
em = C.normalize(mine)
print("thin equal", (C.thin(em > 0.2) == skthin(em > 0.2)).all())
thr = RE.thresholds(99)
rc = RE.image_counts(em, [gt.astype(np.uint8)], thr, 0.0075) if hasattr(RE, "image_counts") else None
t = time.time(); _, mc = C.eval_image(em, [gt]); print("eval %.1fs" % (time.time() - t))
rc = np.asarray(rc, float)
print("counts shape", rc.shape, "max abs count diff", np.abs(rc[:, :4] - mc).max() if rc.shape[1] >= 4 else rc[:3])
_,_,F1 = C.prf(rc); _,_,F2 = C.prf(mc); print("max |F diff| over thresholds", np.abs(F1-F2).max(), "best F", F1.max(), F2.max())
