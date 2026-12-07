"""core.py - numpy-only port of GWi+ODPS (Paper 1) and A-GWi (Paper 2) for Pyodide.

Sources ported (read-only references):
  Paper 1: github.com/kukuhyudhistiro/gwi-odps  revision_dsp/rev/{preproc,kernels,methods,nms,normalize,evaluate}.py
  Paper 2: github.com/kukuhyudhistiro/localgradientactivity-  scripts/methods_v2.py
Only numpy is used, so the page loads fast in Pyodide. OpenCV calls are replaced by
explicit equivalents (filter2D = correlation, cv2 border modes, cv2 5x5 Sobel and
5x5 Gaussian kernels, cv2/PIL histogram equalization). test_core.py checks the port
against the original code.
"""
import numpy as np

# ----------------------------------------------------------------------------- borders
# cv2.BORDER_CONSTANT -> 'zero', BORDER_REFLECT_101 -> 'reflect101', BORDER_REFLECT -> 'reflect'
_NP_PAD = {"reflect101": "reflect", "reflect": "symmetric"}


def pad(img, h, border):
    """h: int or ((top, bottom), (left, right))."""
    if border == "zero":
        return np.pad(img, h, mode="constant")
    return np.pad(img, h, mode=_NP_PAD[border])


def correlate(img, kern, border):
    """cv2.filter2D(img, CV_64F, kern, borderType=border): correlation, anchor at centre."""
    kh, kw = kern.shape
    p = pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), border)
    H, W = img.shape
    out = np.zeros((H, W), np.float64)
    for i in range(kh):
        for j in range(kw):
            w = kern[i, j]
            if w != 0.0:
                out += w * p[i:i + H, j:j + W]
    return out


def correlate_sep(img, kr, kc, border):
    """Separable correlation, rows kernel kr (vertical), cols kernel kc (horizontal)."""
    return correlate(correlate(img, np.asarray(kc, float)[None, :], border),
                     np.asarray(kr, float)[:, None], border)


# ----------------------------------------------------------------------------- preprocessing
def to_gray_u8(rgb):
    f = rgb.astype(np.float64)
    g = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    return np.clip(g, 0, 255).astype(np.uint8)


def he_pil(g):
    """PIL ImageOps.equalize (Paper 1, rev/preproc.py)."""
    h = np.bincount(g.ravel(), minlength=256)
    nz = np.nonzero(h)[0]
    step = (int(h.sum()) - int(h[nz[-1]])) // 255
    if not step:
        return g.copy()
    lut = np.empty(256, np.int64)
    n = step // 2
    for i in range(256):
        lut[i] = n // step
        n += int(h[i])
    return np.clip(lut, 0, 255).astype(np.uint8)[g]


def he_cv2(g):
    """cv2.equalizeHist (Paper 2, methods_v2.py)."""
    h = np.bincount(g.ravel(), minlength=256).astype(np.int64)
    total = g.size
    i0 = int(np.nonzero(h)[0][0])
    if h[i0] == total:
        return np.full_like(g, i0)
    scale = 255.0 / (total - h[i0])
    lut = np.zeros(256, np.int64)
    s = 0
    for i in range(i0 + 1, 256):
        s += int(h[i])
        lut[i] = int(np.rint(s * scale))
    return np.clip(lut, 0, 255).astype(np.uint8)[g]


def preprocess(rgb, he="pil"):
    """Returns float64 in [0, 1]. he: 'pil' (Paper 1), 'cv2' (Paper 2) or 'none'."""
    g = to_gray_u8(rgb)
    if he == "pil":
        g = he_pil(g)
    elif he == "cv2":
        g = he_cv2(g)
    return g.astype(np.float64) / 255.0, g


# ----------------------------------------------------------------------------- Paper 1 kernels
def orientations_deg(N):
    return [i * (180.0 / N) for i in range(N)]


def _grids(k, theta_rad):
    h = k // 2
    x, y = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1))
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return x * c + y * s, -x * s + y * c


def gabor_pair(k, lam, theta_deg, sigma_ratio=0.56, gamma=0.5, dc="raw"):
    k = k if k % 2 == 1 else k + 1
    sigma = sigma_ratio * lam
    xt, yt = _grids(k, np.deg2rad(theta_deg))
    env = np.exp(-0.5 * (xt ** 2 + (gamma ** 2) * yt ** 2) / sigma ** 2)
    arg = 2.0 * np.pi * xt / lam
    kr, ki = env * np.cos(arg), env * np.sin(arg)
    if dc == "zero":
        kr = kr - kr.mean()
    return kr, ki


def gabor_bank(k, lam, N=8, sigma_ratio=0.56, gamma=0.5, dc="raw"):
    pairs = [gabor_pair(k, lam, t, sigma_ratio, gamma, dc) for t in orientations_deg(N)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def gabor_responses(img, k, lam, N=8, sigma_ratio=0.56, gamma=0.5, part="imag",
                    dc="raw", border="zero"):
    """Per-orientation magnitude maps, shape (N, H, W). part: imag (GWi) or complex (GWC)."""
    reals, imags = gabor_bank(k, lam, N, sigma_ratio, gamma, dc)
    resp = np.empty((N,) + img.shape)
    for i in range(N):
        q = correlate(img, imags[i], border)
        if part == "imag":
            resp[i] = np.abs(q)
        else:
            r = correlate(img, reals[i], border)
            resp[i] = np.sqrt(r * r + q * q)
    return resp


def pool(resp):
    idx = np.argmax(resp, axis=0).astype(np.int32)
    mag = np.take_along_axis(resp, idx[None], axis=0)[0]
    return mag, idx


# ----------------------------------------------------------------------------- ODPS
def odps_offsets(N, d, mode):
    out = []
    for k in range(N):
        t = np.deg2rad(k * 180.0 / N)
        dx, dy = np.cos(t) * d, np.sin(t) * d
        if mode == "nearest":
            dx, dy = float(np.round(dx)), float(np.round(dy))
        out.append((dx, dy))
    return out


def _shift(img, dx, dy, mode, outside):
    """S[y, x] = img[y + dy, x + dx]; outside 'zero' or 'reflect' (reflect-101)."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sx, sy = xx + dx, yy + dy

    def fetch(iy, ix):
        if outside == "zero":
            ok = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            v = img[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)]
            return np.where(ok, v, 0.0)
        iy = _refl101(iy, H)
        ix = _refl101(ix, W)
        return img[iy, ix]

    if mode == "nearest":
        return fetch(np.rint(sy).astype(np.int64), np.rint(sx).astype(np.int64))
    x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    fx, fy = sx - x0, sy - y0
    return ((1 - fx) * (1 - fy) * fetch(y0, x0) + fx * (1 - fy) * fetch(y0, x0 + 1)
            + (1 - fx) * fy * fetch(y0 + 1, x0) + fx * fy * fetch(y0 + 1, x0 + 1))


def _refl101(i, n):
    if n == 1:
        return np.zeros_like(i)
    period = 2 * n - 2
    i = np.mod(i, period)
    return np.where(i >= n, period - i, i)


def odps(mag, idx, N=8, d=2.0, mode="nearest", outside="zero"):
    mag = mag.astype(np.float32)
    keep = np.zeros(mag.shape, bool)
    m64 = mag.astype(np.float64)
    for k, (dx, dy) in enumerate(odps_offsets(N, d, mode)):
        sel = idx == k
        if not sel.any():
            continue
        pos = _shift(m64, dx, dy, mode, outside).astype(np.float32)
        neg = _shift(m64, -dx, -dy, mode, outside).astype(np.float32)
        keep |= sel & (mag >= pos) & (mag >= neg)
    return np.where(keep, mag, np.float32(0)).astype(np.float32)


# ----------------------------------------------------------------------------- normalization
def normalize(raw, quantize_8bit=True):
    raw = raw.astype(np.float32)
    mn, mx = raw.min(), raw.max()
    v = (raw - mn) / (mx - mn) if mx > mn else np.zeros_like(raw)
    if quantize_8bit:
        v = (v * 255.0).clip(0, 255).astype(np.uint8).astype(np.float32) / 255.0
    return v.astype(np.float32)


# ----------------------------------------------------------------------------- Paper 2: A-GWi
SIGMA_COEF = {"paper": float(np.sqrt(np.log(2.0) / 2.0) / np.pi),
              "octave": float(3.0 * np.sqrt(np.log(2.0) / 2.0) / np.pi)}
SOBEL5_D = np.array([-1, -2, 0, 2, 1], float)     # cv2.getDerivKernels(1, 0, 5)
SOBEL5_S = np.array([1, 4, 6, 4, 1], float)
GAUSS5 = np.array([1, 4, 6, 4, 1], float) / 16.0  # cv2.getGaussianKernel(5, 0)


def minmax01(a):
    mn, mx = a.min(), a.max()
    return (a - mn) / (mx - mn) if mx > mn else np.zeros_like(a)


def rho_sobel(img):
    """estimate_density_sobel: Sobel 5x5 -> |grad| -> min-max -> Gaussian 5x5 (cv2 defaults: reflect-101)."""
    gx = correlate_sep(img, SOBEL5_S, SOBEL5_D, "reflect101")
    gy = correlate_sep(img, SOBEL5_D, SOBEL5_S, "reflect101")
    rho = minmax01(np.sqrt(gx ** 2 + gy ** 2))
    return correlate_sep(rho, GAUSS5, GAUSS5, "reflect101")


def transform_rho(rho, mode="none", seed=0):
    if mode == "cdf":
        flat = rho.ravel()
        order = np.argsort(flat, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(flat.size, dtype=np.float64)
        return (ranks / max(flat.size - 1, 1)).reshape(rho.shape)
    if mode == "shuffle":
        flat = rho.ravel().copy()
        np.random.default_rng(seed).shuffle(flat)
        return flat.reshape(rho.shape)
    return rho


def f0_sigma(rho, p):
    fs = 1.0 / (1.0 + np.exp(-p["k_s"] * (rho - p["rho_c"])))
    f_ad = p["f_min"] + (p["f_max"] - p["f_min"]) * fs
    f0 = f_ad if p["adapt_freq"] else np.full_like(rho, p["f_static"])
    sx = SIGMA_COEF[p["sigma_rel"]] / f_ad if p["adapt_scale"] else np.full_like(rho, p["sigma_static"])
    return f0, sx


AGWI_DEFAULT = dict(f_min=0.05, f_max=0.45, k_s=25.0, rho_c=0.5, N=8, gamma=0.5, ksize=7,
                    adapt_freq=True, adapt_scale=True, sigma_rel="paper", l2=False,
                    f_static=0.25, sigma_static=2.24, rho_mode="none")


def agwi(img, p, rho=None, chunk=1 << 30):
    """Vectorized _agwi_svc. Keeps the Numba loop's index convention: x = row offset,
    y = column offset (orientation set is mirrored; the max over N orientations is unchanged)."""
    if rho is None:
        rho = transform_rho(rho_sobel(img), p["rho_mode"])
    f0, sx = f0_sigma(rho, p)
    sy = sx / p["gamma"]
    k = int(p["ksize"]); h = k // 2
    P = pad(img, h, "reflect")
    H, W = img.shape
    out = np.zeros((H, W))
    isx2, isy2, tf = 1.0 / sx ** 2, 1.0 / sy ** 2, 2.0 * np.pi * f0
    N = int(p["N"])
    for o in range(N):
        th = o * np.pi / N
        c, s = np.cos(th), np.sin(th)
        resp = np.zeros((H, W)); sq = np.zeros((H, W)) if p["l2"] else None
        for xi in range(k):
            for yi in range(k):
                x, y = xi - h, yi - h
                xp, yp = x * c + y * s, -x * s + y * c
                kv = np.exp(-0.5 * (xp * xp * isx2 + yp * yp * isy2)) * np.sin(tf * xp)
                resp += P[xi:xi + H, yi:yi + W] * kv
                if sq is not None:
                    sq += kv * kv
        if sq is not None:
            resp = np.where(sq > 0, resp / np.sqrt(np.where(sq > 0, sq, 1)), resp)
        np.maximum(out, np.abs(resp), out=out)
    return out, rho, f0, sx


def agwi_kernel(f0, sx, gamma=0.5, k=7, theta=0.0):
    """Kernel the Numba loop builds at one pixel, displayed as (row = x, col = y)."""
    h = k // 2
    x, y = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1), indexing="ij")
    c, s = np.cos(theta), np.sin(theta)
    xp, yp = x * c + y * s, -x * s + y * c
    sy = sx / gamma
    return np.exp(-0.5 * (xp ** 2 / sx ** 2 + yp ** 2 / sy ** 2)) * np.sin(2 * np.pi * f0 * xp)


def envelope_mass_in_window(sx, gamma=0.5, k=7):
    """Fraction of the continuous 2D Gaussian envelope mass inside the k x k window."""
    from math import erf, sqrt
    sy = sx / gamma; a = (k / 2.0)
    return erf(a / (sqrt(2) * sx)) * erf(a / (sqrt(2) * sy))


# ----------------------------------------------------------------------------- evaluation
_LUT1 = np.array([c == "1" for c in (
    "0000000000000010000010100000101000000000000000000000101010001010"
    "0000000000000000100010101000101000000000000000001000101010001010"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0100000000000000110010001100100011000000000000001100100011001000")])
_LUT2 = np.array([c == "1" for c in (
    "0000010100000111000000000000111100000000000000000000000000000000"
    "0101010100000101000000000000000001010101000000000000000000000000"
    "0001010100000101000000000000010100000000000000000000000000000000"
    "0101010100000101000000000000000011010101000000000000000000000000")])
_MASK = np.array([[8, 4, 2], [16, 0, 1], [32, 64, 128]], float)


def thin(b):
    """skimage.morphology.thin (Guo-Hall, LUTs copied from scikit-image, BSD-3)."""
    sk = np.asarray(b, bool).astype(np.uint8)
    H, W = sk.shape
    # weights of _MASK: (dy, dx, bit)
    nb = ((-1, -1, 3), (-1, 0, 2), (-1, 1, 1), (0, -1, 4), (0, 1, 0), (1, -1, 5), (1, 0, 6), (1, 1, 7))
    n_old, n_new = -1, int(sk.sum())
    while n_old != n_new:
        n_old = n_new
        for lut in (_LUT1, _LUT2):
            p = np.pad(sk, 1)
            code = np.zeros((H, W), np.uint8)
            for dy, dx, bit in nb:
                code |= p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] << bit
            sk[lut[code] & (sk > 0)] = 0
        n_new = int(sk.sum())
    return sk.astype(bool)


def _greedy(pi, gj, dist, n_pred, n_gt):
    """Greedy one-to-one matching by ascending distance (rounds of locally dominant edges)."""
    mp = np.zeros(n_pred, bool); cnt = 0
    if pi.size == 0:
        return mp, 0
    o0 = np.lexsort((gj, pi))          # same edge order as rev/evaluate.py
    pi, gj, dist = pi[o0], gj[o0], dist[o0]
    o = np.argsort(dist)
    pi, gj = pi[o], gj[o]
    while pi.size:
        _, fp = np.unique(pi, return_index=True)
        _, fg = np.unique(gj, return_index=True)
        first_p = np.zeros(pi.size, bool); first_p[fp] = True
        first_g = np.zeros(pi.size, bool); first_g[fg] = True
        win = first_p & first_g
        mp[pi[win]] = True; cnt += int(win.sum())
        usedp = np.zeros(n_pred, bool); usedp[pi[win]] = True
        usedg = np.zeros(n_gt, bool); usedg[gj[win]] = True
        keep = ~(usedp[pi] | usedg[gj])
        pi, gj = pi[keep], gj[keep]
    return mp, cnt


def _pairs(pred_pts, gt_index, r):
    """All (pred, gt, dist) pairs within distance r, via a dense GT index image."""
    H, W = gt_index.shape
    R = int(np.floor(r))
    pis, gjs, ds = [], [], []
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            dd = float(np.sqrt(dy * dy + dx * dx))
            if dd > r:
                continue
            y, x = pred_pts[:, 0] + dy, pred_pts[:, 1] + dx
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            g = np.full(len(pred_pts), -1)
            g[ok] = gt_index[y[ok], x[ok]]
            m = g >= 0
            pis.append(np.nonzero(m)[0]); gjs.append(g[m]); ds.append(np.full(m.sum(), dd))
    if not pis:
        return np.array([], int), np.array([], int), np.array([])
    return np.concatenate(pis), np.concatenate(gjs), np.concatenate(ds)


def eval_image(emap, gts, n_thr=99, max_dist_frac=0.0075):
    """Counts per threshold: cntR, sumR, cntP, sumP (Berkeley-style, as rev/evaluate.py)."""
    H, W = emap.shape
    r = max_dist_frac * np.hypot(H, W)
    thr = np.linspace(1.0 / (n_thr + 1), 1.0 - 1.0 / (n_thr + 1), n_thr)
    gcache = []
    for g in gts:
        gt = thin(g > 0)
        idx = -np.ones((H, W), int)
        pts = np.argwhere(gt)
        idx[pts[:, 0], pts[:, 1]] = np.arange(len(pts))
        gcache.append((idx, len(pts)))
    out = np.zeros((n_thr, 4))
    for t_i, t in enumerate(thr):
        pred = thin(emap >= t)
        pts = np.argwhere(pred)
        anyp = np.zeros(len(pts), bool); cR = sR = 0
        for gidx, ng in gcache:
            pi, gj, dd = _pairs(pts, gidx, r)
            mp, c = _greedy(pi, gj, dd, len(pts), ng)
            anyp |= mp; cR += c; sR += ng
        out[t_i] = (cR, sR, int(anyp.sum()), len(pts))
    return thr, out


def prf(c):
    R = c[:, 0] / np.maximum(c[:, 1], 1e-10)
    P = c[:, 2] / np.maximum(c[:, 3], 1e-10)
    F = 2 * P * R / np.maximum(P + R, 1e-10)
    return P, R, F
