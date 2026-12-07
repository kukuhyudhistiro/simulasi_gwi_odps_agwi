"""app.py - glue between the page and core.py (runs in Pyodide; also runs in CPython for tests)."""
import json
import numpy as np
import core as C

S = {}      # state: rgb, gts, p1/p2 results
OUT = {}    # uint8 arrays the page reads with getBuffer()


def _u8(a):
    return np.ascontiguousarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def _map01(a, lo=None, hi=None):
    lo = float(a.min()) if lo is None else lo
    hi = float(a.max()) if hi is None else hi
    return _u8(255.0 * (a - lo) / (hi - lo)) if hi > lo else np.zeros(a.shape, np.uint8)


def _div(k):
    m = float(np.abs(k).max()) or 1.0
    return _u8(127.5 + 127.5 * k / m)


# ----------------------------------------------------------------------------- inputs
def _bytes(mem):
    if hasattr(mem, "to_py"):
        mem = mem.to_py()
    return bytes(mem)


def set_rgba(mem, h, w):
    a = np.frombuffer(_bytes(mem), np.uint8).reshape(h, w, 4)
    S["rgb"] = a[:, :, :3].copy()
    S["gts"] = []
    return _shape()


def set_gt(mem, h, w):
    a = np.frombuffer(_bytes(mem), np.uint8).reshape(h, w, 4)
    if (h, w) != S["rgb"].shape[:2]:
        return json.dumps({"error": "Ukuran GT %dx%d berbeda dari citra %dx%d" % (w, h, S["rgb"].shape[1], S["rgb"].shape[0])})
    g = a[:, :, :3].max(axis=2) > 127
    S["gts"] = [g]
    return json.dumps({"ok": True, "edge_px": int(g.sum())})


def _shape():
    h, w = S["rgb"].shape[:2]
    return json.dumps({"h": h, "w": w, "has_gt": bool(S.get("gts"))})


def _blur(a, n=1):
    for _ in range(n):
        a = C.correlate_sep(a, C.GAUSS5, C.GAUSS5, "reflect101")
    return a


def _boundaries(lab):
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:, :] |= lab[1:, :] != lab[:-1, :]
    return b


def _gauss_kernel_cv(sigma):
    """cv2.getGaussianKernel(ksize, sigma) with ksize from cv2.GaussianBlur(ksize=(0,0)) for float images."""
    k = int(np.rint(sigma * 4 * 2 + 1)) | 1
    x = np.arange(k) - (k - 1) / 2.0
    g = np.exp(-x * x / (2 * sigma * sigma))
    return g / g.sum()


def synthetic_tray(H=360, W=480, n_target=110, seed=1, shadow=0.35):
    """Port of ptbm_v2.synthetic_tray (Proposal paket 21 Okt/code): same RNG sequence, ellipses
    evaluated on a crop around each centre instead of the full image (identical result)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((H, W), np.int32)
    img = np.full((H, W), 0.12)
    k, tries = 0, 0
    while k < n_target and tries < 20000:
        tries += 1
        cy, cx = rng.uniform(30, H - 30), rng.uniform(30, W - 30)
        a, b, t = rng.uniform(13, 17), rng.uniform(10, 13), rng.uniform(0, np.pi)
        y0, y1 = max(int(cy) - 19, 0), min(int(cy) + 20, H)
        x0, x1 = max(int(cx) - 19, 0), min(int(cx) + 20, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / a
        v = (-(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)) / b
        m = (u ** 2 + v ** 2) <= 1
        sub = lab[y0:y1, x0:x1]
        ov = (sub[m] > 0).mean()
        if ov > 0.30 or (ov == 0 and rng.random() < 0.6):
            continue
        k += 1
        new = m & (sub == 0)
        sub[new] = k
        shade = np.clip(1 - 0.45 * (u ** 2 + v ** 2), 0, 1)
        img[y0:y1, x0:x1][new] = (0.55 + 0.3 * rng.random()) * shade[new] + 0.15
    contact = np.zeros((H, W), bool)
    for dy, dx in ((0, 1), (1, 0)):
        p, q = lab[:H - dy, :W - dx], lab[dy:, dx:]
        contact[:H - dy, :W - dx] |= (p != q) & (p > 0) & (q > 0)
    g = _gauss_kernel_cv(1.2)
    crease = C.correlate_sep(contact.astype(float), g, g, "reflect101")
    img = img * (1 - shadow * crease / crease.max())
    xx = np.mgrid[0:H, 0:W][1]
    img = img * (0.75 + 0.5 * xx / W)
    img = np.clip(img + 0.015 * rng.standard_normal((H, W)), 0, 1)
    return (img * 255).astype(np.uint8), contact, lab, k


def synth(kind, seed=0, H=321, W=481, opt=None):
    opt = json.loads(opt) if isinstance(opt, str) else (opt or {})
    if kind == "tray":
        g8, contact, lab, n = synthetic_tray(360, 480, int(opt.get("n", 110)), int(seed), float(opt.get("shadow", 0.35)))
        gt = contact if opt.get("gt") == "contact" else _boundaries(lab)
        rgb = np.repeat(g8[:, :, None], 3, axis=2)
        S["rgb"], S["gts"], S["tray"] = rgb, [gt], {"n": n, "contact_px": int(contact.sum())}
        H, W = g8.shape
        OUT["rgb"] = np.ascontiguousarray(np.concatenate([rgb, np.full((H, W, 1), 255, np.uint8)], -1))
        OUT["gt"] = _u8(255 * (1 - gt))
        return json.dumps({"h": H, "w": W, "has_gt": True, "n": n, "contact_px": int(contact.sum())})
    rng = np.random.default_rng(int(seed))
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    lab = np.zeros((H, W), np.int32)
    lines = np.zeros((H, W), bool)
    if kind == "scene":
        img = np.full((H, W), rng.uniform(40, 200))
        for i in range(1, int(rng.integers(5, 9))):
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            if rng.random() < 0.5:
                a, b, t = rng.uniform(H / 10, H / 3), rng.uniform(H / 10, H / 3), rng.uniform(0, np.pi)
                u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
                v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
                m = (u / a) ** 2 + (v / b) ** 2 < 1
            else:
                n = int(rng.integers(3, 7)); r = rng.uniform(H / 8, H / 3)
                ang = np.sort(rng.uniform(0, 2 * np.pi, n))
                px, py = cx + r * np.cos(ang), cy + r * np.sin(ang)
                m = np.ones((H, W), bool)
                for k in range(n):
                    x0, y0, x1, y1 = px[k], py[k], px[(k + 1) % n], py[(k + 1) % n]
                    m &= (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0) >= 0
            lab[m] = i
            img[m] = rng.uniform(20, 235)
        img += rng.normal(0, 6, img.shape) + _blur(rng.normal(0, 10, img.shape))
        gt = _boundaries(lab)
    elif kind == "pattern":
        img = np.full((H, W), 110.0)
        gt = np.zeros((H, W), bool)
        band = H // 4
        for j, c in enumerate([12, 30, 60, 100]):      # vertical steps of rising contrast
            x0 = 30 + j * 30
            img[:band, x0:x0 + 15] += c
            gt[:band, x0] = gt[:band, x0 + 15] = True
        for j, wd in enumerate([1, 2, 3, 5, 8]):        # bars
            x0 = 30 + j * 30
            img[band:2 * band, x0:x0 + wd] += 70
            lines[band:2 * band, x0 + wd // 2] = True
        for j, s in enumerate([0.8, 1.5, 3.0]):         # Gaussian ridges
            x0 = 40 + j * 45
            img[2 * band:3 * band] += 80 * np.exp(-0.5 * ((xx[2 * band:3 * band] - x0) / s) ** 2)
            lines[2 * band:3 * band, x0] = True
        r = np.hypot(xx - 370, yy - 110)                 # disc + ring for orientations
        img[r < 60] += 60; img[(r > 80) & (r < 84)] -= 60
        lab[r < 60] = 1; lines |= (np.abs(r - 82) < 0.5)
        th = np.linspace(0, np.pi, 4)                    # oriented steps in the last band
        for j, t in enumerate(th):
            x0 = 30 + j * 110; m = ((xx - x0 - 40) * np.cos(t) + (yy - 3.5 * band - 10) * np.sin(t) > 0)
            m &= (yy >= 3 * band + 2) & (xx >= x0) & (xx < x0 + 90)
            img[m] += 50; lab[m] = 10 + j
        gt |= _boundaries(lab) | lines
        img += rng.normal(0, 3, img.shape)
    else:  # "texture": textured half + smooth half, objects in both
        img = 90 + 60 * (xx / W)
        tex = (np.sin(2 * np.pi * xx / 4.0) * np.sin(2 * np.pi * yy / 5.0)) * 25 + rng.normal(0, 12, (H, W))
        img[:, : W // 2] += tex[:, : W // 2]
        for i, (cx, cy, r) in enumerate([(120, 110, 55), (130, 240, 40), (360, 110, 55), (350, 240, 40)], 1):
            m = np.hypot(xx - cx, yy - cy) < r
            img[m] = 200 if i % 2 else 40; lab[m] = i
        img[:, : W // 2] += rng.normal(0, 4, (H, W // 2 + W % 2))[:, : W // 2]
        gt = _boundaries(lab)
    rgb = np.clip(np.stack([img, img * 0.97, img * 1.03], -1), 0, 255).astype(np.uint8)
    S["rgb"] = rgb
    S["gts"] = [gt]
    OUT["rgb"] = np.ascontiguousarray(np.concatenate([rgb, np.full((H, W, 1), 255, np.uint8)], -1))
    OUT["gt"] = _u8(255 * (1 - gt))
    return _shape()


# ----------------------------------------------------------------------------- Paper 1
def run_p1(js):
    p = json.loads(js)
    k, lam, N = int(p["k"]), float(p["lam"]), int(p["N"])
    img, g = C.preprocess(S["rgb"], p["he"])
    OUT["p1_gray"] = C.to_gray_u8(S["rgb"]); OUT["p1_he"] = g
    border = p["border"]
    resp = C.gabor_responses(img, k, lam, N, p["sr"], p["gamma"], "imag", "raw", border)
    mag, idx = C.pool(resp)
    od = C.odps(mag, idx, N, p["d"], p["mode"], p["outside"])
    gwc, _ = C.pool(C.gabor_responses(img, k, lam, N, p["sr"], p["gamma"], "complex", p["dc"], border))
    vmax = float(np.percentile(resp, 99.5)) or 1.0
    reals, imags = C.gabor_bank(k, lam, N, p["sr"], p["gamma"], p["dc"])
    for i in range(N):
        OUT["p1_k%d" % i] = _div(imags[i])
        OUT["p1_kr%d" % i] = _div(reals[i])
        OUT["p1_r%d" % i] = _map01(np.minimum(resp[i], vmax), 0, vmax)
    S["p1"] = {"gwi": C.normalize(mag), "odps": C.normalize(od), "gwc": C.normalize(gwc)}
    OUT["p1_mag"] = _u8(255 * S["p1"]["gwi"]); OUT["p1_idx"] = idx.astype(np.uint8)
    OUT["p1_odps"] = _u8(255 * S["p1"]["odps"]); OUT["p1_gwc"] = _u8(255 * S["p1"]["gwc"])
    kept = float((od > 0).mean())
    offs = C.odps_offsets(N, p["d"], p["mode"])
    eff = [round(float(np.hypot(a, b)), 2) for a, b in offs]
    dc_r = [float(r.sum()) for r in reals]
    return json.dumps({"N": N, "k": k if k % 2 else k + 1, "kept": kept, "eff": eff,
                       "mac_gwi": N * k * k, "mac_gwc": 2 * N * k * k,
                       "dc_real0": dc_r[0], "sigma": p["sr"] * lam})


# ----------------------------------------------------------------------------- Paper 2
def run_p2(js):
    p = json.loads(js)
    q = dict(C.AGWI_DEFAULT); q.update(p)
    img, g = C.preprocess(S["rgb"], q.pop("he", "cv2"))
    OUT["p2_he"] = g
    mag, rho, f0, sx = C.agwi(img, q)
    st = dict(q, adapt_freq=False, adapt_scale=False, f_static=q["f_min"],
              sigma_static=C.SIGMA_COEF[q["sigma_rel"]] / q["f_min"])
    smag, *_ = C.agwi(img, st, rho=rho)
    a, b = C.normalize(mag), C.normalize(smag)
    S["p2"] = {"agwi": a, "static": b}; S["p2_maps"] = (f0, sx, q)
    OUT["p2_rho"] = _map01(rho, 0, 1)
    OUT["p2_f0"] = _map01(f0, q["f_min"], q["f_max"])
    smin, smax = C.SIGMA_COEF[q["sigma_rel"]] / q["f_max"], C.SIGMA_COEF[q["sigma_rel"]] / q["f_min"]
    OUT["p2_sig"] = _map01(np.clip(sx, smin, smax), smin, smax)
    OUT["p2_out"] = _u8(255 * a); OUT["p2_static"] = _u8(255 * b)
    OUT["p2_diff"] = _map01(np.abs(a - b), 0, max(float(np.abs(a - b).max()), 1e-9))
    hist, _ = np.histogram(f0, bins=40, range=(q["f_min"], q["f_max"]))
    near = float(np.mean(f0 <= q["f_min"] + 0.01 * (q["f_max"] - q["f_min"])))
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    kern = {}
    for name, f in (("min", float(f0.min())), ("med", float(np.median(f0))), ("max", float(f0.max()))):
        s = C.SIGMA_COEF[q["sigma_rel"]] / f if q["adapt_scale"] else q["sigma_static"]
        kk = C.agwi_kernel(f, s, q["gamma"], int(q["ksize"]))
        OUT["p2_k" + name] = _div(kk)
        kern[name] = {"f0": f, "sigma": s, "l2": float(np.linalg.norm(kk)),
                      "mass": C.envelope_mass_in_window(s, q["gamma"], int(q["ksize"]))}
    return json.dumps({"hist": hist.tolist(), "near_fmin": near, "corr": corr,
                       "rho_med": float(np.median(rho)), "rho_p90": float(np.percentile(rho, 90)),
                       "kern": kern, "ksize": int(q["ksize"])})


def probe(r, c):
    f0, sx, q = S["p2_maps"]
    r, c = int(r), int(c)
    kk = C.agwi_kernel(float(f0[r, c]), float(sx[r, c]), q["gamma"], int(q["ksize"]))
    OUT["p2_kprobe"] = _div(kk)
    return json.dumps({"f0": float(f0[r, c]), "sigma": float(sx[r, c]), "l2": float(np.linalg.norm(kk))})


# ----------------------------------------------------------------------------- evaluation
def eval_one(name, n_thr=99):
    src = {"gwi": S.get("p1", {}).get("gwi"), "odps": S.get("p1", {}).get("odps"),
           "gwc": S.get("p1", {}).get("gwc"), "agwi": S.get("p2", {}).get("agwi"),
           "static": S.get("p2", {}).get("static")}[name]
    if src is None or not S.get("gts"):
        return json.dumps({"skip": True})
    thr, cnt = C.eval_image(src, S["gts"], int(n_thr))
    P, R, F = C.prf(cnt)
    i = int(np.argmax(F))
    o = np.argsort(R); Rs, Ps = R[o], P[o]
    env = np.maximum.accumulate(Ps[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate(([0.0], Rs))) * env))
    return json.dumps({"P": P.tolist(), "R": R.tolist(), "F": F.tolist(), "best": float(F[i]),
                       "t": float(thr[i]), "Pb": float(P[i]), "Rb": float(R[i]), "ap": ap})
