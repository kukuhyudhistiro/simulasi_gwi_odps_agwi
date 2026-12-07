"""Draft GT for jagung3.png without any Gabor/GWi/PTBM operator (avoids circularity).
Foreground: Otsu on the green channel (gaps between kernels stay dark); open/close; fill holes;
drop small parts.
Instances: Euclidean distance transform -> h-maxima markers -> marker watershed (skimage).
Outputs: instance labels, boundary GT (silhouette + contact), contact-only GT, overlay,
LabelMe JSON and COCO JSON (polygons) for manual correction."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import binary_opening, binary_closing, disk, remove_small_objects, h_maxima
from skimage.segmentation import watershed, find_boundaries
from skimage.measure import find_contours, approximate_polygon, regionprops

src, out = sys.argv[1], sys.argv[2]
H_PARAM = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
GROW = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
rgba = np.array(Image.open(src).convert("RGBA")); rgb = rgba[:, :, :3].astype(float)
H, W = rgb.shape[:2]
def mask(ch):
    m = ch > threshold_otsu(ch)
    m = ndi.binary_closing(ndi.binary_opening(m, iterations=1), iterations=1)
    return remove_small_objects(ndi.binary_fill_holes(m), 150)
# markers: green channel separates touching kernels (rims and gaps are dark in G)
core = mask(rgb[:, :, 1])
Dc = ndi.gaussian_filter(ndi.distance_transform_edt(core), 1.5)
mk, n = ndi.label(h_maxima(Dc, H_PARAM))
# silhouette: red channel keeps the orange rims; t is reported
t = threshold_otsu(rgb[:, :, 0])
fg = mask(rgb[:, :, 0]) | core
lab_core = watershed(-Dc, mk, mask=core)
# grow each kernel outward into the red-channel silhouette (orange rims), nearest label first
from skimage.segmentation import expand_labels
lab = expand_labels(lab_core, distance=GROW) * fg
# drop tiny fragments, relabel
for r in regionprops(lab):
    if r.area < 120: lab[lab == r.label] = 0
lab, _, _ = (lambda a: (a, None, None))(np.searchsorted(np.unique(lab), lab))
nlab = int(lab.max())
inner = find_boundaries(lab, mode="inner") & (lab > 0)
contact = np.zeros((H, W), bool)
for dy, dx in ((0, 1), (1, 0)):
    p, q = lab[:H - dy, :W - dx], lab[dy:, dx:]
    contact[:H - dy, :W - dx] |= (p != q) & (p > 0) & (q > 0)
bnd = np.zeros((H, W), bool)
for dy, dx in ((0, 1), (1, 0)):
    p, q = lab[:H - dy, :W - dx], lab[dy:, dx:]
    bnd[:H - dy, :W - dx] |= (p != q)
Image.fromarray(lab.astype(np.uint16)).save(f"{out}/jagung3_labels_DRAFT.png")
Image.fromarray((bnd * 255).astype(np.uint8)).save(f"{out}/jagung3_gt_boundary_DRAFT.png")
Image.fromarray((contact * 255).astype(np.uint8)).save(f"{out}/jagung3_gt_contact_DRAFT.png")
# overlay
rng = np.random.default_rng(0); cols = rng.integers(60, 255, (nlab + 1, 3)); cols[0] = 0
ov = (0.55 * rgb + 0.45 * cols[lab]).astype(np.uint8); ov[lab == 0] = rgb[lab == 0].astype(np.uint8)
ov[bnd] = [255, 255, 255]; ov[contact] = [232, 37, 26]
Image.fromarray(ov).save(f"{out}/jagung3_overlay_DRAFT.png")
# polygons
shapes, anns = [], []
for i in range(1, nlab + 1):
    m = np.pad(lab == i, 1)
    cs = find_contours(m.astype(float), 0.5)
    if not cs: continue
    c = max(cs, key=len); c = approximate_polygon(c, 0.8) - 1
    pts = [[float(x), float(y)] for y, x in c]
    shapes.append({"label": "kernel", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}, "description": "draft, auto"})
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    anns.append({"id": i, "image_id": 1, "category_id": 1, "segmentation": [[v for p in pts for v in p]],
                 "area": float((lab == i).sum()), "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], "iscrowd": 0})
json.dump({"version": "5.4.1", "flags": {}, "shapes": shapes, "imagePath": "jagung3.png", "imageData": None,
           "imageHeight": H, "imageWidth": W}, open(f"{out}/jagung3.json", "w"), indent=1)
json.dump({"images": [{"id": 1, "file_name": "jagung3.png", "height": H, "width": W}],
           "categories": [{"id": 1, "name": "kernel"}], "annotations": anns},
          open(f"{out}/jagung3_coco_DRAFT.json", "w"))
print(json.dumps({"otsu_t_red": float(t), "h": H_PARAM, "grow_px": GROW, "markers": int(n), "instances": nlab, "contact_px": int(contact.sum()),
                  "boundary_px": int(bnd.sum()), "fg_frac": float(fg.mean())}))
