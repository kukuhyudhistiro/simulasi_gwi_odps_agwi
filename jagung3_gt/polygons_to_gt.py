"""Rasterize corrected polygons (LabelMe .json or COCO .json from CVAT) into GT PNGs.
Usage: python polygons_to_gt.py jagung3.json out_prefix      (LabelMe)
       python polygons_to_gt.py annotations.json out_prefix  (COCO 1.0 export from CVAT)
Writes <prefix>_labels.png (uint16), <prefix>_gt_boundary.png, <prefix>_gt_contact.png (white = edge)."""
import json, sys
import numpy as np
from PIL import Image, ImageDraw

src, pre = sys.argv[1], sys.argv[2]
d = json.load(open(src))
if "shapes" in d:   # LabelMe
    H, W = d["imageHeight"], d["imageWidth"]
    polys = [s["points"] for s in d["shapes"] if s.get("shape_type", "polygon") == "polygon"]
else:               # COCO
    H, W = d["images"][0]["height"], d["images"][0]["width"]
    polys = [list(zip(a["segmentation"][0][0::2], a["segmentation"][0][1::2])) for a in d["annotations"]]
im = Image.new("I", (W, H), 0)
dr = ImageDraw.Draw(im)
for i, p in enumerate(polys, 1):            # later polygons win where they overlap
    dr.polygon([tuple(map(float, q)) for q in p], fill=i, outline=i)
lab = np.array(im, dtype=np.int32)
bnd = np.zeros((H, W), bool); con = np.zeros((H, W), bool)
for dy, dx in ((0, 1), (1, 0)):
    p, q = lab[:H - dy, :W - dx], lab[dy:, dx:]
    bnd[:H - dy, :W - dx] |= p != q
    con[:H - dy, :W - dx] |= (p != q) & (p > 0) & (q > 0)
Image.fromarray(lab.astype(np.uint16)).save(pre + "_labels.png")
Image.fromarray((bnd * 255).astype(np.uint8)).save(pre + "_gt_boundary.png")
Image.fromarray((con * 255).astype(np.uint8)).save(pre + "_gt_contact.png")
print(f"{len(polys)} instances, {int(bnd.sum())} boundary px, {int(con.sum())} contact px")
