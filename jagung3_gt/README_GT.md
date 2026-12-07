# jagung3: draft ground truth (PERLU KOREKSI MANUAL)

Status: draft otomatis, 7 Des 2026. Belum boleh dipakai sebagai GT di paper sebelum dikoreksi dan diperiksa.

## Cara dibuat (tanpa Gabor/GWi/A-GWi/PTBM, supaya evaluasi tidak sirkular)
`make_gt.py jagung3_original.png <out> [h=1.0] [grow=6]`
1. Core mask: Otsu pada green channel, opening/closing 1 iterasi, fill holes, buang komponen < 150 px. Celah dan rim antarbutir gelap di green channel, jadi butir yang bersentuhan terpisah.
2. Markers: h-maxima (h = 1) pada EDT core yang di-smooth (Gaussian σ = 1,5) → 32 marker.
3. Instance: watershed(−EDT) dari marker di dalam core, lalu `expand_labels` 6 px ke dalam silhouette (Otsu red channel ∪ core) agar rim oranye ikut.
4. GT: `boundary` = semua perubahan label (silhouette + contact), `contact` = perubahan label antara dua butir.

Hasil: 32 instance, 5910 boundary px, 916 contact px. Hitungan visual saya sekitar 33; cek ulang jumlah butir.

## Kelemahan yang perlu dikoreksi
- Silhouette sedikit di dalam rim oranye gelap pada beberapa butir (threshold red channel).
- Garis contact di antara butir yang hanya berdekatan (ada celah tipis) bisa tercatat sebagai contact karena expand_labels menutup celah ≤ 6 px.
- Posisi garis contact mengikuti watershed EDT, bukan lekuk (crease) yang terlihat.
- Butir kecil di kiri bawah dan butir putih (atas) perlu dicek.

## Cara koreksi
LabelMe (desktop): `pip install labelme`, lalu `labelme jagung3.png` di folder ini. `jagung3.json` (polygon label "kernel") otomatis terbuka. Geser titik, hapus/tambah polygon, simpan.
CVAT: buat task dengan `jagung3.png`, lalu Actions → Upload annotations → COCO 1.0 → `jagung3_coco_DRAFT.json`. Setelah koreksi: Export → COCO 1.0.
Setelah koreksi, buat ulang GT PNG:
`python polygons_to_gt.py jagung3.json jagung3_final` (atau file COCO hasil export CVAT).
Uji round-trip draft: 32 instance, kesesuaian foreground 98,9% dengan label map asli.

## File
- jagung3.png: foto (RGB, tanpa alpha), dipakai dashboard dan LabelMe
- jagung3_original.png: unggahan asli (RGBA)
- jagung3_labels_DRAFT.png: instance label map (uint16, 0 = background)
- jagung3_gt_boundary_DRAFT.png, jagung3_gt_contact_DRAFT.png: GT biner, putih = edge
- jagung3_overlay_DRAFT.png: pratinjau (putih = boundary, merah = contact)
- jagung3.json (LabelMe), jagung3_coco_DRAFT.json (COCO 1.0 untuk CVAT)
- make_gt.py, polygons_to_gt.py

## Catatan evaluasi
Dengan GT "contact only", F-measure peta edge penuh rendah (GWi+ODPS 0,156; A-GWi 0,144) karena edge silhouette dihitung sebagai false positive. Untuk PTBM, ukur recall contact atau batasi evaluasi ke interior mask (misal C = {D ≥ 2}), bukan F terhadap semua edge.

## Update 7 Des 2026: GT manual
Polygon dikoreksi pengguna di LabelMe (`jagung3.json`, salinan `jagung3_final_labelme.json`), 1 annotator, 32 instance.
`python polygons_to_gt.py jagung3_final_labelme.json jagung3_final` → `jagung3_final_labels.png`, `jagung3_final_gt_boundary.png` (6011 px), `jagung3_final_gt_contact.png` (872 px).
Draft vs manual: foreground IoU 0,959; median IoU per instance 0,96 (1 instance < 0,8).
F terbaik (99 threshold), draft → manual, silhouette + contact: GWi 0,662→0,685; GWi+ODPS 0,666→0,685; GWC 0,284→0,286; A-GWi 0,652→0,669; static f_min 0,704→0,730. Contact only: semua turun 0,007–0,014 (0,09–0,15).
