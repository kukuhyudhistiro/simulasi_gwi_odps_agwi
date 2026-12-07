# Dashboard simulasi GWi+ODPS (Paper 1) dan A-GWi (Paper 2)

Dashboard web yang menjalankan pipeline kedua paper di browser dengan Pyodide (numpy saja), tanpa server.

- **Paper 1, GWi+ODPS:** naskah revisi DSP (under review); kode acuan `revision_dsp/rev/` di [gwi-odps](https://github.com/kukuhyudhistiro/gwi-odps).
- **Paper 2, A-GWi:** JESA 59(9), 2026, [doi:10.18280/jesa.590906](https://doi.org/10.18280/jesa.590906); kode acuan `scripts/methods_v2.py` di [localgradientactivity-](https://github.com/kukuhyudhistiro/localgradientactivity-).

## Menjalankan

- `dashboard_mandiri.html`: buka langsung di browser (butuh internet untuk memuat Pyodide v0.29.5 dari jsDelivr).
- `index.html`: memuat `core.py`, `app.py` dan `samples/` lewat HTTP, jadi perlu server statis, misalnya `python -m http.server` di folder ini, atau GitHub Pages.

Default HE adalah *no HE*; preset "Manuscript" menyalakan HE seperti protokol naskah (PIL untuk Paper 1, OpenCV untuk Paper 2).

## Isi

| File | Isi |
|---|---|
| index.html | Halaman dashboard: tab Paper 1, Paper 2, per-image evaluation, reported results, Nomenclature, code fidelity; sakelar light/dark |
| dashboard_mandiri.html | Versi satu file (Python dan sampel tertanam) |
| core.py | Port numpy: GWi, GWC raw/zero-DC, ODPS, rho_L, A-GWi, HE (PIL/OpenCV), evaluasi Berkeley (99 threshold, toleransi 0.0075 diagonal, greedy matching) |
| app.py | Penghubung halaman dan core.py: citra sintetis (scene, pattern, texture, grain tray dari ptbm_v2.py), tahap pipeline, evaluasi per citra |
| test_core.py | Uji kesetaraan port terhadap kode repo asli (butuh numpy, scipy, opencv-contrib, scikit-image, numba dan kedua repo) |
| samples/ | Foto jagung3 dan GT-nya (final hasil koreksi LabelMe, serta draft otomatis) |
| jagung3_gt/ | Pembuatan GT jagung3: draft otomatis (`make_gt.py`), anotasi LabelMe final, konversi poligon ke peta boundary/contact (`polygons_to_gt.py`); lihat `README_GT.md` |

Hasil uji (CPython): selisih ≤ 3e-15 untuk GWi, GWC, ODPS (zero padding), rho_L, A-GWi dan ablasinya; hitungan evaluasi 99 threshold identik dengan `rev/evaluate.py`.

Catatan: GT jagung3 dibuat oleh satu annotator; belum ada uji kesepakatan antar-annotator.
