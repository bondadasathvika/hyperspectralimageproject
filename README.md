# HyperMineral

AI-based mineral detection and per-pixel abundance estimation from hyperspectral imagery, using a spectral
autoencoder with an endmember-guided decoder. Multispectral sensors get mineral group indices instead. The app has
a FastAPI backend (all science) and a React frontend (interface only).

> **Cuprite is airborne, not satellite.** The bundled benchmark is the AVIRIS Cuprite scene. It is used to develop
> and validate the method. Satellite scenes (EMIT, PRISMA, EnMAP, Hyperion, Sentinel-2, Landsat, ASTER) are
> supported through the readers described below.

---

## 1. Setup on Windows

Requirements: Python 3.11–3.13, Node.js 20+, about 2 GB of disk space. A GPU is optional.

```powershell
cd HyperMineral
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# Optional GPU build (NVIDIA): .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

cd frontend
npm install
```

Put the Cuprite files in `dataset/Cuprite/` (`Cuprite_data_R188.mat`, `Cuprite_GT_nEnd12.mat`, from
https://github.com/gaetanosettembre/data_unmixing). The original files are only read, never modified.

### Run

Use two terminals:

```powershell
# 1 - backend (http://127.0.0.1:8000, API docs at /docs)
cd HyperMineral\backend
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000

# 2 - frontend (http://localhost:5173)
cd HyperMineral\frontend
npm run dev
```

Open http://localhost:5173 and click **Load Sample Cuprite Dataset**. Then follow the pages in order:
Model Training → Mineral Unmixing → Abundance Maps → Model Evaluation → Export.

### Tests

```powershell
cd HyperMineral\backend
..\.venv\Scripts\python -m pytest tests -q
```

The 13 tests cover the spec's checklist: shapes and band alignment, image orientation, band-0 outlier logging,
resampling identity, exact FCLS on noise-free data, training plus checkpoint reload, the abundance constraints,
pixel queries, metrics, the EMIT-format pipeline (AOI, masks, resampling, GeoTIFF with the correct CRS and
transform), Landsat indices with refusal to unmix, and every API endpoint. Tests write only to a temporary folder.

---

## 2. Getting a real EMIT scene (NASA Earthdata)

1. Create a free account at https://urs.earthdata.nasa.gov.
2. Open https://search.earthdata.nasa.gov and search for **"EMIT L2A Estimated Surface Reflectance"**
   (short name `EMITL2ARFL`, version 001).
3. Draw your area, e.g. Cuprite, Nevada (~117.20° W, 37.53° N), and pick a cloud-free granule.
4. Download two files from the same granule: `EMIT_L2A_RFL_*.nc` (reflectance) and `EMIT_L2A_MASK_*.nc` (cloud/water mask).
5. In **Dataset Explorer → Upload**, select both files together. A full scene is about 1.8 GB in memory, so enter an
   **AOI at ingest** (e.g. `-117.26,37.50,-117.15,37.58`). Otherwise the reader refuses scenes over 3 GB.

You can also use `earthaccess` in Python (`earthaccess.search_data(short_name="EMITL2ARFL", bounding_box=...)`).

If you just want to try the satellite workflow offline, `python backend/scripts/make_demo_scenes.py` writes
**synthetic demonstration** files in EMIT and Landsat formats to `dataset/demo/`. They are generated from the library
spectra with known abundances and are not real observations; their names contain `DEMO`.

---

## 3. Data handling

| Step | Implementation |
|---|---|
| Cuprite reshape | `Y` (188 × 47,500) is reshaped to 250 × 190 × 188 in MATLAB column-major order (`order='F'`). The orientation was checked visually, and test 2 checks it automatically. |
| Band alignment | `SlectBands == slctBnds` is asserted, and `M_aligned = M[slctBnds − 1]` (188 × 12) is used. |
| Non-monotonic wavelengths | The AVIRIS spectrometer overlaps (0.675→0.654 µm, 1.2568→1.2556 µm) are logged. Band order is kept, charts sort by wavelength, and duplicate library wavelengths are averaged before resampling. |
| Scaling | Cuprite is divided by 10,000. EMIT is used as delivered (fill −9999 → NaN). PRISMA: `min + DN·(max−min)/65535`. EnMAP: gain/offset from the XML. Sentinel-2: `(DN + offset)/10000`. Landsat: `DN·2.75e−5 − 0.2`. |
| Outliers | A band is dropped if more than 1% of its values fall outside [0, 1.5]. Cuprite band 0 (0.4196 µm) is dropped for this reason: 6,724 values up to 6.55. A pixel is masked if more than 10% of its bands are out of range; otherwise isolated values are clipped. Every action is logged. |
| Bad bands | Provider flags are applied, plus water absorption (1.34–1.45, 1.79–1.96 µm), above 2.45 µm, and below 0.40 µm. The Cuprite authors' 188-band selection is kept as provided. |
| Masks | Provider cloud/shadow/water masks (EMIT MASK, Sentinel-2 SCL, Landsat QA_PIXEL, EnMAP QL) are applied. Vegetation is masked at NDVI > 0.3 and water at NDWI > 0.3 when no provider water mask exists. |
| Georeferencing | CRS and transform are kept from reader to GeoTIFF. EMIT is orthorectified with its GLT. AOI can be a pixel window, a WGS84 bbox, or a GeoJSON polygon. |
| Library resampling | Gaussian spectral response functions are built from each band's centre and FWHM (provider SRFs are supported via `srf_resample`). For Cuprite the exact index alignment is used. |

---

## 4. Method

**Linear mixing with brightness:** `y ≈ s · M a`, with `a ≥ 0`, `Σa = 1`, and `s` a per-pixel illumination/shade
factor. Why `s` is needed: on Cuprite, the median sum of unconstrained NNLS abundances is **0.73**, so the image is
darker than the library spectra. Adding `s` lowers the reconstruction RMSE from 0.037 to 0.014.

**Network.**
- Encoder: fully connected B → 256 → 128 → 64 with BatchNorm, LeakyReLU and dropout, or a 1-D CNN.
- Abundances: softmax over K outputs, so they are non-negative and sum to 1.
- Brightness head: produces `s ∈ (0.3, 1.5)`.
- Decoder: linear, `ŷ = s·E a`. `E` is the library matrix, fixed by default. Optionally `E` is learnable, kept
  non-negative and regularised towards the library, with the drift reported.
- B and K come from the data; nothing is hard-coded.

**Training.**
1. **Stage 1 (synthetic, supervised).** Sparse Dirichlet abundances (α = 0.3, ≤ 4 minerals per pixel), brightness
   0.5–1.2, a Fan bilinear term ≤ 0.1, and SNR 20–40 dB. Loss = abundance MSE + reconstruction MSE.
2. **Stage 2 (real pixels, unsupervised).** Loss = reconstruction MSE + 0.1·SAM + 0.001·entropy sparsity
   (+ optional TV) + a **synthetic anchor** (the stage-1 loss on synthetic batches).
   - The anchor was added after a measured failure: without it, fine-tuning raised synthetic abundance RMSE from
     0.023 to 0.19, i.e. the network forgot its physically grounded mapping.
   - Pixels are split into 16 × 16 spatial blocks, 20% held out for validation.
3. Adam optimiser, ReduceLROnPlateau, early stopping, fixed seeds.
4. Checkpoints store the weights, sensor, wavelengths, endmembers, normalisation, hyperparameters and metrics. A
   model is refused on a dataset whose band centres differ by more than 1 nm.

**Baselines.** FCLS (Heinz & Chang); **scaled FCLS** (FCLS plus free brightness, solved exactly via NNLS, the same
physical model as the network); NNLS; SAM classification.

---

## 5. Results on Cuprite (CPU, default settings, seed 42)

Model: FC autoencoder, 91,021 parameters, 60 + 15 epochs (stage 2 stopped early).

**Synthetic mixtures with known abundances.** Abundance RMSE on 3,000 held-out pixels per row:

| SNR | Neural network | Scaled FCLS | FCLS |
|---|---|---|---|
| noise-free | 0.042 | **0.003** | 0.205 |
| 40 dB | 0.044 | **0.011** | 0.207 |
| 30 dB | 0.048 | **0.030** | 0.204 |
| 20 dB | **0.075** | 0.079 | 0.209 |

**Real Cuprite pixels** (no ground truth, so only reconstruction is measured; all 47,500 pixels):

| | Neural network | Scaled FCLS | FCLS |
|---|---|---|---|
| Reconstruction RMSE | 0.0210 | **0.0141** | 0.0366 |
| Mean SAM | 2.38° | **2.05°** | 4.77° |

NN vs scaled FCLS agreement: abundance RMSE 0.092, dominant mineral identical on 68.7% of pixels. Constraints hold
exactly (min abundance ≥ 0, |Σa − 1| < 4e−7).

**What these numbers mean.**
- At high SNR the exact least-squares solver beats the network. The network only catches up around 20 dB.
- Strict FCLS (no brightness term) is much worse on both synthetic and real data. That is the brightness mismatch,
  not a weakness of FCLS as an algorithm.
- On real pixels the network does not beat scaled FCLS on reconstruction.
- No accuracy figure is claimed for real scenes.

**Qualitative check against USGS Cuprite maps.** The library-endmember solution makes Nontronite, Sphene and
Kaolinite 2 dominant. Alunite comes out at only 1.6% mean abundance, while published USGS maps show extensive
alunite zones. The likely causes:
- The library (lab) spectra do not match the image endmembers.
- Four endmember pairs are nearly collinear: Kaolinite 2/Montmorillonite at 3.4°, Muscovite/Chalcedony at 3.7°,
  Andradite/Montmorillonite at 4.0°, Pyrope/Sphene at 4.1°. The condition number is 482.

Treat the Cuprite maps as a model output to be interpreted, not as validated mineralogy.

---

## 6. Limitations and open issues

- **No real satellite scene was tested here.** The environment has no Earthdata credentials. The EMIT and Landsat
  readers were tested end-to-end on synthetic files written in those formats. The PRISMA, EnMAP and Sentinel-2
  readers follow the product specifications but have **not** been run on real files. Hyperion is supported only as
  surface-reflectance GeoTIFF/ENVI, because archived L1 radiance would need atmospheric correction.
- Comparison with the EMIT L2B mineral product is not implemented yet.
- ASTER L2 is HDF4 and cannot be read with h5py; provide it as a 9-band GeoTIFF together with the acquisition date.
- Training on CPU takes about 2 minutes for Cuprite. Large scenes are held in RAM during training; inference is batched.
- The project folder is inside OneDrive. Syncing `.venv` and `node_modules` uses a lot of CPU, so consider moving
  the project out of OneDrive or excluding those folders.
- Explainable AI is intentionally not implemented.

## 7. Structure

```
backend/app/
  io/             readers (MAT, EMIT NetCDF, PRISMA HE5, GeoTIFF/ENVI, EnMAP, Sentinel-2, Landsat), geo helpers
  preprocessing/  bad bands, outliers, masks
  spectral/       library, Gaussian SRF resampling, separability
  models/         autoencoders, losses
  training/       synthetic generator, two-stage trainer, checkpoints
  inference/      batched unmixing + baselines
  indices/        multispectral mineral indices
  evaluation/     FCLS / scaled FCLS / NNLS / SAM, metrics
  visualization/  PNG rendering, WGS84 reprojection
  services/       dataset store, jobs, results, export (CSV/NPY/GeoTIFF/PNG/PDF)
  api/            FastAPI routes + Pydantic schemas
backend/tests/    pytest suite
frontend/src/     React + TypeScript + Tailwind + Recharts + Plotly + Leaflet
dataset/          original data (read-only) + spectral_library/
```
