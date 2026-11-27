"""All REST endpoints under /api."""
from __future__ import annotations

import io
import json
import shutil

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image

from app.api import schemas as S
from app.core import config
from app.indices.mineral_indices import compute_indices
from app.inference.unmix import run_unmixing
from app.io.detect import read_any
from app.io.geo import pixel_to_lonlat
from app.preprocessing.pipeline import MASK_CODES
from app.services import datasets as dss
from app.services import export as ex
from app.services import results as rs
from app.services import training_service as ts
from app.services.jobs import JOBS
from app.spectral import library as lib
from app.spectral.resample import sort_unique
from app.training.checkpoint import IncompatibleModel, check_compatible, load_meta
from app.utils.store import new_id, safe_id
from app.visualization import render
from app.visualization.warp import rgba_to_wgs84

router = APIRouter(prefix="/api")


def _err(e: Exception):
    if isinstance(e, (KeyError, dss.NotFound, FileNotFoundError)):
        raise HTTPException(404, str(e).strip("'\""))
    if isinstance(e, (ValueError, IncompatibleModel, IndexError)):
        raise HTTPException(400, str(e))
    raise e


def _png(data: bytes, meta: dict | None = None, wgs84: bool = False, extra_headers: dict | None = None):
    headers = dict(extra_headers or {})
    if wgs84:
        if not meta or not meta.get("georeferenced"):
            raise HTTPException(400, "Dataset is not georeferenced; basemap overlay is unavailable.")
        rgba = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))
        rgba, bounds = rgba_to_wgs84(rgba, meta["crs_wkt"], meta["transform"])
        data = render.to_png(rgba)
        headers["X-Bounds"] = json.dumps(bounds)
    headers["Access-Control-Expose-Headers"] = "X-Bounds, X-Composite-Bands"
    headers["Cache-Control"] = "no-store"
    return Response(data, media_type="image/png", headers=headers)


# ------------------------------------------------------------------ health
@router.get("/health", response_model=S.Health)
def health():
    import torch
    cuda = torch.cuda.is_available()
    return S.Health(status="ok", torch_version=torch.__version__, cuda_available=cuda, device="cuda" if cuda else "cpu",
                    gpu_name=torch.cuda.get_device_name(0) if cuda else None,
                    cuprite_files_present=(config.CUPRITE_DIR / "Cuprite_data_R188.mat").exists())


# ------------------------------------------------------------------ datasets
@router.post("/datasets/upload")
def upload(files: list[UploadFile] = File(...), name: str | None = Form(None), sensor: str | None = Form(None),
           bbox: str | None = Form(None, description="min_lon,min_lat,max_lon,max_lat"),
           acquisition_date: str | None = Form(None), ndvi_threshold: float | None = Form(None)):
    raw = config.UPLOAD_DIR / "_raw" / new_id("raw")
    raw.mkdir(parents=True)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    total = 0
    try:
        for f in files:
            fn = (f.filename or "upload.bin").replace("\\", "/").split("/")[-1]
            with open(raw / fn, "wb") as out:
                while chunk := f.file.read(8 * 1024 * 1024):
                    total += len(chunk)
                    if total > limit:
                        raise ValueError(f"Upload exceeds the {config.MAX_UPLOAD_MB} MB limit (HM_MAX_UPLOAD_MB).")
                    out.write(chunk)
        bb = [float(v) for v in bbox.split(",")] if bbox else None
        if bb is not None and len(bb) != 4:
            raise ValueError("bbox must be 'min_lon,min_lat,max_lon,max_lat'.")
        scene = read_any(raw, sensor, bb, acquisition_date)
        kind = "satellite" if scene.platform == "satellite" else "uploaded"
        meta = dss.save_scene(scene, name or files[0].filename or "uploaded scene", kind,
                              ndvi_threshold=ndvi_threshold)
        return meta
    except Exception as e:  # noqa: BLE001
        _err(e)
    finally:
        shutil.rmtree(raw, ignore_errors=True)


@router.post("/datasets/sample/cuprite")
def sample_cuprite(force: bool = False):
    try:
        return dss.load_cuprite_sample(force)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/datasets", response_model=list[S.DatasetSummary])
def datasets():
    return dss.list_datasets()


@router.get("/datasets/{ds_id}/metadata")
def metadata(ds_id: str):
    try:
        return dss.get_meta(safe_id(ds_id))
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.delete("/datasets/{ds_id}")
def delete_dataset(ds_id: str):
    dss.get_meta(safe_id(ds_id))
    dss.delete_dataset(ds_id)
    return {"deleted": ds_id}


COMPOSITES = {"true-color": (0.65, 0.55, 0.47), "false-color": (2.20, 1.65, 0.86), "cir": (0.86, 0.65, 0.55)}


@router.get("/datasets/{ds_id}/rgb")
def rgb(ds_id: str, type: str = Query("true-color", pattern="^(true-color|false-color|cir)$"), wgs84: bool = False):
    try:
        m = dss.get_meta(safe_id(ds_id))
        cube = dss.load_cube(ds_id)
        valid = dss.load_mask(ds_id) != 1
        targets = COMPOSITES[type]
        wl = np.asarray(m["wavelengths_um"])
        if type == "false-color" and wl.max() < 2.0:
            targets = COMPOSITES["cir"]
        png, idx = render.composite(cube, wl, targets, valid)
        bands = ";".join(f"{wl[i]:.3f}" for i in idx)
        return _png(png, m, wgs84, {"X-Composite-Bands": bands})
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/datasets/{ds_id}/band/{index}")
def band(ds_id: str, index: int, wgs84: bool = False, format: str = "png"):
    try:
        m = dss.get_meta(safe_id(ds_id))
        if not 0 <= index < m["bands"]:
            raise IndexError(f"Band index {index} out of range 0..{m['bands'] - 1}")
        a = np.asarray(dss.load_cube(ds_id)[..., index], float)
        mask = dss.load_mask(ds_id)
        v = a[(mask != 1) & np.isfinite(a)]
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
        if format == "json":
            return {"index": index, "wavelength_um": m["wavelengths_um"][index], "p02": lo, "p98": hi,
                    "min": float(v.min()) if v.size else None, "max": float(v.max()) if v.size else None,
                    "mean": float(v.mean()) if v.size else None}
        return _png(render.scalar_map(a, lo, hi, "gray"), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/datasets/{ds_id}/pixel-spectrum/{row}/{col}", response_model=S.PixelSpectrum)
def pixel_spectrum(ds_id: str, row: int, col: int):
    try:
        m = dss.get_meta(safe_id(ds_id))
        if not (0 <= row < m["rows"] and 0 <= col < m["cols"]):
            raise IndexError(f"Pixel ({row}, {col}) outside image {m['rows']}x{m['cols']}")
        y = np.asarray(dss.load_cube(ds_id)[row, col], float)
        code = int(dss.load_mask(ds_id)[row, col])
        ll = pixel_to_lonlat(m.get("crs_wkt"), m.get("transform"), row, col)
        return S.PixelSpectrum(row=row, col=col, mask_code=code, mask_label=MASK_CODES.get(code, str(code)),
                               lon=ll[0] if ll else None, lat=ll[1] if ll else None,
                               wavelengths_um=m["wavelengths_um"],
                               reflectance=[float(v) if np.isfinite(v) else None for v in y])
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.post("/datasets/{ds_id}/aoi")
def aoi(ds_id: str, req: S.AOIRequest):
    try:
        return dss.crop_aoi(safe_id(ds_id), req.pixel_window, req.bbox_lonlat, req.geojson, req.name)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/datasets/{ds_id}/mask")
def mask(ds_id: str, format: str = "png", wgs84: bool = False):
    try:
        m = dss.get_meta(safe_id(ds_id))
        mk = dss.load_mask(ds_id)
        if format == "json":
            colors = {str(k): "#%02x%02x%02x" % render.MASK_COLORS[k][:3] for k in MASK_CODES}
            return {"codes": MASK_CODES, "counts": m["mask_counts"], "colors": colors}
        return _png(render.mask_map(mk), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/datasets/{ds_id}/ndvi")
def ndvi(ds_id: str, wgs84: bool = False):
    m = dss.get_meta(safe_id(ds_id))
    nd = dss.load_ndvi(ds_id)
    if nd is None:
        raise HTTPException(404, "NDVI not available (no red / NIR bands).")
    return _png(render.scalar_map(nd, -0.2, 0.8, "RdYlGn"), m, wgs84)


# ------------------------------------------------------------------ spectral library
@router.get("/library/endmembers")
def endmembers():
    return [s.to_dict() for s in lib.all_spectra()]


@router.post("/library/upload")
async def library_upload(spectrum: UploadFile = File(...), wavelengths: UploadFile | None = File(None),
                         name: str | None = Form(None)):
    try:
        st = (await spectrum.read()).decode("utf-8", errors="replace")
        wt = (await wavelengths.read()).decode("utf-8", errors="replace") if wavelengths else None
        s = lib.parse_usgs_or_csv(st, wt, name)
        lib.save_user_spectrum(s)
        return s.to_dict()
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.post("/library/resample")
def library_resample(req: S.ResampleRequest):
    try:
        m = dss.get_meta(safe_id(req.dataset_id))
        em = lib.endmembers_for_dataset(m, req.minerals)
        spectra = lib.get_spectra(req.minerals)
        out = []
        for k, s in enumerate(spectra):
            wl, r = sort_unique(s.wavelengths_um, s.reflectance)
            out.append({"name": s.name, "source": s.source, "library_wavelengths_um": wl.tolist(),
                        "library_reflectance": r.tolist(),
                        "resampled": [None if not np.isfinite(v) else float(v) for v in em.M[:, k]]})
        return {"dataset_id": m["id"], "sensor": m["sensor"], "method": em.method, "details": em.details,
                "coverage_ok": em.coverage_ok, "wavelengths_um": m["wavelengths_um"], "fwhm_um": m.get("fwhm_um"),
                "spectra": out}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/library/separability")
def separability(dataset_id: str, minerals: str | None = None, threshold_deg: float = 5.0):
    try:
        m = dss.get_meta(safe_id(dataset_id))
        names = [s.strip() for s in minerals.split(",")] if minerals else None
        em = lib.endmembers_for_dataset(m, names)
        M = np.nan_to_num(em.M)
        sam = lib.spectral_angle_matrix(M)
        K = len(em.names)
        pairs = sorted(({"a": em.names[i], "b": em.names[j], "sam_deg": float(sam[i, j])}
                        for i in range(K) for j in range(i + 1, K)), key=lambda p: p["sam_deg"])
        sv = np.linalg.svd(M, compute_uv=False)
        return {"dataset_id": m["id"], "sensor": m["sensor"], "names": em.names, "sam_deg": sam.tolist(),
                "threshold_deg": threshold_deg, "hard_to_separate": [p for p in pairs if p["sam_deg"] < threshold_deg],
                "closest_pairs": pairs[:5], "condition_number": float(sv[0] / sv[-1]), "method": em.method,
                "note": (f"Pairs with spectral angle below {threshold_deg} deg are nearly collinear at this sensor's "
                         "resolution; their individual abundances are poorly identifiable and may trade off.")}
    except Exception as e:  # noqa: BLE001
        _err(e)


# ------------------------------------------------------------------ models / training
@router.post("/model/train", response_model=S.JobCreated)
def train_model(req: S.TrainRequest):
    try:
        m = dss.get_meta(safe_id(req.dataset_id))
        if not m.get("unmixing_allowed"):
            raise ValueError(m.get("unmixing_note"))
        params = req.model_dump(exclude={"dataset_id", "name", "minerals"})
        jid = JOBS.submit("training", ts.train_on_dataset, ds_id=req.dataset_id, params=params,
                          minerals=req.minerals, name=req.name)
        return {"job_id": jid}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/model/training-status/{job_id}", response_model=S.JobStatus)
def training_status(job_id: str):
    try:
        return JOBS.get(job_id)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    try:
        JOBS.get(job_id); JOBS.cancel(job_id)
        return {"cancelling": job_id}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/jobs")
def jobs():
    return JOBS.list()


@router.get("/models")
def models():
    return ts.list_models()


@router.get("/models/{model_id}")
def model(model_id: str):
    try:
        return ts.get_model(safe_id(model_id))
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/models/{model_id}/compatible/{ds_id}")
def compatible(model_id: str, ds_id: str):
    try:
        check_compatible(load_meta(safe_id(model_id)), dss.get_meta(safe_id(ds_id)))
        return {"compatible": True, "reason": None}
    except IncompatibleModel as e:
        return {"compatible": False, "reason": str(e)}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.delete("/models/{model_id}")
def delete_model(model_id: str):
    from app.training.checkpoint import model_dir
    load_meta(safe_id(model_id))
    shutil.rmtree(model_dir(model_id), ignore_errors=True)
    return {"deleted": model_id}


# ------------------------------------------------------------------ unmixing / indices
@router.post("/unmixing/predict", response_model=S.JobCreated)
def predict(req: S.PredictRequest):
    try:
        ds = dss.get_meta(safe_id(req.dataset_id))
        check_compatible(load_meta(safe_id(req.model_id)), ds)

        def job(progress, should_stop):
            return run_unmixing(req.dataset_id, req.model_id, req.dominant_threshold, req.sam_threshold_deg,
                                req.run_fcls, req.device, progress)
        return {"job_id": JOBS.submit("unmixing", job)}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/unmixing/status/{job_id}", response_model=S.JobStatus)
def unmixing_status(job_id: str):
    try:
        return JOBS.get(job_id)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.post("/indices/compute", response_model=S.JobCreated)
def indices(req: S.IndicesRequest):
    try:
        ds = dss.get_meta(safe_id(req.dataset_id))
        from app.indices.mineral_indices import sensor_key
        if sensor_key(ds["sensor"]) is None:
            raise ValueError(f"Mineral indices are defined for Sentinel-2, Landsat 8/9 and ASTER, not {ds['sensor']}.")
        return {"job_id": JOBS.submit("indices", lambda progress, should_stop: compute_indices(req.dataset_id, progress))}
    except Exception as e:  # noqa: BLE001
        _err(e)


# ------------------------------------------------------------------ results
@router.get("/results")
def results():
    return rs.list_results()


@router.get("/results/{rid}")
def result(rid: str):
    try:
        return rs.get_meta(safe_id(rid))
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/abundance-maps")
def abundance_maps(rid: str):
    """List of maps with per-mineral statistics; each image at /abundance-maps/{k}.png."""
    try:
        m = rs.get_meta(safe_id(rid))
        if m["type"] != "unmixing":
            raise ValueError("This result contains mineral indices, not abundances. Use /index-maps.")
        A = rs.arr(rid, "abundances_nn")
        valid = rs.arr(rid, "valid", False)
        out = []
        for k, n in enumerate(m["endmember_names"]):
            v = np.asarray(A[..., k])[valid]
            out.append({"index": k, "name": n, "color": render.MINERAL_COLORS[k % 16], "mean": float(v.mean()),
                        "p95": float(np.percentile(v, 95)), "max": float(v.max()),
                        "fraction_above_30pct": float(np.mean(v >= 0.3)),
                        "url_nn": f"/api/results/{rid}/abundance-maps/{k}.png?method=nn",
                        "url_fcls": f"/api/results/{rid}/abundance-maps/{k}.png?method=fcls" if m["fcls_run"] else None,
                        "url_sfcls": f"/api/results/{rid}/abundance-maps/{k}.png?method=sfcls" if m["fcls_run"] else None})
        return {"result_id": rid, "scale": "0-100 % (fixed)", "colormap": "hm_blue", "maps": out}
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/abundance-cube")
def abundance_cube(rid: str):
    """Raw network abundances for the map viewer.

    Body: valid mask (rows*cols uint8, zero-padded to a multiple of 4 bytes) followed by the
    float32 abundance cube (rows, cols, K) in C order, exactly as saved by inference.
    """
    try:
        m = rs.get_meta(safe_id(rid))
        if m["type"] != "unmixing":
            raise ValueError("This result contains mineral indices, not abundances.")
        A = np.ascontiguousarray(rs.arr(rid, "abundances_nn", False), dtype="<f4")
        valid = np.asarray(rs.arr(rid, "valid", False), dtype=np.uint8).ravel()
        pad = (-valid.size) % 4
        body = valid.tobytes() + b"\0" * pad + A.tobytes()
        return Response(body, media_type="application/octet-stream", headers={
            "X-Shape": f"{A.shape[0]},{A.shape[1]},{A.shape[2]}", "Access-Control-Expose-Headers": "X-Shape"})
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/abundance-maps/{k}.png")
def abundance_png(rid: str, k: int, method: str = Query("nn", pattern="^(nn|fcls|sfcls)$"), wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        A = rs.arr(rid, f"abundances_{method}")
        if not 0 <= k < A.shape[2]:
            raise IndexError(f"Mineral index {k} out of range")
        return _png(render.scalar_map(np.asarray(A[..., k]), 0.0, 1.0, "hm_blue"), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/rgb-abundance")
def rgb_abundance(rid: str, r: int, g: int, b: int, method: str = Query("nn", pattern="^(nn|fcls|sfcls)$"),
                  wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        A = rs.arr(rid, f"abundances_{method}")
        return _png(render.rgb_abundance(A[..., r], A[..., g], A[..., b]), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/dominant-map")
def dominant_map(rid: str, method: str = Query("nn", pattern="^(nn|fcls|sfcls|sam)$"), format: str = "png",
                 wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        names = m["endmember_names"]
        lab = rs.arr(rid, "sam_class" if method == "sam" else f"dominant_{method}", False)
        if format == "json":
            valid = lab != -1
            legend = [{"index": k, "name": n, "color": render.MINERAL_COLORS[k % 16],
                       "fraction": float(np.mean(lab[valid] == k))} for k, n in enumerate(names)]
            legend.append({"index": -2, "name": "Below threshold / unclassified", "color": render.UNCLASSIFIED_COLOR,
                           "fraction": float(np.mean(lab[valid] == -2))})
            thr = (f"spectral angle <= {rs.get_evaluation(rid)['sam_classification']['threshold_deg']} deg"
                   if method == "sam" else f"max abundance >= {m['dominant_threshold']}")
            return {"method": method, "threshold": thr, "legend": legend}
        return _png(render.class_map(lab, len(names)), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/error-map")
def error_map(rid: str, method: str = Query("nn", pattern="^(nn|fcls|sfcls)$"),
              metric: str = Query("rmse", pattern="^(rmse|sam)$"), format: str = "png", wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        e = np.asarray(rs.arr(rid, f"{metric}_{method}"), float)
        v = e[np.isfinite(e)]
        vmax = float(np.percentile(v, 99))
        if format == "json":
            return {"vmin": 0.0, "vmax": vmax, "mean": float(v.mean()), "unit": "reflectance" if metric == "rmse" else "deg"}
        return _png(render.scalar_map(e, 0.0, vmax, "hm_orange"), m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/reconstructed-rgb")
def reconstructed_rgb(rid: str, wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        Y = ex.reconstructed_cube(rid)
        valid = rs.arr(rid, "valid", False)
        png, _ = render.composite(Y, np.asarray(m["wavelengths_um"]), COMPOSITES["true-color"], valid)
        return _png(png, m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/index-maps/{k}.png")
def index_png(rid: str, k: int, wgs84: bool = False):
    try:
        m = rs.get_meta(safe_id(rid))
        if m["type"] != "indices":
            raise ValueError("Not an indices result.")
        info = m["indices"][k]
        return _png(render.scalar_map(np.asarray(rs.arr(rid, "indices")[..., k]), info["p02"], info["p98"], "hm_orange"),
                    m, wgs84)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/pixel/{row}/{col}")
def result_pixel(rid: str, row: int, col: int):
    try:
        return rs.pixel(safe_id(rid), row, col)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/results/{rid}/evaluation")
def evaluation(rid: str):
    try:
        return rs.get_evaluation(safe_id(rid))
    except Exception as e:  # noqa: BLE001
        _err(e)


EXPORTS = {
    "csv": (ex.export_csv, "text/csv", "csv"),
    "npy": (ex.export_npy_zip, "application/zip", "npy.zip"),
    "geotiff": (ex.export_geotiff, "image/tiff", "tif"),
    "png": (ex.export_png_zip, "application/zip", "png.zip"),
    "pdf": (ex.export_pdf, "application/pdf", "pdf"),
    "json": (ex.export_metrics, "application/json", "metrics.json"),
    "recon": (ex.export_reconstructed, "application/octet-stream", "reconstructed.npy"),
}


@router.get("/results/{rid}/export")
def export(rid: str, format: str = Query(..., pattern="^(csv|npy|geotiff|png|pdf|json|recon)$")):
    try:
        m = rs.get_meta(safe_id(rid))
        if format == "recon" and m["type"] != "unmixing":
            raise ValueError("Reconstructed cube is only available for unmixing results.")
        fn, mime, ext = EXPORTS[format]
        data = fn(rid)
        return Response(data, media_type=mime,
                        headers={"Content-Disposition": f'attachment; filename="hypermineral_{rid}.{ext}"'})
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/overview")
def overview():
    """Dashboard summary built from the stored datasets, models and results."""
    return JSONResponse({"datasets": dss.list_datasets(), "models": ts.list_models(), "results": rs.list_results(),
                         "jobs": JOBS.list()})
