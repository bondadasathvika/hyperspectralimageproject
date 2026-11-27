"""Tests 10-12: satellite-format scenes (SYNTHETIC DEMONSTRATION files in EMIT / Landsat formats), AOI, masks,
resampling, georeferenced GeoTIFF export, multispectral indices, refusal of 12-mineral unmixing, API endpoints."""
import io
import time
import zipfile

import numpy as np
import rasterio

from app.utils.demo_scenes import write_emit_demo, write_landsat_demo
from conftest import TINY_TRAIN


def _wait(client, url):
    for _ in range(600):
        s = client.get(url).json()
        if s["status"] in ("completed", "failed"):
            return s
        time.sleep(0.5)
    raise TimeoutError(url)


def test_10_emit_pipeline(client, tmp_root):
    folder = tmp_root / "emit_demo"
    rfl, msk, _ = write_emit_demo(folder)
    files = [("files", (p.name, p.read_bytes(), "application/x-netcdf")) for p in (rfl, msk)]
    r = client.post("/api/datasets/upload", files=files, data={"name": "EMIT DEMO (synthetic)"})
    assert r.status_code == 200, r.text
    ds = r.json()
    assert ds["sensor"] == "EMIT" and ds["georeferenced"] and ds["unmixing_allowed"]
    assert ds["bands"] < 285 and all(not (1.32 < w < 1.44) for w in ds["wavelengths_um"])
    assert ds["mask_counts"].get("cloud", 0) == 42 and ds["mask_counts"].get("no data", 0) > 0
    s, w = ds["bounds_wgs84"][0]
    assert 37.5 < s < 37.6 and -117.3 < w < -117.2

    # AOI crop by lon/lat bounding box
    r = client.post(f"/api/datasets/{ds['id']}/aoi", json={"bbox_lonlat": [-117.230, 37.535, -117.210, 37.552]})
    assert r.status_code == 200, r.text
    aoi = r.json()
    assert aoi["rows"] < ds["rows"] and aoi["cols"] < ds["cols"] and aoi["parent_id"] == ds["id"]

    # Library resampled to EMIT bands with Gaussian SRFs
    r = client.post("/api/library/resample", json={"dataset_id": ds["id"]}).json()
    assert r["method"] == "gaussian-srf" and r["coverage_ok"]
    assert len(r["spectra"][0]["resampled"]) == ds["bands"]
    sep = client.get(f"/api/library/separability?dataset_id={ds['id']}").json()
    assert len(sep["sam_deg"]) == 12

    # Train + infer on the full demo scene, export GeoTIFF
    r = client.post("/api/model/train", json={"dataset_id": ds["id"], **TINY_TRAIN})
    st = _wait(client, f"/api/model/training-status/{r.json()['job_id']}")
    assert st["status"] == "completed", st["error"]
    mid = st["result"]["model_id"]
    r = client.post("/api/unmixing/predict", json={"dataset_id": ds["id"], "model_id": mid, "device": "cpu"})
    res = _wait(client, f"/api/unmixing/status/{r.json()['job_id']}")
    assert res["status"] == "completed", res["error"]
    rid = res["result"]["id"]
    g = client.get(f"/api/results/{rid}/export?format=geotiff")
    assert g.status_code == 200
    with rasterio.MemoryFile(g.content) as mf, mf.open() as src:
        assert src.count == 12 and src.crs.to_epsg() == 4326
        assert abs(src.transform.c - (-117.235)) < 1e-9 and abs(src.transform.f - 37.555) < 1e-9
        assert src.descriptions[0] == "Alunite"
        a = src.read()
        v = np.isfinite(a[0])
        assert np.allclose(a[:, v].sum(0), 1, atol=1e-4)
    # model trained on EMIT bands must be refused on the Cuprite (AVIRIS) dataset
    client.post("/api/datasets/sample/cuprite")
    r = client.post("/api/unmixing/predict", json={"dataset_id": "cuprite-benchmark", "model_id": mid})
    assert r.status_code == 400 and "bands" in r.json()["detail"]
    # WGS84 overlay
    o = client.get(f"/api/results/{rid}/abundance-maps/0.png?wgs84=true")
    assert o.status_code == 200 and "X-Bounds" in o.headers


def test_11_landsat_indices_and_refusal(client, tmp_root):
    folder = write_landsat_demo(tmp_root / "landsat_demo")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in folder.iterdir():
            z.write(p, p.name)
    r = client.post("/api/datasets/upload", files=[("files", ("landsat_demo.zip", buf.getvalue(), "application/zip"))],
                    data={"name": "Landsat DEMO (synthetic)"})
    assert r.status_code == 200, r.text
    ds = r.json()
    assert ds["sensor_type"] == "multispectral" and not ds["unmixing_allowed"]
    assert ds["mask_counts"]["cloud"] == 70 and ds["mask_counts"]["water"] == 100
    assert "EPSG" in ds["crs_wkt"] or "UTM" in ds["crs_wkt"]
    # 12-mineral unmixing refused
    r = client.post("/api/model/train", json={"dataset_id": ds["id"], **TINY_TRAIN})
    assert r.status_code == 400 and "not physically identifiable" in r.json()["detail"]
    # indices computed
    r = client.post("/api/indices/compute", json={"dataset_id": ds["id"]})
    st = _wait(client, f"/api/unmixing/status/{r.json()['job_id']}")
    assert st["status"] == "completed", st["error"]
    meta = st["result"]
    assert meta["type"] == "indices" and "not mineral abundances" in meta["note"]
    names = [i["name"] for i in meta["indices"]]
    assert "Clay / Al-OH (hydroxyl)" in names and "Ferric iron (Fe3+)" in names
    px = client.get(f"/api/results/{meta['id']}/pixel/30/30").json()
    assert "indices" in px and px["lat"] is not None


def test_12_api_endpoints(client, cuprite, cuprite_result):
    rid = cuprite_result["id"]
    assert client.get("/api/health").json()["status"] == "ok"
    assert any(d["id"] == cuprite["id"] for d in client.get("/api/datasets").json())
    assert client.get(f"/api/datasets/{cuprite['id']}/metadata").json()["rows"] == 250
    assert client.get(f"/api/datasets/{cuprite['id']}/band/10").status_code == 200
    sp = client.get(f"/api/datasets/{cuprite['id']}/pixel-spectrum/10/20").json()
    assert len(sp["reflectance"]) == 187 and sp["lat"] is None
    assert client.get(f"/api/datasets/{cuprite['id']}/mask?format=json").json()["counts"]["valid"] == 47500
    assert len(client.get("/api/library/endmembers").json()) >= 12
    assert len(client.get("/api/models").json()) >= 1
    am = client.get(f"/api/results/{rid}/abundance-maps").json()
    assert len(am["maps"]) == 12 and am["scale"].startswith("0-100")
    assert client.get(f"/api/results/{rid}/abundance-maps/3.png?method=fcls").status_code == 200
    assert client.get(f"/api/results/{rid}/dominant-map").status_code == 200
    lg = client.get(f"/api/results/{rid}/dominant-map?format=json").json()
    assert abs(sum(x["fraction"] for x in lg["legend"]) - 1) < 1e-6
    assert client.get(f"/api/results/{rid}/error-map").status_code == 200
    assert client.get(f"/api/results/{rid}/reconstructed-rgb").status_code == 200
    for fmt in ("csv", "npy", "geotiff", "png", "pdf", "json", "recon"):
        r = client.get(f"/api/results/{rid}/export?format={fmt}")
        assert r.status_code == 200 and len(r.content) > 100, fmt
    csv = client.get(f"/api/results/{rid}/export?format=csv").text.splitlines()
    assert len(csv) == 47501 and csv[0].startswith("row,col,nn_Alunite")
    # Not georeferenced -> overlay refused with a clear message
    r = client.get(f"/api/results/{rid}/dominant-map?wgs84=true")
    assert r.status_code == 400
    # unknown ids -> 404
    assert client.get("/api/results/res-unknown").status_code == 404
    assert client.get("/api/datasets/nope/metadata").status_code == 404
