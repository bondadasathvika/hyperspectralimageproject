"""Export of results: CSV, NumPy, GeoTIFF, PNG, metrics JSON, reconstructed cube and PDF report."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np

from app.io.geo import affine_from_tuple
from app.services import results as rs
from app.visualization import render


def _names(m):
    return m["endmember_names"] if m["type"] == "unmixing" else [i["name"] for i in m["indices"]]


def _main_array(rid, m):
    return rs.arr(rid, "abundances_nn" if m["type"] == "unmixing" else "indices", False)


def export_csv(rid: str) -> bytes:
    m = rs.get_meta(rid)
    names = _names(m)
    A = _main_array(rid, m)
    valid = rs.arr(rid, "valid", False)
    rr, cc = np.nonzero(valid)
    cols = ["row", "col"]
    data = [rr, cc]
    if m.get("georeferenced"):
        from pyproj import CRS, Transformer
        A_t = affine_from_tuple(m["transform"])
        x, y = A_t @ (cc + 0.5, rr + 0.5)
        lon, lat = Transformer.from_crs(CRS.from_user_input(m["crs_wkt"]), CRS.from_epsg(4326),
                                        always_xy=True).transform(x, y)
        cols += ["lon", "lat"]; data += [np.asarray(lon), np.asarray(lat)]
    pref = "nn_" if m["type"] == "unmixing" else "index_"
    cols += [pref + n.replace(" ", "_") for n in names]
    data += [A[rr, cc, k] for k in range(len(names))]
    if m["type"] == "unmixing":
        try:
            F = rs.arr(rid, "abundances_fcls", False)
            cols += ["fcls_" + n.replace(" ", "_") for n in names]
            data += [F[rr, cc, k] for k in range(len(names))]
            Fs = rs.arr(rid, "abundances_sfcls", False)
            cols += ["sfcls_" + n.replace(" ", "_") for n in names]
            data += [Fs[rr, cc, k] for k in range(len(names))]
        except KeyError:
            pass
        cols += ["rmse_nn", "sam_nn_deg"]
        data += [rs.arr(rid, "rmse_nn", False)[rr, cc], rs.arr(rid, "sam_nn", False)[rr, cc]]
    buf = io.StringIO()
    buf.write(",".join(cols) + "\n")
    mat = np.column_stack(data)
    fmt = ["%d", "%d"] + ["%.7f"] * (mat.shape[1] - 2)
    np.savetxt(buf, mat, fmt=fmt, delimiter=",")
    return buf.getvalue().encode()


def export_npy_zip(rid: str) -> bytes:
    from app.inference.unmix import result_dir
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(result_dir(rid).glob("*.npy")):
            z.write(p, p.name)
        z.write(result_dir(rid) / "meta.json", "meta.json")
        if (result_dir(rid) / "evaluation.json").exists():
            z.write(result_dir(rid) / "evaluation.json", "evaluation.json")
    return buf.getvalue()


def reconstructed_cube(rid: str) -> np.ndarray:
    m = rs.get_meta(rid)
    A = np.nan_to_num(rs.arr(rid, "abundances_nn", False))
    E = rs.arr(rid, "endmembers", False)
    Y = A @ E.T
    if m.get("has_scale"):
        Y *= np.nan_to_num(rs.arr(rid, "scale_nn", False))[..., None]
    Y[~rs.arr(rid, "valid", False)] = np.nan
    return Y.astype(np.float32)


def export_reconstructed(rid: str) -> bytes:
    buf = io.BytesIO()
    np.save(buf, reconstructed_cube(rid))
    return buf.getvalue()


def export_geotiff(rid: str) -> bytes:
    import rasterio
    from rasterio.io import MemoryFile
    m = rs.get_meta(rid)
    names = _names(m)
    A = _main_array(rid, m).astype(np.float32)
    profile = {"driver": "GTiff", "height": m["rows"], "width": m["cols"], "count": len(names), "dtype": "float32",
               "nodata": np.nan, "compress": "deflate"}
    if m.get("georeferenced"):
        profile["crs"] = rasterio.crs.CRS.from_wkt(m["crs_wkt"])
        profile["transform"] = affine_from_tuple(m["transform"])
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            for k, n in enumerate(names):
                dst.write(A[..., k], k + 1)
                dst.set_band_description(k + 1, n)
            dst.update_tags(product="HyperMineral " + ("NN abundance (fraction 0-1)" if m["type"] == "unmixing"
                                                       else "mineral group index (not abundance)"),
                            dataset=m["dataset_name"], sensor=m["sensor"], result_id=rid,
                            georeferenced=str(bool(m.get("georeferenced"))))
        return mem.read()


def export_png_zip(rid: str) -> bytes:
    m = rs.get_meta(rid)
    names = _names(m)
    A = _main_array(rid, m)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, n in enumerate(names):
            fn = n.replace(" ", "_").replace("/", "-")
            if m["type"] == "unmixing":
                z.writestr(f"abundance_{fn}.png", render.scalar_map(A[..., k], 0, 1, "hm_blue"))
            else:
                info = m["indices"][k]
                z.writestr(f"index_{fn}.png", render.scalar_map(A[..., k], info["p02"], info["p98"], "hm_orange"))
        if m["type"] == "unmixing":
            z.writestr("dominant_nn.png", render.class_map(rs.arr(rid, "dominant_nn", False), len(names)))
            z.writestr("legend.json", json.dumps({n: render.MINERAL_COLORS[i % 16] for i, n in enumerate(names)}))
    return buf.getvalue()


def export_metrics(rid: str) -> bytes:
    m = rs.get_meta(rid)
    out = {"result": m}
    try:
        out["evaluation"] = rs.get_evaluation(rid)
    except KeyError:
        pass
    return json.dumps(out, indent=1).encode()


def export_pdf(rid: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    m = rs.get_meta(rid)
    names = _names(m)
    A = _main_array(rid, m)
    ss = getSampleStyleSheet()
    story = [Paragraph("HyperMineral - Mineral Analysis Report", ss["Title"]),
             Paragraph(f"Result {rid} - created {m['created']}", ss["Normal"]), Spacer(1, 8)]
    info = [["Dataset", m["dataset_name"]], ["Sensor / platform", f"{m['sensor']} / {m['platform']}"],
            ["Image size", f"{m['rows']} x {m['cols']} ({m['valid_pixels']} valid pixels)"],
            ["Georeferenced", str(bool(m.get("georeferenced")))]]
    if m["type"] == "unmixing":
        info += [["Model", f"{m['model_name']} ({m['architecture']})"], ["Endmembers", ", ".join(names)]]
    t = Table(info, colWidths=[4 * cm, 12 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    story += [t, Spacer(1, 8)]
    if m["platform"] == "airborne":
        story.append(Paragraph("<b>Note:</b> this is an AVIRIS airborne benchmark scene, not satellite imagery.",
                               ss["Normal"]))
    if m["type"] == "indices":
        story.append(Paragraph(f"<b>{m['note']}</b>", ss["Normal"]))

    def fig_img(fig, w=17):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight"); plt.close(fig); b.seek(0)
        iw, ih = fig.get_size_inches()
        return Image(b, width=w * cm, height=w * cm * ih / iw)

    K = len(names)
    ncol = 4
    nrow = int(np.ceil(K / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.2 * nrow))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if k < K:
            if m["type"] == "unmixing":
                im = ax.imshow(A[..., k] * 100, vmin=0, vmax=100, cmap="hm_blue")
            else:
                im = ax.imshow(A[..., k], vmin=m["indices"][k]["p02"], vmax=m["indices"][k]["p98"], cmap="hm_orange")
            ax.set_title(names[k], fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.046, label="%" if m["type"] == "unmixing" else "index")
    story += [Spacer(1, 6), Paragraph("Abundance maps (neural network, 0-100 %)" if m["type"] == "unmixing"
                                      else "Mineral group index maps", ss["Heading2"]), fig_img(fig)]

    if m["type"] == "unmixing":
        ev = rs.get_evaluation(rid)
        lab = rs.arr(rid, "dominant_nn", False)
        rgb = np.zeros(lab.shape + (3,))
        for k in range(K):
            rgb[lab == k] = np.array(render.hex_rgb(render.MINERAL_COLORS[k % 16])) / 255
        rgb[lab == -2] = np.array(render.hex_rgb(render.UNCLASSIFIED_COLOR)) / 255
        fig, (ax, axl) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [3, 1]})
        ax.imshow(rgb); ax.axis("off"); ax.set_title(f"Dominant mineral (max abundance >= {m['dominant_threshold']:.2f})")
        axl.axis("off")
        for k, n in enumerate(names + ["Unclassified"]):
            c = render.MINERAL_COLORS[k % 16] if k < K else render.UNCLASSIFIED_COLOR
            axl.add_patch(plt.Rectangle((0, 1 - (k + 1) * 0.07), 0.1, 0.05, color=c, transform=axl.transAxes))
            axl.text(0.15, 1 - (k + 1) * 0.07 + 0.01, n, transform=axl.transAxes, fontsize=8)
        story += [PageBreak(), Paragraph("Dominant mineral map", ss["Heading2"]), fig_img(fig, 16)]

        story.append(Paragraph("Evaluation (real pixels, no abundance ground truth)", ss["Heading2"]))
        story.append(Paragraph(ev["validity"], ss["Normal"]))
        rows = [["Metric", "Neural network", "FCLS", "Scaled FCLS"]]
        for key, lab_ in (("rmse", "Reconstruction RMSE"), ("mse", "Reconstruction MSE"),
                          ("sam_mean_deg", "Mean SAM (deg)")):
            rows.append([lab_, f"{ev['nn'][key]:.5f}", f"{ev['fcls'][key]:.5f}" if "fcls" in ev else "-",
                         f"{ev['fcls_scaled'][key]:.5f}" if "fcls_scaled" in ev else "-"])
        if "agreement_nn_vs_fcls" in ev:
            ag = ev["agreement_nn_vs_fcls"]
            rows.append(["Abundance RMSE NN vs FCLS (agreement)", f"{ag['abundance_rmse_between']:.4f}", ""])
            rows.append(["Dominant-mineral agreement", f"{100 * ag['dominant_agreement']:.1f} %", ""])
        t = Table(rows); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                                                ("FONTSIZE", (0, 0), (-1, -1), 8),
                                                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
        story += [t, Spacer(1, 8)]
        se = ev.get("synthetic_from_model")
        if se:
            story.append(Paragraph("Synthetic mixtures with known abundances (computed at training time)",
                                   ss["Heading2"]))
            story.append(Paragraph(se["description"], ss["Normal"]))
            rows = [["SNR", "NN abund. RMSE", "FCLS abund. RMSE", "Scaled FCLS abund. RMSE", "NN recon RMSE"]]
            for lv in se["levels"]:
                rows.append([str(lv["snr_db"]), f"{lv['nn']['abundance_rmse']:.4f}", f"{lv['fcls']['abundance_rmse']:.4f}",
                             f"{lv['fcls_scaled']['abundance_rmse']:.4f}" if "fcls_scaled" in lv else "-",
                             f"{lv['nn']['rmse']:.5f}"])
            t = Table(rows); t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                                                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                                                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
            story.append(t)
        err = rs.arr(rid, "rmse_nn", False)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(err, cmap="hm_orange"); ax.axis("off"); ax.set_title("Per-pixel reconstruction RMSE (NN)")
        plt.colorbar(im, ax=ax, fraction=0.046)
        story += [Spacer(1, 6), fig_img(fig, 10)]
        story.append(Paragraph("Method: spectral autoencoder (softmax abundances, decoder = endmember matrix), "
                               "pre-trained on synthetic Dirichlet mixtures and fine-tuned on real pixels with "
                               "reconstruction + SAM + sparsity losses. FCLS = fully constrained least squares.",
                               ss["Normal"]))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.5 * cm, title="HyperMineral report").build(story)
    return buf.getvalue()
