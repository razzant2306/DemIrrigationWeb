from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import streamlit as st
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from rasterio.io import MemoryFile

from dem_analysis import (
    DEMAnalysisError,
    analyze_dem,
    array_to_geotiff_bytes,
    inspect_dem,
    sanitize_name,
)


st.set_page_config(
    page_title="GeoDEM – Potensi Irigasi",
    page_icon="🗺️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.1rem; font-weight: 750; margin-bottom: 0.15rem;}
    .subtitle {color: #5f6b73; margin-bottom: 1.2rem;}
    .method-box {padding: 0.9rem 1rem; border: 1px solid #d9e2e8; border-radius: 0.7rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

CLASS_COLORS = ["#d73027", "#fee08b", "#91cf60", "#1a9850"]
CLASS_CMAP = ListedColormap(CLASS_COLORS)
CLASS_NORM = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], CLASS_CMAP.N)


def _save_upload_to_temp(upload_bytes: bytes, suffix: str = ".tif") -> str:
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        temp.write(upload_bytes)
        temp.flush()
        return temp.name
    finally:
        temp.close()


def _inspect_upload(upload_bytes: bytes) -> dict:
    path = _save_upload_to_temp(upload_bytes)
    try:
        return inspect_dem(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


def _continuous_figure(
    data: np.ndarray,
    extent: tuple[float, float, float, float],
    title: str,
    cmap_name: str,
    colorbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
):
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(10, 7))
    image = ax.imshow(
        masked,
        cmap=cmap,
        extent=extent,
        origin="upper",
        vmin=vmin,
        vmax=vmax,
    )
    fig.colorbar(image, ax=ax, label=colorbar_label, shrink=0.82)
    ax.set_title(title)
    ax.set_xlabel("Easting (meter)")
    ax.set_ylabel("Northing (meter)")
    fig.tight_layout()
    return fig


def _class_figure(
    data: np.ndarray,
    extent: tuple[float, float, float, float],
    title: str,
    legend_title: str,
    legend_labels: list[str],
):
    masked = np.ma.masked_invalid(data)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(
        masked,
        cmap=CLASS_CMAP,
        norm=CLASS_NORM,
        extent=extent,
        origin="upper",
    )

    legend = [
        Patch(color=color, label=label)
        for color, label in zip(CLASS_COLORS, legend_labels)
    ]
    ax.legend(handles=legend, loc="lower left", title=legend_title)
    ax.set_title(title)
    ax.set_xlabel("Easting (meter)")
    ax.set_ylabel("Northing (meter)")
    fig.tight_layout()
    return fig


def _figure_to_png(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=250, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def _build_downloads(result: dict) -> dict[str, bytes]:
    safe = result["nama_aman"]
    metadata = result["metadata_utm"]

    files = {
        f"dem_utm_{safe}.tif": array_to_geotiff_bytes(result["dem_utm"], metadata),
        f"slope_percent_{safe}.tif": array_to_geotiff_bytes(result["slope_percent"], metadata),
        f"kelas_lereng_{safe}.tif": array_to_geotiff_bytes(result["slope_score"], metadata),
        f"flow_accumulation_{safe}.tif": array_to_geotiff_bytes(result["flow_accumulation"], metadata),
        f"area_tangkapan_ha_{safe}.tif": array_to_geotiff_bytes(result["catchment_area_ha"], metadata),
        f"kelas_aliran_{safe}.tif": array_to_geotiff_bytes(result["flow_score"], metadata),
        f"indeks_potensi_{safe}.tif": array_to_geotiff_bytes(result["potential_index"], metadata),
        f"potensi_irigasi_{safe}.tif": array_to_geotiff_bytes(result["potential_class"], metadata),
        f"luas_kelas_{safe}.csv": result["area_table"].to_csv(index=False).encode("utf-8"),
    }

    potential_fig = _class_figure(
        result["potential_class"],
        result["extent"],
        f"Potensi Irigasi Sawah Berbasis Topografi – {result['nama_wilayah']}",
        "Potensi irigasi",
        ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"],
    )
    files[f"peta_potensi_irigasi_{safe}.png"] = _figure_to_png(potential_fig)
    plt.close(potential_fig)

    metadata_summary = {
        "nama_wilayah": result["nama_wilayah"],
        "projection": result["projection_info"],
        "source_stats": result["source_stats"],
        "slope_stats": result["slope_stats"],
        "flow_stats": result["flow_stats"],
        "settings": result["settings"],
        "catatan": (
            "Hasil merupakan potensi irigasi berbasis topografi yang bersifat indikatif. "
            "Model belum memasukkan curah hujan, debit, tanah, penggunaan lahan, dan jaringan irigasi."
        ),
    }
    files[f"metadata_analisis_{safe}.json"] = json.dumps(
        metadata_summary,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, content in files.items():
            archive.writestr(filename, content)
    zip_buffer.seek(0)

    files[f"hasil_lengkap_{safe}.zip"] = zip_buffer.getvalue()
    return files


def _settings_signature(
    file_bytes: bytes,
    region_name: str,
    manual_nodata: float | None,
    slope_weight: float,
    percentiles: tuple[float, float, float],
) -> str:
    digest = hashlib.sha256()
    digest.update(file_bytes)
    digest.update(region_name.strip().encode("utf-8"))
    digest.update(str(manual_nodata).encode("utf-8"))
    digest.update(str(slope_weight).encode("utf-8"))
    digest.update(str(percentiles).encode("utf-8"))
    return digest.hexdigest()


st.markdown('<div class="main-title">GeoDEM – Analisis Potensi Irigasi Sawah</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Unggah DEM dari wilayah mana pun, lalu sistem menghitung kemiringan, konsentrasi aliran, dan potensi irigasi berbasis topografi.</div>',
    unsafe_allow_html=True,
)

with st.expander("Metode yang digunakan", expanded=False):
    st.markdown(
        """
        <div class="method-box">
        <b>Alur analisis:</b> pembersihan NoData → UTM lokal otomatis → kemiringan lereng →
        flow direction D8 → flow accumulation → pembobotan → kelas potensi.<br><br>
        <b>Kelas lereng:</b> &lt;3% (sangat sesuai), 3–8% (cukup sesuai),
        &gt;8–25% (sesuai marginal), dan &gt;25% (tidak sesuai).<br><br>
        <b>Catatan:</b> peta akhir merupakan hasil indikatif berbasis topografi. Hasil belum
        mempertimbangkan curah hujan, debit sungai, jenis tanah, penggunaan lahan,
        serta jaringan irigasi yang sudah tersedia.
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.header("Input analisis")
    region_name = st.text_input("Nama wilayah", placeholder="Contoh: Ciawi")
    uploaded = st.file_uploader("Unggah DEM", type=["tif", "tiff"])

    upload_bytes = uploaded.getvalue() if uploaded is not None else None
    dem_info = None

    if upload_bytes:
        try:
            dem_info = _inspect_upload(upload_bytes)
            st.success(f"File terbaca: {uploaded.name}")
            st.caption(
                f"{dem_info['width']} × {dem_info['height']} piksel | "
                f"CRS: {dem_info['crs'] or 'tidak tersedia'}"
            )
            with st.expander("Metadata DEM"):
                st.write("**NoData:**", dem_info["nodata"])
                st.write("**Resolusi:**", dem_info["resolution"])
                st.write("**Tipe data:**", dem_info["dtype"])
                st.write("**Proporsi nilai 0:**", f"{dem_info['zero_ratio'] * 100:.2f}%")
                st.json(dem_info["bounds"])
        except DEMAnalysisError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Pengaturan NoData")
    use_manual_nodata = st.checkbox(
        "Tambahkan nilai NoData manual",
        value=True,
        help="Untuk DEM Ciawi, nilai 0 digunakan sebagai background. Matikan jika elevasi 0 adalah data valid.",
    )
    manual_nodata = None
    if use_manual_nodata:
        manual_nodata = float(st.number_input("Nilai NoData manual", value=0.0))

    st.divider()
    st.subheader("Pembobotan")
    slope_weight = st.slider(
        "Bobot kemiringan lereng",
        min_value=0.0,
        max_value=1.0,
        value=0.70,
        step=0.05,
    )
    st.caption(f"Bobot aliran otomatis: {1 - slope_weight:.2f}")

    with st.expander("Pengaturan persentil aliran"):
        p_low = float(st.number_input("Batas rendah", 1.0, 98.0, 70.0, 1.0))
        p_mid = float(st.number_input("Batas sedang", 2.0, 99.0, 85.0, 1.0))
        p_high = float(st.number_input("Batas tinggi", 3.0, 99.9, 95.0, 1.0))

    percentiles = (p_low, p_mid, p_high)
    valid_percentiles = 0 < p_low < p_mid < p_high < 100
    if not valid_percentiles:
        st.error("Persentil harus berurutan: rendah < sedang < tinggi.")

    analyze_clicked = st.button(
        "Jalankan analisis",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None or not region_name.strip() or not valid_percentiles),
    )

current_signature = None
if upload_bytes and region_name.strip() and valid_percentiles:
    current_signature = _settings_signature(
        upload_bytes,
        region_name,
        manual_nodata,
        slope_weight,
        percentiles,
    )

if analyze_clicked and upload_bytes is not None:
    temp_input = _save_upload_to_temp(upload_bytes)
    try:
        with st.spinner("Analisis DEM sedang dijalankan. Waktu proses bergantung pada ukuran raster..."):
            with tempfile.TemporaryDirectory() as workdir:
                result = analyze_dem(
                    temp_input,
                    region_name,
                    manual_nodata=manual_nodata,
                    slope_weight=slope_weight,
                    flow_percentiles=percentiles,
                    workdir=workdir,
                )
                result["downloads"] = _build_downloads(result)

        st.session_state["analysis_result"] = result
        st.session_state["analysis_signature"] = current_signature
        st.success("Analisis selesai.")
    except DEMAnalysisError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error("Terjadi kesalahan yang tidak terduga saat analisis.")
        with st.expander("Detail teknis"):
            st.exception(exc)
    finally:
        if os.path.exists(temp_input):
            os.remove(temp_input)

result = st.session_state.get("analysis_result")
result_signature = st.session_state.get("analysis_signature")

if result is not None and current_signature == result_signature:
    projection = result["projection_info"]
    source_stats = result["source_stats"]
    slope_stats = result["slope_stats"]
    flow_stats = result["flow_stats"]

    st.subheader(f"Ringkasan hasil – {result['nama_wilayah']}")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Elevasi minimum", f"{source_stats['elevation_min']:.2f} m")
    metric_cols[1].metric("Elevasi maksimum", f"{source_stats['elevation_max']:.2f} m")
    metric_cols[2].metric("Kemiringan rata-rata", f"{slope_stats['slope_percent_mean']:.2f}%")
    metric_cols[3].metric("CRS UTM", f"EPSG:{projection['utm_epsg']}")

    st.caption(
        f"Titik tengah: {projection['latitude_center']:.5f}, "
        f"{projection['longitude_center']:.5f} | Zona UTM: {projection['utm_zone']} | "
        f"Resolusi: {slope_stats['x_resolution_m']:.2f} × {slope_stats['y_resolution_m']:.2f} m"
    )

    tabs = st.tabs(
        [
            "DEM UTM",
            "Kemiringan",
            "Kelas lereng",
            "Flow accumulation",
            "Kelas aliran",
            "Potensi irigasi",
            "Tabel & unduhan",
        ]
    )

    with tabs[0]:
        fig = _continuous_figure(
            result["dem_utm"],
            result["extent"],
            f"Digital Elevation Model UTM – {result['nama_wilayah']}",
            "terrain",
            "Elevasi (meter)",
        )
        st.pyplot(fig)
        plt.close(fig)

    with tabs[1]:
        fig = _continuous_figure(
            result["slope_percent"],
            result["extent"],
            f"Kemiringan Lereng – {result['nama_wilayah']}",
            "terrain",
            "Kemiringan (%)",
            vmin=0,
            vmax=25,
        )
        st.pyplot(fig)
        plt.close(fig)
        st.write(
            f"Minimum **{slope_stats['slope_percent_min']:.2f}%**, "
            f"maksimum **{slope_stats['slope_percent_max']:.2f}%**, "
            f"dan rata-rata **{slope_stats['slope_percent_mean']:.2f}%**."
        )

    with tabs[2]:
        fig = _class_figure(
            result["slope_score"],
            result["extent"],
            f"Kesesuaian Lereng untuk Padi Sawah – {result['nama_wilayah']}",
            "Kesesuaian lereng",
            [
                "S4 – Tidak sesuai (>25%)",
                "S3 – Sesuai marginal (>8–25%)",
                "S2 – Cukup sesuai (3–8%)",
                "S1 – Sangat sesuai (<3%)",
            ],
        )
        st.pyplot(fig)
        plt.close(fig)

    with tabs[3]:
        fig = _continuous_figure(
            np.log1p(result["flow_accumulation"]),
            result["extent"],
            f"Flow Accumulation – {result['nama_wilayah']}",
            "cubehelix",
            "Log flow accumulation",
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Flow accumulation menggambarkan jumlah sel hulu yang mengalir ke suatu sel, bukan debit sungai aktual."
        )

    with tabs[4]:
        fig = _class_figure(
            result["flow_score"],
            result["extent"],
            f"Potensi Konsentrasi Aliran – {result['nama_wilayah']}",
            "Konsentrasi aliran",
            ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"],
        )
        st.pyplot(fig)
        plt.close(fig)
        st.write(
            "Batas area tangkapan: "
            f"**{flow_stats['flow_threshold_low_ha']:.2f} ha**, "
            f"**{flow_stats['flow_threshold_mid_ha']:.2f} ha**, dan "
            f"**{flow_stats['flow_threshold_high_ha']:.2f} ha**."
        )

    with tabs[5]:
        fig = _class_figure(
            result["potential_class"],
            result["extent"],
            f"Potensi Irigasi Sawah Berbasis Topografi – {result['nama_wilayah']}",
            "Potensi irigasi",
            ["Rendah", "Sedang", "Tinggi", "Sangat tinggi"],
        )
        st.pyplot(fig)
        plt.close(fig)
        st.info(
            "Peta ini bersifat indikatif. Verifikasi lapangan dan data tambahan tetap diperlukan sebelum digunakan untuk perencanaan irigasi."
        )

    with tabs[6]:
        table = result["area_table"].copy()
        table["Luas (ha)"] = table["Luas (ha)"].round(2)
        table["Persentase (%)"] = table["Persentase (%)"].round(2)
        st.dataframe(table, use_container_width=True, hide_index=True)

        downloads = result["downloads"]
        safe = result["nama_aman"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                "Unduh hasil lengkap (ZIP)",
                data=downloads[f"hasil_lengkap_{safe}.zip"],
                file_name=f"hasil_lengkap_{safe}.zip",
                mime="application/zip",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "Unduh peta potensi (GeoTIFF)",
                data=downloads[f"potensi_irigasi_{safe}.tif"],
                file_name=f"potensi_irigasi_{safe}.tif",
                mime="image/tiff",
                use_container_width=True,
            )
        with col3:
            st.download_button(
                "Unduh tabel luas (CSV)",
                data=downloads[f"luas_kelas_{safe}.csv"],
                file_name=f"luas_kelas_{safe}.csv",
                mime="text/csv",
                use_container_width=True,
            )

elif result is not None and current_signature != result_signature:
    st.info("Input atau pengaturan berubah. Klik **Jalankan analisis** untuk memperbarui hasil.")
else:
    st.markdown(
        """
        ### Cara menggunakan
        1. Isi nama wilayah.
        2. Unggah DEM berformat `.tif` atau `.tiff`.
        3. Atur NoData bila background raster memiliki nilai tertentu.
        4. Klik **Jalankan analisis**.
        5. Periksa peta dan unduh hasilnya.
        """
    )
