from __future__ import annotations

import os
import re
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pysheds.grid import Grid
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.warp import Resampling, calculate_default_transform, reproject


class DEMAnalysisError(RuntimeError):
    """Error yang dapat ditampilkan langsung pada antarmuka aplikasi."""


def sanitize_name(name: str) -> str:
    """Mengubah nama wilayah menjadi nama file yang aman."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "wilayah_analisis"


def _add_nodata_to_mask(
    data: np.ndarray,
    mask: np.ndarray,
    nodata_value: float | int | None,
) -> np.ndarray:
    """Menambahkan satu nilai NoData ke mask yang sudah ada."""
    if nodata_value is None:
        return mask

    try:
        if np.isnan(nodata_value):
            return mask | np.isnan(data)
    except TypeError:
        pass

    return mask | np.isclose(data, nodata_value)


def inspect_dem(path_dem: str) -> dict[str, Any]:
    """Membaca metadata dasar DEM sebelum analisis dijalankan."""
    try:
        with rasterio.open(path_dem) as src:
            band = src.read(1)
            finite = np.isfinite(band)
            zero_count = int(np.sum(finite & np.isclose(band, 0)))
            finite_count = int(np.sum(finite))

            return {
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "crs": str(src.crs) if src.crs else None,
                "nodata": src.nodata,
                "resolution": tuple(float(v) for v in src.res),
                "bounds": {
                    "left": float(src.bounds.left),
                    "bottom": float(src.bounds.bottom),
                    "right": float(src.bounds.right),
                    "top": float(src.bounds.top),
                },
                "dtype": str(band.dtype),
                "zero_ratio": (zero_count / finite_count) if finite_count else 0.0,
            }
    except Exception as exc:
        raise DEMAnalysisError(f"File DEM tidak dapat dibaca: {exc}") from exc


def _determine_local_utm(src_crs: CRS, bounds: rasterio.coords.BoundingBox) -> tuple[CRS, float, float, int]:
    """Menentukan CRS UTM lokal dari titik tengah DEM."""
    if src_crs is None:
        raise DEMAnalysisError(
            "DEM tidak memiliki CRS. Tambahkan CRS pada file terlebih dahulu sebelum analisis."
        )

    center_x = (bounds.left + bounds.right) / 2
    center_y = (bounds.bottom + bounds.top) / 2

    try:
        transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        longitude, latitude = transformer.transform(center_x, center_y)
    except Exception as exc:
        raise DEMAnalysisError(f"CRS DEM tidak dapat dikonversi ke WGS84: {exc}") from exc

    if not np.isfinite(longitude) or not np.isfinite(latitude):
        raise DEMAnalysisError("Koordinat tengah DEM tidak valid.")

    if latitude < -80 or latitude > 84:
        raise DEMAnalysisError(
            "Lokasi DEM berada di luar cakupan umum proyeksi UTM (-80° sampai 84°)."
        )

    zone = int((longitude + 180) // 6) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if latitude >= 0 else 32700) + zone

    return CRS.from_epsg(epsg), float(longitude), float(latitude), zone


def _reproject_to_utm(
    path_dem: str,
    output_path: str,
    manual_nodata: float | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Membersihkan NoData dan mereproyeksi DEM ke UTM lokal."""
    try:
        with rasterio.open(path_dem) as src:
            if src.count < 1:
                raise DEMAnalysisError("DEM tidak memiliki band raster.")
            if src.crs is None:
                raise DEMAnalysisError("DEM tidak memiliki informasi CRS.")

            source_data = src.read(1).astype("float32")
            source_mask = ~np.isfinite(source_data)
            source_mask = _add_nodata_to_mask(source_data, source_mask, src.nodata)
            source_mask = _add_nodata_to_mask(source_data, source_mask, manual_nodata)
            # Menganggap nilai elevasi yang sangat ekstrem sebagai NoData
            source_data_64 = source_data.astype("float64")

            extreme_mask = np.abs(source_data_64) > 100000

            source_mask = source_mask | extreme_mask

            source_clean = np.where(source_mask, -9999, source_data).astype("float32")
            valid_source = source_clean != -9999
            if not np.any(valid_source):
                raise DEMAnalysisError("Tidak ada piksel elevasi valid setelah pembersihan NoData.")

            dst_crs, longitude, latitude, zone = _determine_local_utm(src.crs, src.bounds)

            transform_new, width_new, height_new = calculate_default_transform(
                src.crs,
                dst_crs,
                src.width,
                src.height,
                *src.bounds,
            )

            if width_new <= 0 or height_new <= 0:
                raise DEMAnalysisError("Ukuran raster hasil reproyeksi tidak valid.")

            metadata = src.meta.copy()
            metadata.update(
                {
                    "driver": "GTiff",
                    "crs": dst_crs,
                    "transform": transform_new,
                    "width": width_new,
                    "height": height_new,
                    "count": 1,
                    "dtype": "float32",
                    "nodata": -9999,
                    "compress": "lzw",
                }
            )

            destination = np.full((height_new, width_new), -9999, dtype="float32")

            reproject(
                source=source_clean,
                destination=destination,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=-9999,
                dst_transform=transform_new,
                dst_crs=dst_crs,
                dst_nodata=-9999,
                resampling=Resampling.bilinear,
                init_dest_nodata=True,
            )

            with rasterio.open(output_path, "w", **metadata) as dst:
                dst.write(destination, 1)

            source_values = source_data[~source_mask].astype("float64")
            source_stats = {
                "elevation_min": float(np.nanmin(source_values)),
                "elevation_max": float(np.nanmax(source_values)),
                "elevation_mean": float(np.nanmean(source_values)),
                "source_valid_pixels": int(source_values.size),
                "source_nodata_pixels": int(np.sum(source_mask)),
            }

            projection_info = {
                "source_crs": str(src.crs),
                "utm_crs": str(dst_crs),
                "utm_epsg": int(dst_crs.to_epsg() or 0),
                "longitude_center": longitude,
                "latitude_center": latitude,
                "utm_zone": zone,
            }

            return projection_info, source_stats
    except DEMAnalysisError:
        raise
    except Exception as exc:
        raise DEMAnalysisError(f"Reproyeksi DEM gagal: {exc}") from exc


def _read_utm_dem(path_utm: str) -> tuple[np.ndarray, np.ndarray, Any, CRS, dict[str, Any], tuple[float, float, float, float]]:
    """Membaca DEM UTM dan membentuk mask piksel valid."""
    try:
        with rasterio.open(path_utm) as src:
            dem_masked = src.read(1, masked=True)
            dem_utm = dem_masked.astype("float32").filled(np.nan)
            valid_mask = ~np.ma.getmaskarray(dem_masked)
            transform_utm = src.transform
            crs_utm = src.crs
            metadata_utm = src.meta.copy()
            extent = (
                float(src.bounds.left),
                float(src.bounds.right),
                float(src.bounds.bottom),
                float(src.bounds.top),
            )

        if dem_utm.ndim != 2:
            raise DEMAnalysisError("Band DEM harus berupa raster dua dimensi.")
        if not np.any(valid_mask):
            raise DEMAnalysisError("DEM UTM tidak memiliki piksel valid.")

        return dem_utm, valid_mask, transform_utm, crs_utm, metadata_utm, extent
    except DEMAnalysisError:
        raise
    except Exception as exc:
        raise DEMAnalysisError(f"DEM hasil reproyeksi tidak dapat dibaca: {exc}") from exc


def _calculate_slope(
    dem_utm: np.ndarray,
    valid_mask: np.ndarray,
    transform_utm: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Menghitung kemiringan lereng dalam derajat dan persen."""
    xres = abs(float(transform_utm.a))
    yres = abs(float(transform_utm.e))
    if xres <= 0 or yres <= 0:
        raise DEMAnalysisError("Resolusi raster UTM tidak valid.")

        # Mengubah DEM ke float64 agar perhitungan lebih stabil
    dem_work = dem_utm.astype("float64")
    dem_work[~valid_mask] = np.nan

    # Menghitung perubahan elevasi arah X dan Y
    gradient_y, gradient_x = np.gradient(
        dem_work,
        yres,
        xres
    )

    # Menghitung besar gradien tanpa kuadrat manual
    slope_ratio = np.hypot(
        gradient_x,
        gradient_y
    )

    # Mengubah gradien menjadi kemiringan
    slope_rad = np.arctan(slope_ratio)
    slope_deg = np.degrees(slope_rad)
    slope_percent = slope_ratio * 100

    # Menghilangkan hasil yang tidak valid
    invalid_slope = (
        ~np.isfinite(slope_deg) |
        ~np.isfinite(slope_percent)
    )

    slope_deg[invalid_slope] = np.nan
    slope_percent[invalid_slope] = np.nan

    slope_deg[~valid_mask] = np.nan
    slope_percent[~valid_mask] = np.nan

    # Mengubah kembali ke float32 untuk menghemat memori
    slope_deg = slope_deg.astype("float32")
    slope_percent = slope_percent.astype("float32")

    slope_deg[~valid_mask] = np.nan
    slope_percent[~valid_mask] = np.nan

    values = slope_percent[np.isfinite(slope_percent)]
    if values.size == 0:
        raise DEMAnalysisError("Kemiringan lereng tidak berhasil dihitung.")

    stats = {
        "x_resolution_m": xres,
        "y_resolution_m": yres,
        "slope_percent_min": float(np.nanmin(values)),
        "slope_percent_max": float(np.nanmax(values)),
        "slope_percent_mean": float(np.nanmean(values)),
    }

    return slope_deg, slope_percent, stats


def _classify_slope(slope_percent: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Klasifikasi lereng untuk padi sawah: <3, 3-8, >8-25, dan >25 persen."""
    score = np.full(slope_percent.shape, np.nan, dtype="float32")
    score[(slope_percent >= 0) & (slope_percent < 3)] = 4
    score[(slope_percent >= 3) & (slope_percent <= 8)] = 3
    score[(slope_percent > 8) & (slope_percent <= 25)] = 2
    score[slope_percent > 25] = 1
    score[~valid_mask] = np.nan
    return score


def _calculate_hydrology(path_utm: str, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung flow direction D8 dan flow accumulation dengan pysheds."""
    try:
        grid = Grid.from_raster(path_utm)
        dem_hydrology = grid.read_raster(path_utm)

        pit_filled = grid.fill_pits(dem_hydrology, nodata_out=np.nan)
        depression_filled = grid.fill_depressions(pit_filled, nodata_out=np.nan)
        flat_resolved = grid.resolve_flats(depression_filled, nodata_out=np.nan)

        dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
        flow_direction = grid.flowdir(flat_resolved, dirmap=dirmap, nodata_out=0)
        flow_accumulation = grid.accumulation(
            flow_direction,
            dirmap=dirmap,
            nodata_out=0,
        )

        fdir_view = np.asarray(flow_direction, dtype="float64").copy()
        acc_view = np.asarray(flow_accumulation, dtype="float64").copy()

        if fdir_view.shape != valid_mask.shape or acc_view.shape != valid_mask.shape:
            raise DEMAnalysisError(
                "Ukuran hasil hidrologi tidak sama dengan ukuran DEM hasil reproyeksi."
            )

        fdir_view[~valid_mask] = np.nan
        acc_view[~valid_mask] = np.nan
        return fdir_view, acc_view
    except DEMAnalysisError:
        raise
    except Exception as exc:
        raise DEMAnalysisError(f"Perhitungan hidrologi gagal: {exc}") from exc


def _classify_flow(
    acc_view: np.ndarray,
    valid_mask: np.ndarray,
    transform_utm: Any,
    percentiles: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Mengubah flow accumulation menjadi luas tangkapan dan kelas persentil."""
    p_low, p_mid, p_high = percentiles
    if not (0 < p_low < p_mid < p_high < 100):
        raise DEMAnalysisError("Persentil aliran harus berurutan dan berada antara 0 sampai 100.")

    pixel_area_m2 = abs(
        float(transform_utm.a) * float(transform_utm.e)
        - float(transform_utm.b) * float(transform_utm.d)
    )
    if pixel_area_m2 <= 0:
        raise DEMAnalysisError("Luas piksel tidak dapat dihitung.")

    catchment_area_ha = acc_view * pixel_area_m2 / 10000
    catchment_area_ha[~valid_mask] = np.nan

    valid_values = catchment_area_ha[valid_mask & np.isfinite(catchment_area_ha)]
    if valid_values.size == 0:
        raise DEMAnalysisError("Tidak ada nilai flow accumulation yang valid.")

    q_low, q_mid, q_high = np.nanpercentile(valid_values, percentiles)

    score = np.full(catchment_area_ha.shape, np.nan, dtype="float32")
    score[catchment_area_ha < q_low] = 1
    score[(catchment_area_ha >= q_low) & (catchment_area_ha < q_mid)] = 2
    score[(catchment_area_ha >= q_mid) & (catchment_area_ha < q_high)] = 3
    score[catchment_area_ha >= q_high] = 4
    score[~valid_mask] = np.nan

    stats = {
        "pixel_area_m2": pixel_area_m2,
        "pixel_area_ha": pixel_area_m2 / 10000,
        "catchment_area_max_ha": float(np.nanmax(valid_values)),
        "flow_threshold_low_ha": float(q_low),
        "flow_threshold_mid_ha": float(q_mid),
        "flow_threshold_high_ha": float(q_high),
    }

    return catchment_area_ha, score, stats


def _combine_scores(
    slope_score: np.ndarray,
    flow_score: np.ndarray,
    slope_percent: np.ndarray,
    valid_mask: np.ndarray,
    slope_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Menggabungkan skor lereng dan aliran menjadi indeks potensi."""
    if not 0 <= slope_weight <= 1:
        raise DEMAnalysisError("Bobot lereng harus berada antara 0 dan 1.")

    flow_weight = 1 - slope_weight
    slope_normalized = (slope_score - 1) / 3
    flow_normalized = (flow_score - 1) / 3

    index = slope_weight * slope_normalized + flow_weight * flow_normalized
    index[~valid_mask] = np.nan

    classes = np.full(index.shape, np.nan, dtype="float32")
    classes[index < 0.25] = 1
    classes[(index >= 0.25) & (index < 0.50)] = 2
    classes[(index >= 0.50) & (index < 0.75)] = 3
    classes[index >= 0.75] = 4

    # Lereng di atas 25% tetap dianggap berpotensi rendah.
    classes[slope_percent > 25] = 1
    classes[~valid_mask] = np.nan

    return index.astype("float32"), classes


def _build_area_table(classes: np.ndarray, pixel_area_ha: float) -> pd.DataFrame:
    """Menghitung luas dan persentase setiap kelas potensi."""
    names = {
        1: "Potensi rendah",
        2: "Potensi sedang",
        3: "Potensi tinggi",
        4: "Potensi sangat tinggi",
    }

    total_valid = int(np.sum(np.isfinite(classes)))
    if total_valid == 0:
        raise DEMAnalysisError("Kelas potensi tidak memiliki piksel valid.")

    rows: list[dict[str, Any]] = []
    for value, name in names.items():
        pixel_count = int(np.sum(classes == value))
        area_ha = pixel_count * pixel_area_ha
        percentage = pixel_count / total_valid * 100
        rows.append(
            {
                "Kelas": value,
                "Kategori": name,
                "Jumlah Piksel": pixel_count,
                "Luas (ha)": area_ha,
                "Persentase (%)": percentage,
            }
        )

    return pd.DataFrame(rows)


def analyze_dem(
    path_dem: str,
    nama_wilayah: str,
    manual_nodata: float | None = None,
    slope_weight: float = 0.70,
    flow_percentiles: tuple[float, float, float] = (70, 85, 95),
    workdir: str | None = None,
) -> dict[str, Any]:
    """Menjalankan seluruh alur analisis dari DEM sampai kelas potensi irigasi."""
    if not nama_wilayah.strip():
        raise DEMAnalysisError("Nama wilayah belum diisi.")

    own_workdir = workdir is None
    temp_context = tempfile.TemporaryDirectory() if own_workdir else None
    analysis_dir = temp_context.name if temp_context else workdir
    assert analysis_dir is not None

    try:
        safe_name = sanitize_name(nama_wilayah)
        path_utm = os.path.join(analysis_dir, f"dem_{safe_name}_utm.tif")

        projection_info, source_stats = _reproject_to_utm(
            path_dem,
            path_utm,
            manual_nodata,
        )

        dem_utm, valid_mask, transform_utm, crs_utm, metadata_utm, extent = _read_utm_dem(path_utm)
        slope_deg, slope_percent, slope_stats = _calculate_slope(
            dem_utm,
            valid_mask,
            transform_utm,
        )
        slope_score = _classify_slope(slope_percent, valid_mask)

        flow_direction, flow_accumulation = _calculate_hydrology(path_utm, valid_mask)
        catchment_area_ha, flow_score, flow_stats = _classify_flow(
            flow_accumulation,
            valid_mask,
            transform_utm,
            flow_percentiles,
        )

        potential_index, potential_class = _combine_scores(
            slope_score,
            flow_score,
            slope_percent,
            valid_mask,
            slope_weight,
        )

        area_table = _build_area_table(potential_class, flow_stats["pixel_area_ha"])

        return {
            "nama_wilayah": nama_wilayah.strip(),
            "nama_aman": safe_name,
            "dem_utm": dem_utm,
            "valid_mask": valid_mask,
            "slope_deg": slope_deg,
            "slope_percent": slope_percent,
            "slope_score": slope_score,
            "flow_direction": flow_direction,
            "flow_accumulation": flow_accumulation,
            "catchment_area_ha": catchment_area_ha,
            "flow_score": flow_score,
            "potential_index": potential_index,
            "potential_class": potential_class,
            "area_table": area_table,
            "metadata_utm": metadata_utm,
            "transform_utm": transform_utm,
            "crs_utm": crs_utm,
            "extent": extent,
            "projection_info": projection_info,
            "source_stats": source_stats,
            "slope_stats": slope_stats,
            "flow_stats": flow_stats,
            "settings": {
                "manual_nodata": manual_nodata,
                "slope_weight": slope_weight,
                "flow_weight": 1 - slope_weight,
                "flow_percentiles": tuple(float(v) for v in flow_percentiles),
            },
        }
    finally:
        if temp_context is not None:
            temp_context.cleanup()


def array_to_geotiff_bytes(
    array: np.ndarray,
    metadata: dict[str, Any],
    dtype: str = "float32",
    nodata: float | int = -9999,
) -> bytes:
    """Mengubah array hasil analisis menjadi file GeoTIFF dalam memori."""
    output_meta = metadata.copy()
    output_meta.update(
        {
            "driver": "GTiff",
            "height": array.shape[0],
            "width": array.shape[1],
            "count": 1,
            "dtype": dtype,
            "nodata": nodata,
            "compress": "lzw",
        }
    )

    output_data = np.where(np.isfinite(array), array, nodata).astype(dtype)

    with MemoryFile() as memory_file:
        with memory_file.open(**output_meta) as dataset:
            dataset.write(output_data, 1)
        return memory_file.read()
