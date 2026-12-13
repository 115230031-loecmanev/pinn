"""
Modul Visualisasi Terpadu untuk Pembangkit Model, Inversi FMM, & Inversi PINN
=============================================================================
File ini menyatukan seluruh fungsi plotting agar grafik yang dihasilkan oleh:
  - Generate Model (Model 1 s.d. Model 5)
  - Inversi FMM + pyGIMLi (Model 1 s.d. Model 5)
  - Inversi PINN (Model 1 s.d. Model 4)
memiliki tata letak, nama file, skala warna, dan kualitas publikasi yang 100% seragam.

Daftar Output Standar per Folder Model:
  A. generate_model_all/model_X_.../
     - 1_true_velocity.png           : Model kecepatan asli (tanpa overlay sensor)
     - 2_acquisition_geometry.png    : Model kecepatan + posisi source & receiver
     - 3_traveltime_fields.png       : Medan kontur waktu tempuh FMM (isochrons)
     - 4_traveltime_observations.png : Kurva data waktu tempuh observasi T_obs
     - 5_velocity_profiles.png       : Profil kecepatan vertikal 1D

  B. fmm_all/model_X_.../ & pinn_all/model_X_.../ (100% Identik untuk FMM & PINN!)
     - 0_initial_vs_inverted.png     : Model Awal vs Ground Truth vs Hasil Inversi
     - 1_inversion_overview.png      : Ground Truth vs Hasil Inversi vs Absolute Error
     - 2_velocity_profiles.png       : Profil Kecepatan 1D (Initial, True, Inverted)
     - 3_traveltime_fit.png          : Kecocokan Traveltime Observasi vs Prediksi
     - 4_convergence_history.png     : Kurva Konvergensi Optimasi
     - 5_raypath_coverage.png        : Peta Lintasan Sinar & Kerapatan Sinar (DWS)
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Gaya visualisasi modern minimalis seragam untuk seluruh gambar proyek
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.75,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#1F1F1F",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _style_cbar(cb, label: str) -> None:
    cb.set_label(label, fontsize=9.2, color="#333333", labelpad=5)
    cb.ax.tick_params(labelsize=8.5, width=0.6, length=3.0, color="#444444")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#444444")


def _style_clean_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#BDBDBD")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)

from project_config import (
    REGIONAL_LON_MIN,
    REGIONAL_LON_MAX,
    REGIONAL_LAT_MIN,
    REGIONAL_LAT_MAX,
    is_regional_surface_dataset,
)


# ==============================================================================
# 1. Helper Konversi Koordinat & Render Peta Regional (Model 5)
# ==============================================================================
def load_regional_overlays(data_dir: str) -> Dict[str, np.ndarray]:
    """Memuat mask poligon, garis patahan, dan tekstur relief untuk Model 5."""
    return {
        "region_mask": np.load(os.path.join(data_dir, "region_mask.npy")),
        "mask_hr": np.load(os.path.join(data_dir, "mask_hr.npy")),
        "fault_hr": np.load(os.path.join(data_dir, "fault_hr.npy")),
        "hillshade_hr": np.load(os.path.join(data_dir, "hillshade_hr.npy")),
    }


def norm_to_geo(z_norm: np.ndarray, x_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mengonversi koordinat ternormalisasi (z, x) in [0, 1] ke (Longitude, Latitude)."""
    lon = REGIONAL_LON_MIN + np.asarray(x_norm) * (REGIONAL_LON_MAX - REGIONAL_LON_MIN)
    lat = REGIONAL_LAT_MAX - np.asarray(z_norm) * (REGIONAL_LAT_MAX - REGIONAL_LAT_MIN)
    return lon, lat


def render_regional_panel(
    ax: plt.Axes,
    field_2d: np.ndarray,
    overlays: Dict[str, np.ndarray],
    title: str,
    vmin: float,
    vmax: float,
    cmap_name: str = "jet",
    use_hillshade: bool = True,
    show_ylabel: bool = True,
) -> plt.cm.ScalarMappable:
    """Merender bidang 2D ke peta tektonik regional NE Tibetan Plateau."""
    mask_hr = overlays["mask_hr"]
    fault_hr = overlays["fault_hr"]
    hillshade_hr = overlays["hillshade_hr"]
    height_hr, width_hr = mask_hr.shape

    field_hr = zoom(field_2d, (height_hr / field_2d.shape[0], width_hr / field_2d.shape[1]), order=1)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap_name)
    rgb = cmap_obj(norm(field_hr))[:, :, :3].copy()

    if use_hillshade:
        rgb = np.clip(rgb * hillshade_hr[:, :, None], 0.0, 1.0)
    rgb[fault_hr] = [0.08, 0.08, 0.08]
    rgb[~mask_hr] = [1.0, 1.0, 1.0]

    ax.imshow(
        rgb,
        extent=[REGIONAL_LON_MIN, REGIONAL_LON_MAX, REGIONAL_LAT_MIN, REGIONAL_LAT_MAX],
        aspect="auto",
    )
    ax.set_xlim(REGIONAL_LON_MIN, REGIONAL_LON_MAX)
    ax.set_ylim(REGIONAL_LAT_MIN, REGIONAL_LAT_MAX)
    ax.set_xticks([96, 98, 100, 102, 104, 106, 108, 110])
    ax.set_xticklabels(["96°E", "98°E", "100°E", "102°E", "104°E", "106°E", "108°E", "110°E"], fontsize=8.5)
    ax.set_yticks([32, 34, 36, 38, 40, 42])
    ax.set_yticklabels(["32°N", "34°N", "36°N", "38°N", "40°N", "42°N"] if show_ylabel else [], fontsize=8.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)

    scalar_mappable = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    scalar_mappable.set_array([])
    return scalar_mappable


def overlay_sensors_on_ax(
    ax: plt.Axes,
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
    is_regional: bool,
    show_legend: bool = False,
) -> None:
    """Menampilkan penanda titik sumber dan penerima secara seragam pada sumbu plot."""
    if is_regional:
        src_lon, src_lat = norm_to_geo(source_z, source_x)
        rec_lon, rec_lat = norm_to_geo(receiver_z, receiver_x)
        ax.plot(
            rec_lon, rec_lat, "^", color="#1e40af", markersize=3.2,
            markeredgecolor="w", markeredgewidth=0.2, alpha=0.85, zorder=4,
            label=f"Stations ({len(rec_lon)})",
        )
        ax.plot(
            src_lon, src_lat, "k*", markersize=10.5,
            markeredgecolor="w", markeredgewidth=0.6, zorder=5,
            label=f"Sources ({len(src_lon)})",
        )
    else:
        is_well_rec = np.isclose(receiver_x, 1.0)
        is_surf_rec = np.isclose(receiver_z, 0.0) & (~is_well_rec | (np.arange(len(receiver_z)) >= len(receiver_z) // 2))
        well_z = receiver_z[is_well_rec]
        surf_x = receiver_x[is_surf_rec]

        ax.plot(
            source_x[::2], source_z[::2], "r*", markersize=9.0,
            markeredgecolor="k", clip_on=False, zorder=5,
            label=f"Sources ({len(source_z)} at x=0)",
        )
        ax.plot(
            np.ones_like(well_z[::2]), well_z[::2], "w^", markersize=4.8,
            markeredgecolor="k", clip_on=False, zorder=4,
            label=f"Well Receivers ({len(well_z)} at x=1)",
        )
        ax.plot(
            surf_x[::2], np.zeros_like(surf_x[::2]), "c^", markersize=4.8,
            markeredgecolor="k", clip_on=False, zorder=4,
            label=f"Surface Receivers ({len(surf_x)} at z=0)",
        )

    if show_legend:
        ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)


# ==============================================================================
# 2. Penyimpanan & Visualisasi Standar untuk Pembangkit Model (Model 1 s.d. 5)
# ==============================================================================
def save_synthetic_dataset_and_plots(
    output_dir: str,
    model_title: str,
    model_description: str,
    velocity_2d: np.ndarray,
    traveltime_fields: np.ndarray,
    observed_traveltimes: np.ndarray,
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
    is_regional: bool = False,
    regional_overlays: Optional[Dict[str, np.ndarray]] = None,
    fault_line_x: Optional[float] = None,
) -> None:
    """
    Menyimpan file array (.npy), metadata (.txt), dan 5 grafik standar
    secara seragam untuk seluruh script generate_model_1 s.d. generate_model_5.
    """
    os.makedirs(output_dir, exist_ok=True)
    grid_nz, grid_nx = velocity_2d.shape
    depth_z = np.linspace(0.0, 1.0, grid_nz)
    offset_x = np.linspace(0.0, 1.0, grid_nx)
    spacing_dz = depth_z[1] - depth_z[0]
    spacing_dx = offset_x[1] - offset_x[0]

    # 1. Simpan dataset numerik standar (.npy)
    np.save(os.path.join(output_dir, "vel_model.npy"), velocity_2d)
    np.save(os.path.join(output_dir, "T_data.npy"), traveltime_fields)
    np.save(os.path.join(output_dir, "T_obs_receivers.npy"), observed_traveltimes)
    np.save(os.path.join(output_dir, "sources_zx.npy"), np.column_stack([source_z, source_x]))
    np.save(os.path.join(output_dir, "receivers_zx.npy"), np.column_stack([receiver_z, receiver_x]))

    if is_regional and regional_overlays is not None:
        np.save(os.path.join(output_dir, "region_mask.npy"), regional_overlays["region_mask"])
        np.save(os.path.join(output_dir, "mask_hr.npy"), regional_overlays["mask_hr"])
        np.save(os.path.join(output_dir, "fault_hr.npy"), regional_overlays["fault_hr"])
        np.save(os.path.join(output_dir, "hillshade_hr.npy"), regional_overlays["hillshade_hr"])

    # 2. Tulis metadata standar
    metadata_path = os.path.join(output_dir, "metadata.txt")
    with open(metadata_path, "w", encoding="utf-8") as file:
        file.write(f"Synthetic Seismic Tomography Dataset — {model_title}\n")
        file.write("=" * 74 + "\n")
        file.write(f"Deskripsi      : {model_description}\n")
        file.write("Forward Solver : Fast Marching Method (FMM - Library scikit-fmm)\n")
        file.write(f"Grid Size      : {grid_nz} x {grid_nx} nodes (dz={spacing_dz:.4f}, dx={spacing_dx:.4f} km)\n")
        file.write(f"Velocity Range : [{velocity_2d.min():.4f}, {velocity_2d.max():.4f}] km/s\n")
        file.write(f"Jumlah Source  : {len(source_z)}\n")
        file.write(f"Jumlah Receiver: {len(receiver_z)}\n")
        file.write(f"Total T_obs    : {observed_traveltimes.size} data waktu tempuh\n")
        file.write(f"Rentang T_obs  : [{observed_traveltimes.min():.6f}, {observed_traveltimes.max():.6f}] s\n")

    vmin, vmax = float(velocity_2d.min()), float(velocity_2d.max())

    # 3. Plot 1 & Plot 2: Model Kecepatan Asli & Geometri Akuisisi
    fig, ax = plt.subplots(figsize=(6.4, 5.8), facecolor="white")
    if is_regional and regional_overlays is not None:
        sm = render_regional_panel(ax, velocity_2d, regional_overlays, f"True Velocity: {model_title}", vmin, vmax)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.2%", pad=0.12)
        _style_cbar(plt.colorbar(sm, cax=cax), "Velocity (km/s)")
    else:
        im = ax.imshow(velocity_2d, extent=[0, 1, 1, 0], cmap="turbo", vmin=vmin, vmax=vmax, interpolation="bilinear")
        if fault_line_x is not None:
            ax.axvline(x=fault_line_x, color="white", linestyle="--", linewidth=1.6, label=f"Fault (x={fault_line_x:.2f} km)")
        ax.set_xlabel("Offset (km)", fontsize=9.8, labelpad=4)
        ax.set_ylabel("Depth (km)", fontsize=9.8, labelpad=4)
        ax.set_title(f"True Velocity ({model_title})", fontsize=11.0, fontweight="semibold", pad=9)
        ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.12)
        _style_cbar(plt.colorbar(im, cax=cax), "Velocity (km/s)")

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "1_true_velocity.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")

    overlay_sensors_on_ax(ax, source_z, source_x, receiver_z, receiver_x, is_regional, show_legend=True)
    ax.set_title(f"Acquisition Geometry ({model_title})", fontsize=11.0, fontweight="semibold", pad=9)
    fig.savefig(os.path.join(output_dir, "2_acquisition_geometry.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # 4. Plot 3: Medan Waktu Tempuh FMM (Isochrons / Wavefronts)
    num_shots = len(source_z)
    shot_indices = [0, num_shots // 2, num_shots - 1] if num_shots <= 12 else [5, num_shots // 2, num_shots - 6]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharey=True, facecolor="white")
    for idx, shot_idx in enumerate(shot_indices):
        ax = axes[idx]
        shot_field = traveltime_fields[:, :, shot_idx]
        if is_regional and regional_overlays is not None:
            src_lon, src_lat = norm_to_geo(source_z, source_x)
            rec_lon, rec_lat = norm_to_geo(receiver_z, receiver_x)
            render_regional_panel(
                ax, velocity_2d, regional_overlays,
                f"FMM Wavefronts (Source #{shot_idx + 1})",
                vmin, vmax, show_ylabel=(idx == 0),
            )
            masked_field = np.where(regional_overlays["region_mask"], shot_field, np.nan)
            levels = np.arange(0.03, np.nanmax(masked_field), 0.035)
            contours = ax.contour(
                np.linspace(REGIONAL_LON_MIN, REGIONAL_LON_MAX, grid_nx),
                np.linspace(REGIONAL_LAT_MAX, REGIONAL_LAT_MIN, grid_nz),
                masked_field, levels=levels, colors="#1F1F1F", linewidths=1.0,
            )
            ax.clabel(contours, inline=True, fontsize=7.5, fmt="%.2fs")
            ax.plot(rec_lon, rec_lat, "^", color="#2B6CB0", markersize=2.6, alpha=0.6, zorder=4, label="Stations")
            ax.plot(src_lon[shot_idx], src_lat[shot_idx], "k*", markersize=12, markeredgecolor="w", zorder=5, label="Active Source")
        else:
            ax.imshow(velocity_2d, extent=[0, 1, 1, 0], cmap="turbo", alpha=0.32, interpolation="bilinear")
            if fault_line_x is not None:
                ax.axvline(x=fault_line_x, color="#222222", linestyle="--", linewidth=1.1, alpha=0.7)
            levels = np.arange(0, shot_field.max() + 0.03, 0.03)
            contours = ax.contour(shot_field, levels=levels, extent=[0, 1, 1, 0], colors="#1A1A1A", linewidths=1.1)
            ax.clabel(contours, inline=True, fontsize=7.8, fmt="%.2fs")
            ax.plot(source_x[shot_idx], source_z[shot_idx], "r*", markersize=13, markeredgecolor="#1A1A1A", clip_on=False, zorder=5, label="Active Source")
            ax.set_xlabel("Offset (km)", fontsize=9.5)
            if idx == 0:
                ax.set_ylabel("Depth (km)", fontsize=9.5)
            ax.set_title(f"FMM Isochrons (sz = {source_z[shot_idx]:.2f} km)", fontsize=10.5, fontweight="semibold", pad=8)
            ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
        ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "3_traveltime_fields.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # 5. Plot 4: Kurva Traveltime Observasi
    shot_colors = ["#2B6CB0", "#D64545", "#2F855A"]
    if is_regional:
        fig, ax = plt.subplots(figsize=(6.6, 5.2), facecolor="white")
        _, rec_lat = norm_to_geo(receiver_z, receiver_x)
        order_lat = np.argsort(rec_lat)
        for idx, shot_idx in enumerate(shot_indices):
            ax.plot(
                observed_traveltimes[order_lat, shot_idx], rec_lat[order_lat], ".",
                alpha=0.8, color=shot_colors[idx % len(shot_colors)], markersize=4.2, label=f"Source #{shot_idx + 1}",
            )
        ax.set_xlabel("Traveltime (s)", fontsize=9.8)
        ax.set_ylabel("Station Latitude (°N)", fontsize=9.8)
        ax.set_title(f"Observed Traveltimes ({len(receiver_z)} Stations)", fontsize=10.8, fontweight="semibold", pad=8)
        _style_clean_axis(ax)
        ax.legend(loc="lower right", fontsize=8.8, frameon=False)
    else:
        num_well = len(receiver_z) // 2
        well_z = receiver_z[:num_well]
        surf_x = receiver_x[num_well:]
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), facecolor="white")
        for idx, shot_idx in enumerate(shot_indices):
            label_str = f"sz = {source_z[shot_idx]:.2f} km"
            c_line = shot_colors[idx % len(shot_colors)]
            axes[0].plot(observed_traveltimes[:num_well, shot_idx], well_z, color=c_line, linewidth=1.9, label=label_str)
            axes[1].plot(surf_x, observed_traveltimes[num_well:, shot_idx], color=c_line, linewidth=1.9, label=label_str)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Traveltime (s)", fontsize=9.8)
        axes[0].set_ylabel("Receiver Depth (km)", fontsize=9.8)
        axes[0].set_title(f"Well Receivers ({num_well} pts, x = 1.0 km)", fontsize=10.5, fontweight="semibold", pad=8)
        _style_clean_axis(axes[0])
        axes[0].legend(loc="lower right", fontsize=8.8, frameon=False)
        axes[1].set_xlabel("Surface Offset (km)", fontsize=9.8)
        axes[1].set_ylabel("Traveltime (s)", fontsize=9.8)
        axes[1].set_title(f"Surface Receivers ({len(surf_x)} pts, z = 0.0 km)", fontsize=10.5, fontweight="semibold", pad=8)
        _style_clean_axis(axes[1])
        axes[1].legend(loc="lower right", fontsize=8.8, frameon=False)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "4_traveltime_observations.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # 6. Plot 5: Profil Kecepatan Vertikal 1D
    fig, ax = plt.subplots(figsize=(5.4, 5.6), facecolor="white")
    profile_colors = ["#1A1A1A", "#2B6CB0", "#D64545", "#2F855A"]
    if is_regional and regional_overlays is not None:
        sample_lons = [99.0, 101.5, 104.0, 106.5]
        lats = np.linspace(REGIONAL_LAT_MAX, REGIONAL_LAT_MIN, grid_nz)
        for idx, lon_val in enumerate(sample_lons):
            ix = int(round((lon_val - REGIONAL_LON_MIN) / (REGIONAL_LON_MAX - REGIONAL_LON_MIN) * (grid_nx - 1)))
            v_col = np.where(regional_overlays["region_mask"][:, ix], velocity_2d[:, ix], np.nan)
            ax.plot(v_col, lats, color=profile_colors[idx % len(profile_colors)], label=f"Lon {lon_val:.1f}°E", linewidth=1.9)
        ax.set_ylabel("Latitude (°N)", fontsize=9.8)
    else:
        sample_offsets = [0.2, 0.4, 0.6, 0.8]
        for idx, x_val in enumerate(sample_offsets):
            ix = int(round(x_val * (grid_nx - 1)))
            ax.plot(velocity_2d[:, ix], depth_z, color=profile_colors[idx % len(profile_colors)], label=f"x = {x_val:.1f} km", linewidth=1.9)
        ax.invert_yaxis()
        ax.set_ylabel("Depth (km)", fontsize=9.8)
    ax.set_xlabel("Velocity (km/s)", fontsize=9.8)
    ax.set_title(f"1D Velocity Profiles ({model_title})", fontsize=10.5, fontweight="semibold", pad=8)
    _style_clean_axis(ax)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "5_velocity_profiles.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


# ==============================================================================
# 3. Penyimpanan & 6 Plot Visualisasi Seragam untuk Inversi FMM & PINN
# ==============================================================================
def save_standard_inversion_plots(
    output_dir: str,
    data_dir: str,
    method_label: str,
    method_short: str,
    velocity_initial: np.ndarray,
    velocity_true: np.ndarray,
    velocity_inverted: np.ndarray,
    traveltime_observed: np.ndarray,
    traveltime_predicted: np.ndarray,
    ray_density: np.ndarray,
    sample_rays: List[np.ndarray],
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
    vel_mae: float,
    convergence_info: Dict,
    init_label: str = "Initial Model",
    line_color: str = "g",
) -> None:
    """
    Menghasilkan 6 grafik visualisasi standar yang 100% seragam untuk
    baik FMM (`fmm_all/model_X_...`) maupun PINN (`pinn_all/model_X_...`):
      0_initial_vs_inverted.png
      1_inversion_overview.png
      2_velocity_profiles.png
      3_traveltime_fit.png
      4_convergence_history.png
      5_raypath_coverage.png
    """
    os.makedirs(output_dir, exist_ok=True)
    grid_nz, grid_nx = velocity_true.shape
    z_grid = np.linspace(0.0, 1.0, grid_nz)
    abs_error = np.abs(velocity_inverted - velocity_true)

    is_regional = is_regional_surface_dataset(data_dir)
    overlays = load_regional_overlays(data_dir) if is_regional else None

    vmin = min(float(velocity_true.min()), float(velocity_inverted.min()))
    vmax = max(float(velocity_true.max()), float(velocity_inverted.max()))

    if is_regional and overlays is not None:
        err_max = max(0.35, float(np.percentile(abs_error[overlays["region_mask"]], 98)))
    else:
        err_max = max(0.35, float(np.percentile(abs_error, 98)))

    # ------------------------------------------------------------------
    # Plot 0: Initial Velocity vs Ground Truth vs Inverted Velocity
    # ------------------------------------------------------------------
    inv_title = method_label if "Inversion" in method_label else f"{method_label} Inverted"
    _save_three_panel_map(
        save_path=os.path.join(output_dir, "0_initial_vs_inverted.png"),
        panels=[
            (velocity_initial, f"{init_label} [{velocity_initial.min():.2f}-{velocity_initial.max():.2f} km/s]", vmin, vmax, "turbo", False),
            (velocity_true, "Ground Truth", vmin, vmax, "turbo", True),
            (velocity_inverted, inv_title, vmin, vmax, "turbo", True),
        ],
        is_regional=is_regional,
        overlays=overlays,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
    )

    # ------------------------------------------------------------------
    # Plot 1: Ground Truth vs Inverted Velocity vs Absolute Error
    # ------------------------------------------------------------------
    _save_three_panel_map(
        save_path=os.path.join(output_dir, "1_inversion_overview.png"),
        panels=[
            (velocity_true, "Ground Truth", vmin, vmax, "turbo", True),
            (velocity_inverted, inv_title, vmin, vmax, "turbo", True),
            (abs_error, f"Absolute Error (MAE = {vel_mae:.3f} km/s)", 0.0, err_max, "magma", False),
        ],
        is_regional=is_regional,
        overlays=overlays,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
    )

    # ------------------------------------------------------------------
    # Plot 2: Profil Kecepatan Vertikal 1D
    # ------------------------------------------------------------------
    inv_color = "#D64545" if line_color == "r" else "#2B6CB0"
    sample_offsets = [0.2, 0.4, 0.6, 0.8]
    fig, axes = plt.subplots(1, len(sample_offsets), figsize=(14.0, 5.4), sharey=True, facecolor="white")
    for idx, x_val in enumerate(sample_offsets):
        ix = int(round(x_val * (grid_nx - 1)))
        ax = axes[idx]
        if is_regional and overlays is not None:
            mask_col = overlays["region_mask"][:, ix]
            lats = np.linspace(REGIONAL_LAT_MAX, REGIONAL_LAT_MIN, grid_nz)
            ax.plot(np.where(mask_col, velocity_initial[:, ix], np.nan), lats, color="#888888", linestyle=":", linewidth=1.4, label=init_label)
            ax.plot(np.where(mask_col, velocity_true[:, ix], np.nan), lats, color="#1A1A1A", linestyle="-", linewidth=1.9, label="True")
            ax.plot(np.where(mask_col, velocity_inverted[:, ix], np.nan), lats, color=inv_color, linestyle="--", linewidth=1.9, label=method_short)
            lon_val = REGIONAL_LON_MIN + x_val * (REGIONAL_LON_MAX - REGIONAL_LON_MIN)
            ax.set_title(f"Lon {lon_val:.1f}°E", fontsize=10.2, fontweight="semibold", pad=8)
            if idx == 0:
                ax.set_ylabel("Latitude (°N)", fontsize=9.5)
        else:
            ax.plot(velocity_initial[:, ix], z_grid, color="#888888", linestyle=":", linewidth=1.4, label=init_label)
            ax.plot(velocity_true[:, ix], z_grid, color="#1A1A1A", linestyle="-", linewidth=1.9, label="True")
            ax.plot(velocity_inverted[:, ix], z_grid, color=inv_color, linestyle="--", linewidth=1.9, label=method_short)
            ax.set_title(f"x = {x_val:.1f} km", fontsize=10.2, fontweight="semibold", pad=8)
            ax.invert_yaxis()
            if idx == 0:
                ax.set_ylabel("Depth (km)", fontsize=9.5)
        ax.set_xlabel("Velocity (km/s)", fontsize=9.5)
        _style_clean_axis(ax)
        if idx == 0:
            ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "2_velocity_profiles.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 3: Kecocokan Waktu Tempuh (Traveltime Fit)
    # ------------------------------------------------------------------
    num_shots = traveltime_observed.shape[2]
    shot_indices = [0, num_shots // 2, num_shots - 1] if num_shots <= 12 else [5, num_shots // 2, num_shots - 6]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.8), sharey=True, facecolor="white")
    for idx, shot_idx in enumerate(shot_indices):
        ax = axes[idx]
        if is_regional:
            iz_r = np.clip(np.round(receiver_z * (grid_nz - 1)).astype(int), 0, grid_nz - 1)
            ix_r = np.clip(np.round(receiver_x * (grid_nx - 1)).astype(int), 0, grid_nx - 1)
            t_obs_shot = traveltime_observed[iz_r, ix_r, shot_idx]
            t_pred_shot = traveltime_predicted[iz_r, ix_r, shot_idx]
            _, rec_lat = norm_to_geo(receiver_z, receiver_x)
            order = np.argsort(rec_lat)
            ax.plot(t_obs_shot[order], rec_lat[order], ".", color="#1A1A1A", markersize=3.5, alpha=0.75, label="Observed")
            ax.plot(t_pred_shot[order], rec_lat[order], ".", color=inv_color, markersize=2.5, alpha=0.75, label=method_short)
            ax.set_title(f"Source #{shot_idx + 1}", fontsize=10.2, fontweight="semibold", pad=8)
            if idx == 0:
                ax.set_ylabel("Station Latitude (°N)", fontsize=9.5)
        else:
            ax.plot(traveltime_observed[:, -1, shot_idx], z_grid, color="#1A1A1A", linestyle="-", linewidth=1.9, label="Observed")
            ax.plot(traveltime_predicted[:, -1, shot_idx], z_grid, color=inv_color, linestyle="--", linewidth=1.8, label=method_short)
            ax.set_title(f"Shot sz = {source_z[shot_idx]:.2f} km", fontsize=10.2, fontweight="semibold", pad=8)
            ax.invert_yaxis()
            if idx == 0:
                ax.set_ylabel("Receiver Depth (km)", fontsize=9.5)
        ax.set_xlabel("Traveltime (s)", fontsize=9.5)
        _style_clean_axis(ax)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8.8, frameon=False)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "3_traveltime_fit.png"), dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 4: Kurva Konvergensi Optimasi
    # ------------------------------------------------------------------
    _save_convergence_plot(
        save_path=os.path.join(output_dir, "4_convergence_history.png"),
        method_label=method_label,
        convergence_info=convergence_info,
    )

    # ------------------------------------------------------------------
    # Plot 5: Peta Cakupan Sinar (Raypath Coverage & Log10 Ray Density)
    # ------------------------------------------------------------------
    _save_raypath_coverage_plot(
        save_path=os.path.join(output_dir, "5_raypath_coverage.png"),
        method_label=method_label,
        ray_density=ray_density,
        sample_rays=sample_rays,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
        is_regional=is_regional,
        overlays=overlays,
    )


def _save_three_panel_map(
    save_path: str,
    panels: List[Tuple[np.ndarray, str, float, float, str, bool]],
    is_regional: bool,
    overlays: Optional[Dict[str, np.ndarray]],
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
) -> None:
    """Helper internal untuk menyimpan gambar 3 panel horizontal secara seragam."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), facecolor="white")
    for idx, (field, title, c_min, c_max, cmap_name, use_hs) in enumerate(panels):
        ax = axes[idx]
        cbar_lbl = "Abs Error (km/s)" if cmap_name == "magma" else "Velocity (km/s)"
        if is_regional and overlays is not None:
            sm = render_regional_panel(
                ax, field, overlays, title, c_min, c_max, cmap_name, use_hillshade=use_hs, show_ylabel=(idx == 0)
            )
            _style_cbar(plt.colorbar(sm, ax=ax, fraction=0.042, pad=0.032), cbar_lbl)
        else:
            im = ax.imshow(field, extent=[0, 1, 1, 0], cmap=cmap_name, vmin=c_min, vmax=c_max, interpolation="bilinear")
            ax.set_title(title, fontsize=10.5, fontweight="semibold", pad=9)
            ax.set_xlabel("Offset (km)", fontsize=9.5, labelpad=4)
            if idx == 0:
                ax.set_ylabel("Depth (km)", fontsize=9.5, labelpad=4)
            ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
            _style_cbar(plt.colorbar(im, ax=ax, fraction=0.042, pad=0.032), cbar_lbl)
        overlay_sensors_on_ax(ax, source_z, source_x, receiver_z, receiver_x, is_regional, show_legend=(idx == 0))
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def _save_convergence_plot(
    save_path: str,
    method_label: str,
    convergence_info: Dict,
) -> None:
    """Menyimpan grafik konvergensi (Gauss-Newton RMS/MAE untuk FMM atau Loss untuk PINN)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), facecolor="white")
    mode = convergence_info.get("mode", "fmm")

    if mode == "fmm":
        rms_hist = convergence_info["rms_history"]
        mae_hist = convergence_info["vel_mae_history"]
        iters = np.arange(1, len(rms_hist) + 1)

        line1 = ax.plot(iters, np.array(rms_hist) * 1000.0, "o-", color="#2B6CB0", linewidth=1.9, markersize=5, label="Traveltime RMS (ms)")
        ax.set_xlabel("Gauss-Newton Iteration", fontsize=9.8)
        ax.set_ylabel("Traveltime RMS (ms)", color="#2B6CB0", fontsize=9.8)
        ax.tick_params(axis="y", labelcolor="#2B6CB0", labelsize=8.8, direction="out", width=0.7, length=3.0)
        ax.tick_params(axis="x", labelsize=8.8, direction="out", width=0.7, length=3.0)
        ax.spines["top"].set_visible(False)
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#BDBDBD")

        ax_mae = ax.twinx()
        line2 = ax_mae.plot(iters, mae_hist, "s--", color="#D64545", linewidth=1.9, markersize=5, label="Velocity MAE (km/s)")
        ax_mae.set_ylabel("Velocity MAE (km/s)", color="#D64545", fontsize=9.8)
        ax_mae.tick_params(axis="y", labelcolor="#D64545", labelsize=8.8, direction="out", width=0.7, length=3.0)
        ax_mae.spines["top"].set_visible(False)

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="upper right", fontsize=8.8, frameon=False)
        ax.set_title(f"{method_label} Convergence", fontsize=10.8, fontweight="semibold", pad=8)
    else:
        adam_hist = convergence_info.get("adam_hist", [])
        lbfgs_hist = convergence_info.get("lbfgs_hist", [])
        n_adam = len(adam_hist)
        n_lbfgs = len(lbfgs_hist)
        if n_adam > 0:
            ax.semilogy(range(1, n_adam + 1), adam_hist, color="#2B6CB0", linewidth=1.8, label=f"Adam ({n_adam} ep)")
        if n_lbfgs > 0:
            ax.semilogy(
                range(n_adam + 1, n_adam + n_lbfgs + 1), lbfgs_hist,
                color="#D64545", linewidth=1.9, label=f"L-BFGS ({n_lbfgs} eval)",
            )
            if n_adam > 0:
                ax.axvline(x=n_adam, color="#888888", linestyle="--", linewidth=1.0, alpha=0.7, label="Switch")
        ax.set_xlabel("Iteration", fontsize=9.8)
        ax.set_ylabel("Total Loss", fontsize=9.8)
        ax.set_title(f"{method_label} Loss Convergence", fontsize=10.8, fontweight="semibold", pad=8)
        _style_clean_axis(ax)
        ax.legend(fontsize=8.8, frameon=False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def _save_raypath_coverage_plot(
    save_path: str,
    method_label: str,
    ray_density: np.ndarray,
    sample_rays: List[np.ndarray],
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
    is_regional: bool,
    overlays: Optional[Dict[str, np.ndarray]],
) -> None:
    """Menyimpan penampang cakupan sinar (Raypath Coverage) dan kerapatan sinar Log10(DWS)."""
    log_density = np.log10(ray_density + 1e-3)
    d_min = float(np.percentile(log_density, 2))
    d_max = float(np.max(log_density))

    fig, ax = plt.subplots(figsize=(6.6, 5.8), facecolor="white")
    if is_regional and overlays is not None:
        sm = render_regional_panel(
            ax, log_density, overlays,
            f"{method_label} Ray Coverage",
            d_min, d_max, cmap_name="inferno", use_hillshade=False, show_ylabel=True,
        )
        for ray_pts in sample_rays:
            if len(ray_pts) > 1:
                r_lon, r_lat = norm_to_geo(ray_pts[:, 0], ray_pts[:, 1])
                ax.plot(r_lon, r_lat, color="cyan", linewidth=0.5, alpha=0.4, zorder=3)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.2%", pad=0.12)
        _style_cbar(plt.colorbar(sm, cax=cax), r"$\log_{10}(\mathrm{DWS})$")
    else:
        im = ax.imshow(
            log_density, extent=[0, 1, 1, 0], cmap="inferno",
            vmin=d_min, vmax=d_max, interpolation="bilinear",
        )
        for ray_pts in sample_rays:
            if len(ray_pts) > 1:
                ax.plot(ray_pts[:, 1], ray_pts[:, 0], color="white", linewidth=0.55, alpha=0.45, zorder=3)
        ax.set_xlabel("Offset (km)", fontsize=9.8, labelpad=4)
        ax.set_ylabel("Depth (km)", fontsize=9.8, labelpad=4)
        ax.set_title(f"{method_label} Ray Coverage", fontsize=11.0, fontweight="semibold", pad=9)
        ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.12)
        _style_cbar(plt.colorbar(im, cax=cax), r"$\log_{10}(\mathrm{DWS})$")

    overlay_sensors_on_ax(ax, source_z, source_x, receiver_z, receiver_x, is_regional, show_legend=True)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)
