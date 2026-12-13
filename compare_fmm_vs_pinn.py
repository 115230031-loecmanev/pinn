"""
Komparasi Komprehensif Inversi Tomografi Seismik: FMM (pyGIMLi) vs PINN
===========================================================================
Script ini membandingkan kinerja kuantitatif (MAE, RMSE, Relative Error,
Traveltime Misfit, dan Durasi Komputasi) serta visualisasi 3x3 panel
(termasuk perbandingan Raypath Coverage FMM vs PINN) untuk seluruh 5 skenario
model geologi sintetik di folder `comparison_fmm_vs_pinn/`.

Cara Menjalankan:
  python compare_fmm_vs_pinn.py
"""

import os
import re
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from project_config import (
    SCENARIOS,
    COMPARISON_OUTPUT_DIR,
    REGIONAL_LAT_MIN,
    REGIONAL_LAT_MAX,
    is_regional_surface_dataset,
)
from visualization_utils import (
    load_regional_overlays,
    render_regional_panel,
    overlay_sensors_on_ax,
)


# ==============================================================================
# 1. Evaluasi Metrik Kuantitatif & Pembacaan Durasi dari Laporan
# ==============================================================================
def parse_runtime_from_report(report_path: str) -> float:
    """Mengekstrak durasi eksekusi (detik) dari file `inversion_report.txt`."""
    if not os.path.exists(report_path):
        return 0.0
    with open(report_path, "r", encoding="utf-8", errors="ignore") as file:
        content = file.read()
    match = re.search(r"Total Durasi\s*:\s*([\d\.]+)\s*detik", content)
    return float(match.group(1)) if match else 0.0


def parse_iter_info_from_report(report_path: str, is_pinn: bool = False) -> str:
    """Mengekstrak jumlah iterasi FMM atau jumlah Adam epochs + L-BFGS steps PINN."""
    if not os.path.exists(report_path):
        return "-"
    with open(report_path, "r", encoding="utf-8", errors="ignore") as file:
        content = file.read()
    if is_pinn:
        m_adam = re.search(r"Adam Epochs\s*:\s*(\d+)", content)
        m_lbfgs = re.search(r"L-BFGS Steps\s*:\s*(\d+)", content)
        if m_adam and m_lbfgs:
            return f"{m_adam.group(1)} ep + {m_lbfgs.group(1)} L-BFGS"
        return "-"
    m_iter = re.search(r"Iterasi pyGIMLi\s*:\s*(\d+)", content)
    return f"{m_iter.group(1)} iter" if m_iter else "-"


def evaluate_metrics(
    vel_pred: np.ndarray,
    vel_true: np.ndarray,
    traveltime_pred: np.ndarray,
    traveltime_obs: np.ndarray,
    data_dir: str,
) -> Dict[str, float]:
    """Menghitung MAE, RMSE, Relative Error, Max Error, dan Traveltime Misfit."""
    abs_err = np.abs(vel_pred - vel_true)
    if is_regional_surface_dataset(data_dir):
        mask = np.load(os.path.join(data_dir, "region_mask.npy"))
        valid_err = abs_err[mask]
        valid_true = vel_true[mask]
        mae = float(np.mean(valid_err))
        rmse = float(np.sqrt(np.mean((vel_pred[mask] - valid_true) ** 2)))
        rel_err = float(mae / np.mean(valid_true) * 100.0)
        max_err = float(np.max(valid_err))
    else:
        mae = float(np.mean(abs_err))
        rmse = float(np.sqrt(np.mean((vel_pred - vel_true) ** 2)))
        rel_err = float(mae / np.mean(vel_true) * 100.0)
        max_err = float(np.max(abs_err))

    tt_mae = float(np.mean(np.abs(traveltime_pred - traveltime_obs))) * 1000.0
    tt_rmse = float(np.sqrt(np.mean((traveltime_pred - traveltime_obs) ** 2))) * 1000.0
    return {
        "mae": mae,
        "rmse": rmse,
        "rel_err": rel_err,
        "max_err": max_err,
        "tt_mae_ms": tt_mae,
        "tt_rmse_ms": tt_rmse,
    }


# ==============================================================================
# 2. Visualisasi Perbandingan 3x3 Panel (Model, Error, Profil 1D, & Raypath)
# ==============================================================================
def plot_scenario_comparison(scenario: Dict[str, str], out_dir: str) -> str:
    """
    Membuat gambar komparasi 3x3 panel untuk satu skenario model:
      Baris 1 : (a) Ground Truth  | (b) FMM Inverted      | (c) PINN Inverted
      Baris 2 : (d) Profil 1D     | (e) FMM Abs Error     | (f) PINN Abs Error
      Baris 3 : (g) Metrik Ringkas| (h) FMM Ray Coverage  | (i) PINN Ray Coverage
    """
    data_dir = scenario["data_dir"]
    fmm_dir = scenario["fmm_dir"]
    pinn_dir = scenario["pinn_dir"]

    vel_true = np.load(os.path.join(data_dir, "vel_model.npy"))
    vel_fmm = np.load(os.path.join(fmm_dir, "vel_inv.npy"))
    vel_pinn = np.load(os.path.join(pinn_dir, "vel_inv.npy"))
    ray_fmm = np.load(os.path.join(fmm_dir, "ray_density.npy"))
    ray_pinn = np.load(os.path.join(pinn_dir, "ray_density.npy"))
    sources_zx = np.load(os.path.join(data_dir, "sources_zx.npy"))
    receivers_zx = np.load(os.path.join(data_dir, "receivers_zx.npy"))

    err_fmm = np.abs(vel_fmm - vel_true)
    err_pinn = np.abs(vel_pinn - vel_true)

    is_regional = is_regional_surface_dataset(data_dir)
    overlays = load_regional_overlays(data_dir) if is_regional else None

    if is_regional and overlays is not None:
        rmask = overlays["region_mask"]
        mae_fmm = float(np.mean(err_fmm[rmask]))
        mae_pinn = float(np.mean(err_pinn[rmask]))
        rmse_fmm = float(np.sqrt(np.mean((vel_fmm[rmask] - vel_true[rmask]) ** 2)))
        rmse_pinn = float(np.sqrt(np.mean((vel_pinn[rmask] - vel_true[rmask]) ** 2)))
        err_max = max(0.35, float(np.percentile(err_fmm[rmask], 98)))
    else:
        mae_fmm = float(np.mean(err_fmm))
        mae_pinn = float(np.mean(err_pinn))
        rmse_fmm = float(np.sqrt(np.mean((vel_fmm - vel_true) ** 2)))
        rmse_pinn = float(np.sqrt(np.mean((vel_pinn - vel_true) ** 2)))
        err_max = max(0.35, float(np.percentile(err_fmm, 98)))

    vmin = float(vel_true.min())
    vmax = float(vel_true.max())
    log_ray_fmm = np.log10(ray_fmm + 1e-3)
    log_ray_pinn = np.log10(ray_pinn + 1e-3)
    ray_min = float(min(np.percentile(log_ray_fmm, 2), np.percentile(log_ray_pinn, 2)))
    ray_max = float(max(np.max(log_ray_fmm), np.max(log_ray_pinn)))

    # Tipografi modern minimalis (tanpa em-dash, tanpa banner berlebih, font bersih)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.75,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#1F1F1F",
    })

    color_fmm = "#2B6CB0"   # Clean Slate Blue
    color_pinn = "#D64545"  # Clean Coral Red
    color_true = "#1A1A1A"  # Charcoal

    fig, axes = plt.subplots(3, 3, figsize=(17.6, 14.6), facecolor="white")
    fig.suptitle(
        scenario["name"],
        fontsize=14.5,
        fontweight="semibold",
        color="#1A1A1A",
        y=0.975,
    )

    def _style_colorbar(cb, label):
        cb.set_label(label, fontsize=9.2, color="#333333", labelpad=5)
        cb.ax.tick_params(labelsize=8.5, width=0.6, length=3.0, color="#444444")
        cb.outline.set_linewidth(0.6)
        cb.outline.set_edgecolor("#444444")

    def _plot_2d(ax, field, title, c_min, c_max, cmap_name, cbar_label, use_hs=True, show_leg=False):
        if is_regional and overlays is not None:
            sm = render_regional_panel(ax, field, overlays, title, c_min, c_max, cmap_name, use_hillshade=use_hs)
            cb = plt.colorbar(sm, ax=ax, fraction=0.042, pad=0.032)
            _style_colorbar(cb, cbar_label)
        else:
            im = ax.imshow(field, extent=[0, 1, 1, 0], cmap=cmap_name, vmin=c_min, vmax=c_max, interpolation="bilinear")
            ax.set_title(title, fontsize=10.5, fontweight="semibold", pad=9, color="#1F1F1F")
            ax.set_xlabel("Offset (km)", fontsize=9.5, labelpad=4)
            ax.set_ylabel("Depth (km)", fontsize=9.5, labelpad=4)
            ax.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
            cb = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.032)
            _style_colorbar(cb, cbar_label)
        overlay_sensors_on_ax(
            ax, sources_zx[:, 0], sources_zx[:, 1], receivers_zx[:, 0], receivers_zx[:, 1],
            is_regional=is_regional, show_legend=show_leg,
        )

    # Baris 1: Penampang Kecepatan 2D
    _plot_2d(axes[0, 0], vel_true, "(a) Ground Truth", vmin, vmax, "turbo", "Velocity (km/s)", True, True)
    _plot_2d(axes[0, 1], vel_fmm, f"(b) Inversion (FMM), MAE = {mae_fmm:.3f} km/s", vmin, vmax, "turbo", "Velocity (km/s)", True, False)
    _plot_2d(axes[0, 2], vel_pinn, f"(c) PINN, MAE = {mae_pinn:.3f} km/s", vmin, vmax, "turbo", "Velocity (km/s)", True, False)

    # Baris 2: Profil Kecepatan 1D & Galat Absolut
    grid_nz, grid_nx = vel_true.shape
    ix_1, ix_2 = int(0.35 * (grid_nx - 1)), int(0.70 * (grid_nx - 1))
    ax_p = axes[1, 0]
    ax_p.set_facecolor("white")
    if is_regional and overlays is not None:
        lats = np.linspace(REGIONAL_LAT_MAX, REGIONAL_LAT_MIN, grid_nz)
        m1, m2 = overlays["region_mask"][:, ix_1], overlays["region_mask"][:, ix_2]
        ax_p.plot(np.where(m1, vel_true[:, ix_1], np.nan), lats, color=color_true, linestyle="-", linewidth=2.0, label="True (100.9°E)")
        ax_p.plot(np.where(m1, vel_fmm[:, ix_1], np.nan), lats, color=color_fmm, linestyle="--", linewidth=1.8, label="Inversion (FMM) 100.9°E")
        ax_p.plot(np.where(m1, vel_pinn[:, ix_1], np.nan), lats, color=color_pinn, linestyle="-.", linewidth=1.8, label="PINN 100.9°E")
        ax_p.plot(np.where(m2, vel_true[:, ix_2], np.nan), lats, color="#888888", linestyle="-", linewidth=1.3, alpha=0.65, label="True (105.8°E)")
        ax_p.plot(np.where(m2, vel_fmm[:, ix_2], np.nan), lats, color=color_fmm, linestyle=":", linewidth=1.5, alpha=0.8, label="Inversion (FMM) 105.8°E")
        ax_p.plot(np.where(m2, vel_pinn[:, ix_2], np.nan), lats, color=color_pinn, linestyle=":", linewidth=1.5, alpha=0.8, label="PINN 105.8°E")
        ax_p.set_ylabel("Latitude (°N)", fontsize=9.5)
    else:
        z_grid = np.linspace(0.0, 1.0, grid_nz)
        ax_p.plot(vel_true[:, ix_1], z_grid, color=color_true, linestyle="-", linewidth=2.0, label="True (x=0.35)")
        ax_p.plot(vel_fmm[:, ix_1], z_grid, color=color_fmm, linestyle="--", linewidth=1.8, label="Inversion (FMM) x=0.35")
        ax_p.plot(vel_pinn[:, ix_1], z_grid, color=color_pinn, linestyle="-.", linewidth=1.8, label="PINN x=0.35")
        ax_p.plot(vel_true[:, ix_2], z_grid, color="#888888", linestyle="-", linewidth=1.3, alpha=0.65, label="True (x=0.70)")
        ax_p.plot(vel_fmm[:, ix_2], z_grid, color=color_fmm, linestyle=":", linewidth=1.5, alpha=0.8, label="Inversion (FMM) x=0.70")
        ax_p.plot(vel_pinn[:, ix_2], z_grid, color=color_pinn, linestyle=":", linewidth=1.5, alpha=0.8, label="PINN x=0.70")
        ax_p.invert_yaxis()
        ax_p.set_ylabel("Depth (km)", fontsize=9.5)
    ax_p.set_title("(d) 1D Velocity Profiles", fontsize=10.5, fontweight="semibold", pad=9, color="#1F1F1F")
    ax_p.set_xlabel("Velocity (km/s)", fontsize=9.5)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#BDBDBD")
    ax_p.set_axisbelow(True)
    ax_p.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
    ax_p.legend(loc="lower left", fontsize=7.4, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")

    _plot_2d(axes[1, 1], err_fmm, f"(e) Inversion (FMM) Error, RMSE = {rmse_fmm:.3f} km/s", 0.0, err_max, "magma", "Abs Error (km/s)", False, False)
    _plot_2d(axes[1, 2], err_pinn, f"(f) PINN Error, RMSE = {rmse_pinn:.3f} km/s", 0.0, err_max, "magma", "Abs Error (km/s)", False, False)

    # Baris 3: Metrik Ringkas & Raypath Coverage
    ax_bar = axes[2, 0]
    ax_bar.set_facecolor("white")
    metrics_labels = ["MAE", "RMSE"]
    x_pos = np.arange(len(metrics_labels))
    bar_w = 0.34
    fmm_vals = [mae_fmm * 1000.0, rmse_fmm * 1000.0]
    pinn_vals = [mae_pinn * 1000.0, rmse_pinn * 1000.0]
    imp_pcts = [
        (mae_fmm - mae_pinn) / mae_fmm * 100.0,
        (rmse_fmm - rmse_pinn) / rmse_fmm * 100.0,
    ]
    b_f = ax_bar.bar(x_pos - bar_w / 2, fmm_vals, bar_w, label="Inversion (FMM)", color=color_fmm, edgecolor="none", zorder=3)
    b_p = ax_bar.bar(x_pos + bar_w / 2, pinn_vals, bar_w, label="PINN", color=color_pinn, edgecolor="none", zorder=3)

    max_h = max(fmm_vals + pinn_vals)
    ax_bar.set_ylim(0, max_h * 1.25)
    for bar in b_f:
        h = bar.get_height()
        ax_bar.annotate(
            f"{h:.1f}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            color="#222222",
        )
    for bar, imp in zip(b_p, imp_pcts):
        h = bar.get_height()
        sign_txt = f"-{imp:.1f}%" if imp >= 0 else f"+{abs(imp):.1f}%"
        ax_bar.annotate(
            f"{h:.1f}\n({sign_txt})",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#A62B2B" if imp >= 0 else "#444444",
        )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(metrics_labels, fontsize=9.8)
    ax_bar.set_ylabel("Error (m/s)", fontsize=9.5)
    ax_bar.set_title("(g) Error Metrics", fontsize=10.5, fontweight="semibold", pad=9, color="#1F1F1F")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5, color="#BDBDBD", zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(labelsize=8.8, direction="out", width=0.7, length=3.0)
    ax_bar.legend(loc="upper left", fontsize=8.8, frameon=False)

    _plot_2d(axes[2, 1], log_ray_fmm, "(h) Inversion (FMM) Ray Coverage", ray_min, ray_max, "inferno", r"$\log_{10}(\mathrm{DWS})$", False, False)
    _plot_2d(axes[2, 2], log_ray_pinn, "(i) PINN Ray Coverage", ray_min, ray_max, "inferno", r"$\log_{10}(\mathrm{DWS})$", False, False)

    plt.subplots_adjust(left=0.055, right=0.965, top=0.925, bottom=0.048, wspace=0.28, hspace=0.30)
    out_fig = os.path.join(out_dir, f"compare_{scenario['slug']}.png")
    fig.savefig(out_fig, dpi=300, bbox_inches="tight", pad_inches=0.20, facecolor="white")
    plt.close(fig)
    return out_fig


# ==============================================================================
# 3. Titik Masuk Utama (CLI Entry Point)
# ==============================================================================
def main() -> None:
    os.makedirs(COMPARISON_OUTPUT_DIR, exist_ok=True)
    summary_rows = []

    print("=" * 88)
    print("KOMPARASI HASIL INVERSI TOMOGRAFI SEISMIK: FMM (pyGIMLi) vs PINN")
    print("=" * 88)

    for scenario in SCENARIOS:
        fmm_dir = scenario["fmm_dir"]
        pinn_dir = scenario["pinn_dir"]
        data_dir = scenario["data_dir"]

        if not (os.path.exists(os.path.join(fmm_dir, "vel_inv.npy")) and os.path.exists(os.path.join(pinn_dir, "vel_inv.npy"))):
            print(f"[SKIP] {scenario['name']} karena hasil FMM/PINN belum lengkap.")
            continue

        vel_true = np.load(os.path.join(data_dir, "vel_model.npy"))
        T_obs = np.load(os.path.join(data_dir, "T_data.npy"))

        vel_fmm = np.load(os.path.join(fmm_dir, "vel_inv.npy"))
        T_fmm = np.load(os.path.join(fmm_dir, "T_pred.npy"))
        rt_fmm = parse_runtime_from_report(os.path.join(fmm_dir, "inversion_report.txt"))

        vel_pinn = np.load(os.path.join(pinn_dir, "vel_inv.npy"))
        T_pinn = np.load(os.path.join(pinn_dir, "T_pred.npy"))
        rt_pinn = parse_runtime_from_report(os.path.join(pinn_dir, "inversion_report.txt"))

        m_fmm = evaluate_metrics(vel_fmm, vel_true, T_fmm, T_obs, data_dir)
        m_pinn = evaluate_metrics(vel_pinn, vel_true, T_pinn, T_obs, data_dir)
        fig_path = plot_scenario_comparison(scenario, COMPARISON_OUTPUT_DIR)

        imp_mae = (m_fmm["mae"] - m_pinn["mae"]) / m_fmm["mae"] * 100.0
        imp_rmse = (m_fmm["rmse"] - m_pinn["rmse"]) / m_fmm["rmse"] * 100.0

        fmm_iter_str = parse_iter_info_from_report(os.path.join(fmm_dir, "inversion_report.txt"), is_pinn=False)
        pinn_iter_str = parse_iter_info_from_report(os.path.join(pinn_dir, "inversion_report.txt"), is_pinn=True)

        summary_rows.append({
            "sc": scenario,
            "fmm": m_fmm,
            "pinn": m_pinn,
            "rt_fmm": rt_fmm,
            "rt_pinn": rt_pinn,
            "iter_fmm": fmm_iter_str,
            "iter_pinn": pinn_iter_str,
            "imp_mae": imp_mae,
            "imp_rmse": imp_rmse,
            "fig_path": fig_path,
        })

        print(f"\n[{scenario['name']}]")
        print(f"  - FMM  ({fmm_iter_str}): MAE = {m_fmm['mae']:.4f} km/s ({m_fmm['rel_err']:.2f}%) | RMSE = {m_fmm['rmse']:.4f} km/s | TT MAE = {m_fmm['tt_mae_ms']:.2f} ms | Waktu = {rt_fmm:.1f}s")
        print(f"  - PINN ({pinn_iter_str}): MAE = {m_pinn['mae']:.4f} km/s ({m_pinn['rel_err']:.2f}%) | RMSE = {m_pinn['rmse']:.4f} km/s | TT MAE = {m_pinn['tt_mae_ms']:.2f} ms | Waktu = {rt_pinn:.1f}s")
        print(f"  -> Selisih Error PINN vs FMM: MAE {imp_mae:+.1f}% | RMSE {imp_rmse:+.1f}%")

    if not summary_rows:
        return

    # Bar chart ringkasan MAE & RMSE seluruh 4 model (minimalis modern)
    labels = [r["sc"]["short_name"] for r in summary_rows]
    fmm_maes = [r["fmm"]["mae"] * 1000.0 for r in summary_rows]
    pinn_maes = [r["pinn"]["mae"] * 1000.0 for r in summary_rows]
    fmm_rmses = [r["fmm"]["rmse"] * 1000.0 for r in summary_rows]
    pinn_rmses = [r["pinn"]["rmse"] * 1000.0 for r in summary_rows]
    imp_maes = [r["imp_mae"] for r in summary_rows]
    imp_rmses = [r["imp_rmse"] for r in summary_rows]

    color_fmm = "#2B6CB0"
    color_pinn = "#D64545"

    x_idx = np.arange(len(labels))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), facecolor="white")
    fig.suptitle(
        "Inversion (FMM) vs PINN Velocity Error Across Models",
        fontsize=13.5,
        fontweight="semibold",
        color="#1A1A1A",
        y=0.98,
    )

    configs = [
        (axes[0], fmm_maes, pinn_maes, imp_maes, "MAE (m/s)", "(a) Mean Absolute Error"),
        (axes[1], fmm_rmses, pinn_rmses, imp_rmses, "RMSE (m/s)", "(b) Root Mean Square Error"),
    ]
    for ax, fv, pv, imps, ylabel, title in configs:
        ax.set_facecolor("white")
        bf = ax.bar(x_idx - width / 2, fv, width, label="Inversion (FMM)", color=color_fmm, edgecolor="none", zorder=3)
        bp = ax.bar(x_idx + width / 2, pv, width, label="PINN", color=color_pinn, edgecolor="none", zorder=3)
        ax.set_ylim(0, max(fv + pv) * 1.24)
        ax.set_ylabel(ylabel, fontsize=10.0)
        ax.set_title(title, fontsize=11.0, fontweight="semibold", pad=9, color="#1F1F1F")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5, color="#BDBDBD", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9.0, direction="out", width=0.7, length=3.0)
        ax.legend(loc="upper left", fontsize=9.2, frameon=False)

        for bar in bf:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.8, color="#222222")
        for bar, imp in zip(bp, imps):
            h = bar.get_height()
            tag = f"-{imp:.1f}%" if imp >= 0 else f"+{abs(imp):.1f}%"
            ax.annotate(f"{h:.1f}\n({tag})", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.3, color="#A62B2B" if imp >= 0 else "#444444")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(COMPARISON_OUTPUT_DIR, "summary_bar_chart_fmm_vs_pinn.png"), dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)

    # Tulis ringkasan Markdown
    md_path = os.path.join(COMPARISON_OUTPUT_DIR, "RINGKASAN_KOMPARASI_FMM_VS_PINN.md")
    with open(md_path, "w", encoding="utf-8") as file:
        file.write("# Laporan Komparasi Kinerja Inversi Tomografi Seismik: FMM (`pyGIMLi`) vs `PINN`\n\n")
        file.write(
            "> **Protokol Komparasi Apple-to-Apple:**\n"
            "> - **Forward Modeling Sintetik & FMM:** Fast Marching Method (FMM) menggunakan library `scikit-fmm` (`skfmm`).\n"
            "> - **Inversi Konvensional:** Solver Gauss-Newton & regularisasi menggunakan library `pyGIMLi` (`pg.frameworks.Inversion`).\n"
            "> - **Model 1 s.d. Model 4 (Cross-hole + Geofon Permukaan):** 51 titik sumber di sumur kiri ($x=0{,}0\\text{ km}$), 51 geofon sumur kanan ($x=1{,}0\\text{ km}$), dan 51 geofon permukaan atas ($z=0{,}0\\text{ km}$).\n\n"
        )
        file.write(
            "| Skenario Model | Metode | Iterasi / Epoch | MAE Kecepatan (km/s) | RMSE Kecepatan (km/s) | "
            "Relative Error (%) | Traveltime MAE (ms) | Waktu (s) | Reduksi MAE PINN vs FMM |\n"
        )
        file.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for row in summary_rows:
            name = row["sc"]["short_name"]
            mf, mp = row["fmm"], row["pinn"]
            file.write(
                f"| **{name}** | FMM (`pyGIMLi`) | {row['iter_fmm']} | {mf['mae']:.4f} ({mf['mae'] * 1000:.1f} m/s) | "
                f"{mf['rmse']:.4f} | {mf['rel_err']:.2f}% | {mf['tt_mae_ms']:.2f} ms | {row['rt_fmm']:.1f} s | - |\n"
            )
            file.write(
                f"| **{name}** | **PINN** | **{row['iter_pinn']}** | **{mp['mae']:.4f} ({mp['mae'] * 1000:.1f} m/s)** | "
                f"**{mp['rmse']:.4f}** | **{mp['rel_err']:.2f}%** | **{mp['tt_mae_ms']:.2f} ms** | "
                f"{row['rt_pinn']:.1f} s | **{row['imp_mae']:+.1f}%** |\n"
            )

    print("\n" + "=" * 88)
    print(f"[SUKSES] Seluruh plot 3x3 (termasuk Raypath Coverage) & tabel disimpan di: {os.path.abspath(COMPARISON_OUTPUT_DIR)}")
    print("=" * 88)


if __name__ == "__main__":
    main()
