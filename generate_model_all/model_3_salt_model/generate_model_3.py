"""
Pembangkit Data Sintetik — Model 3: Salt Velocity Model (Adopsi Xiang et al., 2026 Fig. 6a)
===========================================================================================
Direktori : generate_model_all/model_3_salt_model/
Deskripsi :
  Model kecepatan 2D berlapis sedimen bergelombang halus (2.50–3.45 km/s) dengan
  intrusi tubuh garam (salt body) berkecepatan tinggi tajam (4.50 km/s) berbentuk
  kubah ganda (double-peaked salt dome) yang mengadopsi geometri Salt Velocity Model
  pada Figure 6(a) Xiang et al. (2026) / SEG-EAGE 3D Salt Model pada domain standar
  1.0 x 1.0 km (101 x 101 node).

Konfigurasi Akuisisi & Forward Modeling:
  - Forward Solver : Fast Marching Method (FMM - Library `scikit-fmm`)
  - Geometri       : 51 Source (x=0 km), 51 Receiver Kanan (x=1 km), 51 Receiver Atas (z=0 km)
"""

import os
import sys
import time
import argparse
import numpy as np
from scipy.interpolate import PchipInterpolator

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from project_config import (
    DOMAIN_Z_MIN,
    DOMAIN_Z_MAX,
    DOMAIN_X_MIN,
    DOMAIN_X_MAX,
    DEFAULT_GRID_NZ,
    DEFAULT_GRID_NX,
    DEFAULT_NUM_SOURCES,
    DEFAULT_NUM_WELL_RECEIVERS,
    DEFAULT_NUM_SURFACE_RECEIVERS,
)
from fmm_forward_modelling import create_acquisition_geometry, simulate_all_shots_fmm
from visualization_utils import save_synthetic_dataset_and_plots

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def create_layered_anomaly_velocity(
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
) -> np.ndarray:
    """
    Membangun model kecepatan 2D Salt Velocity Model mengadopsi Figure 6(a)
    Xiang et al. (2026) (potongan 2D SEG/EAGE Salt Model) yang dipetakan ke
    domain standar [DOMAIN_X_MIN, DOMAIN_X_MAX] x [DOMAIN_Z_MIN, DOMAIN_Z_MAX].
    """
    depth_z = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    offset_x = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    grid_z, grid_x = np.meshgrid(depth_z, offset_x, indexing="ij")

    # Koordinat ternormalisasi u = x/X in [0, 1], v = z/Z in [0, 1]
    u = (grid_x - DOMAIN_X_MIN) / (DOMAIN_X_MAX - DOMAIN_X_MIN)
    v = (grid_z - DOMAIN_Z_MIN) / (DOMAIN_Z_MAX - DOMAIN_Z_MIN)
    u_1d = (offset_x - DOMAIN_X_MIN) / (DOMAIN_X_MAX - DOMAIN_X_MIN)

    # 1. Lima batas lapisan sedimen bergelombang halus (seperti kurva hitam Fig. 6a)
    undul = (
        0.014 * np.sin(2.0 * np.pi * 2.5 * u + 0.4)
        + 0.009 * np.sin(2.0 * np.pi * 5.0 * u + 1.2)
    )
    z_if1 = 0.135 + 0.90 * undul
    z_if2 = 0.335 + 1.00 * undul
    z_if3 = 0.465 + 0.95 * undul
    z_if4 = 0.555 + 1.05 * undul
    z_if5 = 0.805 + 0.85 * undul

    # 2. Kecepatan latar 6 lapisan sedimen (2.50 -> 3.45 km/s) sesuai colorbar Fig. 6a & profil Fig. 7
    velocity = np.full_like(grid_z, 2.50, dtype=np.float64)
    velocity = np.where(v >= z_if1, 2.75, velocity)
    velocity = np.where(v >= z_if2, 2.90, velocity)
    velocity = np.where(v >= z_if3, 3.00, velocity)
    velocity = np.where(v >= z_if4, 3.30, velocity)
    velocity = np.where(v >= z_if5, 3.45, velocity)

    # 3. Kontur atas tubuh garam (double-peaked salt dome, Vp = 4.50 km/s) sesuai Fig. 6a Xiang et al. (2026)
    salt_u_ctrl = np.array([0.000, 0.145, 0.250, 0.350, 0.470, 0.560, 0.660, 0.750, 0.820, 0.885, 1.000])
    salt_v_ctrl = np.array([1.150, 1.000, 0.810, 0.700, 0.635, 0.710, 0.865, 0.685, 0.820, 1.000, 1.150])
    salt_top_interp = PchipInterpolator(salt_u_ctrl, salt_v_ctrl)
    salt_top_v = salt_top_interp(u_1d)[np.newaxis, :]

    salt_mask = (u >= 0.145) & (u <= 0.885) & (v >= salt_top_v)
    velocity = np.where(salt_mask, 4.50, velocity)

    return np.clip(velocity, 2.50, 4.50)


def run_model_3(
    output_dir: str = BASE_DIR,
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
    num_sources: int = DEFAULT_NUM_SOURCES,
    num_well_receivers: int = DEFAULT_NUM_WELL_RECEIVERS,
    num_surface_receivers: int = DEFAULT_NUM_SURFACE_RECEIVERS,
) -> None:
    """Menjalankan pembangkitan model, simulasi FMM, dan penyimpanan visualisasi Model 3."""
    velocity_2d = create_layered_anomaly_velocity(grid_nz=grid_nz, grid_nx=grid_nx)
    geometry = create_acquisition_geometry(num_sources, num_well_receivers, num_surface_receivers)

    source_z = geometry["source_z"]
    source_x = geometry["source_x"]
    receiver_z = geometry["all_receiver_z"]
    receiver_x = geometry["all_receiver_x"]

    start_time = time.time()
    traveltime_fields = simulate_all_shots_fmm(
        velocity_2d=velocity_2d,
        source_z_array=source_z,
        source_x_array=source_x,
    )
    elapsed_sec = time.time() - start_time

    spacing_dz = (DOMAIN_Z_MAX - DOMAIN_Z_MIN) / (grid_nz - 1)
    spacing_dx = (DOMAIN_X_MAX - DOMAIN_X_MIN) / (grid_nx - 1)
    observed_traveltimes = np.zeros((len(receiver_z), len(source_z)), dtype=np.float64)
    for rec_idx, (rz, rx) in enumerate(zip(receiver_z, receiver_x)):
        iz = int(np.clip(round((rz - DOMAIN_Z_MIN) / spacing_dz), 0, grid_nz - 1))
        ix = int(np.clip(round((rx - DOMAIN_X_MIN) / spacing_dx), 0, grid_nx - 1))
        observed_traveltimes[rec_idx, :] = traveltime_fields[iz, ix, :]

    save_synthetic_dataset_and_plots(
        output_dir=output_dir,
        model_title="Model 3 (Salt Velocity Model)",
        model_description="Model kecepatan 2D berlapis sedimen (2.50-3.45 km/s) dengan tubuh garam kubah ganda (4.50 km/s) mengadopsi Fig. 6a Xiang et al. (2026).",
        velocity_2d=velocity_2d,
        traveltime_fields=traveltime_fields,
        observed_traveltimes=observed_traveltimes,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
    )
    print(f"[Model 3 Selesai] FMM ({len(source_z)} src, {len(receiver_z)} rec) dalam {elapsed_sec:.2f}s -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Model 3: Layered Anomaly (FMM)")
    parser.add_argument("--output-dir", type=str, default=BASE_DIR)
    parser.add_argument("--nz", type=int, default=DEFAULT_GRID_NZ)
    parser.add_argument("--nx", type=int, default=DEFAULT_GRID_NX)
    parser.add_argument("--n-sources", type=int, default=DEFAULT_NUM_SOURCES)
    parser.add_argument("--n-well-receivers", type=int, default=DEFAULT_NUM_WELL_RECEIVERS)
    parser.add_argument("--n-surface-receivers", type=int, default=DEFAULT_NUM_SURFACE_RECEIVERS)
    args = parser.parse_args()

    run_model_3(
        output_dir=args.output_dir,
        grid_nz=args.nz,
        grid_nx=args.nx,
        num_sources=args.n_sources,
        num_well_receivers=args.n_well_receivers,
        num_surface_receivers=args.n_surface_receivers,
    )


if __name__ == "__main__":
    main()
