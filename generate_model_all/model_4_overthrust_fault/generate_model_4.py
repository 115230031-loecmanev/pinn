"""
Pembangkit Data Sintetik — Model 4: Overthrust Fault Model (Adopsi Gou et al., 2023 Fig. 10a)
=============================================================================================
Direktori : generate_model_all/model_4_overthrust_fault/
Deskripsi :
  Model kecepatan 2D Overthrust (SEG/EAGE Overthrust slice) yang mengadopsi
  Figure 10(a) Gou et al. (2023): perlapisan sedimen datar di sisi kiri yang
  terlipat membentuk antiklin dan terpotong sistem sesar naik (reverse faults &
  converging thrust sheets) di sisi kanan di atas basement berkecepatan tinggi
  (2.00–4.50 km/s) pada domain standar 1.0 x 1.0 km (101 x 101 node).

Konfigurasi Akuisisi & Forward Modeling:
  - Forward Solver : Fast Marching Method (FMM - Library `scikit-fmm`)
  - Geometri       : 51 Source (x=0 km), 51 Receiver Kanan (x=1 km), 51 Receiver Atas (z=0 km)
"""

import os
import sys
import time
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter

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
DEFAULT_FAULT_X_KM = 0.50
DEFAULT_FAULT_THROW_KM = 0.18


def create_vertical_fault_velocity(
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
    fault_x_km: float = DEFAULT_FAULT_X_KM,
    fault_throw_km: float = DEFAULT_FAULT_THROW_KM,
) -> np.ndarray:
    """
    Membangun model kecepatan 2D Overthrust Fault Model (sesar naik & antiklin)
    mengadopsi Figure 10(a) Gou et al. (2023) (potongan 2D SEG/EAGE Overthrust)
    dengan rentang kecepatan terskala 2.00–4.50 km/s pada domain 1.0 x 1.0 km.
    """
    depth_z = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    offset_x = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    grid_z, grid_x = np.meshgrid(depth_z, offset_x, indexing="ij")

    # Koordinat ternormalisasi u = x/X in [0, 1], v = z/Z in [0, 1]
    u = (grid_x - DOMAIN_X_MIN) / (DOMAIN_X_MAX - DOMAIN_X_MIN)
    v = (grid_z - DOMAIN_Z_MIN) / (DOMAIN_Z_MAX - DOMAIN_Z_MIN)

    # 1. Pengangkatan antiklin di separuh kanan (u > 0.45) akibat kompresi sesar naik
    arch_uplift = 0.27 * np.exp(-((u - 0.86) / 0.30) ** 2) * (0.5 * (1.0 + np.tanh((u - 0.46) / 0.08)))
    # Kedalaman stratigrafi efektif (sedimen di atas detachment terlipat naik)
    v_strat = v + arch_uplift

    # 2. Perlapisan sedimen multiskala (mengikuti stratigrafi Fig. 10a Gou et al., 2023)
    velocity = np.full_like(grid_z, 2.00, dtype=np.float64)
    velocity = np.where(v_strat >= 0.05, 2.45, velocity)
    velocity = np.where(v_strat >= 0.16, 2.25, velocity)  # Zona shale kecepatan rendah
    velocity = np.where(v_strat >= 0.25, 2.75, velocity)
    velocity = np.where(v_strat >= 0.34, 3.30, velocity)  # Lapisan tipis penanda 1
    velocity = np.where(v_strat >= 0.38, 2.85, velocity)
    velocity = np.where(v_strat >= 0.43, 3.45, velocity)  # Lapisan tipis penanda 2
    velocity = np.where(v_strat >= 0.46, 2.95, velocity)
    velocity = np.where(v_strat >= 0.54, 3.25, velocity)

    # 3. Sesar naik miring memotong antiklin bagian atas (truncation / fault offset)
    fault_plane_v = 0.68 - 0.82 * (u - 0.50)
    upper_footwall = (u > 0.52) & (v > fault_plane_v) & (v < 0.64)
    # Di bawah bidang sesar utama, stratigrafi tetap relatif datar (tidak terangkat penuh)
    v_flat = v + 0.06 * np.exp(-((u - 0.85) / 0.28) ** 2)
    flat_sed = np.where(v_flat >= 0.54, 3.25, np.where(v_flat >= 0.46, 3.05, 2.90))
    velocity = np.where(upper_footwall, flat_sed, velocity)

    # 4. Lapisan pra-basement kecepatan tinggi (oranye-merah) & zona detachment kuning
    velocity = np.where(v >= 0.64, 4.05, velocity)
    velocity = np.where(v >= 0.72, 3.60, velocity)

    # 5. Dua lembaran sesar naik konvergen (converging reverse thrust wedges) naik dari detachment
    # Thrust utama (bawah-tengah): (u=0.49, v=0.68) -> (u=0.73, v=0.42)
    t1_center = 0.68 - 1.05 * (u - 0.49)
    t1_half_thick = 0.055 * np.clip(1.0 - (u - 0.50) / 0.26, 0.0, 1.0)
    thrust_1_core = (u >= 0.48) & (u <= 0.74) & (np.abs(v - t1_center) <= t1_half_thick)

    # Thrust cabang (splay kanan): (u=0.55, v=0.69) -> (u=0.88, v=0.44)
    t2_center = 0.69 - 0.76 * (u - 0.55)
    t2_half_thick = 0.042 * np.clip(1.0 - (u - 0.56) / 0.34, 0.0, 1.0)
    thrust_2_core = (u >= 0.54) & (u <= 0.88) & (np.abs(v - t2_center) <= t2_half_thick)

    # Selubung detachment kuning tipis di bawah thrust
    thrust_halo = (
        ((u >= 0.48) & (u <= 0.76) & (v > t1_center) & (v <= t1_center + t1_half_thick + 0.03))
        | ((u >= 0.54) & (u <= 0.90) & (v > t2_center) & (v <= t2_center + t2_half_thick + 0.025))
    )
    velocity = np.where(thrust_halo & (v < 0.72), 3.65, velocity)
    velocity = np.where((thrust_1_core | thrust_2_core) & (v < 0.72), 4.05, velocity)

    # 6. Basement kristalin datar berkecepatan tinggi di bagian dasar (v >= 0.77)
    velocity = np.where(v >= 0.77, 4.50, velocity)

    return np.clip(velocity, 2.00, 4.50)


def run_model_4(
    output_dir: str = BASE_DIR,
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
    fault_x_km: float = DEFAULT_FAULT_X_KM,
    fault_throw_km: float = DEFAULT_FAULT_THROW_KM,
    num_sources: int = DEFAULT_NUM_SOURCES,
    num_well_receivers: int = DEFAULT_NUM_WELL_RECEIVERS,
    num_surface_receivers: int = DEFAULT_NUM_SURFACE_RECEIVERS,
) -> None:
    """Menjalankan pembangkitan model, simulasi FMM, dan penyimpanan visualisasi Model 4."""
    velocity_2d = create_vertical_fault_velocity(
        grid_nz=grid_nz, grid_nx=grid_nx, fault_x_km=fault_x_km, fault_throw_km=fault_throw_km
    )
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
        model_title="Model 4 (Overthrust Fault Model)",
        model_description="Model kecepatan 2D Overthrust dengan antiklin & sesar naik konvergen (2.00-4.50 km/s) mengadopsi Fig. 10a Gou et al. (2023).",
        velocity_2d=velocity_2d,
        traveltime_fields=traveltime_fields,
        observed_traveltimes=observed_traveltimes,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
    )
    print(f"[Model 4 Selesai] FMM ({len(source_z)} src, {len(receiver_z)} rec) dalam {elapsed_sec:.2f}s -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Model 4: Vertical Fault (FMM)")
    parser.add_argument("--output-dir", type=str, default=BASE_DIR)
    parser.add_argument("--fault-x", type=float, default=DEFAULT_FAULT_X_KM)
    parser.add_argument("--fault-throw", type=float, default=DEFAULT_FAULT_THROW_KM)
    parser.add_argument("--nz", type=int, default=DEFAULT_GRID_NZ)
    parser.add_argument("--nx", type=int, default=DEFAULT_GRID_NX)
    parser.add_argument("--n-sources", type=int, default=DEFAULT_NUM_SOURCES)
    parser.add_argument("--n-well-receivers", type=int, default=DEFAULT_NUM_WELL_RECEIVERS)
    parser.add_argument("--n-surface-receivers", type=int, default=DEFAULT_NUM_SURFACE_RECEIVERS)
    args = parser.parse_args()

    run_model_4(
        output_dir=args.output_dir,
        grid_nz=args.nz,
        grid_nx=args.nx,
        fault_x_km=args.fault_x,
        fault_throw_km=args.fault_throw,
        num_sources=args.n_sources,
        num_well_receivers=args.n_well_receivers,
        num_surface_receivers=args.n_surface_receivers,
    )


if __name__ == "__main__":
    main()
