"""
Pembangkit Data Sintetik — Model 1: Flat Horizontal Layers
==========================================================
Direktori : generate_model_all/model_1_flat_layers/
Deskripsi :
  Model geologi berlapis datar horizontal murni tanpa anomali lokal.
  Kecepatan meningkat secara gradasional dari ~1.80 km/s di permukaan
  hingga ~4.00 km/s pada kedalaman 1.0 km.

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


def create_flat_layers_velocity(
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
) -> np.ndarray:
    """Membangun model kecepatan berlapis datar horizontal yang halus."""
    depth_z = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    offset_x = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    grid_z, _ = np.meshgrid(depth_z, offset_x, indexing="ij")

    velocity = 1.80 + 2.20 * grid_z + 0.25 * np.sin(2.5 * np.pi * grid_z)
    velocity = gaussian_filter(velocity, sigma=3.0)
    return np.clip(velocity, 1.60, 4.20)


def run_model_1(
    output_dir: str = BASE_DIR,
    grid_nz: int = DEFAULT_GRID_NZ,
    grid_nx: int = DEFAULT_GRID_NX,
    num_sources: int = DEFAULT_NUM_SOURCES,
    num_well_receivers: int = DEFAULT_NUM_WELL_RECEIVERS,
    num_surface_receivers: int = DEFAULT_NUM_SURFACE_RECEIVERS,
) -> None:
    """Menjalankan pembangkitan model, simulasi FMM, dan penyimpanan visualisasi Model 1."""
    velocity_2d = create_flat_layers_velocity(grid_nz=grid_nz, grid_nx=grid_nx)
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
        model_title="Model 1 (Flat Horizontal Layers)",
        model_description="Model lapisan geologi datar horizontal murni tanpa anomali lokal.",
        velocity_2d=velocity_2d,
        traveltime_fields=traveltime_fields,
        observed_traveltimes=observed_traveltimes,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
    )
    print(f"[Model 1 Selesai] FMM ({len(source_z)} src, {len(receiver_z)} rec) dalam {elapsed_sec:.2f}s -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Model 1: Flat Layers (FMM)")
    parser.add_argument("--output-dir", type=str, default=BASE_DIR)
    parser.add_argument("--nz", type=int, default=DEFAULT_GRID_NZ)
    parser.add_argument("--nx", type=int, default=DEFAULT_GRID_NX)
    parser.add_argument("--n-sources", type=int, default=DEFAULT_NUM_SOURCES)
    parser.add_argument("--n-well-receivers", type=int, default=DEFAULT_NUM_WELL_RECEIVERS)
    parser.add_argument("--n-surface-receivers", type=int, default=DEFAULT_NUM_SURFACE_RECEIVERS)
    args = parser.parse_args()

    run_model_1(
        output_dir=args.output_dir,
        grid_nz=args.nz,
        grid_nx=args.nx,
        num_sources=args.n_sources,
        num_well_receivers=args.n_well_receivers,
        num_surface_receivers=args.n_surface_receivers,
    )


if __name__ == "__main__":
    main()
