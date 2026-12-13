"""
Konfigurasi Terpusat Proyek Tomografi Seismik: FMM (pyGIMLi) vs PINN
========================================================================
File ini menjadi satu-satunya sumber kebenaran (Single Source of Truth) untuk:
  1. Konstanta domain model dan ukuran grid (101 x 101 node).
  2. Konfigurasi akuisisi standar (51 source, 51 receiver kanan, 51 receiver atas).
  3. Daftar 5 skenario model geologi beserta jalur folder input/output yang seragam.
"""

import os
from typing import Dict, List


# ==============================================================================
# 1. Konstanta Domain & Grid Model
# ==============================================================================
DOMAIN_Z_MIN = 0.0  # Kedalaman minimum (km)
DOMAIN_Z_MAX = 1.0  # Kedalaman maksimum (km)
DOMAIN_X_MIN = 0.0  # Offset horizontal minimum (km)
DOMAIN_X_MAX = 1.0  # Offset horizontal maksimum (km)

DEFAULT_GRID_NZ = 101  # Jumlah titik node vertikal (spasi dz = 0.01 km = 10 m)
DEFAULT_GRID_NX = 101  # Jumlah titik node horizontal (spasi dx = 0.01 km = 10 m)

# Koordinat geografis khusus Model 5 (NE Tibetan Plateau / ChinArray II)
REGIONAL_LON_MIN = 96.0
REGIONAL_LON_MAX = 110.0
REGIONAL_LAT_MIN = 31.0
REGIONAL_LAT_MAX = 43.0


# ==============================================================================
# 2. Konfigurasi Geometri Akuisisi Standar (Model 1 s.d. Model 4)
# ==============================================================================
DEFAULT_NUM_SOURCES = 51            # 51 titik sumber di sumur kiri (x = 0.0 km)
DEFAULT_NUM_WELL_RECEIVERS = 51     # 51 geofon di sumur kanan (x = 1.0 km)
DEFAULT_NUM_SURFACE_RECEIVERS = 51  # 51 geofon di permukaan atas (z = 0.0 km)


# ==============================================================================
# 3. Daftar 4 Skenario Model Geologi dengan Penamaan Folder Seragam
# ==============================================================================
SCENARIOS: List[Dict[str, str]] = [
    {
        "id": "1",
        "slug": "model_1_flat_layers",
        "name": "Model 1: Flat Horizontal Layers",
        "short_name": "M1: Flat Layers",
        "script_path": os.path.join("generate_model_all", "model_1_flat_layers", "generate_model_1.py"),
        "data_dir": os.path.join("generate_model_all", "model_1_flat_layers"),
        "fmm_dir": os.path.join("fmm_all", "model_1_flat_layers"),
        "pinn_dir": os.path.join("pinn_all", "model_1_flat_layers"),
    },
    {
        "id": "2",
        "slug": "model_2_dipping_layers",
        "name": "Model 2: Dipping Layers (15° Dip)",
        "short_name": "M2: Dipping Layers",
        "script_path": os.path.join("generate_model_all", "model_2_dipping_layers", "generate_model_2.py"),
        "data_dir": os.path.join("generate_model_all", "model_2_dipping_layers"),
        "fmm_dir": os.path.join("fmm_all", "model_2_dipping_layers"),
        "pinn_dir": os.path.join("pinn_all", "model_2_dipping_layers"),
    },
    {
        "id": "3",
        "slug": "model_3_salt_model",
        "name": "Model 3: Salt Velocity Model (Xiang et al., 2026)",
        "short_name": "M3: Salt Model",
        "script_path": os.path.join("generate_model_all", "model_3_salt_model", "generate_model_3.py"),
        "data_dir": os.path.join("generate_model_all", "model_3_salt_model"),
        "fmm_dir": os.path.join("fmm_all", "model_3_salt_model"),
        "pinn_dir": os.path.join("pinn_all", "model_3_salt_model"),
    },
    {
        "id": "4",
        "slug": "model_4_overthrust_fault",
        "name": "Model 4: Overthrust Fault Model (Gou et al., 2023)",
        "short_name": "M4: Overthrust Fault",
        "script_path": os.path.join("generate_model_all", "model_4_overthrust_fault", "generate_model_4.py"),
        "data_dir": os.path.join("generate_model_all", "model_4_overthrust_fault"),
        "fmm_dir": os.path.join("fmm_all", "model_4_overthrust_fault"),
        "pinn_dir": os.path.join("pinn_all", "model_4_overthrust_fault"),
    },
]

COMPARISON_OUTPUT_DIR = "comparison_fmm_vs_pinn"


def get_scenario_by_id(model_id: str) -> Dict[str, str]:
    """Mengambil dictionary konfigurasi skenario berdasarkan ID ('1' s.d. '4')."""
    for scenario in SCENARIOS:
        if scenario["id"] == str(model_id):
            return scenario
    raise ValueError(f"Model ID '{model_id}' tidak dikenali. Pilih '1' sampai '4'.")


def is_regional_surface_dataset(data_dir: str) -> bool:
    """Memeriksa apakah folder data merupakan skenario peta regional (Model 5)."""
    required_files = ("region_mask.npy", "mask_hr.npy", "fault_hr.npy", "hillshade_hr.npy")
    return all(os.path.exists(os.path.join(data_dir, fname)) for fname in required_files)
