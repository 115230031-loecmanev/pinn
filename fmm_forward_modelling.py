"""
Modul Inti Forward Modeling Fast Marching Method (FMM) & Ray Tracing
====================================================================
File ini menyediakan komponen fisika pemodelan ke depan yang dipakai bersama
oleh seluruh script pembangkit data (Model 1 s.d. 5) dan script inversi:

  1. Solver Persamaan Eikonal 2D dengan Fast Marching Method (FMM) berbasis
     library `scikit-fmm` (`skfmm.travel_time`), dilengkapi cadangan algoritma
     FMM Min-Heap (Sethian, 1996).
  2. Penyusunan & pemuatan geometri sensor (source dan receiver).
  3. Penelusuran sinar seismik (Steepest-Descent Ray Tracing) mengikuti arah
     gradien negatif waktu tempuh (-grad T) untuk matriks Jacobian dan peta
     cakupan sinar (Raypath Coverage / DWS) pada FMM maupun PINN.
"""

import os
import heapq
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.sparse as sp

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

try:
    import skfmm
    HAS_SKFMM = True
except ImportError:
    HAS_SKFMM = False


# ==============================================================================
# 1. Solver Persamaan Eikonal 2D: Fast Marching Method (FMM)
# ==============================================================================
def compute_traveltime_fmm_2d(
    velocity_2d: np.ndarray,
    grid_spacing_z: float,
    grid_spacing_x: float,
    source_z_index: int,
    source_x_index: int,
) -> np.ndarray:
    """
    Menghitung medan waktu tempuh gelombang seismik T(z, x) dari satu sumber
    menggunakan Fast Marching Method (FMM) pada persamaan Eikonal 2D:
        |grad T(z, x)|^2 = 1 / v(z, x)^2
    """
    safe_velocity = np.clip(velocity_2d, 0.4, 10.0)

    if HAS_SKFMM:
        level_set_phi = np.ones_like(safe_velocity, dtype=np.float64)
        level_set_phi[source_z_index, source_x_index] = 0.0
        traveltime_field = skfmm.travel_time(
            level_set_phi,
            safe_velocity,
            dx=[grid_spacing_z, grid_spacing_x],
        )
        return np.asarray(traveltime_field, dtype=np.float64)

    return _compute_traveltime_fmm_fallback(
        safe_velocity, grid_spacing_z, grid_spacing_x, source_z_index, source_x_index
    )


def simulate_all_shots_fmm(
    velocity_2d: np.ndarray,
    source_z_array: np.ndarray,
    source_x_val: float = DOMAIN_X_MIN,
    source_x_array: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Menghitung medan waktu tempuh FMM untuk seluruh titik sumber dan
    mengembalikan array 3D berukuran (nz, nx, num_sources).
    """
    grid_nz, grid_nx = velocity_2d.shape
    num_sources = len(source_z_array)
    spacing_dz = (DOMAIN_Z_MAX - DOMAIN_Z_MIN) / (grid_nz - 1)
    spacing_dx = (DOMAIN_X_MAX - DOMAIN_X_MIN) / (grid_nx - 1)

    if source_x_array is None:
        source_x_array = np.full_like(source_z_array, source_x_val, dtype=np.float64)

    traveltime_fields = np.zeros((grid_nz, grid_nx, num_sources), dtype=np.float64)

    for shot_idx, (src_z, src_x) in enumerate(zip(source_z_array, source_x_array)):
        source_iz = int(np.clip(round((float(src_z) - DOMAIN_Z_MIN) / spacing_dz), 0, grid_nz - 1))
        source_ix = int(np.clip(round((float(src_x) - DOMAIN_X_MIN) / spacing_dx), 0, grid_nx - 1))
        traveltime_fields[:, :, shot_idx] = compute_traveltime_fmm_2d(
            velocity_2d=velocity_2d,
            grid_spacing_z=spacing_dz,
            grid_spacing_x=spacing_dx,
            source_z_index=source_iz,
            source_x_index=source_ix,
        )

    return traveltime_fields


def _compute_traveltime_fmm_fallback(
    velocity_2d: np.ndarray,
    dz: float,
    dx: float,
    source_iz: int,
    source_ix: int,
) -> np.ndarray:
    """Algoritma cadangan FMM (Sethian, 1996) berbasis skema upwind & Min-Heap."""
    nz, nx = velocity_2d.shape
    slowness_2d = 1.0 / velocity_2d
    traveltime = np.full((nz, nx), np.inf, dtype=np.float64)
    node_state = np.zeros((nz, nx), dtype=np.int8)  # 0: Far, 1: Narrow Band, 2: Alive

    traveltime[source_iz, source_ix] = 0.0
    node_state[source_iz, source_ix] = 1
    narrow_band_heap = [(0.0, source_iz, source_ix)]

    inv_dz2 = 1.0 / (dz * dz)
    inv_dx2 = 1.0 / (dx * dx)

    while narrow_band_heap:
        _, iz, ix = heapq.heappop(narrow_band_heap)
        if node_state[iz, ix] == 2:
            continue
        node_state[iz, ix] = 2

        for next_iz, next_ix in ((iz - 1, ix), (iz + 1, ix), (iz, ix - 1), (iz, ix + 1)):
            if not (0 <= next_iz < nz and 0 <= next_ix < nx):
                continue
            if node_state[next_iz, next_ix] == 2:
                continue

            tz_neighbor = min(
                traveltime[next_iz - 1, next_ix] if (next_iz > 0 and node_state[next_iz - 1, next_ix] == 2) else np.inf,
                traveltime[next_iz + 1, next_ix] if (next_iz < nz - 1 and node_state[next_iz + 1, next_ix] == 2) else np.inf,
            )
            tx_neighbor = min(
                traveltime[next_iz, next_ix - 1] if (next_ix > 0 and node_state[next_iz, next_ix - 1] == 2) else np.inf,
                traveltime[next_iz, next_ix + 1] if (next_ix < nx - 1 and node_state[next_iz, next_ix + 1] == 2) else np.inf,
            )

            new_time = _solve_upwind_quadratic(
                tz_neighbor, tx_neighbor, slowness_2d[next_iz, next_ix], dz, dx, inv_dz2, inv_dx2
            )

            if new_time < traveltime[next_iz, next_ix]:
                traveltime[next_iz, next_ix] = new_time
                node_state[next_iz, next_ix] = 1
                heapq.heappush(narrow_band_heap, (new_time, next_iz, next_ix))

    return traveltime


def _solve_upwind_quadratic(
    tz: float,
    tx: float,
    slowness: float,
    dz: float,
    dx: float,
    inv_dz2: float,
    inv_dx2: float,
) -> float:
    """Menyelesaikan persamaan kuadrat lokal skema upwind Eikonal."""
    if tz == np.inf:
        return tx + slowness * dx
    if tx == np.inf:
        return tz + slowness * dz
    if abs(tz - tx) >= slowness * max(dz, dx):
        return (tz + slowness * dz) if (tz < tx) else (tx + slowness * dx)

    coeff_a = inv_dz2 + inv_dx2
    coeff_b = -2.0 * (tz * inv_dz2 + tx * inv_dx2)
    coeff_c = (tz * tz) * inv_dz2 + (tx * tx) * inv_dx2 - (slowness * slowness)
    discriminant = max(0.0, coeff_b * coeff_b - 4.0 * coeff_a * coeff_c)
    return (-coeff_b + np.sqrt(discriminant)) / (2.0 * coeff_a)


# ==============================================================================
# 2. Penyusunan & Pemuatan Geometri Sensor (Source & Receiver)
# ==============================================================================
def create_acquisition_geometry(
    num_sources: int = DEFAULT_NUM_SOURCES,
    num_well_receivers: int = DEFAULT_NUM_WELL_RECEIVERS,
    num_surface_receivers: int = DEFAULT_NUM_SURFACE_RECEIVERS,
) -> Dict[str, np.ndarray]:
    """
    Menyusun geometri standar untuk Model 1 s.d. Model 4:
      - 51 Sumber di sumur kiri (x = 0.0 km)
      - 51 Receiver di sumur kanan (x = 1.0 km)
      - 51 Receiver di permukaan atas (z = 0.0 km)
    """
    source_z = np.round(np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, num_sources), 4)
    source_x = np.full_like(source_z, DOMAIN_X_MIN)

    well_receiver_z = np.round(np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, num_well_receivers), 4)
    well_receiver_x = np.full_like(well_receiver_z, DOMAIN_X_MAX)

    surface_receiver_x = np.round(np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, num_surface_receivers), 4)
    surface_receiver_z = np.full_like(surface_receiver_x, DOMAIN_Z_MIN)

    return {
        "source_z": source_z,
        "source_x": source_x,
        "well_receiver_z": well_receiver_z,
        "well_receiver_x": well_receiver_x,
        "surface_receiver_z": surface_receiver_z,
        "surface_receiver_x": surface_receiver_x,
        "all_receiver_z": np.concatenate([well_receiver_z, surface_receiver_z]),
        "all_receiver_x": np.concatenate([well_receiver_x, surface_receiver_x]),
    }


def build_receiver_grid_indices(
    nz: int = DEFAULT_GRID_NZ,
    nx: int = DEFAULT_GRID_NX,
    num_well_receivers: int = DEFAULT_NUM_WELL_RECEIVERS,
    num_surface_receivers: int = DEFAULT_NUM_SURFACE_RECEIVERS,
    data_dir: Optional[str] = None,
) -> List[Tuple[int, int]]:
    """
    Mengembalikan daftar indeks grid (iz, ix) seluruh stasiun penerima.
    Jika `data_dir` memuat `receivers_zx.npy` (misal Model 5 peta ChinArray II),
    indeks dibaca langsung dari file tersebut agar konsisten antara FMM & PINN.
    """
    if data_dir is not None:
        receivers_path = os.path.join(data_dir, "receivers_zx.npy")
        if os.path.exists(receivers_path):
            rec_zx = np.load(receivers_path)
            dz = (DOMAIN_Z_MAX - DOMAIN_Z_MIN) / (nz - 1)
            dx = (DOMAIN_X_MAX - DOMAIN_X_MIN) / (nx - 1)
            seen = set()
            custom_indices: List[Tuple[int, int]] = []
            for rz, rx in rec_zx:
                iz = int(np.clip(round((float(rz) - DOMAIN_Z_MIN) / dz), 0, nz - 1))
                ix = int(np.clip(round((float(rx) - DOMAIN_X_MIN) / dx), 0, nx - 1))
                if (iz, ix) not in seen:
                    seen.add((iz, ix))
                    custom_indices.append((iz, ix))
            return custom_indices

    well_iz_list = np.round(np.linspace(0, nz - 1, num_well_receivers)).astype(int)
    surface_ix_list = np.round(np.linspace(0, nx - 1, num_surface_receivers)).astype(int)

    receiver_indices: List[Tuple[int, int]] = []
    for iz in well_iz_list:
        receiver_indices.append((int(iz), int(nx - 1)))
    for ix in surface_ix_list:
        receiver_indices.append((0, int(ix)))

    return receiver_indices


def load_source_coordinates(data_dir: str, num_shots: int) -> Tuple[np.ndarray, np.ndarray]:
    """Memuat koordinat sumber (source_z, source_x) dari `sources_zx.npy`."""
    sources_path = os.path.join(data_dir, "sources_zx.npy")
    if os.path.exists(sources_path):
        src_zx = np.load(sources_path)
        if src_zx.shape[0] == num_shots and src_zx.shape[1] >= 2:
            return src_zx[:, 0].astype(np.float64), src_zx[:, 1].astype(np.float64)

    source_z = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, num_shots)
    source_x = np.full_like(source_z, DOMAIN_X_MIN)
    return source_z, source_x


# ==============================================================================
# 3. Penelusuran Sinar Seismik (Steepest-Descent Ray Tracing) & Ray Coverage
# ==============================================================================
def trace_rays_for_single_shot(
    traveltime_2d: np.ndarray,
    grad_z_2d: np.ndarray,
    grad_x_2d: np.ndarray,
    source_z: float,
    source_x: float,
    receiver_z_array: np.ndarray,
    receiver_x_array: np.ndarray,
    z_grid: np.ndarray,
    x_grid: np.ndarray,
    step_factor: float = 0.35,
    record_paths: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Menelusuri lintasan sinar seismik dari seluruh receiver kembali menuju
    satu titik sumber mengikuti arah gradien negatif waktu tempuh (-grad T).
    """
    grid_nz, grid_nx = traveltime_2d.shape
    spacing_dz = z_grid[1] - z_grid[0]
    spacing_dx = x_grid[1] - x_grid[0]
    z_min, z_max = z_grid[0], z_grid[-1]
    x_min, x_max = x_grid[0], x_grid[-1]

    step_length = step_factor * min(spacing_dz, spacing_dx)
    max_steps = int(3.5 * (grid_nz + grid_nx) / step_factor)

    num_rays = len(receiver_z_array)
    current_z = receiver_z_array.astype(np.float64).copy()
    current_x = receiver_x_array.astype(np.float64).copy()
    is_active = np.ones(num_rays, dtype=bool)
    ray_indices = np.arange(num_rays, dtype=np.int32)

    row_list, col_list, length_list = [], [], []
    ray_paths: List[List[Tuple[float, float]]] = (
        [[(float(current_z[i]), float(current_x[i]))] for i in range(num_rays)]
        if record_paths
        else []
    )

    for _ in range(max_steps):
        if not np.any(is_active):
            break

        active_ids = ray_indices[is_active]
        cz = current_z[is_active]
        cx = current_x[is_active]
        distance_to_source = np.hypot(cz - source_z, cx - source_x)

        reached_source = distance_to_source <= 1.2 * step_length
        if np.any(reached_source):
            done_ids = active_ids[reached_source]
            mid_z = 0.5 * (cz[reached_source] + source_z)
            mid_x = 0.5 * (cx[reached_source] + source_x)
            iz = np.clip(np.round((mid_z - z_min) / spacing_dz).astype(np.int32), 0, grid_nz - 1)
            ix = np.clip(np.round((mid_x - x_min) / spacing_dx).astype(np.int32), 0, grid_nx - 1)

            row_list.append(done_ids)
            col_list.append(iz * grid_nx + ix)
            length_list.append(distance_to_source[reached_source])
            is_active[done_ids] = False

            if record_paths:
                for rid in done_ids:
                    ray_paths[int(rid)].append((float(source_z), float(source_x)))

        still_moving = ~reached_source
        if not np.any(still_moving):
            break

        moving_ids = active_ids[still_moving]
        cz = cz[still_moving]
        cx = cx[still_moving]
        distance_to_source = distance_to_source[still_moving]

        gz, gx = _interpolate_gradient_bilinear(
            cz, cx, grad_z_2d, grad_x_2d, z_min, x_min, spacing_dz, spacing_dx, grid_nz, grid_nx
        )
        grad_norm = np.hypot(gz, gx)

        direct_dir_z = (source_z - cz) / (distance_to_source + 1e-12)
        direct_dir_x = (source_x - cx) / (distance_to_source + 1e-12)

        use_direct = (grad_norm < 1e-8) | (distance_to_source < 2.5 * min(spacing_dz, spacing_dx))
        dir_z = np.where(use_direct, direct_dir_z, -gz / (grad_norm + 1e-12))
        dir_x = np.where(use_direct, direct_dir_x, -gx / (grad_norm + 1e-12))

        dot_product = dir_z * (source_z - cz) + dir_x * (source_x - cx)
        wrong_direction = dot_product < -0.5 * distance_to_source
        dir_z = np.where(wrong_direction, direct_dir_z, dir_z)
        dir_x = np.where(wrong_direction, direct_dir_x, dir_x)

        step = np.minimum(step_length, distance_to_source)
        next_z = np.clip(cz + step * dir_z, z_min, z_max)
        next_x = np.clip(cx + step * dir_x, x_min, x_max)
        actual_step = np.hypot(next_z - cz, next_x - cx)

        is_stuck = actual_step < 1e-7
        if np.any(is_stuck):
            next_z = np.where(is_stuck, np.clip(cz + step * direct_dir_z, z_min, z_max), next_z)
            next_x = np.where(is_stuck, np.clip(cx + step * direct_dir_x, x_min, x_max), next_x)
            actual_step = np.hypot(next_z - cz, next_x - cx)

        mid_z = 0.5 * (cz + next_z)
        mid_x = 0.5 * (cx + next_x)
        iz = np.clip(np.round((mid_z - z_min) / spacing_dz).astype(np.int32), 0, grid_nz - 1)
        ix = np.clip(np.round((mid_x - x_min) / spacing_dx).astype(np.int32), 0, grid_nx - 1)

        row_list.append(moving_ids)
        col_list.append(iz * grid_nx + ix)
        length_list.append(actual_step)

        current_z[moving_ids] = next_z
        current_x[moving_ids] = next_x

        if record_paths:
            for idx_local, rid in enumerate(moving_ids):
                ray_paths[int(rid)].append((float(next_z[idx_local]), float(next_x[idx_local])))

    all_rows = np.concatenate(row_list) if row_list else np.empty(0, dtype=np.int32)
    all_cols = np.concatenate(col_list) if col_list else np.empty(0, dtype=np.int32)
    all_lengths = np.concatenate(length_list) if length_list else np.empty(0, dtype=np.float64)
    formatted_paths = [np.array(p) for p in ray_paths] if record_paths else []

    return all_rows, all_cols, all_lengths, formatted_paths


def compute_raypath_coverage_from_traveltimes(
    traveltime_cube: np.ndarray,
    z_grid: np.ndarray,
    x_grid: np.ndarray,
    source_z_array: np.ndarray,
    source_x_array: np.ndarray,
    receiver_indices: List[Tuple[int, int]],
    max_sample_rays: int = 80,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Menghitung peta kerapatan sinar (Ray Density / DWS) dan contoh lintasan sinar
    dari medan waktu tempuh 3D `T(z, x, shot)`.
    Dipakai bersama oleh FMM dan PINN agar visualisasi raypath coverage 100% seragam.
    """
    grid_nz, grid_nx, num_shots = traveltime_cube.shape
    spacing_dz = z_grid[1] - z_grid[0]
    spacing_dx = x_grid[1] - x_grid[0]

    ray_density = np.zeros(grid_nz * grid_nx, dtype=np.float64)
    sample_rays: List[np.ndarray] = []

    shot_sample_step = max(1, num_shots // 5)
    rec_sample_step = max(1, len(receiver_indices) // 16)

    for shot_idx, (src_z, src_x) in enumerate(zip(source_z_array, source_x_array)):
        iz_src = int(np.clip(round((float(src_z) - z_grid[0]) / spacing_dz), 0, grid_nz - 1))
        ix_src = int(np.clip(round((float(src_x) - x_grid[0]) / spacing_dx), 0, grid_nx - 1))

        valid_recs = [
            (iz_r, ix_r)
            for iz_r, ix_r in receiver_indices
            if not (abs(iz_r - iz_src) <= 1 and abs(ix_r - ix_src) <= 1)
        ]
        if not valid_recs:
            continue

        rec_z_arr = np.array([z_grid[iz_r] for iz_r, _ in valid_recs], dtype=np.float64)
        rec_x_arr = np.array([x_grid[ix_r] for _, ix_r in valid_recs], dtype=np.float64)

        traveltime_2d = traveltime_cube[:, :, shot_idx]
        grad_z_2d, grad_x_2d = np.gradient(traveltime_2d, spacing_dz, spacing_dx)

        should_record = (shot_idx % shot_sample_step == 0)
        _, cols, lengths, paths = trace_rays_for_single_shot(
            traveltime_2d=traveltime_2d,
            grad_z_2d=grad_z_2d,
            grad_x_2d=grad_x_2d,
            source_z=z_grid[iz_src],
            source_x=x_grid[ix_src],
            receiver_z_array=rec_z_arr,
            receiver_x_array=rec_x_arr,
            z_grid=z_grid,
            x_grid=x_grid,
            record_paths=should_record,
        )

        np.add.at(ray_density, cols, lengths)

        if should_record:
            for local_idx in range(0, len(paths), rec_sample_step):
                if len(sample_rays) < max_sample_rays:
                    sample_rays.append(paths[local_idx])

    return ray_density.reshape(grid_nz, grid_nx), sample_rays


def _interpolate_gradient_bilinear(
    z_pts: np.ndarray,
    x_pts: np.ndarray,
    grad_z_2d: np.ndarray,
    grad_x_2d: np.ndarray,
    z_min: float,
    x_min: float,
    dz: float,
    dx: float,
    nz: int,
    nx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolasi bilinear gradien waktu tempuh (dT/dz, dT/dx) pada posisi sinar."""
    float_z = np.clip((z_pts - z_min) / dz, 0.0, nz - 1.0001)
    float_x = np.clip((x_pts - x_min) / dx, 0.0, nx - 1.0001)
    iz0 = float_z.astype(np.int32)
    ix0 = float_x.astype(np.int32)
    weight_z = float_z - iz0
    weight_x = float_x - ix0

    gz = (
        (1 - weight_z) * (1 - weight_x) * grad_z_2d[iz0, ix0]
        + (1 - weight_z) * weight_x * grad_z_2d[iz0, ix0 + 1]
        + weight_z * (1 - weight_x) * grad_z_2d[iz0 + 1, ix0]
        + weight_z * weight_x * grad_z_2d[iz0 + 1, ix0 + 1]
    )
    gx = (
        (1 - weight_z) * (1 - weight_x) * grad_x_2d[iz0, ix0]
        + (1 - weight_z) * weight_x * grad_x_2d[iz0, ix0 + 1]
        + weight_z * (1 - weight_x) * grad_x_2d[iz0 + 1, ix0]
        + weight_z * weight_x * grad_x_2d[iz0 + 1, ix0 + 1]
    )
    return gz, gx
