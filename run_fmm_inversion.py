"""
Inversi Tomografi Seismik Konvensional: Fast Marching Method (FMM) + pyGIMLi
============================================================================
Script ini menjalankan inversi tomografi seismik waktu tempuh dengan arsitektur:
  1. Forward Modeling : Fast Marching Method (FMM) via library `scikit-fmm`
  2. Ray Tracing      : Steepest-Descent mengikuti arah -grad T
  3. Engine Inversi   : Gauss-Newton & Regularisasi via library `pyGIMLi`

Seluruh hasil inversi disimpan dengan struktur 100% seragam di `fmm_all/model_X_.../`:
  - 6 Grafik Visualisasi (0_initial_vs_inverted.png s.d. 5_raypath_coverage.png)
  - 6 Array Numerik      (vel_true, vel_ini, vel_inv, vel_abs_error, T_pred, ray_density)
  - 1 Laporan Metrik     (inversion_report.txt)

Cara Menjalankan:
  python run_fmm_inversion.py --model 1      # Inversi Model 1
  python run_fmm_inversion.py --all          # Inversi seluruh Model 1 s.d. 5
"""

import os
import time
import argparse
from typing import Dict, List, Tuple
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
import pygimli as pg

from project_config import (
    DOMAIN_Z_MIN,
    DOMAIN_Z_MAX,
    DOMAIN_X_MIN,
    DOMAIN_X_MAX,
    DEFAULT_NUM_WELL_RECEIVERS,
    DEFAULT_NUM_SURFACE_RECEIVERS,
    SCENARIOS,
    get_scenario_by_id,
    is_regional_surface_dataset,
)
from fmm_forward_modelling import (
    compute_traveltime_fmm_2d,
    build_receiver_grid_indices,
    load_source_coordinates,
    trace_rays_for_single_shot,
    compute_raypath_coverage_from_traveltimes,
)
from visualization_utils import save_standard_inversion_plots


# ==============================================================================
# 1. Operator Forward Modeling FMM untuk Kerangka Inversi pyGIMLi
# ==============================================================================
class FastMarchingGimliModelling(pg.frameworks.MeshModelling):
    """
    Menghubungkan solver Fast Marching Method (`scikit-fmm`) dengan solver
    inversi Gauss-Newton milik library `pyGIMLi`.

    Parameter model yang dioptimasi oleh pyGIMLi adalah kelambanan (slowness s = 1 / v)
    pada setiap sel grid berukuran (grid_nz * grid_nx).
    """

    def __init__(
        self,
        gimli_mesh: pg.Mesh,
        z_grid: np.ndarray,
        x_grid: np.ndarray,
        source_z_shots: np.ndarray,
        source_x_shots: np.ndarray,
        shot_receiver_pairs: List[Tuple[int, int, int]],
    ):
        super().__init__()
        self.setMesh(gimli_mesh)

        self.z_grid = z_grid
        self.x_grid = x_grid
        self.grid_nz = len(z_grid)
        self.grid_nx = len(x_grid)
        self.spacing_dz = z_grid[1] - z_grid[0]
        self.spacing_dx = x_grid[1] - x_grid[0]

        self.source_z_shots = source_z_shots
        self.source_x_shots = source_x_shots
        self.shot_receiver_pairs = shot_receiver_pairs

        # Kelompokkan daftar receiver berdasarkan indeks sumber agar cepat dihitung
        self.receivers_per_shot: Dict[int, List[Tuple[int, int, int]]] = {}
        for pair_idx, (shot_idx, iz_rec, ix_rec) in enumerate(shot_receiver_pairs):
            self.receivers_per_shot.setdefault(shot_idx, []).append((pair_idx, iz_rec, ix_rec))

        self._jacobian_matrix = pg.SparseMapMatrix()
        self.setJacobian(self._jacobian_matrix)

        self.last_traveltime_cube = np.zeros(
            (self.grid_nz, self.grid_nx, len(source_z_shots)), dtype=np.float64
        )

    def response(self, slowness_model: pg.Vector) -> pg.Vector:
        """Menghitung waktu tempuh prediksi FMM (`T_calc`) untuk model slowness saat ini."""
        slowness_2d = np.clip(np.asarray(slowness_model, dtype=np.float64), 1.0 / 4.8, 1.0 / 1.2)
        velocity_2d = (1.0 / slowness_2d).reshape(self.grid_nz, self.grid_nx)

        predicted_times = np.zeros(len(self.shot_receiver_pairs), dtype=np.float64)

        for shot_idx, (src_z, src_x) in enumerate(zip(self.source_z_shots, self.source_x_shots)):
            iz_src = int(round((src_z - self.z_grid[0]) / self.spacing_dz))
            ix_src = int(round((src_x - self.x_grid[0]) / self.spacing_dx))

            traveltime_2d = compute_traveltime_fmm_2d(
                velocity_2d=velocity_2d,
                grid_spacing_z=self.spacing_dz,
                grid_spacing_x=self.spacing_dx,
                source_z_index=iz_src,
                source_x_index=ix_src,
            )
            self.last_traveltime_cube[:, :, shot_idx] = traveltime_2d

            for pair_idx, iz_rec, ix_rec in self.receivers_per_shot.get(shot_idx, []):
                predicted_times[pair_idx] = traveltime_2d[iz_rec, ix_rec]

        return pg.Vector(predicted_times)

    def createJacobian(self, slowness_model: pg.Vector) -> None:
        """
        Membangun matriks sensitivitas Jacobian (dT / ds = panjang lintasan sinar)
        menggunakan steepest-descent ray tracing lalu menyimpannya ke `SparseMapMatrix`.
        """
        slowness_flat = np.clip(np.asarray(slowness_model, dtype=np.float64), 1.0 / 4.8, 1.0 / 1.2)
        velocity_2d = (1.0 / slowness_flat).reshape(self.grid_nz, self.grid_nx)

        num_data = len(self.shot_receiver_pairs)
        num_params = self.grid_nz * self.grid_nx
        global_rows, global_cols, global_vals = [], [], []

        for shot_idx, (src_z, src_x) in enumerate(zip(self.source_z_shots, self.source_x_shots)):
            shot_receivers = self.receivers_per_shot.get(shot_idx, [])
            if not shot_receivers:
                continue

            iz_src = int(round((src_z - self.z_grid[0]) / self.spacing_dz))
            ix_src = int(round((src_x - self.x_grid[0]) / self.spacing_dx))

            traveltime_2d = compute_traveltime_fmm_2d(
                velocity_2d=velocity_2d,
                grid_spacing_z=self.spacing_dz,
                grid_spacing_x=self.spacing_dx,
                source_z_index=iz_src,
                source_x_index=ix_src,
            )
            self.last_traveltime_cube[:, :, shot_idx] = traveltime_2d
            grad_z_2d, grad_x_2d = np.gradient(traveltime_2d, self.spacing_dz, self.spacing_dx)

            pair_indices = np.array([item[0] for item in shot_receivers], dtype=np.int32)
            rec_iz_arr = np.array([item[1] for item in shot_receivers], dtype=np.int32)
            rec_ix_arr = np.array([item[2] for item in shot_receivers], dtype=np.int32)

            local_rows, local_cols, local_lengths, _ = trace_rays_for_single_shot(
                traveltime_2d=traveltime_2d,
                grad_z_2d=grad_z_2d,
                grad_x_2d=grad_x_2d,
                source_z=self.z_grid[iz_src],
                source_x=self.x_grid[ix_src],
                receiver_z_array=self.z_grid[rec_iz_arr],
                receiver_x_array=self.x_grid[rec_ix_arr],
                z_grid=self.z_grid,
                x_grid=self.x_grid,
                record_paths=False,
            )

            ray_traveltime = np.bincount(
                local_rows, weights=local_lengths * slowness_flat[local_cols], minlength=len(shot_receivers)
            )
            fmm_traveltime = traveltime_2d[rec_iz_arr, rec_ix_arr]
            scale_factors = np.where(ray_traveltime > 1e-6, fmm_traveltime / ray_traveltime, 1.0)

            global_rows.append(pair_indices[local_rows])
            global_cols.append(local_cols)
            global_vals.append(local_lengths * scale_factors[local_rows])

        csr_jacobian = sp.csr_matrix(
            (np.concatenate(global_vals), (np.concatenate(global_rows), np.concatenate(global_cols))),
            shape=(num_data, num_params),
        )
        coo_jacobian = csr_jacobian.tocoo()

        self._jacobian_matrix.clear()
        self._jacobian_matrix.resize(num_data, num_params)
        for row_idx, col_idx, val in zip(
            coo_jacobian.row.tolist(), coo_jacobian.col.tolist(), coo_jacobian.data.tolist()
        ):
            self._jacobian_matrix.setVal(row_idx, col_idx, val)


# ==============================================================================
# 2. Helper Pembuatan Mesh pyGIMLi & Model Awal 1D
# ==============================================================================
def create_gimli_grid_mesh(grid_nz: int, grid_nx: int) -> pg.Mesh:
    """Membuat grid 2D pyGIMLi dengan `grid_nz * grid_nx` sel parameter."""
    x_edges = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx + 1)
    z_edges = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz + 1)
    mesh = pg.createGrid(x=x_edges, y=z_edges)
    for cell in mesh.cells():
        cell.setMarker(1)
    return mesh


def build_initial_velocity_model(
    traveltime_data: np.ndarray,
    source_z_shots: np.ndarray,
    source_x_shots: np.ndarray,
    spacing_dz: float,
    grid_nz: int,
    grid_nx: int,
) -> np.ndarray:
    """Membangun model kecepatan awal 1D (cross-hole) atau homogen (peta regional)."""
    if np.allclose(source_x_shots, 0.0):
        source_iz_list = [int(round(sz / spacing_dz)) for sz in source_z_shots]
        apparent_velocities = [
            1.0 / max(traveltime_data[iz, -1, k], 0.1) for k, iz in enumerate(source_iz_list)
        ]
        velocity_1d = gaussian_filter(
            np.interp(np.arange(grid_nz), source_iz_list, apparent_velocities), sigma=8.0
        )
        return np.tile(velocity_1d[:, np.newaxis], (1, grid_nx))

    z_grid = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    x_grid = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    grid_z, grid_x = np.meshgrid(z_grid, x_grid, indexing="ij")
    v_sum = 0.0
    for shot_idx, (sz, sx) in enumerate(zip(source_z_shots, source_x_shots)):
        dist = np.hypot(grid_z - sz, grid_x - sx)
        valid = dist > 0.1
        v_sum += float(np.median(dist[valid] / np.maximum(traveltime_data[:, :, shot_idx][valid], 1e-3)))
    v_const = np.clip(v_sum / max(len(source_z_shots), 1), 1.8, 4.0)
    return np.full((grid_nz, grid_nx), v_const, dtype=np.float64)


# ==============================================================================
# 3. Pipeline Utama Inversi FMM + pyGIMLi
# ==============================================================================
def run_fmm_gimli_inversion(
    data_dir: str,
    output_dir: str,
    max_iterations: int = 4,
    regularization_lambda: float = 15.0,
) -> Dict[str, float]:
    """Menjalankan pipeline lengkap inversi FMM (`scikit-fmm`) + `pyGIMLi`."""
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Muat dataset sintetik
    velocity_true = np.load(os.path.join(data_dir, "vel_model.npy"))
    traveltime_data = np.load(os.path.join(data_dir, "T_data.npy"))
    grid_nz, grid_nx = velocity_true.shape
    num_shots = traveltime_data.shape[2]

    z_grid = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    x_grid = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    spacing_dz = z_grid[1] - z_grid[0]
    spacing_dx = x_grid[1] - x_grid[0]

    is_regional = is_regional_surface_dataset(data_dir)
    source_z_shots, source_x_shots = load_source_coordinates(data_dir, num_shots)
    receiver_indices = build_receiver_grid_indices(
        nz=grid_nz,
        nx=grid_nx,
        num_well_receivers=DEFAULT_NUM_WELL_RECEIVERS,
        num_surface_receivers=DEFAULT_NUM_SURFACE_RECEIVERS,
        data_dir=data_dir if is_regional else None,
    )
    receiver_z_arr = np.array([z_grid[iz] for iz, _ in receiver_indices], dtype=np.float64)
    receiver_x_arr = np.array([x_grid[ix] for _, ix in receiver_indices], dtype=np.float64)

    # 2. Susun pasangan sumber-penerima aktif dan nilai waktu tiba T_obs
    shot_receiver_pairs: List[Tuple[int, int, int]] = []
    observed_times_list: List[float] = []
    for shot_idx, (src_z, src_x) in enumerate(zip(source_z_shots, source_x_shots)):
        iz_src = int(round((src_z - DOMAIN_Z_MIN) / spacing_dz))
        ix_src = int(round((src_x - DOMAIN_X_MIN) / spacing_dx))
        for iz_rec, ix_rec in receiver_indices:
            if abs(iz_rec - iz_src) <= 1 and abs(ix_rec - ix_src) <= 1:
                continue
            t_val = float(traveltime_data[iz_rec, ix_rec, shot_idx])
            if t_val <= 1e-4:
                continue
            shot_receiver_pairs.append((shot_idx, iz_rec, ix_rec))
            observed_times_list.append(t_val)
    observed_times = np.array(observed_times_list, dtype=np.float64)

    # 3. Bangun model awal, mesh pyGIMLi, dan forward operator FMM
    velocity_initial = build_initial_velocity_model(
        traveltime_data, source_z_shots, source_x_shots, spacing_dz, grid_nz, grid_nx
    )
    current_slowness = (1.0 / velocity_initial).reshape(-1)
    velocity_current = velocity_initial.copy()

    gimli_mesh = create_gimli_grid_mesh(grid_nz, grid_nx)
    forward_operator = FastMarchingGimliModelling(
        gimli_mesh=gimli_mesh,
        z_grid=z_grid,
        x_grid=x_grid,
        source_z_shots=source_z_shots,
        source_x_shots=source_x_shots,
        shot_receiver_pairs=shot_receiver_pairs,
    )

    print("=" * 76)
    print(f"FMM + pyGIMLi Inversion | Data: {data_dir}")
    print("=" * 76)
    print(f"  - Ukuran Grid    : {grid_nz} x {grid_nx} ({grid_nz * grid_nx} sel pyGIMLi)")
    print(f"  - Sensor Aktif   : {num_shots} Sources | {len(receiver_indices)} Receivers ({len(observed_times)} sinar)")
    print(f"  - Model Awal     : [{velocity_initial.min():.3f}, {velocity_initial.max():.3f}] km/s")
    print(f"  - Engine Inversi : pyGIMLi Gauss-Newton (maxIter={max_iterations}, lam={regularization_lambda})")
    print("-" * 76)

    # 4. Jalankan optimasi Gauss-Newton via pyGIMLi
    gimli_inversion = pg.frameworks.Inversion(fop=forward_operator, verbose=False)
    gimli_inversion.setRegularization(cType=1, zWeight=0.8)
    relative_error = np.full_like(observed_times, 0.005)
    region_mask = np.load(os.path.join(data_dir, "region_mask.npy")) if is_regional else None

    rms_history: List[float] = []
    vel_mae_history: List[float] = []

    for iteration in range(max_iterations):
        iter_start = time.time()
        inverted_slowness_vec = gimli_inversion.run(
            dataVals=observed_times,
            errorVals=relative_error,
            startModel=current_slowness,
            lam=regularization_lambda * (0.85 ** iteration),
            maxIter=1,
            verbose=False,
        )

        raw_slowness_2d = np.asarray(inverted_slowness_vec, dtype=np.float64).reshape(grid_nz, grid_nx)
        raw_velocity_2d = 1.0 / np.clip(raw_slowness_2d, 1.0 / 4.8, 1.0 / 1.2)
        velocity_current = np.clip(gaussian_filter(raw_velocity_2d, sigma=1.0), 1.35, 4.60)
        current_slowness = (1.0 / velocity_current).reshape(-1)

        response_vec = np.asarray(gimli_inversion.response, dtype=np.float64)
        rms_misfit = float(np.sqrt(np.mean((observed_times - response_vec) ** 2)))
        rms_history.append(rms_misfit)

        if is_regional and region_mask is not None:
            current_mae = float(np.mean(np.abs(velocity_current[region_mask] - velocity_true[region_mask])))
        else:
            current_mae = float(np.mean(np.abs(velocity_current - velocity_true)))
        vel_mae_history.append(current_mae)

        print(
            f"  [pyGIMLi Iter {iteration + 1:2d}/{max_iterations}] "
            f"TT RMS: {rms_misfit * 1000:6.2f} ms | "
            f"Vel MAE: {current_mae:.4f} km/s | "
            f"Waktu: {time.time() - iter_start:.2f}s"
        )

    # 5. Evaluasi akhir waktu tempuh & cakupan lintasan sinar (Raypath Coverage)
    _ = forward_operator.response(pg.Vector(current_slowness))
    predicted_traveltimes = forward_operator.last_traveltime_cube.copy()
    ray_density, sample_rays = compute_raypath_coverage_from_traveltimes(
        traveltime_cube=predicted_traveltimes,
        z_grid=z_grid,
        x_grid=x_grid,
        source_z_array=source_z_shots,
        source_x_array=source_x_shots,
        receiver_indices=receiver_indices,
    )
    elapsed_total = time.time() - start_time

    # 6. Hitung metrik akhir, simpan .npy, 6 grafik standar, dan laporan .txt
    metrics = _evaluate_and_save_fmm_results(
        output_dir=output_dir,
        data_dir=data_dir,
        velocity_initial=velocity_initial,
        velocity_true=velocity_true,
        velocity_inverted=velocity_current,
        observed_traveltimes=traveltime_data,
        predicted_traveltimes=predicted_traveltimes,
        ray_density=ray_density,
        sample_rays=sample_rays,
        source_z=source_z_shots,
        source_x=source_x_shots,
        receiver_z=receiver_z_arr,
        receiver_x=receiver_x_arr,
        rms_history=rms_history,
        vel_mae_history=vel_mae_history,
        num_obs_pairs=len(observed_times),
        max_iterations=max_iterations,
        regularization_lambda=regularization_lambda,
        elapsed_total=elapsed_total,
        is_regional=is_regional,
        region_mask=region_mask,
    )
    return metrics


def _evaluate_and_save_fmm_results(
    output_dir: str,
    data_dir: str,
    velocity_initial: np.ndarray,
    velocity_true: np.ndarray,
    velocity_inverted: np.ndarray,
    observed_traveltimes: np.ndarray,
    predicted_traveltimes: np.ndarray,
    ray_density: np.ndarray,
    sample_rays: List[np.ndarray],
    source_z: np.ndarray,
    source_x: np.ndarray,
    receiver_z: np.ndarray,
    receiver_x: np.ndarray,
    rms_history: List[float],
    vel_mae_history: List[float],
    num_obs_pairs: int,
    max_iterations: int,
    regularization_lambda: float,
    elapsed_total: float,
    is_regional: bool,
    region_mask: np.ndarray,
) -> Dict[str, float]:
    """Menyimpan seluruh output FMM (.npy, 6 grafik standar, dan laporan teks)."""
    abs_error = np.abs(velocity_inverted - velocity_true)
    if is_regional and region_mask is not None:
        valid_err = abs_error[region_mask]
        valid_true = velocity_true[region_mask]
        vel_mae = float(np.mean(valid_err))
        vel_rmse = float(np.sqrt(np.mean((velocity_inverted[region_mask] - valid_true) ** 2)))
        vel_max_err = float(np.max(valid_err))
        vel_rel_err = float(vel_mae / np.mean(valid_true) * 100.0)
    else:
        vel_mae = float(np.mean(abs_error))
        vel_rmse = float(np.sqrt(np.mean((velocity_inverted - velocity_true) ** 2)))
        vel_max_err = float(np.max(abs_error))
        vel_rel_err = float(vel_mae / np.mean(velocity_true) * 100.0)

    tt_mae = float(np.mean(np.abs(predicted_traveltimes - observed_traveltimes)))
    tt_rmse = float(np.sqrt(np.mean((predicted_traveltimes - observed_traveltimes) ** 2)))

    # Simpan 6 file array standar (.npy)
    np.save(os.path.join(output_dir, "vel_true.npy"), velocity_true)
    np.save(os.path.join(output_dir, "vel_ini.npy"), velocity_initial)
    np.save(os.path.join(output_dir, "vel_inv.npy"), velocity_inverted)
    np.save(os.path.join(output_dir, "vel_abs_error.npy"), abs_error)
    np.save(os.path.join(output_dir, "T_pred.npy"), predicted_traveltimes)
    np.save(os.path.join(output_dir, "ray_density.npy"), ray_density)

    # Simpan 6 grafik visualisasi standar (.png)
    save_standard_inversion_plots(
        output_dir=output_dir,
        data_dir=data_dir,
        method_label="Inversion (FMM)",
        method_short="Inversion (FMM)",
        velocity_initial=velocity_initial,
        velocity_true=velocity_true,
        velocity_inverted=velocity_inverted,
        traveltime_observed=observed_traveltimes,
        traveltime_predicted=predicted_traveltimes,
        ray_density=ray_density,
        sample_rays=sample_rays,
        source_z=source_z,
        source_x=source_x,
        receiver_z=receiver_z,
        receiver_x=receiver_x,
        vel_mae=vel_mae,
        convergence_info={"mode": "fmm", "rms_history": rms_history, "vel_mae_history": vel_mae_history},
        init_label="Initial 1D Model",
        line_color="g",
    )

    # Simpan laporan kuantitatif (.txt)
    report_path = os.path.join(output_dir, "inversion_report.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("======================================================================\n")
        file.write("FMM + pyGIMLi Tomography: Laporan Hasil Inversi Seismik Konvensional\n")
        file.write("======================================================================\n")
        file.write(f"Waktu Eksekusi     : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(f"Total Durasi       : {elapsed_total:.2f} detik\n")
        file.write("Metode Forward     : Fast Marching Method (Library scikit-fmm / skfmm)\n")
        file.write("Metode Inversi     : Library pyGIMLi (pg.frameworks.Inversion Gauss-Newton)\n")
        file.write(f"Direktori Data     : {data_dir}\n")
        file.write(f"Direktori Output   : {output_dir}\n\n")
        file.write("Geometri Data Observasi:\n")
        file.write(f"  - Jumlah Sumber    : {len(source_z)} sources\n")
        file.write(f"  - Jumlah Stasiun   : {len(receiver_z)} receivers\n")
        file.write(f"  - Total T_obs      : {num_obs_pairs} pasangan source-receiver\n\n")
        file.write("Konfigurasi Parameter Inversi:\n")
        file.write(f"  - Iterasi pyGIMLi     : {max_iterations}\n")
        file.write(f"  - Regularisasi Lambda : {regularization_lambda}\n\n")
        file.write("Kuantifikasi Kinerja Inversi:\n")
        file.write(f"  - Velocity MAE   : {vel_mae:.5f} km/s ({vel_mae * 1000:.2f} m/s)\n")
        file.write(f"  - Velocity RMSE  : {vel_rmse:.5f} km/s ({vel_rmse * 1000:.2f} m/s)\n")
        file.write(f"  - Max Vel Error  : {vel_max_err:.5f} km/s\n")
        file.write(f"  - Relative Error : {vel_rel_err:.2f} %\n")
        file.write(f"  - Traveltime MAE : {tt_mae * 1000:.3f} ms ({tt_mae:.6f} s)\n")
        file.write(f"  - Traveltime RMSE: {tt_rmse * 1000:.3f} ms ({tt_rmse:.6f} s)\n")
        file.write("======================================================================\n")

    print("-" * 76)
    print(f"[SELESAI] Hasil FMM + pyGIMLi disimpan di: {output_dir}")
    print(f"  -> Vel MAE: {vel_mae:.4f} km/s ({vel_mae * 1000:.1f} m/s) | RMSE: {vel_rmse:.4f} km/s | Rel: {vel_rel_err:.2f}% | Waktu: {elapsed_total:.2f}s")
    print("=" * 76 + "\n")

    return {
        "vel_mae": vel_mae,
        "vel_rmse": vel_rmse,
        "vel_max_err": vel_max_err,
        "vel_rel_err": vel_rel_err,
        "tt_mae": tt_mae,
        "tt_rmse": tt_rmse,
        "runtime": elapsed_total,
    }


# ==============================================================================
# 4. Titik Masuk Utama (CLI Entry Point)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="FMM (scikit-fmm) + pyGIMLi Seismic Tomography Inversion")
    parser.add_argument("--model", type=str, default=None, choices=["1", "2", "3", "4"])
    parser.add_argument("--data-dir", type=str, default=SCENARIOS[0]["data_dir"])
    parser.add_argument("--output-dir", type=str, default=SCENARIOS[0]["fmm_dir"])
    parser.add_argument("--n-iter", type=int, default=8, help="Jumlah iterasi pyGIMLi (default: 8)")
    parser.add_argument("--lam", type=float, default=15.0, help="Bobot regularisasi lambda (default: 15.0)")
    parser.add_argument("--all", action="store_true", help="Jalankan inversi untuk seluruh Model 1 s.d. 4")
    args = parser.parse_args()

    if args.all:
        for scenario in SCENARIOS:
            if os.path.exists(scenario["data_dir"]):
                print(f"\n>>> Menjalankan FMM + pyGIMLi untuk {scenario['name']} <<<")
                run_fmm_gimli_inversion(
                    data_dir=scenario["data_dir"],
                    output_dir=scenario["fmm_dir"],
                    max_iterations=args.n_iter,
                    regularization_lambda=args.lam,
                )
    elif args.model:
        scenario = get_scenario_by_id(args.model)
        run_fmm_gimli_inversion(
            data_dir=scenario["data_dir"],
            output_dir=scenario["fmm_dir"],
            max_iterations=args.n_iter,
            regularization_lambda=args.lam,
        )
    else:
        run_fmm_gimli_inversion(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            max_iterations=args.n_iter,
            regularization_lambda=args.lam,
        )


if __name__ == "__main__":
    main()
