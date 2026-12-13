"""
Inversi Tomografi Seismik Berbasis Physics-Informed Neural Network (PINN)
=============================================================================
Script ini menjalankan inversi tomografi waktu tempuh berbasis PINN
(Waheed et al., 2021) menggunakan PyTorch:
  1. Factored Eikonal Equation : T(x, xs) = T0(x, xs) * tau(x, xs)
  2. Dual-Network Arsitektur   : VelocityNet v(z, x) & TauNet tau(z, x, sz)
                                 dengan Multi-Scale Fourier Feature Embedding
  3. Geometri Apple-to-Apple   : 100% identik dengan `run_fmm_inversion.py`
                                 (masking ketat NaN di luar lokasi sensor)
  4. Optimasi Hibrida          : Adam + CosineAnnealingLR lalu L-BFGS Strong-Wolfe

Seluruh hasil inversi disimpan dengan struktur 100% seragam di `pinn_all/model_X_.../`:
  - 6 Grafik Visualisasi (0_initial_vs_inverted.png s.d. 5_raypath_coverage.png)
  - 6 Array Numerik      (vel_true, vel_ini, vel_inv, vel_abs_error, T_pred, ray_density)
  - 1 Checkpoint Bobot   (pinn_checkpoint.pt)
  - 1 Laporan Metrik     (inversion_report.txt)

Cara Menjalankan:
  python run_pinn_inversion.py --model 1      # Inversi Model 1
  python run_pinn_inversion.py --all          # Inversi seluruh Model 1 s.d. 5
  python run_pinn_inversion.py --all --quick  # Uji cepat seluruh Model 1 s.d. 5
"""

import os
import time
import argparse
from typing import Dict, Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn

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
    build_receiver_grid_indices,
    load_source_coordinates,
    compute_raypath_coverage_from_traveltimes,
)
from visualization_utils import save_standard_inversion_plots


# ==============================================================================
# 1. Arsitektur Dual-Network PINN (Fourier Feature Embedding + MLP)
# ==============================================================================
class FourierEmbedding(nn.Module):
    """
    Spectrum-Balanced Multi-Scale Fourier Feature Positional Encoding.
    Memetakan koordinat input x ke [x, scale_k * sin(2^k*pi*x), scale_k * cos(2^k*pi*x)]
    agar jaringan saraf mampu menangkap kontras tajam seperti sesar & salt body.
    """

    def __init__(self, in_dim: int, num_freqs: int = 4):
        super().__init__()
        k = torch.arange(num_freqs, dtype=torch.float32)
        freqs = (2.0 ** k) * np.pi
        scales = 1.0 / (1.6 ** k)
        self.register_buffer("freqs", freqs)
        self.register_buffer("scales", scales)
        self.out_dim = in_dim + 2 * in_dim * num_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x.unsqueeze(-1) * self.freqs
        sin_feat = (torch.sin(proj) * self.scales).reshape(x.shape[0], -1)
        cos_feat = (torch.cos(proj) * self.scales).reshape(x.shape[0], -1)
        return torch.cat([x, sin_feat, cos_feat], dim=-1)


class VelocityNet(nn.Module):
    """Jaringan Kecepatan Medium 2D: (z, x) -> v(z, x) dalam rentang (0, vmax) km/s."""

    def __init__(
        self,
        hidden_dim: int = 96,
        num_layers: int = 4,
        vmax: float = 5.0,
        num_freqs: int = 4,
    ):
        super().__init__()
        self.vmax = vmax
        self.embed = FourierEmbedding(in_dim=2, num_freqs=num_freqs)
        layers: List[nn.Module] = [nn.Linear(self.embed.out_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        out_layer = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(out_layer.weight, gain=0.2)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = self.embed(torch.cat([z, x], dim=-1))
        return self.vmax * torch.sigmoid(self.net(inp))


class TauNet(nn.Module):
    """Jaringan Faktor Waktu Tempuh 3D: (z, x, sz) -> tau(z, x, sz) dalam (0, tau_max)."""

    def __init__(
        self,
        hidden_dim: int = 96,
        num_layers: int = 4,
        tau_max: float = 5.0,
        num_freqs: int = 4,
    ):
        super().__init__()
        self.tau_max = tau_max
        self.embed = FourierEmbedding(in_dim=3, num_freqs=num_freqs)
        layers: List[nn.Module] = [nn.Linear(self.embed.out_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        out_layer = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(out_layer.weight, gain=0.2)
        nn.init.constant_(out_layer.bias, -1.3863)  # 5.0 * sigmoid(-1.3863) ≈ 1.0 di awal
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, x: torch.Tensor, sz: torch.Tensor) -> torch.Tensor:
        inp = self.embed(torch.cat([z, x, sz], dim=-1))
        return self.tau_max * torch.sigmoid(self.net(inp))


# ==============================================================================
# 2. Pemuatan Data Observasi Sensor & Titik Kolokasi PDE (Apple-to-Apple)
# ==============================================================================
def load_tomography_dataset(
    data_dir: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict:
    """
    Memuat data sintetik dan memisahkan secara ketat:
      1. Data observasi `rec_bc` HANYA pada posisi stasiun penerima (titik lain di-mask NaN).
      2. Gradien moveout 1D sepanjang susunan geofon batas (khusus Model 1 s.d. 4).
      3. Titik kolokasi PDE `train_pde_data` yang hanya berisi koordinat (tanpa label T_obs).
    """
    vel_true = np.load(os.path.join(data_dir, "vel_model.npy"))
    traveltime_full = np.load(os.path.join(data_dir, "T_data.npy"))

    grid_nz, grid_nx = vel_true.shape
    num_shots = traveltime_full.shape[2]
    spacing_dz = (DOMAIN_Z_MAX - DOMAIN_Z_MIN) / (grid_nz - 1)
    spacing_dx = (DOMAIN_X_MAX - DOMAIN_X_MIN) / (grid_nx - 1)

    is_regional = is_regional_surface_dataset(data_dir)
    source_z, source_x = load_source_coordinates(data_dir, num_shots)
    source_id = source_z.copy() if np.allclose(source_x, 0.0) else np.linspace(0.0, 1.0, num_shots)

    z_grid = np.linspace(DOMAIN_Z_MIN, DOMAIN_Z_MAX, grid_nz)
    x_grid = np.linspace(DOMAIN_X_MIN, DOMAIN_X_MAX, grid_nx)
    Z, X, SZ = np.meshgrid(z_grid, x_grid, source_id, indexing="ij")
    SZ_PHYS = source_z[np.newaxis, np.newaxis, :]
    SX_PHYS = source_x[np.newaxis, np.newaxis, :]

    receiver_indices = build_receiver_grid_indices(
        nz=grid_nz,
        nx=grid_nx,
        num_well_receivers=DEFAULT_NUM_WELL_RECEIVERS,
        num_surface_receivers=DEFAULT_NUM_SURFACE_RECEIVERS,
        data_dir=data_dir if is_regional else None,
    )

    # Masking ketat: seluruh titik di luar lokasi receiver diisi NaN
    traveltime_masked = np.full_like(traveltime_full, np.nan)
    for iz_r, ix_r in receiver_indices:
        traveltime_masked[iz_r, ix_r, :] = traveltime_full[iz_r, ix_r, :]

    # Solusi latar analitik T0 untuk persamaan Eikonal terfaktorisasi
    src_iz = np.clip(np.round((source_z - DOMAIN_Z_MIN) / spacing_dz).astype(int), 0, grid_nz - 1)
    src_ix = np.clip(np.round((source_x - DOMAIN_X_MIN) / spacing_dx).astype(int), 0, grid_nx - 1)
    vs_1d = vel_true[src_iz, src_ix]
    VS = vs_1d[np.newaxis, np.newaxis, :]

    dist = np.sqrt((Z - SZ_PHYS) ** 2 + (X - SX_PHYS) ** 2)
    T0 = dist / VS
    px0 = np.divide(X - SX_PHYS, T0 * (VS ** 2), out=np.zeros_like(T0), where=T0 > 1e-8)
    pz0 = np.divide(Z - SZ_PHYS, T0 * (VS ** 2), out=np.zeros_like(T0), where=T0 > 1e-8)

    def to_tensor(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr.reshape(-1, 1), dtype=dtype, device=device)

    # 1. Pasangan sumber-penerima eksak (identik dengan FMM)
    rec_z_list, rec_x_list, rec_sz_list, rec_T_list, rec_T0_list = [], [], [], [], []
    for shot_idx in range(num_shots):
        iz_s, ix_s = src_iz[shot_idx], src_ix[shot_idx]
        for iz_r, ix_r in receiver_indices:
            if abs(iz_r - iz_s) <= 1 and abs(ix_r - ix_s) <= 1:
                continue
            rec_z_list.append(z_grid[iz_r])
            rec_x_list.append(x_grid[ix_r])
            rec_sz_list.append(source_id[shot_idx])
            rec_T_list.append(traveltime_masked[iz_r, ix_r, shot_idx])
            rec_T0_list.append(T0[iz_r, ix_r, shot_idx])

    if np.isnan(rec_T_list).any():
        raise RuntimeError("Ditemukan NaN pada data penerima rec_bc!")

    rec_bc = {
        "z": to_tensor(np.array(rec_z_list)),
        "x": to_tensor(np.array(rec_x_list)),
        "sz": to_tensor(np.array(rec_sz_list)),
        "T_obs": to_tensor(np.array(rec_T_list)),
        "T0": to_tensor(np.array(rec_T0_list)),
    }

    # 2. Gradien moveout 1D sepanjang susunan geofon batas (untuk Model 1 s.d. 4)
    if not is_regional:
        well_iz = np.round(np.linspace(0, grid_nz - 1, DEFAULT_NUM_WELL_RECEIVERS)).astype(int)
        surf_ix = np.round(np.linspace(0, grid_nx - 1, DEFAULT_NUM_SURFACE_RECEIVERS)).astype(int)
        dz_well = z_grid[well_iz[1]] - z_grid[well_iz[0]]
        dx_surf = x_grid[surf_ix[1]] - x_grid[surf_ix[0]]

        pz_well = np.gradient(traveltime_masked[well_iz, grid_nx - 1, :], dz_well, axis=0)
        z_w, sz_w = np.meshgrid(z_grid[well_iz], source_id, indexing="ij")
        well_grad_bc: Optional[Dict[str, torch.Tensor]] = {
            "z": to_tensor(z_w),
            "x": to_tensor(np.ones_like(z_w) * DOMAIN_X_MAX),
            "sz": to_tensor(sz_w),
            "T0": to_tensor(T0[well_iz, grid_nx - 1, :]),
            "pz0": to_tensor(pz0[well_iz, grid_nx - 1, :]),
            "pz_obs": to_tensor(pz_well),
        }

        px_surf = np.gradient(traveltime_masked[0, surf_ix, :], dx_surf, axis=0)
        x_s_arr, sz_s_arr = np.meshgrid(x_grid[surf_ix], source_id, indexing="ij")
        valid_s = T0[0, surf_ix, :] > 0.02
        surf_grad_bc: Optional[Dict[str, torch.Tensor]] = {
            "z": to_tensor(np.zeros_like(x_s_arr)[valid_s]),
            "x": to_tensor(x_s_arr[valid_s]),
            "sz": to_tensor(sz_s_arr[valid_s]),
            "T0": to_tensor(T0[0, surf_ix, :][valid_s]),
            "px0": to_tensor(px0[0, surf_ix, :][valid_s]),
            "px_obs": to_tensor(px_surf[valid_s]),
        }
    else:
        well_grad_bc = None
        surf_grad_bc = None

    # 3. Syarat batas titik sumber
    src_bc = {
        "z": to_tensor(source_z),
        "x": to_tensor(source_x),
        "sz": to_tensor(source_id),
        "vs": to_tensor(vs_1d),
    }

    # 4. Titik kolokasi PDE di dalam domain (0 data T_obs interior)
    stride = 2 if device.type == "cpu" else 1
    Z_sub = Z[::stride, ::stride, :]
    X_sub = X[::stride, ::stride, :]
    SZ_sub = SZ[::stride, ::stride, :]
    T0_sub = T0[::stride, ::stride, :]
    px0_sub = px0[::stride, ::stride, :]
    pz0_sub = pz0[::stride, ::stride, :]

    n_spatial = Z_sub.shape[0] * Z_sub.shape[1]
    train_pde_data = {
        "z_2d": torch.tensor(Z_sub[:, :, 0].reshape(n_spatial, 1), dtype=dtype, device=device),
        "x_2d": torch.tensor(X_sub[:, :, 0].reshape(n_spatial, 1), dtype=dtype, device=device),
        "z_3d": torch.tensor(Z_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "x_3d": torch.tensor(X_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "sz_3d": torch.tensor(SZ_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "T0_3d": torch.tensor(T0_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "px0_3d": torch.tensor(px0_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "pz0_3d": torch.tensor(pz0_sub.reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "valid_3d": torch.tensor((T0_sub > 0.015).reshape(n_spatial, num_shots), dtype=dtype, device=device),
        "n_spatial": n_spatial,
        "n_shots": num_shots,
        "n_total_pts": int((T0_sub > 0.015).sum()),
    }

    return {
        "rec_bc": rec_bc,
        "well_grad_bc": well_grad_bc,
        "surf_grad_bc": surf_grad_bc,
        "src_bc": src_bc,
        "train_pde_data": train_pde_data,
        "pde_eval_full": {"z": to_tensor(Z), "x": to_tensor(X), "sz": to_tensor(SZ)},
        "rec_indices": receiver_indices,
        "is_regional": is_regional,
        "vel_true": vel_true,
        "T_data": traveltime_full,
        "T0": T0,
        "Z_shape": Z.shape,
        "z": z_grid,
        "x": x_grid,
        "sz": source_z,
        "sx": source_x,
    }


# ==============================================================================
# 3. Fungsi Loss Fisika (Factored Eikonal PDE + Data Stasiun) & Pelatihan
# ==============================================================================
def compute_total_loss(
    vt_net: nn.Module,
    tau_net: nn.Module,
    rec_bc: Dict[str, torch.Tensor],
    src_bc: Dict[str, torch.Tensor],
    pde_batch: Dict[str, torch.Tensor],
    well_grad_bc: Optional[Dict[str, torch.Tensor]] = None,
    surf_grad_bc: Optional[Dict[str, torch.Tensor]] = None,
    w_data: float = 5000.0,
    w_pde: float = 30.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Menghitung total loss gabungan: Data Stasiun + Moveout Batas + Sumber + PDE Eikonal."""
    # 1. Loss data waktu tempuh di stasiun penerima
    tau_r = tau_net(rec_bc["z"], rec_bc["x"], rec_bc["sz"])
    dT_sq = (rec_bc["T0"] * tau_r - rec_bc["T_obs"]) ** 2
    loss_rec = w_data * (torch.mean(dT_sq) + 120.0 * torch.mean(dT_sq ** 2))

    # 2. Loss gradien moveout 1D antar-geofon batas
    loss_moveout = torch.tensor(0.0, device=rec_bc["z"].device)
    if well_grad_bc is not None and surf_grad_bc is not None:
        zw = well_grad_bc["z"].detach().requires_grad_(True)
        tw = tau_net(zw, well_grad_bc["x"], well_grad_bc["sz"])
        tw_z = torch.autograd.grad(tw, zw, torch.ones_like(tw), create_graph=True)[0]
        pzw = well_grad_bc["T0"] * tw_z + tw * well_grad_bc["pz0"]

        xs = surf_grad_bc["x"].detach().requires_grad_(True)
        ts = tau_net(surf_grad_bc["z"], xs, surf_grad_bc["sz"])
        ts_x = torch.autograd.grad(ts, xs, torch.ones_like(ts), create_graph=True)[0]
        pxs = surf_grad_bc["T0"] * ts_x + ts * surf_grad_bc["px0"]

        loss_moveout = 18.0 * (
            torch.mean((pzw - well_grad_bc["pz_obs"]) ** 2)
            + torch.mean((pxs - surf_grad_bc["px_obs"]) ** 2)
        )

    # 3. Syarat batas titik sumber (tau = 1 dan kecepatan lubang bor sumber)
    tau_0 = tau_net(src_bc["z"], src_bc["x"], src_bc["sz"])
    v_0 = vt_net(src_bc["z"], src_bc["x"])
    loss_src = 8.0 * torch.mean((tau_0 - 1.0) ** 2) + 3.0 * torch.mean((v_0 - src_bc["vs"]) ** 2)
    loss_bc_total = loss_rec + loss_moveout + loss_src

    # 4. Residu Fisika Persamaan Eikonal Terfaktorisasi (autograd)
    n_b, n_s = pde_batch["z_3d"].shape
    z3 = pde_batch["z_3d"].reshape(-1, 1).detach().requires_grad_(True)
    x3 = pde_batch["x_3d"].reshape(-1, 1).detach().requires_grad_(True)
    sz3 = pde_batch["sz_3d"].reshape(-1, 1)

    t3 = tau_net(z3, x3, sz3)
    v2d = vt_net(pde_batch["z_2d"], pde_batch["x_2d"])

    t3_x, t3_z = torch.autograd.grad(
        outputs=t3,
        inputs=[x3, z3],
        grad_outputs=torch.ones_like(t3),
        create_graph=True,
        retain_graph=True,
    )

    tau_mat = t3.reshape(n_b, n_s)
    px3 = pde_batch["T0_3d"] * t3_x.reshape(n_b, n_s) + tau_mat * pde_batch["px0_3d"]
    pz3 = pde_batch["T0_3d"] * t3_z.reshape(n_b, n_s) + tau_mat * pde_batch["pz0_3d"]
    grad_sq = px3 ** 2 + pz3 ** 2
    s3 = torch.sqrt(grad_sq + 1e-8)

    val3 = pde_batch["valid_3d"]
    val_sum = torch.clamp(val3.sum(), min=1.0)

    res_norm = (v2d * s3 - 1.0) * val3
    res_vel = ((v2d - 1.0 / torch.clamp(s3, min=0.18)) / 3.0) * val3
    res_std = (grad_sq - 1.0 / (v2d ** 2)) * val3

    # Konsistensi perpotongan multi-sumber
    w_row = torch.clamp(val3.sum(dim=1, keepdim=True), min=1.0)
    s_mean = (s3 * val3).sum(dim=1, keepdim=True) / w_row
    loss_ms_var = torch.sum(((s3 - s_mean.detach()) ** 2) * val3) / val_sum
    loss_ms_proj = torch.mean((v2d * s_mean - 1.0) ** 2)

    loss_pde = w_pde * (
        torch.sum(res_norm ** 2) / val_sum
        + 0.6 * (torch.sum(res_vel ** 2) / val_sum)
        + 0.4 * (torch.sum(res_std ** 2) / val_sum)
        + 1.0 * loss_ms_var
        + 0.6 * loss_ms_proj
    )

    return loss_bc_total + loss_pde, loss_bc_total, loss_pde


def train_pinn(
    vt_net: nn.Module,
    tau_net: nn.Module,
    data: Dict,
    adam_epochs: int = 90,
    lbfgs_steps: int = 220,
    batch_size: int = 4096,
    lr: float = 3e-3,
    w_data: float = 5000.0,
) -> Tuple[List[float], List[float]]:
    """Melatih Dual-Network PINN dalam dua tahap: Adam lalu L-BFGS Strong-Wolfe."""
    adam_hist: List[float] = []
    lbfgs_hist: List[float] = []

    rec_bc = data["rec_bc"]
    src_bc = data["src_bc"]
    well_grad_bc = data["well_grad_bc"]
    surf_grad_bc = data["surf_grad_bc"]
    pde_data = data["train_pde_data"]

    n_spatial = pde_data["n_spatial"]
    device = pde_data["z_2d"].device
    spatial_keys = ("z_2d", "x_2d", "z_3d", "x_3d", "sz_3d", "T0_3d", "px0_3d", "pz0_3d", "valid_3d")
    spatial_batch = max(256, batch_size // pde_data["n_shots"])

    # Tahap 1: Pre-training Adam
    if adam_epochs > 0:
        print(f"\n[Tahap 1/2] Pre-training Adam ({adam_epochs} epochs, lr={lr})...")
        optimizer_adam = torch.optim.Adam(list(vt_net.parameters()) + list(tau_net.parameters()), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=adam_epochs, eta_min=3e-4)

        t0_adam = time.time()
        for epoch in range(adam_epochs):
            perm = torch.randperm(n_spatial, device=device)
            w_p = 15.0 if epoch < (adam_epochs // 3) else 35.0
            epoch_loss, num_batches = 0.0, 0

            for start in range(0, n_spatial, spatial_batch):
                idx = perm[start : start + spatial_batch]
                pde_batch = {k: pde_data[k][idx] for k in spatial_keys}
                optimizer_adam.zero_grad()
                loss, _, _ = compute_total_loss(
                    vt_net, tau_net, rec_bc, src_bc, pde_batch,
                    well_grad_bc=well_grad_bc, surf_grad_bc=surf_grad_bc,
                    w_data=w_data, w_pde=w_p,
                )
                loss.backward()
                optimizer_adam.step()
                epoch_loss += loss.item()
                num_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(num_batches, 1)
            adam_hist.append(avg_loss)

            if (epoch + 1) % 15 == 0 or epoch == 0 or epoch == adam_epochs - 1:
                print(f"  [Adam] Epoch {epoch + 1:4d}/{adam_epochs} | Loss: {avg_loss:.6e} | Waktu: {time.time() - t0_adam:.1f}s")

    # Tahap 2: Fine-tuning L-BFGS
    if lbfgs_steps > 0:
        print(f"\n[Tahap 2/2] Fine-tuning L-BFGS (maks {lbfgs_steps} iterasi Strong-Wolfe)...")
        gen = torch.Generator(device=device)
        gen.manual_seed(1234)
        sub_sz = min(n_spatial, 1300 if pde_data["n_shots"] <= 15 else 500)
        sub_idx = torch.randperm(n_spatial, generator=gen, device=device)[:sub_sz]
        lbfgs_batch = {k: pde_data[k][sub_idx] for k in spatial_keys}

        optimizer_lbfgs = torch.optim.LBFGS(
            list(vt_net.parameters()) + list(tau_net.parameters()),
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=int(lbfgs_steps * 1.25),
            history_size=50,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )
        t0_lbfgs = time.time()

        def closure():
            optimizer_lbfgs.zero_grad()
            loss, _, _ = compute_total_loss(
                vt_net, tau_net, rec_bc, src_bc, lbfgs_batch,
                well_grad_bc=well_grad_bc, surf_grad_bc=surf_grad_bc,
                w_data=w_data, w_pde=35.0,
            )
            loss.backward()
            lbfgs_hist.append(loss.item())
            if len(lbfgs_hist) == 1 or len(lbfgs_hist) % 25 == 0:
                print(f"  [L-BFGS] Eval {len(lbfgs_hist):4d} | Loss: {loss.item():.6e} | Waktu: {time.time() - t0_lbfgs:.1f}s")
            return loss

        optimizer_lbfgs.step(closure)
        print(f"  [L-BFGS] Selesai ({len(lbfgs_hist)} evaluasi) dalam {time.time() - t0_lbfgs:.1f}s")

    return adam_hist, lbfgs_hist


# ==============================================================================
# 4. Pipeline Utama Inversi PINN & Penyimpanan Output Seragam
# ==============================================================================
def run_pinn_tomography(
    data_dir: str,
    output_dir: str,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    """Menjalankan pipeline lengkap inversi PINN dan menyimpan 6 plot standar."""
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(1234)
    np.random.seed(1234)

    print("=" * 76)
    print(f"PINN Inversion (PyTorch) | Data: {data_dir}")
    print("=" * 76)
    print(f"  - Device       : {args.device_str}")
    print(f"  - Adam / L-BFGS: {args.adam_epochs} epochs / {args.lbfgs_iter} steps")

    t_start = time.time()
    data = load_tomography_dataset(data_dir, device=device)
    print(f"  - Sensor Aktif : {len(data['sz'])} Sources | {len(data['rec_indices'])} Receivers ({data['rec_bc']['T_obs'].shape[0]} data T_obs)")
    print(f"  - Kolokasi PDE : {data['train_pde_data']['n_total_pts']} titik koordinat (0 data interior)")

    vt_net = VelocityNet(hidden_dim=96, num_layers=4, vmax=5.0, num_freqs=4).to(device)
    tau_net = TauNet(hidden_dim=96, num_layers=4, tau_max=5.0, num_freqs=4).to(device)

    with torch.no_grad():
        v_ini = vt_net(data["pde_eval_full"]["z"], data["pde_eval_full"]["x"]).cpu().numpy().reshape(data["Z_shape"])[:, :, 0]

    adam_hist, lbfgs_hist = train_pinn(
        vt_net=vt_net,
        tau_net=tau_net,
        data=data,
        adam_epochs=args.adam_epochs,
        lbfgs_steps=args.lbfgs_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        w_data=args.w_data,
    )

    vt_net.eval()
    tau_net.eval()
    with torch.no_grad():
        v_pred = vt_net(data["pde_eval_full"]["z"], data["pde_eval_full"]["x"]).cpu().numpy().reshape(data["Z_shape"])[:, :, 0]
        tau_pred = tau_net(data["pde_eval_full"]["z"], data["pde_eval_full"]["x"], data["pde_eval_full"]["sz"]).cpu().numpy().reshape(data["Z_shape"])
        T_pred = tau_pred * data["T0"]

    # Hitung Raypath Coverage & DWS dari medan waktu tempuh prediksi PINN (seragam dengan FMM!)
    ray_density, sample_rays = compute_raypath_coverage_from_traveltimes(
        traveltime_cube=T_pred,
        z_grid=data["z"],
        x_grid=data["x"],
        source_z_array=data["sz"],
        source_x_array=data["sx"],
        receiver_indices=data["rec_indices"],
    )
    elapsed_total = time.time() - t_start

    vel_true = data["vel_true"]
    abs_err = np.abs(v_pred - vel_true)
    if data["is_regional"]:
        region_mask = np.load(os.path.join(data_dir, "region_mask.npy"))
        valid_err = abs_err[region_mask]
        valid_true = vel_true[region_mask]
        vel_mae = float(np.mean(valid_err))
        vel_rmse = float(np.sqrt(np.mean((v_pred[region_mask] - valid_true) ** 2)))
        vel_max_err = float(np.max(valid_err))
        vel_rel_err = float(vel_mae / np.mean(valid_true) * 100.0)
    else:
        vel_mae = float(np.mean(abs_err))
        vel_rmse = float(np.sqrt(np.mean((v_pred - vel_true) ** 2)))
        vel_max_err = float(np.max(abs_err))
        vel_rel_err = float(vel_mae / np.mean(vel_true) * 100.0)

    tt_mae = float(np.mean(np.abs(T_pred - data["T_data"])))
    tt_rmse = float(np.sqrt(np.mean((T_pred - data["T_data"]) ** 2)))

    # Simpan 6 file array standar (.npy) + checkpoint bobot PyTorch (.pt)
    np.save(os.path.join(output_dir, "vel_true.npy"), vel_true)
    np.save(os.path.join(output_dir, "vel_ini.npy"), v_ini)
    np.save(os.path.join(output_dir, "vel_inv.npy"), v_pred)
    np.save(os.path.join(output_dir, "vel_abs_error.npy"), abs_err)
    np.save(os.path.join(output_dir, "T_pred.npy"), T_pred)
    np.save(os.path.join(output_dir, "ray_density.npy"), ray_density)

    torch.save({
        "vt_net_state_dict": vt_net.state_dict(),
        "tau_net_state_dict": tau_net.state_dict(),
        "vel_mae": vel_mae,
        "vel_rmse": vel_rmse,
        "tt_mae": tt_mae,
        "args": vars(args),
    }, os.path.join(output_dir, "pinn_checkpoint.pt"))

    # Simpan 6 grafik visualisasi standar (.png) — 100% seragam dengan FMM!
    receiver_z_arr = np.array([data["z"][iz] for iz, _ in data["rec_indices"]], dtype=np.float64)
    receiver_x_arr = np.array([data["x"][ix] for _, ix in data["rec_indices"]], dtype=np.float64)
    save_standard_inversion_plots(
        output_dir=output_dir,
        data_dir=data_dir,
        method_label="PINN",
        method_short="PINN",
        velocity_initial=v_ini,
        velocity_true=vel_true,
        velocity_inverted=v_pred,
        traveltime_observed=data["T_data"],
        traveltime_predicted=T_pred,
        ray_density=ray_density,
        sample_rays=sample_rays,
        source_z=data["sz"],
        source_x=data["sx"],
        receiver_z=receiver_z_arr,
        receiver_x=receiver_x_arr,
        vel_mae=vel_mae,
        convergence_info={"mode": "pinn", "adam_hist": adam_hist, "lbfgs_hist": lbfgs_hist},
        init_label="Initial (Random)",
        line_color="r",
    )

    # Simpan laporan kuantitatif (.txt)
    report_path = os.path.join(output_dir, "inversion_report.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("======================================================================\n")
        file.write("Laporan Hasil Inversi Tomografi Seismik Berbasis PINN\n")
        file.write("======================================================================\n")
        file.write(f"Waktu Eksekusi     : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(f"Total Durasi       : {elapsed_total:.2f} detik ({elapsed_total / 60:.2f} menit)\n")
        file.write(f"Device Komputasi   : {args.device_str}\n")
        file.write(f"Direktori Data     : {data_dir}\n")
        file.write(f"Direktori Output   : {output_dir}\n\n")
        file.write("Geometri Data Observasi (Identik dengan FMM):\n")
        file.write(f"  - Jumlah Sumber    : {len(data['sz'])} sources\n")
        file.write(f"  - Jumlah Stasiun   : {len(data['rec_indices'])} receivers\n")
        file.write(f"  - Total T_obs      : {int(data['rec_bc']['T_obs'].shape[0])} pasangan source-receiver\n")
        file.write(f"  - Titik Kolokasi   : {data['train_pde_data']['n_total_pts']} titik PDE\n\n")
        file.write("Konfigurasi Optimasi:\n")
        file.write(f"  - Adam Epochs      : {args.adam_epochs}\n")
        file.write(f"  - L-BFGS Steps     : {args.lbfgs_iter}\n")
        file.write(f"  - Learning Rate    : {args.lr}\n\n")
        file.write("Kuantifikasi Kinerja Inversi:\n")
        file.write(f"  - Velocity MAE   : {vel_mae:.5f} km/s ({vel_mae * 1000:.2f} m/s)\n")
        file.write(f"  - Velocity RMSE  : {vel_rmse:.5f} km/s ({vel_rmse * 1000:.2f} m/s)\n")
        file.write(f"  - Max Vel Error  : {vel_max_err:.5f} km/s\n")
        file.write(f"  - Relative Error : {vel_rel_err:.2f} %\n")
        file.write(f"  - Traveltime MAE : {tt_mae * 1000:.3f} ms ({tt_mae:.6f} s)\n")
        file.write(f"  - Traveltime RMSE: {tt_rmse * 1000:.3f} ms ({tt_rmse:.6f} s)\n")
        file.write("======================================================================\n")

    print("-" * 76)
    print(f"[SELESAI] Hasil PINN disimpan di: {output_dir}")
    print(f"  -> Vel MAE: {vel_mae:.4f} km/s ({vel_mae * 1000:.1f} m/s) | RMSE: {vel_rmse:.4f} km/s | Rel: {vel_rel_err:.2f}% | Waktu: {elapsed_total:.1f}s")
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
# 5. Titik Masuk Utama (CLI Entry Point)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="PINN Seismic Tomography Inversion Runner")
    parser.add_argument("--model", type=str, default=None, choices=["1", "2", "3", "4"])
    parser.add_argument("--data-dir", type=str, default=SCENARIOS[0]["data_dir"])
    parser.add_argument("--output-dir", type=str, default=SCENARIOS[0]["pinn_dir"])
    parser.add_argument("--adam-epochs", type=int, default=150)
    parser.add_argument("--lbfgs-iter", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--w-data", type=float, default=5000.0)
    parser.add_argument("--quick", action="store_true", help="Mode cepat (45 epoch Adam + 60 step L-BFGS)")
    parser.add_argument("--all", action="store_true", help="Jalankan inversi untuk seluruh Model 1 s.d. 4")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.quick:
        args.adam_epochs = 45
        args.lbfgs_iter = 60

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        args.device_str = f"CUDA GPU ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        args.device_str = "CPU"

    if args.all:
        for scenario in SCENARIOS:
            if os.path.exists(scenario["data_dir"]):
                print(f"\n>>> Menjalankan PINN untuk {scenario['name']} <<<")
                run_pinn_tomography(scenario["data_dir"], scenario["pinn_dir"], device, args)
    elif args.model:
        scenario = get_scenario_by_id(args.model)
        run_pinn_tomography(scenario["data_dir"], scenario["pinn_dir"], device, args)
    else:
        run_pinn_tomography(args.data_dir, args.output_dir, device, args)


if __name__ == "__main__":
    main()
