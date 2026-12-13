# Analisis Perbandingan Inversi Tomografi Seismik Berbasis FMM dan PINN Berdasarkan Persamaan Eikonal

Repositori ini berisi kode komputasi, model kecepatan sintetik, serta hasil evaluasi komparatif yang setara (*apple-to-apple*) antara dua metode inversi tomografi seismik waktu tempuh 2D (*2D seismic traveltime tomography*) berdasarkan Persamaan Eikonal:

1. **Metode Konvensional — Fast Marching Method (FMM) + Gauss-Newton (`pyGIMLi`)**
   * Pemodelan ke depan (*forward modeling*) Persamaan Eikonal 2D isotropik menggunakan **Fast Marching Method (FMM)** dari pustaka `scikit-fmm`.
   * Penelusuran sinar *steepest-descent* ($-\nabla T$) untuk menyusun matriks sensitivitas Jacobian *sparse*.
   * Pembaruan model kecepatan berbasis inversi **Gauss-Newton** dengan regularisasi **Tikhonov** melalui kerangka kerja `pyGIMLi`.
2. **Metode Modern — Physics-Informed Neural Network (PINN)**
   * Arsitektur *Dual-Network* PINN (`VelocityNet` dan `TauNet`) berbasis `PyTorch` dengan *Multi-Scale Fourier Feature Embedding*.
   * Menyelesaikan **Persamaan Eikonal terfaktorkan** ($T = T_0 \cdot \tau$) secara *mesh-free* menggunakan *automatic differentiation* (`torch.autograd`).
   * Dilatih dengan optimasi dua tahap **Adam (*Cosine Annealing*) → L-BFGS (*Strong-Wolfe*)** tanpa bergantung pada penyusunan model kecepatan awal eksplisit.

---

## Struktur Repositori

```text
├── README.md                           # Dokumentasi utama repositori
├── project_config.py                   # Konfigurasi terpusat: domain (1x1 km), grid (101x101), sensor, & 4 skenario
├── fmm_forward_modelling.py            # Forward solver FMM (scikit-fmm), geometri akuisisi, ray tracing (-∇T), & DWS
├── generate_all_models.py              # Script utama untuk membangkitkan seluruh 4 model kecepatan sintetik
├── run_fmm_inversion.py                # Script inversi konvensional FMM (scikit-fmm) + Gauss-Newton (pyGIMLi)
├── run_pinn_inversion.py               # Script inversi PINN berbasis PyTorch (Adam + L-BFGS)
├── visualization_utils.py              # Modul visualisasi terpadu untuk model sintetik, FMM, dan PINN
├── compare_fmm_vs_pinn.py              # Script evaluasi komparatif 3x3 panel, bar chart, & tabel ringkasan
│
├── generate_model_all/                 # 4 skenario model kecepatan sintetik & data waktu tempuh FMM
│   ├── model_1_flat_layers/            # Model 1: Perlapisan Datar Horizontal
│   ├── model_2_dipping_layers/         # Model 2: Perlapisan Miring 15°
│   ├── model_3_salt_model/             # Model 3: Intrusi Salt Body (Xiang et al., 2026)
│   └── model_4_overthrust_fault/       # Model 4: Sesar Naik / Overthrust Fault (Gou et al., 2023)
│
├── fmm_all/                            # Output inversi FMM + Gauss-Newton (struktur seragam untuk 4 model)
│   ├── model_1_flat_layers/
│   ├── model_2_dipping_layers/
│   ├── model_3_salt_model/
│   └── model_4_overthrust_fault/
│
├── pinn_all/                           # Output inversi PINN (struktur 100% seragam dengan FMM)
│   ├── model_1_flat_layers/
│   ├── model_2_dipping_layers/
│   ├── model_3_salt_model/
│   └── model_4_overthrust_fault/
│
└── comparison_fmm_vs_pinn/             # Grafik komparasi 3x3 panel, bar chart, & tabel ringkasan metrik
```

---

## Ringkasan Fungsi Setiap File Python

| File | Fungsi Utama |
| :--- | :--- |
| [`project_config.py`](project_config.py) | Pusat konfigurasi bersama (*Single Source of Truth*): batas domain $1{,}0 \times 1{,}0\text{ km}$, grid $101 \times 101$ ($\Delta z = \Delta x = 10\text{ m}$), 51 sumber & 102 penerima (*cross-hole* + permukaan), serta daftar 4 skenario. |
| [`fmm_forward_modelling.py`](fmm_forward_modelling.py) | Implementasi *forward solver* Persamaan Eikonal 2D (`scikit-fmm` + cadangan Min-Heap), pemetaan indeks koordinat sensor, penelusuran sinar *steepest-descent* ($-\nabla T$), dan perhitungan cakupan sinar (*raypath coverage* / DWS). |
| [`generate_all_models.py`](generate_all_models.py) | Menjalankan seluruh skrip pembangkitan model di `generate_model_all/` (Model 1 s.d. Model 4) secara berurutan. |
| [`run_fmm_inversion.py`](run_fmm_inversion.py) | Menjalankan inversi konvensional dengan menggabungkan *forward operator* FMM (`scikit-fmm`) dan mesin inversi Gauss-Newton Tikhonov (`pyGIMLi`), lalu menyimpan 6 grafik standar & laporan teks. |
| [`run_pinn_inversion.py`](run_pinn_inversion.py) | Menjalankan inversi PINN (`VelocityNet` + `TauNet` + *Fourier Embedding*) dengan *masking* interior ketat (0 data interior), optimasi Adam + L-BFGS, serta *post-processing* DWS dari medan waktu tempuh prediksi. |
| [`visualization_utils.py`](visualization_utils.py) | Modul visualisasi bersama agar skala warna, tata letak penampang kecepatan 2D, galat absolut, profil 1D, kurva konvergensi, dan DWS seragam antara FMM dan PINN. |
| [`compare_fmm_vs_pinn.py`](compare_fmm_vs_pinn.py) | Membandingkan keluaran `fmm_all/` dan `pinn_all/` secara objektif menjadi panel komparasi $3 \times 3$, diagram batang MAE/RMSE, dan tabel ringkasan Markdown. |

---

## Ringkasan Hasil Komparasi (FMM vs PINN)

Pengujian dilakukan pada domain $1{,}0 \times 1{,}0\text{ km}$ ($101 \times 101$ titik grid) dengan geometri sensor identik: **51 sumber** di sumur kiri ($x = 0\text{ km}$), **51 penerima** di sumur kanan ($x = 1\text{ km}$), dan **51 penerima** di permukaan ($z = 0\text{ km}$), tanpa data interior.

| Skenario Model | Metode | Iterasi / Epoch | MAE (km/s) | RMSE (km/s) | Relative Error | TT MAE (ms) | Waktu (s) | Reduksi MAE PINN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Flat Layers** | FMM (`pyGIMLi`) | 8 iter | 0.0353 | 0.0556 | 1.20% | 0.46 ms | 223.4 s | — |
| **M1: Flat Layers** | **PINN** | **150 ep + 350 L-BFGS** | **0.0121** | **0.0162** | **0.41%** | **0.55 ms** | 628.9 s | **+65.6%** |
| **M2: Dipping Layers** | FMM (`pyGIMLi`) | 8 iter | 0.0708 | 0.1076 | 2.42% | 1.09 ms | 192.5 s | — |
| **M2: Dipping Layers** | **PINN** | **150 ep + 350 L-BFGS** | **0.0147** | **0.0200** | **0.50%** | **0.56 ms** | 623.3 s | **+79.3%** |
| **M3: Salt Model** | FMM (`pyGIMLi`) | 8 iter | 0.2008 | 0.3051 | 6.24% | 2.83 ms | 187.0 s | — |
| **M3: Salt Model** | **PINN** | **150 ep + 350 L-BFGS** | **0.1689** | **0.2631** | **5.25%** | **2.15 ms** | 564.2 s | **+15.9%** |
| **M4: Overthrust Fault** | FMM (`pyGIMLi`) | 8 iter | 0.2861 | 0.3862 | 8.37% | 4.60 ms | 202.8 s | — |
| **M4: Overthrust Fault** | **PINN** | **150 ep + 350 L-BFGS** | **0.2297** | **0.2892** | **6.72%** | **3.12 ms** | 558.8 s | **+19.7%** |

![Ringkasan Komparasi FMM vs PINN](comparison_fmm_vs_pinn/summary_bar_chart_fmm_vs_pinn.png)

### Contoh Visualisasi Komparasi 3×3 Panel — Model 4 (*Overthrust Fault*)

![Komparasi FMM vs PINN Model 4 Overthrust Fault](comparison_fmm_vs_pinn/compare_model_4_overthrust_fault.png)

> Panel visualisasi $3 \times 3$ untuk seluruh skenario (Model 1 s.d. Model 4) dan tabel lengkap dapat dilihat di folder [`comparison_fmm_vs_pinn/`](comparison_fmm_vs_pinn/).

---

## Daftar File Output Standar

* **Setiap folder di `generate_model_all/model_X_.../`:**
  * Skrip `generate_model_X.py`, data `.npy` (`vel_model`, `T_data`, `T_obs_receivers`, `sources_zx`, `receivers_zx`), `metadata.txt`, serta 5 grafik (`1_true_velocity.png` s.d. `5_velocity_profiles.png`).
* **Setiap folder di `fmm_all/model_X_.../` dan `pinn_all/model_X_.../`:**
  * 6 grafik seragam: `0_initial_vs_inverted.png`, `1_inversion_overview.png`, `2_velocity_profiles.png`, `3_traveltime_fit.png`, `4_convergence_history.png`, dan `5_raypath_coverage.png`.
  * Array hasil `.npy` (`vel_true`, `vel_ini`, `vel_inv`, `vel_abs_error`, `T_pred`, `ray_density`), `inversion_report.txt`, serta `pinn_checkpoint.pt` (khusus PINN).

---

## Cara Menjalankan Pipeline

Pastikan lingkungan Python ($\ge 3.9$) memiliki pustaka `numpy`, `scipy`, `matplotlib`, `scikit-fmm`, `pygimli`, dan `torch`.

```bash
# 1. Bangkitkan seluruh 4 model kecepatan sintetik & data waktu tempuh FMM
python generate_all_models.py

# 2. Jalankan inversi konvensional FMM + Gauss-Newton (pyGIMLi) untuk seluruh model
python run_fmm_inversion.py --all

# 3. Jalankan inversi PINN (PyTorch Adam + L-BFGS) untuk seluruh model
python run_pinn_inversion.py --all

# 4. Bangkitkan grafik komparasi 3x3 panel, bar chart, & tabel ringkasan
python compare_fmm_vs_pinn.py
```

Untuk menjalankan satu skenario tertentu saja (misalnya Model 4 — *Overthrust Fault*):

```bash
python generate_model_all/model_4_overthrust_fault/generate_model_4.py
python run_fmm_inversion.py --model 4
python run_pinn_inversion.py --model 4
python compare_fmm_vs_pinn.py
```

---

## Referensi Utama

* **Waheed, U. bin, Haghighat, E., Alkhalifah, T., Song, C., & Hao, Q. (2021a).** *PINNeik: Eikonal solution using physics-informed neural networks.* Computers & Geosciences, 155, 104833.
* **Waheed, U. bin, Alkhalifah, T., Haghighat, E., Song, C., & Virieux, J. (2021b).** *PINNtomo: Seismic tomography using physics-informed neural networks.* arXiv:2104.01588.
* **Sethian, J. A. (1996).** *A fast marching level set method for monotonically advancing fronts.* PNAS, 93(4), 1591–1595.
* **Rücker, C., Günther, T., & Wagner, F. M. (2017).** *pyGIMLi: An open-source library for modelling and inversion in geophysics.* Computers & Geosciences, 109, 106–123.
* **Gou, R., Zhang, Y., Zhu, X., & Gao, J. (2023).** *Bayesian physics-informed neural networks for the subsurface tomography based on the eikonal equation.* IEEE Transactions on Geoscience and Remote Sensing, 61.
* **Xiang, J., et al. (2026).** *Salt velocity model benchmark for eikonal traveltime tomography.*
