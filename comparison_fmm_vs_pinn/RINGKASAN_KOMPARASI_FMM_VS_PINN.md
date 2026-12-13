# Laporan Komparasi Kinerja Inversi Tomografi Seismik: FMM (`pyGIMLi`) vs `PINN`

> **Protokol Komparasi Apple-to-Apple:**
> - **Forward Modeling Sintetik & FMM:** Fast Marching Method (FMM) menggunakan library `scikit-fmm` (`skfmm`).
> - **Inversi Konvensional:** Solver Gauss-Newton & regularisasi menggunakan library `pyGIMLi` (`pg.frameworks.Inversion`).
> - **Model 1 s.d. Model 4 (Cross-hole + Geofon Permukaan):** 51 titik sumber di sumur kiri ($x=0{,}0\text{ km}$), 51 geofon sumur kanan ($x=1{,}0\text{ km}$), dan 51 geofon permukaan atas ($z=0{,}0\text{ km}$).

| Skenario Model | Metode | Iterasi / Epoch | MAE Kecepatan (km/s) | RMSE Kecepatan (km/s) | Relative Error (%) | Traveltime MAE (ms) | Waktu (s) | Reduksi MAE PINN vs FMM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Flat Layers** | FMM (`pyGIMLi`) | 8 iter | 0.0353 (35.3 m/s) | 0.0556 | 1.20% | 0.46 ms | 223.4 s | - |
| **M1: Flat Layers** | **PINN** | **150 ep + 350 L-BFGS** | **0.0121 (12.1 m/s)** | **0.0162** | **0.41%** | **0.55 ms** | 628.9 s | **+65.6%** |
| **M2: Dipping Layers** | FMM (`pyGIMLi`) | 8 iter | 0.0708 (70.8 m/s) | 0.1076 | 2.42% | 1.09 ms | 192.5 s | - |
| **M2: Dipping Layers** | **PINN** | **150 ep + 350 L-BFGS** | **0.0147 (14.7 m/s)** | **0.0200** | **0.50%** | **0.56 ms** | 623.3 s | **+79.3%** |
| **M3: Salt Model** | FMM (`pyGIMLi`) | 8 iter | 0.2008 (200.8 m/s) | 0.3051 | 6.24% | 2.83 ms | 187.0 s | - |
| **M3: Salt Model** | **PINN** | **150 ep + 350 L-BFGS** | **0.1689 (168.9 m/s)** | **0.2631** | **5.25%** | **2.15 ms** | 564.2 s | **+15.9%** |
| **M4: Overthrust Fault** | FMM (`pyGIMLi`) | 8 iter | 0.2861 (286.1 m/s) | 0.3862 | 8.37% | 4.60 ms | 202.8 s | - |
| **M4: Overthrust Fault** | **PINN** | **150 ep + 350 L-BFGS** | **0.2297 (229.7 m/s)** | **0.2892** | **6.72%** | **3.12 ms** | 558.8 s | **+19.7%** |
