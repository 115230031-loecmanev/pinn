"""
Runner Pembangkit Seluruh Model Sintetik (Model 1 s.d. Model 4)
===============================================================
Menjalankan keempat script pembangkit model geologi sintetik berbasis
Fast Marching Method (`scikit-fmm`) secara berurutan dalam satu perintah:

  python generate_all_models.py
"""

import subprocess
import sys
from project_config import SCENARIOS


def main() -> None:
    print("=" * 74)
    print("MEMBANGKITKAN SELURUH MODEL SINTETIK (MODEL 1 s.d. MODEL 4) DENGAN FMM")
    print("=" * 74)
    for scenario in SCENARIOS:
        print(f"\n>>> Menjalankan {scenario['name']} ({scenario['script_path']}) <<<")
        subprocess.run([sys.executable, scenario["script_path"]], check=True)
    print("\n" + "=" * 74)
    print("[SUKSES] Seluruh 4 dataset model sintetik selesai dibangkitkan!")
    print("=" * 74)


if __name__ == "__main__":
    main()
