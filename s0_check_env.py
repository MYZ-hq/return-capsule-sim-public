# s0_check_env.py —— 檢查環境是否裝好。執行： python s0_check_env.py
import importlib
need = ["numpy", "scipy", "matplotlib", "skyfield"]
opt = ["cartopy", "pymsis"]
ok = True
for m in need:
    try:
        mod = importlib.import_module(m); print(f"[OK]   {m} {getattr(mod,'__version__','')}")
    except Exception:
        print(f"[缺少] {m}  → 請執行： pip install {m}"); ok = False
for m in opt:
    try:
        mod = importlib.import_module(m); print(f"[OK]   {m} {getattr(mod,'__version__','')}（選用）")
    except Exception:
        print(f"[未裝] {m}（選用，沒有也能跑，只是地圖/大氣模型會用簡化版）")
print("\n環境檢查通過，可以開始！" if ok else "\n請先安裝缺少的套件。")
