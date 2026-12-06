# =====================================================================
# atmosphere.py —— 大氣密度與密度擾動（共用工具）
# ---------------------------------------------------------------------
# 任務：提供再入模擬使用的大氣密度 ρ(h)。
#   基準大氣（ATM_BASE）：
#     "msis"        NRLMSIS 2.0 經驗模型（Emmert et al. 2021），取任務日期 MISSION_DATE、預定著陸點位置、
#                   太陽活動 MSIS_F107，先算成 0～200 km 的對數密度表再內插（預設）
#     "exponential" 指數大氣 ρ0·exp(−h/H)（舊版基準，供穩健性比較）
#   密度擾動：仿 Earth-GRAM 的小尺度擾動模型（NASA/TM-20210022157 §2.12），
#     正規化擾動 μ 沿高度以一階自迴歸產生：μ(z+Δz) = r·μ(z) + √(1−r²)·q，r = exp(−Δz/L)，q ~ N(0,1)；
#     相對密度擾動 δ(z) = σ(z)·μ(z)，ρ = ρ_base·exp(δ)。
#     σ(z)：3σ 在 DENS_PERT_3SIG[0] 高度以下為其值，線性增至 DENS_PERT_3SIG[1] 高度的值，其上維持
#           （預設 20 km 以下 5%、100 km 以上 25%，依 Desai 等的 Stardust 分析中 GRAM-95 的 ±5%～±25%）。
#     相關尺度 L = DENS_PERT_CORR（GRAM 的數值存於其資料檔，未公開；列為假設並於 s8 檢驗敏感度）。
# 輸入：config.py 的 ATM_BASE、MISSION_DATE、MSIS_F107、TARGET_LAT/LON、RHO0、SCALE_HEIGHT、DENS_PERT_*
# 輸出：函式 density()、perturbation()、sigma_frac()、temperature()、sound_speed()：供 s3、s4、s5、s8、plasma 相關計算呼叫
# 單獨執行：列出基準密度與擾動標準差
# 說明文件：《專案記錄和專案內容》第 3.19 節
# =====================================================================
import os, glob, shutil, tempfile
import numpy as np
from config import *

Z_PERT = np.arange(0.0, 200001.0, 1000.0)     # 擾動格點 [m]
_TABLE = {}


def _msis_table(date=None, f107=None):
    """NRLMSIS 2.0 在預定著陸點上空 0～200 km 的對數密度表（每 1 km）。"""
    date = date or MISSION_DATE; f107 = MSIS_F107 if f107 is None else f107
    key = (date, f107)
    if key not in _TABLE:
        from pymsis import msis
        src = msis._MSIS_PARAMETER_PATH            # pymsis 無法讀取含非 ASCII 字元的路徑：複製到系統暫存資料夾
        if not src.isascii():
            dst = os.path.join(tempfile.gettempdir(), "pymsis_parm") + os.sep
            os.makedirs(dst, exist_ok=True)
            for f in glob.glob(os.path.join(src, "*.parm")):       # 先複製到暫存名稱再改名：平行程序同時複製時不會讀到半個檔案
                t = dst + os.path.basename(f)
                if not os.path.exists(t) or os.path.getsize(t) != os.path.getsize(f):
                    tmp = f"{t}.{os.getpid()}.tmp"; shutil.copy(f, tmp); os.replace(tmp, t)
            msis._MSIS_PARAMETER_PATH = dst
        alts = np.arange(0, 201, 1.0)
        out = msis.calculate(np.datetime64(date), TARGET_LON, TARGET_LAT, alts, f107s=f107, f107as=f107, aps=[[MSIS_AP] * 7])
        _TABLE[key] = (alts * 1e3, np.log(np.squeeze(out[..., msis.Variable.MASS_DENSITY])),
                       np.squeeze(out[..., msis.Variable.TEMPERATURE]))
    return _TABLE[key][:2]


def temperature(h):
    """NRLMSIS 2.0 在預定落點上空的溫度 [K]（音速與 Mach 數用；基準大氣為指數大氣時也使用）。"""
    _msis_table()
    a, _, T = _TABLE[(MISSION_DATE, MSIS_F107)]
    return np.interp(np.maximum(h, 0.0), a, T)


def sound_speed(h):
    """音速 [m/s]：√(γ·R·T)，γ = 1.4、R = 287.05 J/(kg·K)（100 km 以下空氣成分近似不變）。"""
    return np.sqrt(1.4 * 287.05 * temperature(h))


def base_density(h, base=None):
    base = base or ATM_BASE
    h = np.maximum(h, 0.0)
    if base == "msis":
        a, lr = _msis_table()
        return np.exp(np.interp(h, a, lr))
    return RHO0 * np.exp(-h / SCALE_HEIGHT)


def sigma_frac(z):
    """密度擾動的 1σ（相對值）隨高度的分布。"""
    (z0, s0), (z1, s1) = DENS_PERT_3SIG
    return np.interp(z, [z0, z1], [s0 / 3, s1 / 3])


def perturbation(q, corr=None, scale=1.0):
    """由標準常態亂數 q（長度 = len(Z_PERT)）產生相對密度擾動 δ(z)；corr 為相關尺度 [m]，scale 為擾動大小倍數（穩健性測試用）。"""
    L = DENS_PERT_CORR if corr is None else corr
    r = np.exp(-np.diff(Z_PERT, prepend=Z_PERT[0]) / L)
    mu = np.empty_like(Z_PERT); mu[0] = q[0]
    for k in range(1, len(Z_PERT)):
        mu[k] = r[k] * mu[k - 1] + np.sqrt(1 - r[k]**2) * q[k]
    return scale * sigma_frac(Z_PERT) * mu


def density(h, delta=None, base=None):
    """大氣密度 [kg/m³]：基準大氣 × exp(δ(h))；delta 為 perturbation() 的結果（None 為無擾動）。"""
    rho = base_density(h, base)
    if delta is not None:
        rho = rho * np.exp(np.interp(np.maximum(h, 0.0), Z_PERT, delta))
    return rho


if __name__ == "__main__":
    print(f"基準大氣 {ATM_BASE}（{MISSION_DATE[:10]}，F10.7 = {MSIS_F107}）；擾動相關尺度 {DENS_PERT_CORR/1e3:.0f} km")
    print(f"  {'高度 km':>7s}{'NRLMSIS':>12s}{'指數大氣':>12s}{'擾動 1σ':>9s}")
    for hk in [0, 10, 20, 40, 60, 80, 100, 120]:
        print(f"  {hk:7d}{base_density(hk*1e3, 'msis'):12.3e}{base_density(hk*1e3, 'exponential'):12.3e}{sigma_frac(hk*1e3)*100:8.1f}%")
