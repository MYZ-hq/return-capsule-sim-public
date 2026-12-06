# =====================================================================
# plasma.py —— 再入電漿與通訊黑障判斷（共用工具）
# ---------------------------------------------------------------------
# 任務：由返回艙速度與當地大氣密度，求艙體前方（駐點區）的電子數密度 n_e，
#   與發射頻率 F_TX 的臨界電子密度 n_c 比較，判斷是否處於黑障。
#
# 【模型】
#   (1) 平衡空氣：N2、O2、NO、N、O、NO+、e⁻ 七種成分（忽略氬與其他離子）。
#       各成分的配分函數以剛性轉子 + 諧振子 + 電子能階計算，平衡常數由配分函數與
#       解離能、游離能求得（統計熱力學；分子常數取自 NIST 標準值）。
#   (2) 正震波：質量、動量、能量守恆，震波後為化學平衡，疊代求震波後狀態。
#   (3) 駐點：震波後氣流等熵減速至停滯（總焓不變，壓力 p0 ≈ p2 + ½ρ2u2²），
#       在 (T0, p0) 求平衡電子密度。
#   (4) 臨界電子密度 n_c = ε0·m_e·(2πf)²/e²（電漿頻率等於發射頻率）；
#       BLACKOUT_NE_FACTOR·n_e > n_c 時電波無法穿透，判定為黑障。
#   結果先在（速度, 大氣密度）格點上算成表，存於 plasma_table.npz，之後內插查表。
#
# 【適用範圍與限制】
#   - 平衡假設：高空（約 80～90 km 以上）氣體稀薄、反應來不及達到平衡，實際電子密度
#     低於平衡值；因此黑障只在 BLACKOUT_TOP 以下判斷。本專題關心的是黑障「結束」，
#     發生在較低高度，平衡假設較適用。
#   - 駐點電子密度為艙體周圍的最大值；天線若位於側面或背面，電子密度較低，
#     以 BLACKOUT_NE_FACTOR 修正（預設 1：以駐點值判斷，偏保守，黑障結束較晚）。
#   - 未計入碰撞造成的衰減與鏈路餘裕；n_e > n_c 為簡化判據。
#
# 【輸入】 config.py：F_TX、ATM_T_INF、BLACKOUT_NE_FACTOR
# 【輸出】 plasma_table.npz（快取，可刪除，下次自動重建）
#          函式 ln_ne()、n_crit()、ln_ne_ratio()：供 s3、s5 呼叫
# 說明文件：《專案記錄和專案內容》第 3.16 節
# =====================================================================
import os
import numpy as np
from config import *

KB = 1.380649e-23        # 波茲曼常數 [J/K]
HP = 6.62607015e-34      # 普朗克常數 [J·s]
ME = 9.1093837015e-31    # 電子質量 [kg]
AMU = 1.66053906660e-27  # 原子質量單位 [kg]
QE = 1.602176634e-19     # 基本電荷 [C]
EPS0 = 8.8541878128e-12  # 真空介電係數 [F/m]
EV_K = QE / KB           # 1 eV 對應的溫度 [K]

# ---------- 分子常數（NIST Chemistry WebBook；Huber & Herzberg） ----------
D_N2, D_O2, D_NO = 9.759, 5.116, 6.497   # 解離能 D0 [eV]
IE_NO = 9.264                            # NO 游離能 [eV]
N_TO_O = 2 * 0.7808 / (2 * 0.2095)       # 乾空氣的 N、O 原子數比（忽略氬）
E0_NO = (D_N2 / 2 + D_O2 / 2 - D_NO) * EV_K
# 名稱: (質量 [amu], 對稱數 σ（原子為 0）, θ_rot [K], θ_vib [K], 電子能階 [(簡併度, 能量 [K])], 零點能 [K])
SPECIES = {
    "N2":  (28.0134, 2, 2.875, 3393.0, [(1, 0.0), (3, 72230.0)], 0.0),
    "O2":  (31.9988, 2, 2.080, 2273.0, [(3, 0.0), (2, 11390.0), (1, 18985.0)], 0.0),
    "NO":  (30.0061, 1, 2.453, 2739.0, [(2, 0.0), (2, 174.0)], E0_NO),
    "N":   (14.0067, 0, 0.0, 0.0, [(4, 0.0), (10, 27660.0), (6, 41490.0)], D_N2 / 2 * EV_K),
    "O":   (15.9994, 0, 0.0, 0.0, [(5, 0.0), (3, 228.0), (1, 326.0), (5, 22830.0), (1, 48620.0)], D_O2 / 2 * EV_K),
    "NO+": (30.0061 - ME / AMU, 1, 2.873, 3419.0, [(1, 0.0)], E0_NO + IE_NO * EV_K),
    "e":   (ME / AMU, 0, 0.0, 0.0, [(2, 0.0)], 0.0),
}
TABLE_FILE = "plasma_table.npz"
TABLE_VERSION = 1


def _lnQ(name, T):
    """每單位體積的配分函數取自然對數 [ln(1/m³)]。"""
    m, sig, thr, thv, el, _ = SPECIES[name]
    lq = 1.5 * np.log(2 * np.pi * m * AMU * KB * T / HP**2)
    if sig:
        lq = lq + np.log(T / (sig * thr)) - np.log1p(-np.exp(-thv / T))
    return lq + np.log(sum(g * np.exp(-th / T) for g, th in el))


def _energy(name, T):
    """每個粒子的焓 / k [K]：移動 5/2·T + 轉動 + 振動 + 電子激發 + 零點能。"""
    m, sig, thr, thv, el, e0 = SPECIES[name]
    e = 2.5 * T + e0
    if sig:
        e = e + T + thv / np.expm1(thv / T)
    z = sum(g * np.exp(-th / T) for g, th in el)
    return e + sum(g * th * np.exp(-th / T) for g, th in el) / z


def equilibrium(T, p):
    """平衡空氣在溫度 T [K]、壓力 p [Pa] 下各成分的數密度 [1/m³]（dict），可輸入陣列。"""
    T, p = np.broadcast_arrays(np.asarray(T, float), np.asarray(p, float))
    L = {s: _lnQ(s, T) for s in SPECIES}
    E = {s: SPECIES[s][5] for s in SPECIES}
    # 平衡常數（以原子 N、O 表示其他成分）：ln n_s = Σ 原子 ln n − ln K_s
    lk_n2 = 2 * L["N"] - L["N2"] - (2 * E["N"] - E["N2"]) / T
    lk_o2 = 2 * L["O"] - L["O2"] - (2 * E["O"] - E["O2"]) / T
    lk_no = L["N"] + L["O"] - L["NO"] - (E["N"] + E["O"] - E["NO"]) / T
    lk_ion = L["N"] + L["O"] - L["NO+"] - L["e"] - (E["N"] + E["O"] - E["NO+"]) / T     # N + O ⇌ NO⁺ + e⁻
    ln_ntot = np.log(p / (KB * T))
    a = 0.5 * (np.log(0.79) + ln_ntot + lk_n2)        # 初值：未解離空氣
    b = 0.5 * (np.log(0.21) + ln_ntot + lk_o2)

    def comp(a, b):
        return dict(N2=np.exp(2 * a - lk_n2), O2=np.exp(2 * b - lk_o2), NO=np.exp(a + b - lk_no),
                    N=np.exp(a), O=np.exp(b), ion=np.exp(0.5 * (a + b - lk_ion)))
    for _ in range(200):
        n = comp(a, b)
        tot = n["N2"] + n["O2"] + n["NO"] + n["N"] + n["O"] + 2 * n["ion"]
        NA = 2 * n["N2"] + n["NO"] + n["N"] + n["ion"]
        OA = 2 * n["O2"] + n["NO"] + n["O"] + n["ion"]
        f1 = np.log(tot) - ln_ntot
        f2 = np.log(NA) - np.log(OA) - np.log(N_TO_O)
        # 解析 Jacobian（對 a = ln n_N、b = ln n_O 的偏導數）
        t_a = 2 * n["N2"] + n["NO"] + n["N"] + n["ion"]
        t_b = 2 * n["O2"] + n["NO"] + n["O"] + n["ion"]
        j11, j12 = t_a / tot, t_b / tot
        j21 = (4 * n["N2"] + n["NO"] + n["N"] + 0.5 * n["ion"]) / NA - (n["NO"] + 0.5 * n["ion"]) / OA
        j22 = (n["NO"] + 0.5 * n["ion"]) / NA - (4 * n["O2"] + n["NO"] + n["O"] + 0.5 * n["ion"]) / OA
        det = j11 * j22 - j12 * j21
        da = np.clip(-(f1 * j22 - f2 * j12) / det, -2, 2)
        db = np.clip(-(j11 * f2 - j21 * f1) / det, -2, 2)
        a, b = a + da, b + db
        if max(np.abs(da).max(), np.abs(db).max()) < 1e-10:
            break
    n = comp(a, b)
    return {"N2": n["N2"], "O2": n["O2"], "NO": n["NO"], "N": n["N"], "O": n["O"], "NO+": n["ion"], "e": n["ion"]}


def state(T, p):
    """平衡空氣的密度 ρ [kg/m³]、比焓 h [J/kg]、電子數密度 n_e [1/m³]。"""
    n = equilibrium(T, p)
    rho = sum(n[s] * SPECIES[s][0] * AMU for s in n)
    h = KB * sum(n[s] * _energy(s, np.asarray(T, float)) for s in n) / rho
    return rho, h, n["e"]


def _T_from_hp(h, p, lo=150.0, hi=30000.0):
    """由比焓與壓力反求平衡溫度（對 ln T 二分法）。"""
    a, b = np.full_like(h, np.log(lo)), np.full_like(h, np.log(hi))
    for _ in range(45):
        m = 0.5 * (a + b)
        hm = state(np.exp(m), p)[1]
        a, b = np.where(hm < h, m, a), np.where(hm < h, b, m)
    return np.exp(0.5 * (a + b))


def stagnation(V, rho1, T1=None):
    """正震波 + 平衡化學 + 等熵減速至駐點。回傳 dict（T2、p2、T0、p0、n_e0 等）。"""
    T1 = ATM_T_INF if T1 is None else T1
    V, rho1 = np.broadcast_arrays(np.asarray(V, float), np.asarray(rho1, float))
    p1 = rho1 * KB * T1 / (28.96 * AMU)
    h1 = state(np.full_like(V, T1), p1)[1]
    eps = np.full_like(V, 0.1)                         # 密度比 ρ1/ρ2
    for _ in range(30):
        p2 = p1 + rho1 * V**2 * (1 - eps)
        h2 = h1 + 0.5 * V**2 * (1 - eps**2)
        T2 = _T_from_hp(h2, p2)
        rho2 = state(T2, p2)[0]
        eps_new = rho1 / rho2
        if np.abs(eps_new - eps).max() < 1e-7:
            eps = eps_new
            break
        eps = 0.5 * (eps + eps_new)
    p2 = p1 + rho1 * V**2 * (1 - eps); h2 = h1 + 0.5 * V**2 * (1 - eps**2)
    T2 = _T_from_hp(h2, p2); rho2 = state(T2, p2)[0]
    p0 = p2 + 0.5 * rho2 * (eps * V)**2
    T0 = _T_from_hp(h1 + 0.5 * V**2, p0)
    return dict(T2=T2, p2=p2, rho2=rho2, T0=T0, p0=p0, ne0=state(T0, p0)[2])


def _table():
    """（速度, ln 大氣密度）格點上的駐點 ln n_e；有快取檔則直接讀取。"""
    key = np.array([TABLE_VERSION, ATM_T_INF])
    if os.path.exists(TABLE_FILE):
        d = np.load(TABLE_FILE)
        if np.array_equal(d["key"], key):
            return d["V"], d["lrho"], d["lne"]
    V = np.linspace(500.0, 9000.0, 69)
    lrho = np.linspace(np.log(1e-8), np.log(1.3), 81)
    VV, RR = np.meshgrid(V, lrho, indexing="ij")
    print("建立電漿查表（第一次執行需要數十秒）…")
    lne = np.log(np.maximum(stagnation(VV, np.exp(RR))["ne0"], 1.0))
    np.savez(TABLE_FILE, key=key, V=V, lrho=lrho, lne=lne)
    return V, lrho, lne


_INTERP = None


def ln_ne(v, rho):
    """駐點電子數密度的自然對數 [ln(1/m³)]。v [m/s]、rho [kg/m³] 可為陣列。"""
    global _INTERP
    if _INTERP is None:
        from scipy.interpolate import RegularGridInterpolator
        V, lrho, lne = _table()
        _INTERP = RegularGridInterpolator((V, lrho), lne, bounds_error=False, fill_value=None)
    v = np.clip(np.asarray(v, float), 500.0, 9000.0)
    lr = np.clip(np.log(np.maximum(np.asarray(rho, float), 1e-30)), np.log(1e-8), np.log(1.3))
    out = _INTERP(np.column_stack([v.ravel(), lr.ravel()])).reshape(v.shape)
    return np.where(np.asarray(v) <= 500.0, 0.0, out)


def n_crit(f=F_TX):
    """臨界電子數密度 [1/m³]：電漿頻率等於 f。"""
    return EPS0 * ME * (2 * np.pi * f)**2 / QE**2


def ln_ne_ratio(v, rho, f=F_TX, factor=None):
    """ln(factor · n_e / n_c)：大於 0 表示電波無法穿透（黑障）。factor 預設為 BLACKOUT_NE_FACTOR。"""
    factor = BLACKOUT_NE_FACTOR if factor is None else factor
    return ln_ne(v, rho) + np.log(factor) - np.log(n_crit(f))


if __name__ == "__main__":
    # 合理性檢查（非驗證）：平衡空氣成分、正震波後溫度、駐點電子密度
    for T in [2000, 3000, 4000, 6000, 8000, 10000]:
        n = equilibrium(T, 101325.0); tot = sum(n.values())
        print(f"1 atm, {T:5d} K：" + "，".join(f"{s} {n[s]/tot:.2e}" for s in ["N2", "O2", "NO", "N", "O", "e"]))
    from atmosphere import density
    for V, h in [(7800, 80e3), (7000, 65e3), (6000, 60e3), (5000, 56e3), (4000, 52e3), (3000, 48e3)]:
        r = stagnation(np.array([V]), np.array([density(h)]))
        print(f"V {V} m/s, h {h/1e3:.0f} km：T2 {r['T2'][0]:.0f} K，T0 {r['T0'][0]:.0f} K，p0 {r['p0'][0]:.0f} Pa，"
              f"n_e0 {r['ne0'][0]:.2e} m⁻³（n_c = {n_crit():.2e}）")
