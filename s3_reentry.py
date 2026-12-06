# =====================================================================
# s3_reentry.py —— 再入彈道模型（第二階段）
# ---------------------------------------------------------------------
# 任務：由再入介面（120 km）的狀態積分至濺落，求飛行狀態、黑障時段與落點。
#   本程式提供彈道模型 simulate3d()（s2 的落點對準、s4 的蒙地卡羅都呼叫它），
#   單獨執行時計算標稱情況（標稱點火、標稱大氣、平均風場），輸出其飛行歷程。
#
# 【模型】3 自由度質點、彈道式（無升力）再入，地固座標系（隨地球自轉的直角座標，ECEF）；地球模型見 config.EARTH_MODEL
#   狀態：位置 r、相對地球的速度 v
#   dv/dt = g(r) − 2ω×v − ω×(ω×r) − ½·ρ·|v_a|·v_a·(C_D·A + C_D,傘·A_傘·充氣比例)/m
#     g(r)：重力（geo.gravity_scalar；WGS 84 + J2，或正球體點質量 −μ·r/|r|³）
#     第 2、3 項為地球自轉造成的科氏與離心加速度（ω = 7.2921159×10⁻⁵ rad/s）
#     高度 h（大氣、風、音速、開傘、濺落、黑障判斷）為橢球的大地高度（正球體模型為 |r| − RE）
#     v_a = v − w 為相對空氣的速度，w 為風速（wind.py，東、北分量轉為地固座標）
#     ρ 為大氣密度（atmosphere.py：NRLMSIS 2.0 基準 × exp(δ)，δ 為隨高度相關的擾動）
#   降落傘（config 可設定）：預設兩段式。相對空氣的 Mach 數降至 DROGUE_DEPLOY_MACH 時展開減速傘，高度降至 CHUTE_DEPLOY_ALT
#     時釋放減速傘、展開主傘；面積各在 DROGUE_INFLATE_TIME、CHUTE_INFLATE_TIME 內線性增至全開。DROGUE_ON = False 時不使用減速傘。
#     音速由 NRLMSIS 2.0 溫度求得（atmosphere.sound_speed）
#   積分：RK45，相對誤差 1e-8，最大步長 1 s；開傘、濺落以事件函數精確定位
# 【黑障】BLACKOUT_MODEL = "plasma"：開傘前、高度 ≤ BLACKOUT_TOP、且駐點平衡電子密度 > 臨界密度
#         （plasma.py；以相對空氣的速度與當地密度查表）。進入與結束時刻以連續解求根（不受輸出解析度影響）。
#         "altitude"：高度介於 BLACKOUT_BOTTOM～BLACKOUT_TOP
# 【熱通量】Sutton–Graves 駐點熱通量 q = k·√(ρ/R_n)·|v_a|³，k = 1.7415×10⁻⁴（地球大氣）
# 【時間基準】自標稱離軌點火指令時刻起算（文件 2.4 節第 6 條）；本程式的圖另以「再入介面後」標示
# 輸入：s2_entry_states.npz（標稱情況的再入介面狀態）；config.py 的返回艙、降落傘、大氣、風場、黑障參數
# 輸出：s3_nominal_trajectory.npz：標稱軌跡（0.5 s 解析度；t、r、v、緯度、經度、高度、相對空氣速度、飛行路徑角、
#         過載、熱通量、ln(n_e/n_c)、黑障旗標），供 s4、s5 使用
#       s3_nominal_trajectory.csv：同一標稱軌跡的逐點資料（每個輸出格點一列：時刻、地固座標位置與速度、緯度、經度、大地高度、
#         地速與地面航向、東北風速、相對空氣速度、Mach 數、飛行路徑角、密度、減速過載、熱通量、ln(n_e/n_c)、黑障旗標、飛行階段）
#       s3_nominal_events.csv：標稱情況的關鍵事件與數值（精度報告；含 s2 與本程式再入角的定義差）
#       s3_descent_check.csv：傘降時間檢查：模型積分與終端速度積分（獨立估算）的比較，及降落傘設計（有無減速傘、減速傘大小、
#         單段式 10 km 開傘、主傘高度與直徑）的敏感度：自同一起點至濺落的時間、15 km 以下（強風層）的時間、與模型積分的相對差
#       s3_nominal_profile.png：標稱情況的高度、速度、減速過載、熱通量歷程（黑障時段標示）
#       函式 simulate3d()、flight_profile()、profile_table()：供 s2、s4、s8 呼叫
# 執行： python s3_reentry.py
# 說明文件：《專案記錄和專案內容》第 3.6 節
# =====================================================================
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from config import *
from geo import OMEGA_E, ecef_to_llh, enu_basis, geod_scalar, gravity_scalar
from atmosphere import Z_PERT, base_density, sound_speed
from plasma import ln_ne_ratio
import wind

K_SG = 1.7415e-4      # Sutton–Graves 常數（地球）
_DZ_RHO = Z_PERT[1] - Z_PERT[0]


def _ln_rho_table(delta=None, base=None):
    """擾動後的對數密度表（Z_PERT 格點）。"""
    lr = np.log(base_density(Z_PERT, base))
    return lr if delta is None else lr + delta


def _wind_table(k):
    """風場剖面（高度格點, 東向, 北向）；k 為 None 時回傳 None（無風）；k 也可直接給 (高度, 東向, 北向) 陣列。"""
    if k is None or not WIND_ON:
        return None
    if isinstance(k, tuple):
        return np.asarray(k[0], float), np.asarray(k[1], float), np.asarray(k[2], float)
    z, U, V, _, _ = wind.profiles()
    if isinstance(k, str):
        return z, U.mean(0).astype(float), V.mean(0).astype(float)
    return z, U[int(k)].astype(float), V[int(k)].astype(float)


def _interp_uniform(x, x0, dx, y):
    """等間距格點的線性內插（純量，供積分右端函數使用；比 np.interp 快）。"""
    s = (x - x0) / dx
    if s <= 0.0:
        return y[0]
    i = int(s)
    if i >= len(y) - 1:
        return y[-1]
    f = s - i
    return y[i] * (1.0 - f) + y[i + 1] * f


def simulate3d(r0, v0, t0=0.0, delta=None, wind_k="mean", cd=CAPSULE_CD, chute_cd=CHUTE_CD, drogue_cd=DROGUE_CD,
               mass=CAPSULE_MASS, diameter=CAPSULE_DIAMETER, base=None, rotate=True,
               dt_out=1.0, dt_chute=10.0, dt_open=None, open_s=0.0, full=False, ne_factor=None, integ=None):
    """由再入介面狀態（地固座標 r0 [m]、v0 [m/s]，時刻 t0 [s]）積分至濺落。
    降落傘：DROGUE_ON 時，相對空氣的 Mach 數降至 DROGUE_DEPLOY_MACH（或高度降至 DROGUE_DEPLOY_ALT）展開減速傘，
    高度降至 CHUTE_DEPLOY_ALT 時釋放減速傘並展開主傘；不使用減速傘時，主傘於 CHUTE_DEPLOY_ALT 直接展開。
    delta：密度擾動（atmosphere.perturbation 的結果；None 為無擾動）；wind_k：風剖面編號、"mean"（平均風）、None（無風）
    或 (高度, 東向, 北向) 陣列；base：基準大氣（None 為 ATM_BASE）；ne_factor：黑障判斷的電子密度比（None 為 BLACKOUT_NE_FACTOR）。
    輸出格點：主傘展開前每 dt_out；主傘展開後 open_s 秒內每 dt_open（充氣過程，dt_open 為 None 時不另設）、之後每 dt_chute。
    integ：積分設定（dict，覆寫 method、rtol、atol、max_step；None 為預設 RK45、1e-8、最大步長 1 s；供 v4c 收斂測試）。
    回傳 dict：t、r、v（輸出格點的狀態）、t_drogue（減速傘展開；未使用為 NaN）、
    t_chute（主傘展開）、t_land、lat_land、lon_land、t_bo0、t_bo1（黑障進入、結束；無黑障為 NaN）、
    r_exit、v_exit（黑障結束當下的位置與速度，取自連續解）；
    full=True 時另含 lat、lon、h、va（相對空氣速度）、mach、gamma、g_load、q、lnratio、blackout、rho。"""
    cdA0 = cd * np.pi * diameter**2 / 4
    cdA_d = drogue_cd * np.pi * DROGUE_DIAMETER**2 / 4
    cdA_m = chute_cd * np.pi * CHUTE_DIAMETER**2 / 4
    lr = _ln_rho_table(delta, base).tolist()
    aa = sound_speed(Z_PERT).tolist()
    wt = _wind_table(wind_k)
    if wt is not None:
        zw, uw, vw = wt[0], wt[1].tolist(), wt[2].tolist()
        zw0, dzw, ztop = float(zw[0]), float(zw[1] - zw[0]), float(zw[-1])
    om = OMEGA_E if rotate else 0.0
    om2 = om * om

    def wind_ecef(h, sl, cl, so, co):
        """東、北風分量 → 地固座標（以當地的東、北方向；橢球模型為大地緯度）。"""
        if wt is None or h >= ztop:
            return 0.0, 0.0, 0.0
        ue = _interp_uniform(h, zw0, dzw, uw); vn = _interp_uniform(h, zw0, dzw, vw)
        return -ue * so - vn * sl * co, ue * co - vn * sl * so, vn * cl

    def rhs(t, Y, cdA_x, t_open, tau):
        """cdA_x：該段額外的傘阻力面積；t_open：該傘展開時刻；tau：充氣時間。"""
        x, y, z, vx, vy, vz = Y
        h, sl, cl, so, co = geod_scalar(x, y, z)
        rho = math.exp(_interp_uniform(h, 0.0, _DZ_RHO, lr))
        wx, wy, wz = wind_ecef(h, sl, cl, so, co)
        ax, ay, az = vx - wx, vy - wy, vz - wz
        va = math.sqrt(ax * ax + ay * ay + az * az)
        frac = 0.0 if t_open is None else min(max((t - t_open) / tau, 0.0), 1.0)
        k = 0.5 * rho * va * (cdA0 + cdA_x * frac) / mass
        gx, gy, gz = gravity_scalar(x, y, z)
        return [vx, vy, vz,
                gx - k * ax + 2.0 * om * vy + om2 * x,
                gy - k * ay - 2.0 * om * vx + om2 * y,
                gz - k * az]

    def hit(alt):
        f = lambda t, Y, *a: geod_scalar(Y[0], Y[1], Y[2])[0] - alt
        f.terminal, f.direction = True, -1
        return f

    def mach_ev(M):
        def f(t, Y, *a):
            h, sl, cl, so, co = geod_scalar(Y[0], Y[1], Y[2])
            wx, wy, wz = wind_ecef(h, sl, cl, so, co)
            va = math.sqrt((Y[3] - wx)**2 + (Y[4] - wy)**2 + (Y[5] - wz)**2)
            return va / _interp_uniform(h, 0.0, _DZ_RHO, aa) - M
        f.terminal, f.direction = True, -1
        return f

    opts = dict(method="RK45", rtol=1e-8, atol=[1e-3] * 3 + [1e-6] * 3, max_step=1.0, dense_output=True)
    if integ:
        opts.update(integ)
    y0 = np.r_[np.asarray(r0, float), np.asarray(v0, float)]
    segs = []
    ev_main = hit(CHUTE_DEPLOY_ALT)
    if DROGUE_ON:                                     # 第一段：無傘，至減速傘觸發或主傘高度（先到者）
        ev_d = hit(DROGUE_DEPLOY_ALT) if DROGUE_DEPLOY_ALT is not None else mach_ev(DROGUE_DEPLOY_MACH)
        sA = solve_ivp(rhs, (t0, t0 + 5000.0), y0, args=(0.0, None, 1.0), events=[ev_d, ev_main], **opts)
        segs.append(sA)
        if sA.t_events[0].size and not sA.t_events[1].size:          # 減速傘段
            td = sA.t[-1]
            sB = solve_ivp(rhs, (td, td + 20000.0), sA.y[:, -1], args=(cdA_d, td, DROGUE_INFLATE_TIME), events=ev_main, **opts)
            segs.append(sB)
        else:
            td = np.nan
    else:
        td = np.nan
        segs.append(solve_ivp(rhs, (t0, t0 + 20000.0), y0, args=(0.0, None, 1.0), events=ev_main, **opts))
    tc = segs[-1].t[-1]                                 # 主傘展開
    sC = solve_ivp(rhs, (tc, tc + 20000.0), segs[-1].y[:, -1], args=(cdA_m, tc, CHUTE_INFLATE_TIME), events=hit(0.0), **opts)
    segs.append(sC)
    tl = sC.t[-1]
    bounds = [sg.t[0] for sg in segs] + [tl]

    def SOL(tt):
        """分段連續解：時刻（純量或陣列）→ 6 × n 狀態。"""
        tt = np.atleast_1d(np.asarray(tt, float))
        Yo = np.empty((6, tt.size))
        k = np.clip(np.searchsorted(bounds, tt, side="right") - 1, 0, len(segs) - 1)
        for i_, sg in enumerate(segs):
            m = k == i_
            if m.any():
                Yo[:, m] = sg.sol(tt[m])
        return Yo

    t1 = t0 + np.arange(0.0, tc - t0, dt_out)
    if dt_open is not None and open_s > 0:                 # 主傘充氣過程（減速度變化快）以較細的格點輸出
        t2 = np.concatenate([np.arange(tc, min(tc + open_s, tl), dt_open), np.arange(tc + open_s, tl, dt_chute)])
    else:
        t2 = np.arange(tc, tl, dt_chute)
    t2 = t2[t2 < tl - 1e-6]
    t = np.concatenate([t1, t2, [tl]])
    Y = np.hstack([SOL(t1), SOL(t2) if t2.size else np.empty((6, 0)), sC.y[:, -1:]])
    r, v = Y[:3].T, Y[3:].T
    latl, lonl, _ = ecef_to_llh(r[-1])

    # ---- 黑障進入與結束：在連續解上求根 ----
    def bo_fun(tt):
        Yt = SOL(tt)[:, 0]; rr = Yt[:3]; h, sl, cl, so, co = geod_scalar(*rr)
        if BLACKOUT_MODEL == "plasma":
            rho = math.exp(_interp_uniform(h, 0.0, _DZ_RHO, lr))
            va = np.linalg.norm(Yt[3:] - np.array(wind_ecef(h, sl, cl, so, co)))
            return min(BLACKOUT_TOP - h, float(ln_ne_ratio(np.array([va]), np.array([rho]), factor=ne_factor)[0]))
        return min(BLACKOUT_TOP - h, h - BLACKOUT_BOTTOM)
    gb = np.array([bo_fun(tt) for tt in t1])
    inside = np.where(gb > 0)[0]
    t_bo0 = t_bo1 = np.nan
    if inside.size:
        i0, i1 = inside[0], inside[-1]
        t_bo0 = brentq(bo_fun, t1[i0 - 1], t1[i0], xtol=1e-4) if i0 > 0 else t1[0]
        t_hi = t1[i1 + 1] if i1 + 1 < len(t1) else tc
        t_bo1 = brentq(bo_fun, t1[i1], t_hi, xtol=1e-4) if bo_fun(t_hi) < 0 else t_hi
    Yx = SOL(t_bo1)[:, 0] if np.isfinite(t_bo1) else np.full(6, np.nan)
    out = dict(t=t, r=r, v=v, t_drogue=td, t_chute=tc, t_land=tl, lat_land=float(latl), lon_land=float(lonl),
               t_bo0=t_bo0, t_bo1=t_bo1, r_exit=Yx[:3], v_exit=Yx[3:])
    if not full:
        return out
    out.update(flight_profile(t, r, v, td, tc, t_bo0, t_bo1, delta, wind_k, cd, chute_cd, drogue_cd, mass, diameter, base, ne_factor))
    return out


def flight_profile(t, r, v, td, tc, t_bo0, t_bo1, delta=None, wind_k="mean", cd=CAPSULE_CD, chute_cd=CHUTE_CD,
                   drogue_cd=DROGUE_CD, mass=CAPSULE_MASS, diameter=CAPSULE_DIAMETER, base=None, ne_factor=None):
    """輸出格點上的飛行狀態（與 simulate3d 同一組密度、風場與傘參數）：t、r、v 為 simulate3d 的輸出格點與狀態，
    td、tc、t_bo0、t_bo1 為其事件時刻。回傳 lat、lon、h（大地高度）、va（相對空氣速度）、mach、gamma（相對空氣的飛行路徑角）、
    g_load（減速過載）、q（駐點熱通量）、lnratio（ln(n_e/n_c)，開傘前）、blackout、rho，以及 wind_e、wind_n（東、北風速）、
    ground_speed、heading（相對地球的速度與地面航向）。供 simulate3d(full=True) 與 s4 的逐點資料輸出。"""
    t, r, v = np.asarray(t, float), np.asarray(r, float), np.asarray(v, float)
    cdA0 = cd * np.pi * diameter**2 / 4
    cdA_d = drogue_cd * np.pi * DROGUE_DIAMETER**2 / 4
    cdA_m = chute_cd * np.pi * CHUTE_DIAMETER**2 / 4
    lr = _ln_rho_table(delta, base).tolist()
    wt = _wind_table(wind_k)
    lat, lon, h = ecef_to_llh(r)
    rho = np.exp(np.interp(np.maximum(h, 0.0), Z_PERT, np.asarray(lr)))
    e_, n_, u_ = enu_basis(lat, lon)
    if wt is not None:
        ue = np.interp(h, wt[0], wt[1], right=0.0); vn = np.interp(h, wt[0], wt[2], right=0.0)
        w = ue[:, None] * e_ + vn[:, None] * n_
    else:
        ue = vn = np.zeros(len(t))
        w = np.zeros_like(v)
    va_vec = v - w; va = np.linalg.norm(va_vec, axis=1)
    gamma = np.arcsin(np.clip(np.sum(va_vec * u_, axis=1) / np.maximum(va, 1e-9), -1, 1))
    fd_ = np.clip((t - td) / DROGUE_INFLATE_TIME, 0, 1) * ((t >= td) & (t < tc)) if np.isfinite(td) else 0.0 * t
    fm_ = np.clip((t - tc) / CHUTE_INFLATE_TIME, 0, 1) * (t >= tc)
    g_load = 0.5 * rho * va**2 * (cdA0 + cdA_d * fd_ + cdA_m * fm_) / mass / G0
    pre = t < tc
    q = np.where(pre, K_SG * np.sqrt(rho / NOSE_RADIUS) * va**3, 0.0)
    lnr = np.where(pre, ln_ne_ratio(va, rho, factor=ne_factor), np.nan)
    blackout = (t >= t_bo0) & (t <= t_bo1) if np.isfinite(t_bo0) else np.zeros(len(t), bool)
    return dict(lat=lat, lon=lon, h=h, va=va, mach=va / sound_speed(h), gamma=gamma, g_load=g_load, q=q, lnratio=lnr,
                blackout=blackout, rho=rho, wind_e=ue, wind_n=vn, ground_speed=np.linalg.norm(v, axis=1),
                heading=np.degrees(np.arctan2(np.sum(v * e_, axis=1), np.sum(v * n_, axis=1))) % 360)


PROFILE_COLS = [("t_s", "t", 1), ("x_m", "x", 1), ("y_m", "y", 1), ("z_m", "z", 1), ("vx_mps", "vx", 1), ("vy_mps", "vy", 1),
                ("vz_mps", "vz", 1), ("lat_deg", "lat", 1), ("lon_deg", "lon", 1), ("alt_km", "h", 1e-3),
                ("ground_speed_mps", "ground_speed", 1), ("heading_deg", "heading", 1), ("wind_e_mps", "wind_e", 1),
                ("wind_n_mps", "wind_n", 1), ("airspeed_mps", "va", 1), ("mach", "mach", 1), ("fpa_air_deg", "gamma", None),
                ("density_kgm3", "rho", 1), ("g_load", "g_load", 1), ("heat_flux_Wcm2", "q", 1e-4), ("ln_ne_nc", "lnratio", 1),
                ("blackout", "blackout", 1)]


PROFILE_DIGITS = {**{c: 10 for c in ("t_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps")}, "lat_deg": 9, "lon_deg": 9}   # 有效位數


def profile_table(t, r, v, prof, td, tc):
    """逐點資料表（欄名 → 數值陣列）：t、r、v 與 flight_profile 的結果，另加飛行階段（0 無傘、1 減速傘、2 主傘）。"""
    src = {**prof, **dict(t=np.asarray(t, float), x=r[:, 0], y=r[:, 1], z=r[:, 2], vx=v[:, 0], vy=v[:, 1], vz=v[:, 2])}
    tab = {c: (np.degrees(src[k]) if f is None else src[k] * f) for c, k, f in PROFILE_COLS}
    tab["blackout"] = tab["blackout"].astype(int)
    tab["phase"] = np.where(src["t"] >= tc, 2, np.where(np.isfinite(td) & (src["t"] >= td), 1, 0))
    return tab


def state_at(res, tt):
    """由輸出格點內插任意時刻的位置與速度（線性內插；供需要事件時刻狀態的程式使用）。"""
    r = np.array([np.interp(tt, res["t"], res["r"][:, k]) for k in range(3)])
    v = np.array([np.interp(tt, res["t"], res["v"][:, k]) for k in range(3)])
    return r, v


if __name__ == "__main__":
    import csv, time
    import matplotlib.pyplot as plt
    setup_plot()
    S = np.load(out("s2", "s2_entry_states.npz"))
    ln_ne_ratio(np.array([7000.0]), np.array([1e-4]))          # 先建立（或讀入）電漿查表
    t0 = time.time()
    nom = simulate3d(S["r_ei"][0], S["v_ei"][0], float(S["t_ei"][0]), wind_k="mean", dt_out=0.5, dt_chute=1.0, full=True)
    tei = float(S["t_ei"][0])
    print(f"標稱情況積分完成（{time.time()-t0:.1f} s）；基準大氣 {ATM_BASE}，風場 {'平均探空剖面' if WIND_ON else '無'}，地球自轉納入")
    pre = nom["t"] < nom["t_chute"]
    hot = (nom["t"] < nom["t_drogue"]) if np.isfinite(nom["t_drogue"]) else pre
    i_g = np.argmax(np.where(hot, nom["g_load"], 0)); i_q = np.argmax(nom["q"])
    post = ~pre; i_c = np.argmax(np.where(post, nom["g_load"], 0))
    at = lambda key, tt: float(np.interp(tt, nom["t"], nom[key]))
    td_, tc_, tl_ = nom["t_drogue"], nom["t_chute"], nom["t_land"]
    t_top = td_ if np.isfinite(td_) else tc_
    t15 = float(np.interp(-15e3, -nom["h"], nom["t"]))          # 降過 15 km 的時刻（強風層）
    rows = [("再入介面時刻（自點火）", "s", tei),
            ("再入介面速度（相對地球）", "m/s", nom["va"][0]),
            ("再入介面飛行路徑角（相對地球）", "deg", np.degrees(nom["gamma"][0])),
            ("再入角（s2，地心徑向定義）", "deg", np.degrees(float(S["gamma_rel"][0]))),
            ("再入角定義差（本表的橢球法線定義 − s2 的地心徑向定義）", "deg", np.degrees(nom["gamma"][0]) - np.degrees(float(S["gamma_rel"][0]))),
            ("最大減速過載", "g", nom["g_load"][i_g]), ("最大過載高度", "km", nom["h"][i_g] / 1e3),
            ("最大熱通量", "W/cm2", nom["q"][i_q] / 1e4), ("最大熱通量高度", "km", nom["h"][i_q] / 1e3),
            ("累積加熱量", "kJ/cm2", np.trapezoid(nom["q"][pre], nom["t"][pre]) / 1e7),
            ("黑障進入（自點火）", "s", nom["t_bo0"]), ("黑障進入高度", "km", at("h", nom["t_bo0"]) / 1e3),
            ("黑障結束（自點火）", "s", nom["t_bo1"]), ("黑障結束高度", "km", at("h", nom["t_bo1"]) / 1e3),
            ("黑障結束速度（相對空氣）", "m/s", at("va", nom["t_bo1"])), ("黑障長度", "s", nom["t_bo1"] - nom["t_bo0"])]
    if np.isfinite(td_):
        rows += [("減速傘展開（自點火）", "s", td_), ("減速傘展開高度", "km", at("h", td_) / 1e3),
                 ("減速傘展開 Mach 數", "-", at("mach", td_)), ("減速傘展開速度", "m/s", at("va", td_))]
    rows += [("主傘展開（自點火）", "s", tc_), ("主傘展開高度", "km", at("h", tc_) / 1e3), ("主傘展開時速度", "m/s", at("va", tc_)),
             ("主傘展開衝擊過載", "g", nom["g_load"][i_c]),
             ("濺落時刻（自點火）", "s", tl_), ("濺落速度", "m/s", nom["va"][-1]),
             ("主傘傘降時間", "s", tl_ - tc_), ("開傘至濺落總時間（減速傘或主傘展開起）", "s", tl_ - t_top),
             ("15 km 以下至濺落的時間（強風層）", "s", tl_ - t15),
             ("落點緯度", "deg", nom["lat_land"]), ("落點經度", "deg", nom["lon_land"])]
    print("\n【標稱情況】")
    for name, unit, x in rows:
        print(f"  {name:30s}{x:12.3f} {unit}")
    with open(out("s3", "s3_nominal_events.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["項目", "單位", "數值"])
        w.writerows([[n, u, f"{x:.6g}"] for n, u, x in rows])
    keep = ["t", "r", "v", "lat", "lon", "h", "va", "mach", "gamma", "g_load", "q", "lnratio", "blackout", "rho"]
    np.savez(out("s3", "s3_nominal_trajectory.npz"), t_drogue=td_, t_chute=tc_, t_land=tl_, t_bo0=nom["t_bo0"], t_bo1=nom["t_bo1"],
             t_ei=tei, lat_land=nom["lat_land"], lon_land=nom["lon_land"], **{k: nom[k] for k in keep})
    save_columns(out("s3", "s3_nominal_trajectory.csv"), profile_table(nom["t"], nom["r"], nom["v"], nom, td_, tc_), PROFILE_DIGITS)
    print("已存資料 s3_nominal_events.csv、s3_nominal_trajectory.npz、s3_nominal_trajectory.csv")

    # ---------- 傘降時間檢查：終端速度積分（獨立估算）與降落傘設計的敏感度 ----------
    cdA_cap = CAPSULE_CD * np.pi * CAPSULE_DIAMETER**2 / 4
    area = lambda d_, c_: c_ * np.pi * d_**2 / 4
    h_top = at("h", t_top)                                     # 比較的起點：預設設計的第一個傘展開高度
    def stages(st):
        """各段（上界, 下界, 總阻力面積）以終端速度積分：回傳（總時間, 15 km 以下時間, 海平面終端速度）。"""
        T = T15 = 0.0
        for hi, lo, cdA in st:
            zz = np.linspace(lo, hi, 4001)
            vt = np.sqrt(2 * CAPSULE_MASS * MU / (RE + zz)**2 / (base_density(zz) * cdA))
            T += np.trapezoid(1.0 / vt, zz)
            z2 = zz[zz <= 15e3]
            if z2.size > 1:
                T15 += np.trapezoid(1.0 / vt[zz <= 15e3], z2)
        return T, T15, vt[0]
    dA, mA = area(DROGUE_DIAMETER, DROGUE_CD), area(CHUTE_DIAMETER, CHUTE_CD)
    H = CHUTE_DEPLOY_ALT
    designs = [("預設設計" + ("：減速傘 + 主傘" if DROGUE_ON else "：主傘"),
                [(h_top, H, cdA_cap + (dA if DROGUE_ON else 0.0)), (H, 0.0, cdA_cap + mA)]),
               ("不使用減速傘，主傘於同一高度", [(h_top, H, cdA_cap), (H, 0.0, cdA_cap + mA)]),
               ("減速傘直徑 1.4 倍艙體（Genesis 比例）", [(h_top, H, cdA_cap + area(1.4 * CAPSULE_DIAMETER, DROGUE_CD)), (H, 0.0, cdA_cap + mA)]),
               ("單段式：10 km 開主傘（隼鳥二號）", [(h_top, 10e3, cdA_cap), (10e3, 0.0, cdA_cap + mA)]),
               ("主傘展開 5 km", [(h_top, 5e3, cdA_cap + (dA if DROGUE_ON else 0.0)), (5e3, 0.0, cdA_cap + mA)])]
    for dc in (4.0, 5.0, 8.0):
        designs.append((f"主傘直徑 {dc:g} m", [(h_top, H, cdA_cap + (dA if DROGUE_ON else 0.0)), (H, 0.0, cdA_cap + area(dc, CHUTE_CD))]))
    drows = [["模型積分（s3 標稱情況，含開傘減速、平均風）", f"{h_top/1e3:.2f}", f"{tl_ - t_top:.1f}", f"{(tl_ - t_top)/60:.2f}",
              f"{(tl_ - t15)/60:.2f}", f"{nom['va'][-1]:.2f}", "simulate3d", "0.0"]]
    for name, st in designs:
        T, T15, v0_ = stages(st)
        drows.append([name, f"{h_top/1e3:.2f}", f"{T:.1f}", f"{T/60:.2f}", f"{T15/60:.2f}", f"{v0_:.2f}",
                      "終端速度積分 t = ∫ dh / v_t，v_t = √(2mg / (ρ·ΣC_D·A))", f"{(T / (tl_ - t_top) - 1) * 100:+.1f}"])
    with open(out("s3", "s3_descent_check.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["設計", "起點高度_km", "起點至濺落時間_s", "起點至濺落時間_min", "15km以下時間_min", "海平面終端速度_mps", "方法",
                    "起點至濺落時間與模型積分的相對差_%"])
        w.writerows(drows)
    print(f"開傘至濺落：模型 {(tl_ - t_top)/60:.1f} 分鐘（15 km 以下 {(tl_ - t15)/60:.1f} 分鐘）；"
          f"終端速度積分 {stages(designs[0][1])[0]/60:.1f} 分鐘；已存資料 s3_descent_check.csv")

    # ---------- 圖：標稱情況的飛行歷程（再入介面至主傘展開） ----------
    m = pre
    tt = nom["t"][m] - tei
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for a, y, lab in [(ax[0, 0], nom["h"][m] / 1e3, "高度 (km)"), (ax[0, 1], nom["va"][m] / 1e3, "相對空氣速度 (km/s)"),
                      (ax[1, 0], nom["g_load"][m], "減速過載 (g)"), (ax[1, 1], nom["q"][m] / 1e4, "駐點熱通量 (W/cm²)")]:
        a.plot(tt, y, color="C0", lw=1.4)
        a.axvspan(nom["t_bo0"] - tei, nom["t_bo1"] - tei, color="C1", alpha=0.15, lw=0, label="黑障")
        a.set_ylabel(lab); a.grid(alpha=0.3)
    ax[0, 0].legend(loc="upper right")
    for a in ax[1]: a.set_xlabel("再入介面後時間 (s)")
    fig.tight_layout(); fig.savefig(out("s3", "s3_nominal_profile.png"), dpi=130); print("已存圖 s3_nominal_profile.png")
    plt.show()
