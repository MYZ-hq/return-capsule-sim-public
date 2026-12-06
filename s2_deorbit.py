# =====================================================================
# s2_deorbit.py —— 離軌點火、再入介面條件與落點對準（第二階段）
# =====================================================================
# 任務：(1) 決定在軌軌道的方位與離軌點火位置，使標稱軌跡落在預定落點（落點對準）；
#       (2) 對標稱點火與 MC_SAMPLES 個點火誤差情況，求返回艙抵達再入介面（120 km）時的狀態，交給 s3、s4。
#   模擬範圍：點火 → 再入介面（尚未進入大氣，大氣段由 s3 計算）。
#
# 【座標與時間】慣性座標（ECI）在標稱點火時刻 t = 0 與地固座標（ECEF）重合；之後地固座標以 ω 繞 z 軸轉動。
#   時間一律自標稱離軌點火指令時刻起算。
# 【在軌軌道】圓軌道，半徑 r0 = RE + ORBIT_ALT（或由 ORBIT_TLE 求平均高度）、傾角 i，
#   方位以升交點經度 Ω（t = 0 時的慣性經度）與點火點的緯度幅角 u_b 描述。
# 【點火】瞬時點火（推力約 172 N、點火約 3 分鐘，以瞬時近似）。點火時刻誤差 Δt 使點火點沿軌道前移 n·Δt。
#   Δv 向量（沿軌 T、徑向 R、軌道面法向 W）= Δv·(−cosα·cosβ, sinα·cosβ, sinβ)，α 為俯仰、β 為偏航
# 【滑行】點火後至再入介面（120 km）大氣阻力可忽略，只有重力；地球模型見 config.EARTH_MODEL：
#   "wgs84_j2"：重力含 J2，沒有解析解，於地固座標數值積分（DOP853，相對誤差 1e-11），在大地高度 ENTRY_INTERFACE_ALT 停止。
#   "sphere"  ：二體問題的解析解（克卜勒軌道）：由點火後的 r、v 求偏心率向量、半通徑與半長軸，
#     再入介面在下降段 θ_EI = 2π − arccos((p/r_EI − 1)/e)，飛行時間由克卜勒方程求得。
#   兩者皆轉為地固座標：r_F = R_z(−ωt)·r_I，v_F = R_z(−ωt)·v_I − ω × r_F。
#   再入角 γ 以位置向量為準（γ = arcsin(r·v / |r||v|)），與 v3 相同；橢球上大地法線與位置向量最多相差約 0.19°。
# 【落點對準】標稱點火、標稱大氣與平均風場下，以 s3 的彈道模型積分至濺落：
#   (a) 落點緯度只取決於 u_b（地球與大氣對 z 軸對稱），以割線法求 u_b 使落點緯度等於 TARGET_LAT；
#   (b) Ω 改變 δ 時整條軌跡繞 z 軸轉 δ，落點經度恰好改變 δ，故 Ω 一步即可對準 TARGET_LON。
#   PASS_DIRECTION 決定以下降段（由北往南）或上升段抵達。
# 【誤差】（1σ，見 config.py）點火量 SIG_DV_FRAC、方向 SIG_POINT_DEG（俯仰、偏航）、時刻 SIG_TIGN_S；
#   MC_SAMPLES 組，拉丁超立方抽樣，亂數種子 MC_SEED
# 【輸入】 config.py：ORBIT_ALT、ORBIT_INC 或 ORBIT_TLE、DEORBIT_MODE、DEORBIT_DV 或 ENTRY_GAMMA_DEG、DEORBIT_PITCH_DEG、
#          SAT_MASS_AT_BURN、DEORBIT_THRUST、ENTRY_CORRIDOR_DEG、ENTRY_INTERFACE_ALT、TARGET_LAT/LON、PASS_DIRECTION、
#          MC_SAMPLES、MC_SAMPLING、MC_SEED、SIG_DV_FRAC、SIG_POINT_DEG、SIG_TIGN_S
# 【輸出】 s2_entry_states.npz：第 0 筆為標稱情況，其後為點火誤差情況（欄位見 STATE_KEYS；r_ei、v_ei 為地固座標）；
#          另含 Omega、u_b、orbit_alt、orbit_inc、burn_lat、burn_lon、dv_nominal
#          s2_targeting.csv：落點對準結果（精度報告）
#          s2_entry_states.csv：同上，每個情況一列（點火誤差、再入介面時刻、位置、速度、再入角、相對標稱的沿航向與橫向位置、近地點高度）
#          s2_entry_dispersion.csv：點火誤差情況的再入介面狀態統計（最小、標稱、最大、1σ、99.73% 範圍、受控再入範圍內的比例）
#          timeseries/case_<i>.csv（EXPORT_TIMESERIES）：每個情況的滑行段逐點資料（點火至再入介面，每 EXPORT_COAST_DT 秒；
#            時刻、地固座標位置與速度、緯度、經度、大地高度、速度、飛行路徑角、地面航向）
#          s2_entry_conditions.png：(a) 再入角與點火量；(b) 各情況的再入介面位置與再入角
#          函式 deorbit3d()、coast_state()、coast_ecef()、coast_table()、orbit_rv()、burn_cases()：供 s4、s8、v4a 呼叫
# 執行： python s2_deorbit.py
# 說明文件：《專案記錄和專案內容》第 3.5 節
# =====================================================================
import os
import numpy as np
from scipy.integrate import solve_ivp
from config import *
from geo import OMEGA_E, ELLIPSOID, ecef_to_llh, enu_basis, local_en, rot_z, geod_scalar, gravity_scalar


def resolve_orbit():
    """在軌軌道：有 ORBIT_TLE 時由 TLE 計算（平均運動 → 半長軸 → 平均高度；傾角），否則用 ORBIT_ALT、ORBIT_INC。"""
    if not ORBIT_TLE:
        return ORBIT_ALT, ORBIT_INC, "預設（ELS-R100）"
    from skyfield.api import EarthSatellite, load
    sat = EarthSatellite(ORBIT_TLE[0], ORBIT_TLE[1], "user", load.timescale())
    n = sat.model.no_kozai / 60.0                       # [rad/s]
    a = (MU / n**2) ** (1 / 3)
    if sat.model.ecco > 0.01:
        print(f"注意：TLE 偏心率 {sat.model.ecco:.4f}，本模型以平均高度的圓軌道近似")
    return a - RE, np.degrees(sat.model.inclo), f"TLE（NORAD {sat.model.satnum}）"


ORBIT_ALT_USED, ORBIT_INC_USED, ORBIT_SOURCE = resolve_orbit()
R0 = RE + ORBIT_ALT_USED
VC = np.sqrt(MU / R0)
N_ORB = VC / R0                                         # 在軌平均角速度 [rad/s]
STATE_KEYS = ["dv", "pitch", "yaw", "dt_ign", "t_ei", "r_ei", "v_ei", "v", "gamma", "v_rel", "gamma_rel",
              "lat_ei", "lon_ei", "perigee_alt", "t_coast"]


def orbit_rv(Om, u, inc=None):
    """圓軌道上緯度幅角 u [rad] 處的慣性位置、速度（升交點經度 Om [rad]）。"""
    i = np.radians(ORBIT_INC_USED if inc is None else inc)
    cO, sO, cu, su, ci, si = np.cos(Om), np.sin(Om), np.cos(u), np.sin(u), np.cos(i), np.sin(i)
    r = R0 * np.array([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si])
    v = VC * np.array([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si])
    return r, v


def _M(theta, e):
    E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(theta / 2))
    return E - e * np.sin(E)


def _coast_rhs(t, Y):
    """滑行段（無大氣）的運動方程，地固座標：重力 + 科氏 + 離心。"""
    x, y, z, vx, vy, vz = Y
    gx, gy, gz = gravity_scalar(x, y, z)
    om = OMEGA_E
    return [vx, vy, vz, gx + 2.0 * om * vy + om * om * x, gy - 2.0 * om * vx + om * om * y, gz]


def _ei_event(alt):
    f = lambda t, Y: geod_scalar(Y[0], Y[1], Y[2])[0] - alt
    f.terminal, f.direction = True, -1
    return f


def _integrate_coast(tb, rF0, vF0, ei_alt, dense=False, t_eval=None, tol=1.0):
    """滑行段數值積分（DOP853，相對誤差 1e-11、絕對誤差 0.1 mm 與 0.1 μm/s）；tol 為兩者的倍數，供 v4c 收斂測試。"""
    return solve_ivp(_coast_rhs, (tb, tb + 3 * 3600.0), np.r_[rF0, vF0], method="DOP853", rtol=1e-11 * tol,
                     atol=[1e-4 * tol] * 3 + [1e-7 * tol] * 3, events=_ei_event(ei_alt), dense_output=dense, t_eval=t_eval)


def deorbit3d(Om, u_b, dv, pitch=0.0, yaw=0.0, dt_ign=0.0, ei_alt=ENTRY_INTERFACE_ALT):
    """點火 → 再入介面。Om、u_b [rad]；dv [m/s]；pitch、yaw [度]；dt_ign [s]。
    回傳再入介面狀態（地固座標）與滑行段的參數；抵達不了再入介面時回傳 None。"""
    r, v = orbit_rv(Om, u_b + N_ORB * dt_ign)
    T = v / np.linalg.norm(v); R = r / np.linalg.norm(r); W = np.cross(r, v); W /= np.linalg.norm(W)
    al, be = np.radians(pitch), np.radians(yaw)
    v1 = v + dv * (-np.cos(al) * np.cos(be) * T + np.sin(al) * np.cos(be) * R + np.sin(be) * W)
    h = np.cross(r, v1); hn = np.linalg.norm(h)
    ev = np.cross(v1, h) / MU - r / np.linalg.norm(r); e = np.linalg.norm(ev)
    a = 1 / (2 / np.linalg.norm(r) - v1 @ v1 / MU); p = hn**2 / MU
    r_ei = RE + ei_alt
    P = ev / e; Q = np.cross(h / hn, P)
    th0 = np.arctan2(r @ Q, r @ P) % (2 * np.pi)
    conic = dict(P=P, Q=Q, p=p, e=e, a=a, th0=th0, r_burn=r)          # 點火後的密切軌道（二體）
    if ELLIPSOID:
        if a * (1 - e) >= WGS84_A + ei_alt:                             # 近地點高於赤道的再入介面：到不了
            return None
        Rb = rot_z(-OMEGA_E * dt_ign)
        rF0 = Rb @ r; vF0 = Rb @ v1 - np.cross([0.0, 0.0, OMEGA_E], rF0)
        sol = _integrate_coast(dt_ign, rF0, vF0, ei_alt)
        if not sol.t_events[0].size:
            return None
        t_ei = float(sol.t_events[0][0]); rF, vF = sol.y_events[0][0][:3], sol.y_events[0][0][3:]
        Ri = rot_z(OMEGA_E * t_ei)
        rI = Ri @ rF; vI = Ri @ (vF + np.cross([0.0, 0.0, OMEGA_E], rF))
        conic.update(th=np.nan, burn=(dt_ign, rF0, vF0))
    else:
        if a * (1 - e) >= r_ei:
            return None
        th = 2 * np.pi - np.arccos(np.clip((p / r_ei - 1) / e, -1, 1))
        n = np.sqrt(MU / a**3)
        t_ei = dt_ign + ((_M(th, e) - _M(th0, e)) % (2 * np.pi)) / n
        rI = r_ei * (np.cos(th) * P + np.sin(th) * Q)
        vI = np.sqrt(MU / p) * (-np.sin(th) * P + (e + np.cos(th)) * Q)
        Rz = rot_z(-OMEGA_E * t_ei)
        rF = Rz @ rI
        vF = Rz @ vI - np.cross([0.0, 0.0, OMEGA_E], rF)
        conic.update(th=th)
    lat, lon, _ = ecef_to_llh(rF)
    nI, nF = np.linalg.norm(rI), np.linalg.norm(rF)
    return dict(dv=dv, pitch=pitch, yaw=yaw, dt_ign=dt_ign, t_ei=t_ei, r_ei=rF, v_ei=vF,
                v=np.linalg.norm(vI), gamma=np.arcsin(rI @ vI / (nI * np.linalg.norm(vI))),
                v_rel=np.linalg.norm(vF), gamma_rel=np.arcsin(rF @ vF / (nF * np.linalg.norm(vF))),
                lat_ei=float(lat), lon_ei=float(lon), perigee_alt=a * (1 - e) - RE, t_coast=t_ei - dt_ign, _conic=conic)


def coast_state(d, tt):
    """滑行段在時刻 tt（自標稱點火起算，介於點火與再入介面之間）的地固座標位置、速度（n × 3）。"""
    tt = np.atleast_1d(np.asarray(tt, float))
    c = d["_conic"]
    if ELLIPSOID:
        tb, rF0, vF0 = c["burn"]
        sol = _integrate_coast(tb, rF0, vF0, ENTRY_INTERFACE_ALT, dense=True)
        Y = sol.sol(np.clip(tt, tb, sol.t[-1]))
        return Y[:3].T, Y[3:].T
    e, a, p = c["e"], c["a"], c["p"]; n = np.sqrt(MU / a**3)
    E0 = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(c["th0"] / 2), np.sqrt(1 + e) * np.cos(c["th0"] / 2))
    M = (E0 - e * np.sin(E0)) + n * (tt - d["dt_ign"])
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    th = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    rr = p / (1 + e * np.cos(th))
    rI = rr[:, None] * (np.cos(th)[:, None] * c["P"] + np.sin(th)[:, None] * c["Q"])
    vI = np.sqrt(MU / p) * (-np.sin(th)[:, None] * c["P"] + (e + np.cos(th))[:, None] * c["Q"])
    rF = np.array([rot_z(-OMEGA_E * t) @ x for t, x in zip(tt, rI)])
    vF = np.array([rot_z(-OMEGA_E * t) @ x for t, x in zip(tt, vI)]) - np.cross([0.0, 0.0, OMEGA_E], rF)
    return rF, vF


def coast_ecef(d, n=200):
    """點火至再入介面的軌跡（地固座標，n × 3）與時刻（自標稱點火起算）。"""
    t = np.linspace(d["dt_ign"], d["t_ei"], n)
    return coast_state(d, t)[0], t


def _solve_dv(gamma_deg):
    """DEORBIT_MODE = "gamma"：求使再入角（慣性）等於 gamma_deg 的點火量。"""
    from scipy.optimize import brentq
    g = lambda dv: np.degrees(deorbit3d(0.0, 0.0, dv, DEORBIT_PITCH_DEG)["gamma"]) - gamma_deg
    ok = [dv for dv in np.arange(1.0, 3000.0, 1.0) if deorbit3d(0.0, 0.0, dv, DEORBIT_PITCH_DEG) is not None]
    lo, hi = ok[0], ok[-1]
    if not (g(lo) > 0 > g(hi)):
        raise ValueError(f"再入角 {gamma_deg}° 超出可達範圍（{g(lo)+gamma_deg:.2f}° ～ {g(hi)+gamma_deg:.2f}°）")
    return brentq(g, lo, hi, xtol=1e-6)


DV_NOMINAL = DEORBIT_DV if DEORBIT_MODE == "dv" else _solve_dv(ENTRY_GAMMA_DEG)


def nominal_landing(Om, u_b):
    """標稱點火、標稱大氣、平均風場下的落點。"""
    from s3_reentry import simulate3d
    d = deorbit3d(Om, u_b, DV_NOMINAL, DEORBIT_PITCH_DEG)
    res = simulate3d(d["r_ei"], d["v_ei"], d["t_ei"], wind_k="mean", dt_out=5.0, dt_chute=60.0)
    return res, d


def target_orbit(verbose=True):
    """落點對準：求 (Ω, u_b) 使標稱落點等於 (TARGET_LAT, TARGET_LON)。"""
    s = np.sin(np.radians(TARGET_LAT)) / np.sin(np.radians(ORBIT_INC_USED))
    if abs(s) > 1:
        raise ValueError(f"傾角 {ORBIT_INC_USED}° 的軌道到不了緯度 {TARGET_LAT}°")
    u_land = np.pi - np.arcsin(s) if PASS_DIRECTION == "descending" else np.arcsin(s)
    c = deorbit3d(0.0, 0.0, DV_NOMINAL, DEORBIT_PITCH_DEG)["_conic"]
    th_ei = 2 * np.pi - np.arccos(np.clip((c["p"] / (RE + ENTRY_INTERFACE_ALT) - 1) / c["e"], -1, 1))   # 二體近似（只作初值）
    u1 = u_land - (th_ei - c["th0"]) - 1000e3 / RE             # 初值：滑行段圓心角 + 約 1000 km 大氣段
    Om = 0.0
    f = lambda u: nominal_landing(Om, u)[0]["lat_land"] - TARGET_LAT
    u0, f0 = u1 - 0.01, f(u1 - 0.01); f1 = f(u1)
    hist = []
    for it in range(30):                                         # 割線法：緯度
        u2 = u1 - f1 * (u1 - u0) / (f1 - f0)
        u0, f0, u1, f1 = u1, f1, u2, f(u2)
        hist.append((it + 1, np.degrees(u1), f1))
        if abs(f1) < 1e-7:
            break
    res, _ = nominal_landing(Om, u1)
    Om += np.radians((TARGET_LON - res["lon_land"] + 540) % 360 - 180)   # 經度：Ω 平移
    res, d = nominal_landing(Om, u1)
    if verbose:
        for it, u, fl in hist:
            print(f"  割線法第 {it} 次：u_b = {u:.6f}°，落點緯度誤差 {fl:+.2e}°")
    return Om % (2 * np.pi), u1 % (2 * np.pi), res, d, len(hist)


def burn_cases(Om, u_b, n=None, seed=MC_SEED):
    """標稱情況 + n（預設 MC_SAMPLES）個點火誤差情況。四個誤差（點火量、俯仰、偏航、時刻）一次抽出，互相獨立。"""
    z = mc_normal(MC_SAMPLES if n is None else n, 4, seed)
    cases = [deorbit3d(Om, u_b, DV_NOMINAL, DEORBIT_PITCH_DEG)]
    cases += [deorbit3d(Om, u_b, DV_NOMINAL * (1 + SIG_DV_FRAC * z_dv), DEORBIT_PITCH_DEG + SIG_POINT_DEG * z_p, SIG_POINT_DEG * z_y,
                        SIG_TIGN_S * z_t) for z_dv, z_p, z_y, z_t in z]
    if any(c is None for c in cases):
        raise RuntimeError("有點火誤差情況無法抵達再入介面：請檢查 DEORBIT_DV 與誤差設定")
    return cases


def coast_table(c, dt=None):
    """一個點火情況的滑行段逐點資料（點火至再入介面，每 dt 秒一點並含再入介面；與 deorbit3d 同一積分設定的連續解）。"""
    dt = EXPORT_COAST_DT if dt is None else dt
    tt = np.r_[np.arange(c["dt_ign"], c["t_ei"], dt), c["t_ei"]]
    r, v = coast_state(c, tt)
    lat, lon, h = ecef_to_llh(r)
    e_, n_, u_ = enu_basis(lat, lon)
    sp = np.linalg.norm(v, axis=1)
    return dict(t_s=tt, x_m=r[:, 0], y_m=r[:, 1], z_m=r[:, 2], vx_mps=v[:, 0], vy_mps=v[:, 1], vz_mps=v[:, 2],
                lat_deg=lat, lon_deg=lon, alt_km=h / 1e3, speed_mps=sp,
                fpa_deg=np.degrees(np.arcsin(np.clip(np.sum(v * u_, axis=1) / sp, -1, 1))),
                heading_deg=np.degrees(np.arctan2(np.sum(v * e_, axis=1), np.sum(v * n_, axis=1))) % 360)


def _export_coast(args):
    """平行運算用：第 i 個點火情況的滑行段逐點資料寫成 CSV。"""
    i, c = args
    save_columns(out("s2", os.path.join("timeseries", f"case_{i:05d}.csv")), coast_table(c),
                 {**{k: 10 for k in ("t_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps")}, "lat_deg": 9, "lon_deg": 9})
    return i


if __name__ == "__main__":
    import csv
    import matplotlib.pyplot as plt
    from geo import distance
    setup_plot()
    t_burn = SAT_MASS_AT_BURN * DV_NOMINAL / DEORBIT_THRUST
    period = 2 * np.pi / N_ORB
    print(f"在軌軌道來源：{ORBIT_SOURCE}")
    print(f"在軌圓軌道：高度 {ORBIT_ALT_USED/1e3:.0f} km，傾角 {ORBIT_INC_USED:.1f}°，速度 {VC:.1f} m/s，週期 {period/60:.1f} 分鐘")
    src = "指定" if DEORBIT_MODE == "dv" else f"由目標再入角 {ENTRY_GAMMA_DEG}° 反求"
    print(f"離軌點火：Δv = {DV_NOMINAL:.2f} m/s（{src}），推力俯仰 {DEORBIT_PITCH_DEG:.1f}°，點火時間約 {t_burn:.0f} s，以瞬時近似")

    print(f"\n【落點對準】預定落點 ({TARGET_LAT}°, {TARGET_LON}°)，{PASS_DIRECTION}")
    Om, u_b, res, d, n_it = target_orbit()
    rb, _ = orbit_rv(Om, u_b)
    burn_lat, burn_lon, _ = ecef_to_llh(rb)
    miss = distance(res["lat_land"], res["lon_land"], TARGET_LAT, TARGET_LON)
    print(f"  升交點經度 Ω = {np.degrees(Om):.4f}°，點火點緯度幅角 u_b = {np.degrees(u_b):.4f}°")
    print(f"  離軌點火位置 ({float(burn_lat):.3f}°, {float(burn_lon):.3f}°)；標稱落點 ({res['lat_land']:.5f}°, {res['lon_land']:.5f}°)，"
          f"與預定落點相距 {miss:.1f} m")
    print(f"\n【標稱情況】近地點高度 {d['perigee_alt']/1e3:.1f} km")
    print(f"  再入介面（{ENTRY_INTERFACE_ALT/1e3:.0f} km）：({d['lat_ei']:.2f}°, {d['lon_ei']:.2f}°)，點火後 {d['t_ei']/60:.2f} 分鐘")
    print(f"    慣性：v = {d['v']:.0f} m/s，γ = {np.degrees(d['gamma']):.3f}°；相對地球：v = {d['v_rel']:.0f} m/s，γ = {np.degrees(d['gamma_rel']):.3f}°")
    print(f"  濺落：點火後 {res['t_land']/60:.2f} 分鐘")
    with open(out("s2", "s2_targeting.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["項目", "單位", "數值"])
        w.writerows([["在軌高度", "km", f"{ORBIT_ALT_USED/1e3:.3f}"], ["軌道傾角", "deg", f"{ORBIT_INC_USED:.3f}"],
                     ["標稱點火量", "m/s", f"{DV_NOMINAL:.4f}"], ["升交點經度 Ω", "deg", f"{np.degrees(Om):.6f}"],
                     ["點火點緯度幅角 u_b", "deg", f"{np.degrees(u_b):.6f}"], ["割線法疊代次數", "-", n_it],
                     ["離軌點火緯度", "deg", f"{float(burn_lat):.5f}"], ["離軌點火經度", "deg", f"{float(burn_lon):.5f}"],
                     ["再入介面時刻（自點火）", "s", f"{d['t_ei']:.3f}"], ["再入角（慣性）", "deg", f"{np.degrees(d['gamma']):.4f}"],
                     ["再入角（相對地球）", "deg", f"{np.degrees(d['gamma_rel']):.4f}"],
                     ["再入速度（慣性）", "m/s", f"{d['v']:.2f}"], ["再入速度（相對地球）", "m/s", f"{d['v_rel']:.2f}"],
                     ["標稱落點緯度", "deg", f"{res['lat_land']:.6f}"], ["標稱落點經度", "deg", f"{res['lon_land']:.6f}"],
                     ["標稱落點與預定落點距離", "m", f"{miss:.2f}"], ["濺落時刻（自點火）", "s", f"{res['t_land']:.2f}"]])

    cases = burn_cases(Om, u_b)
    D = {k: np.array([c[k] for c in cases]) for k in STATE_KEYS}
    g = np.degrees(D["gamma"][1:])
    e_, n_, _ = enu_basis(d["lat_ei"], d["lon_ei"])
    hd = np.degrees(np.arctan2(d["v_ei"] @ e_, d["v_ei"] @ n_))            # 標稱再入介面的地面航向
    ee, nn = local_en(d["lat_ei"], d["lon_ei"], D["lat_ei"][1:], D["lon_ei"][1:])
    along = ee * np.sin(np.radians(hd)) + nn * np.cos(np.radians(hd))
    cross = ee * np.cos(np.radians(hd)) - nn * np.sin(np.radians(hd))
    print(f"\n【點火誤差情況】{MC_SAMPLES} 個（{MC_SAMPLING}）（1σ：點火量 {SIG_DV_FRAC*100:.2f}%、方向 {SIG_POINT_DEG:.2f}°、時刻 {SIG_TIGN_S:.1f} s）")
    print(f"  {'項目':16s}{'最小':>10s}{'標稱':>10s}{'最大':>10s}{'1σ':>10s}")
    for name, x, x0 in [("γ_EI 慣性 (度)", g, np.degrees(d["gamma"])), ("v_EI 慣性 (m/s)", D["v"][1:], d["v"]),
                        ("再入介面沿航向 (km)", along, 0.0), ("再入介面橫向 (km)", cross, 0.0),
                        ("抵達時刻 (分)", D["t_ei"][1:] / 60, d["t_ei"] / 60)]:
        print(f"  {name:16s}{x.min():10.3f}{x0:10.3f}{x.max():10.3f}{x.std():10.3f}")
    inside = np.mean((g >= ENTRY_CORRIDOR_DEG[0]) & (g <= ENTRY_CORRIDOR_DEG[1])) * 100
    print(f"  再入角落在受控再入範圍內的比例：{inside:.1f}%")
    with open(out("s2", "s2_entry_dispersion.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["項目", "單位", "最小", "標稱", "最大", "1σ", "0.135百分位", "99.865百分位"])
        for name, unit, x, x0 in [("再入角（慣性）", "deg", g, np.degrees(d["gamma"])), ("再入角（相對地球）", "deg", np.degrees(D["gamma_rel"][1:]), np.degrees(d["gamma_rel"])),
                                  ("再入速度（慣性）", "m/s", D["v"][1:], d["v"]), ("再入介面沿航向位置（相對標稱）", "km", along, 0.0),
                                  ("再入介面橫向位置（相對標稱）", "km", cross, 0.0), ("抵達再入介面時刻（自點火）", "s", D["t_ei"][1:], d["t_ei"]),
                                  ("近地點高度", "km", D["perigee_alt"][1:] / 1e3, d["perigee_alt"] / 1e3)]:
            w.writerow([name, unit, f"{x.min():.5g}", f"{x0:.5g}", f"{x.max():.5g}", f"{x.std():.5g}",
                        f"{np.percentile(x, 0.135):.5g}", f"{np.percentile(x, 99.865):.5g}"])
        w.writerow([f"再入角落在受控再入範圍 {ENTRY_CORRIDOR_DEG} 內的比例", "%", "", f"{inside:.2f}", "", "", "", ""])
        w.writerow(["點火誤差情況數", "-", "", MC_SAMPLES, "", "", "", ""])

    np.savez(out("s2", "s2_entry_states.npz"), orbit_alt=ORBIT_ALT_USED, orbit_inc=ORBIT_INC_USED, Omega=Om, u_b=u_b,
             burn_lat=float(burn_lat), burn_lon=float(burn_lon), dv_nominal=DV_NOMINAL, **D)
    ac0 = np.r_[0.0, along]; cr0 = np.r_[0.0, cross]
    save_columns(out("s2", "s2_entry_states.csv"), dict(
        i=np.arange(len(cases)), dv_mps=D["dv"], pitch_deg=D["pitch"], yaw_deg=D["yaw"], dt_ign_s=D["dt_ign"], t_ei_s=D["t_ei"],
        x_ei_m=D["r_ei"][:, 0], y_ei_m=D["r_ei"][:, 1], z_ei_m=D["r_ei"][:, 2], vx_ei_mps=D["v_ei"][:, 0], vy_ei_mps=D["v_ei"][:, 1],
        vz_ei_mps=D["v_ei"][:, 2], lat_ei_deg=D["lat_ei"], lon_ei_deg=D["lon_ei"], v_inertial_mps=D["v"],
        gamma_inertial_deg=np.degrees(D["gamma"]), v_rel_mps=D["v_rel"], gamma_rel_deg=np.degrees(D["gamma_rel"]),
        along_ei_km=ac0, cross_ei_km=cr0, perigee_alt_km=D["perigee_alt"] / 1e3, t_coast_s=D["t_coast"]), digits=10)
    print("\n已存資料 s2_entry_states.npz、s2_entry_states.csv（第 0 筆為標稱情況）、s2_targeting.csv、s2_entry_dispersion.csv")
    if EXPORT_TIMESERIES:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            n_ = sum(1 for _ in ex.map(_export_coast, enumerate(cases), chunksize=50))
        print(f"已存資料 timeseries/case_*.csv（{n_} 個點火情況的滑行段逐點資料，每 {EXPORT_COAST_DT:g} s）")

    # ---------- 圖 ----------
    dvs = np.linspace(0.7 * DV_NOMINAL, 1.45 * DV_NOMINAL, 151)
    curve = [deorbit3d(Om, u_b, x, DEORBIT_PITCH_DEG) for x in dvs]
    ok = np.array([c is not None for c in curve])
    gam = np.array([np.degrees(c["gamma"]) if c else np.nan for c in curve])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].axhspan(*ENTRY_CORRIDOR_DEG, color="C0", alpha=0.12, label="受控再入範圍")
    ax[0].plot(dvs[ok], gam[ok], color="C0", lw=1.6, label="無方向誤差")
    ax[0].scatter(D["dv"][1:], g, s=3, color="C1", alpha=0.4, zorder=3, label="點火誤差情況")
    ax[0].plot(DV_NOMINAL, np.degrees(d["gamma"]), "o", color="C3", ms=7, zorder=4, label="標稱")
    ax[0].set_xlabel("離軌點火量 Δv (m/s)"); ax[0].set_ylabel("再入介面飛行路徑角 γ_EI，慣性 (度)")
    ax[0].set_title(f"(a) 再入角與點火量（在軌高度 {ORBIT_ALT_USED/1e3:.0f} km）")
    ax[0].legend(loc="upper right"); ax[0].grid(alpha=0.3)
    ax[1].scatter(along, g, s=3, color="C1", alpha=0.3, label="點火誤差情況")
    ax[1].plot(0, np.degrees(d["gamma"]), "o", color="C3", ms=7, label="標稱")
    ax[1].set_xlabel("再入介面位置相對標稱（沿航向）(km)"); ax[1].set_ylabel("γ_EI，慣性 (度)")
    ax[1].set_title(f"(b) 再入介面狀態分布（{MC_SAMPLES} 個點火誤差情況）")
    ax[1].legend(loc="upper right"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out("s2", "s2_entry_conditions.png"), dpi=130); print("已存圖 s2_entry_conditions.png")
    plt.show()
