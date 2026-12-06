# =====================================================================
# v4a_gmat_deorbit_validation.py —— GMAT 離軌飛行驗證（第四階段）
# =====================================================================
# 任務：以 NASA GMAT（General Mission Analysis Tool，獨立的軌道分析工具）檢驗自製的離軌飛行模型：
#   s2 的離軌點火與滑行段（點火至再入介面），以及 s3 的高超音速彈道段（再入介面至減速傘展開前的比較高度）。
#   比較高度：s3 標稱減速傘（不使用減速傘時為主傘）展開高度之上最近的 COMPARE_STEP 整數倍高度（自動計算，下文記為 h_c）。
#   h_c 以下為傘降段（GMAT 沒有降落傘與風的模型），由 s3 的終端速度積分另行檢查。
#
# 【比較項目】皆為標稱情況：點火時刻 t = 0 為 MISSION_DATE，點火前狀態取自 s2（地固座標輸入 GMAT）
#   本研究的地球模型由 config.EARTH_MODEL 決定（wgs84_j2：WGS 84 橢球 + J2；sphere：正球體 + 點質量），下文「本研究的地球」即此設定。
#   A 同一物理（s2 程式驗證）：GMAT 的地球改為與本研究相同（wgs84_j2：WGS 84 形狀、μ = MU、EGM96 重力場取 2 階 0 次即 J2；
#     sphere：半徑 RE、扁率 0、點質量），無大氣、無日月引力。以 GMAT 的脈衝點火（VNB 座標）施加 s2 的點火量，傳播至再入介面高度。
#     比較滑行段每一時刻的位置差，以及抵達再入介面的時刻、位置、速度、再入角。
#   C 同一物理（s3 程式驗證）：自 s2 的標稱再入介面狀態，GMAT 以本研究的地球與重力、NRLMSISE-00 大氣、
#     返回艙阻力參數積分至 h_c。s3 的 simulate3d() 改用「GMAT 沿其軌跡輸出的大氣密度」為密度剖面、無風，積分同一段。
#     比較同一時刻的位置與速度差、抵達 h_c 的時刻與位置、最大減速過載。
#   B 高精度模型（s2、s3 簡化造成的誤差）：GMAT 自同一點火前狀態傳播至 h_c，皆含日月引力、NRLMSISE-00 大氣、返回艙阻力參數。
#     B1 真實地球：JGM-3 重力場（8 × 8，含 J2）+ WGS-84 橢球（大氣以橢球高度計算）。
#     其餘為分解各項影響的診斷組合（不代表任何真實情況）：
#       wgs84_j2：B2 = 本研究的 J2 + WGS 84、無日月引力，與本研究只差大氣模型；B1 − B2 為高階重力場與日月引力。
#       sphere  ：重力場 {JGM-3, 點質量} × 地球形狀 {WGS-84, 正球體}：B2 JGM-3 + 正球體；B3 點質量 + WGS-84；
#                 B4 點質量 + 正球體（與本研究只差大氣模型與日月引力）。
#     本研究的對照為 s2（點火至再入介面）與 s3 標稱軌跡（再入介面以下；h_c 以上沒有風）。
#     比較抵達再入介面的時刻與位置（wgs84_j2：大地高度 120 km；sphere：|r| = RE + 120 km 幾何面，避免高度定義差異），
#     以及抵達 h_c（各自的海平面起算）時的時刻與地面位置：h_c 以下兩者同為傘降段，此處的位置差即簡化對落點的影響。
#
# 【事先訂定的判定標準】（看到結果前訂定）
#   A 通過：再入介面時刻差 ≤ 0.01 s、位置差 ≤ 10 m、再入角差 ≤ 0.001°，滑行段最大位置差 ≤ 10 m
#   C 通過：抵達 h_c 的時刻差 ≤ 1 s、位置差 ≤ 1 km，最大減速過載差 ≤ 1%
#   B 重大偏差：B1 抵達 h_c 的沿航向或橫向位置差超過 s4 全部誤差落點散佈的 1σ（s4_landing_dispersion.csv）
#     （2026-12-03 第一次執行後澄清：標準只適用於代表真實地球的 B1；B2～B4 為診斷組合，不做判定）
#   不通過或重大偏差時依序檢查：(1) 驗證方法（GMAT 設定、座標、時間、定義）；(2) s 系列程式；(3) 模型修正。
#
# 【GMAT】R2026a，以命令列版 GmatConsole 執行本程式產生的腳本（不開視窗）。GMAT 腳本一行只能寫一個敘述，且不接受任何
#   非 ASCII 字元（含註解與路徑），故腳本在系統暫存資料夾執行，完成後複製到輸出資料夾。
#   積分器：A（無大氣）為 RK89 自動步長（精度 1e-12）。有大氣的 B、C 改為 RK89 固定步長 STEP_ATM：GMAT 的 NRLMSISE-00 阻力
#   在自動步長下使步長縮至毫秒以下而失敗（RK89 回報無法滿足精度）。固定步長的收斂以 C 在 STEP_ATM / 2 的結果檢查。
#   位置、速度以地固座標（GMAT 的 EarthFixed）輸入與輸出，時間以點火時刻起算的秒數（Sat.ElapsedSecs）。
#   緯度、經度一律以地心方向計算，比較的是同一個物理位置（與兩者各自的地球形狀無關）。
# 輸入：s2_deorbit_output/s2_entry_states.npz、s3_reentry_output/s3_nominal_trajectory.npz、
#       s4_montecarlo_output/s4_landing_dispersion.csv；config.py 的 MU、RE、MISSION_DATE、MSIS_F107、MSIS_AP、CAPSULE_*、ENTRY_INTERFACE_ALT
# 輸出（v4a_gmat_deorbit_validation_output/）：
#   gmat_A_s2_same_physics.script、gmat_C_s3_same_physics.script、gmat_B1_high_fidelity.script、gmat_B2_high_fidelity_sphere.script
#     及各自的 *_steps.txt（每個積分步的狀態）與 *_events.txt（再入介面、h_c 的狀態）
#   gmat_view_deorbit.script       圖形介面展示用：以 GMAT 開啟後按執行，顯示 3D 軌道與地面軌跡（B1 的設定）
#   v4a_gmat_comparison.csv        精度報告：各比較項目的 GMAT 值、本研究值、差異、標準與判定；B 的分解（J2 與橢球、大氣模型版本）
#   v4a_gmat_atmosphere_check.csv  大氣交叉檢查（沿 B4 路徑）：GMAT 的 NRLMSISE-00 與 pymsis 同模型的比值（驗證方法檢查）、
#                                  NRLMSISE-00 與 NRLMSIS 2.0 的比值（模型版本）、沿路徑與預定落點上空單一剖面的比值（本研究的簡化）
#   v4a_gmat_differences.png       (a) A 滑行段位置差；(b) C 再入段位置與速度差；(c) B 與本研究的高度歷程；(d) B 在 h_c 的地面位置
# 執行： python v4a_gmat_deorbit_validation.py
# 說明文件：《專案記錄和專案內容》第 3.14 節
# =====================================================================
import os, csv, shutil, subprocess, tempfile
from datetime import datetime, timedelta, timezone
import numpy as np
from config import *
from geo import OMEGA_E, ecef_to_llh, enu_basis, local_en

# ---------- 【需修改】 ----------
GMAT_DIR = "/Applications/GMAT R2026a"     # GMAT 安裝資料夾（內含 bin/GmatConsole）
GRAVITY_DEGREE = 8                          # B 的重力場階數（JGM-3）
COMPARE_STEP = 5e3                          # 比較高度取標稱開傘高度之上最近的此整數倍 [m]
STEP_ATM = 0.1                              # 有大氣時 GMAT 的固定積分步長 [s]
CRIT_A = dict(dt=0.01, dr=10.0, dgamma=0.001, coast=10.0)     # A 的判定標準 [s, m, 度, m]
CRIT_C = dict(dt=1.0, dr=1000.0, gload=0.01)                  # C 的判定標準 [s, m, 相對值]
# --------------------------------
# GMAT 的地磁指數為 Kp，atmosphere.py 以 ap = MSIS_AP 呼叫 NRLMSIS：以 Kp–ap 換算表反查（Kp 以 1/3 為級距 0o、0+、1−、1o、…、9o）  [ISGI Kp2ap]
_AP_TABLE = [0, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 22, 27, 32, 39, 48, 56, 67, 80, 94, 111, 132, 154, 179, 207, 236, 300, 400]
KP_EQUIV = float(np.interp(MSIS_AP, _AP_TABLE, np.arange(len(_AP_TABLE)) / 3))
STEP_COLS = ["t", "x", "y", "z", "vx", "vy", "vz", "alt", "rmag", "rho"]
R_EI = RE + ENTRY_INTERFACE_ALT
WORK = os.path.join(tempfile.gettempdir(), "v4a_gmat")   # GMAT 不接受任何非 ASCII 字元（含註解與路徑），故在暫存資料夾執行


# =====================================================================
# 1. GMAT 腳本產生與執行
# =====================================================================
def gmat_epoch(t):
    """點火後 t 秒的 UTC 時刻（MISSION_DATE 為 UTC，與 atmosphere.py 呼叫 NRLMSIS 的時刻相同）→ GMAT 的 UTCGregorian 格式。"""
    e = datetime.fromisoformat(MISSION_DATE).replace(tzinfo=timezone.utc) + timedelta(seconds=float(t))
    return e.strftime("%d %b %Y %H:%M:%S.%f")[:-3]


def gmat_script(name, r0, v0, t_start, fm, earth, burn=None, stops=(), view=False, fixed_step=None):
    """產生 GMAT 腳本。r0、v0：地固座標 [m, m/s]，時刻 t_start（點火後秒數）；fm：dict(degree, order, potential, third, drag)；
    earth："sphere"（半徑 RE、扁率 0、μ）、"wgs84"（WGS 84 形狀、μ）或 "gmat"（GMAT 預設）；
    burn：VNB 點火量 (V, N, B) [m/s]；stops：依序的停止條件 [(GMAT 參數, 值, 事件名稱)]；
    fixed_step：固定積分步長 [s]（None 為自動步長）。"""
    os.makedirs(WORK, exist_ok=True)
    steps, events = os.path.join(WORK, f"{name}_steps.txt"), os.path.join(WORK, f"{name}_events.txt")
    L = [f"% {name}: generated by v4a_gmat_deorbit_validation.py; epoch = MISSION_DATE {MISSION_DATE} UTC + {t_start:.3f} s"]
    if earth == "sphere":
        L += [f"Earth.EquatorialRadius = {RE / 1e3:.6f};", "Earth.Flattening = 0;", f"Earth.Mu = {MU / 1e9:.10f};"]
    elif earth == "wgs84":
        L += [f"Earth.EquatorialRadius = {WGS84_A / 1e3:.6f};", f"Earth.Flattening = {WGS84_F:.15f};", f"Earth.Mu = {MU / 1e9:.10f};"]
    L += ["Create Spacecraft Sat;", "Sat.DateFormat = UTCGregorian;",
          f"Sat.Epoch = '{gmat_epoch(t_start)}';",
          "Sat.CoordinateSystem = EarthFixed;", "Sat.DisplayStateType = Cartesian;"]
    L += [f"Sat.{k} = {x / 1e3:.12f};" for k, x in zip(["X", "Y", "Z", "VX", "VY", "VZ"], list(r0) + list(v0))]
    L += [f"Sat.DryMass = {CAPSULE_MASS};", f"Sat.Cd = {CAPSULE_CD};", f"Sat.DragArea = {np.pi * CAPSULE_DIAMETER**2 / 4:.6f};",
          "Create ForceModel FM;", "FM.CentralBody = Earth;", "FM.PrimaryBodies = {Earth};",
          f"FM.GravityField.Earth.Degree = {fm['degree']};", f"FM.GravityField.Earth.Order = {fm.get('order', fm['degree'])};",
          f"FM.GravityField.Earth.PotentialFile = '{fm.get('potential', 'JGM3.cof')}';"]
    if fm.get("third"):
        L += ["FM.PointMasses = {Sun, Luna};"]
    if fm.get("drag"):
        L += ["FM.Drag.AtmosphereModel = NRLMSISE00;", "FM.Drag.HistoricWeatherSource = 'ConstantFluxAndGeoMag';",
              "FM.Drag.PredictedWeatherSource = 'ConstantFluxAndGeoMag';",
              f"FM.Drag.F107 = {MSIS_F107};", f"FM.Drag.F107A = {MSIS_F107};", f"FM.Drag.MagneticIndex = {KP_EQUIV};"]
    else:
        L += ["FM.Drag.AtmosphereModel = None;"]
    L += ["Create Propagator Prop;", "Prop.FM = FM;", "Prop.Type = RungeKutta89;"]
    if fixed_step is None:
        L += ["Prop.Accuracy = 1e-12;", "Prop.MinStep = 0;", "Prop.MaxStep = 1;"]
    else:
        L += ["FM.ErrorControl = None;", f"Prop.InitialStepSize = {fixed_step};", f"Prop.MinStep = {fixed_step};", f"Prop.MaxStep = {fixed_step};"]
    if burn is not None:
        L += ["Create ImpulsiveBurn Burn;", "Burn.CoordinateSystem = Local;", "Burn.Origin = Earth;", "Burn.Axes = VNB;"]
        L += [f"Burn.Element{k + 1} = {b / 1e3:.12f};" for k, b in enumerate(burn)]
    par = ["Sat.ElapsedSecs", "Sat.EarthFixed.X", "Sat.EarthFixed.Y", "Sat.EarthFixed.Z", "Sat.EarthFixed.VX",
           "Sat.EarthFixed.VY", "Sat.EarthFixed.VZ", "Sat.Earth.Altitude", "Sat.Earth.RMAG"] + (["Sat.FM.AtmosDensity"] if fm.get("drag") else [])
    if not view:
        L += ["Create ReportFile Steps;", f"Steps.Filename = '{steps}';", "Steps.WriteHeaders = false;", "Steps.Precision = 16;",
              "Steps.Add = {" + ", ".join(par) + "};",
              "Create ReportFile Events;", f"Events.Filename = '{events}';", "Events.WriteHeaders = false;", "Events.Precision = 16;"]
    else:
        L += ["Create GroundStation NCU;", "NCU.CentralBody = Earth;", "NCU.StateType = Spherical;", "NCU.HorizonReference = Ellipsoid;"]
        L += [f"NCU.Location{k + 1} = {v};" for k, v in enumerate([RX_STATIONS[0][1], RX_STATIONS[0][2], RX_STATIONS[0][3] / 1e3])]
        L += ["Create GroundStation LandingSite;", "LandingSite.CentralBody = Earth;", "LandingSite.StateType = Spherical;",
              "LandingSite.HorizonReference = Ellipsoid;", f"LandingSite.Location1 = {TARGET_LAT};", f"LandingSite.Location2 = {TARGET_LON};",
              "LandingSite.Location3 = 0;",
              "Create OrbitView View3D;", "View3D.Add = {Sat, Earth, NCU, LandingSite};", "View3D.ViewPointReference = Earth;",
              "View3D.ViewDirection = Sat;", "View3D.ViewScaleFactor = 3;",
              "Create GroundTrackPlot GroundTrack;", "GroundTrack.Add = {Sat, NCU, LandingSite};", "GroundTrack.CentralBody = Earth;"]
    L += ["BeginMissionSequence;"]
    if burn is not None:
        L += ["Maneuver Burn(Sat);"]
    for p, v, ev in stops:
        L += [f"Propagate Prop(Sat) {{{p} = {v}}};"]
        if not view:
            L += ["Report Events " + " ".join(par)]
    text = "\n".join(L) + "\n"
    if not text.isascii():
        raise ValueError("GMAT 腳本含非 ASCII 字元")
    fn = os.path.join(WORK, f"{name}.script")
    open(fn, "w").write(text)
    open(out("v4a", f"{name}.script"), "w").write(text.replace(WORK + os.sep, ""))   # 存檔的副本：報告只留檔名（寫入 GMAT 的 output 資料夾）
    return fn, steps, events


def run_gmat(script):
    """以 GmatConsole 執行腳本；失敗時丟出錯誤並附上 GMAT 的訊息。"""
    for f in (script.replace(".script", "_steps.txt"), script.replace(".script", "_events.txt")):
        if os.path.exists(f):
            os.remove(f)
    r = subprocess.run([os.path.join(GMAT_DIR, "bin", "GmatConsole"), "--run", script], cwd=os.path.join(GMAT_DIR, "bin"),
                       capture_output=True, text=True, errors="replace", timeout=1800)
    bad = [l for l in (r.stdout + r.stderr).splitlines() if "ERROR" in l or "Execution Failed" in l]
    if r.returncode != 0 or bad:
        raise RuntimeError(f"GMAT 執行失敗（{os.path.basename(script)}）：\n" + "\n".join(bad[-10:]))
    for f in (script.replace(".script", "_steps.txt"), script.replace(".script", "_events.txt")):
        shutil.copy(f, out("v4a", os.path.basename(f)))


def read_report(fn):
    """GMAT 報告 → dict（km → m；密度 kg/km³ → kg/m³）。"""
    A = np.atleast_2d(np.loadtxt(fn))
    d = {k: A[:, j] for j, k in enumerate(STEP_COLS[:A.shape[1]])}
    for k in ("x", "y", "z", "vx", "vy", "vz", "alt", "rmag"):
        d[k] = d[k] * 1e3
    if "rho" in d:
        d["rho"] = d["rho"] * 1e-9
    d["r"] = np.column_stack([d["x"], d["y"], d["z"]]); d["v"] = np.column_stack([d["vx"], d["vy"], d["vz"]])
    return d


# =====================================================================
# 2. 本研究的對照值
# =====================================================================
def hermite(tq, t, r, v):
    """以位置與速度做三次 Hermite 內插（位置的內插誤差遠小於線性內插）。"""
    tq = np.atleast_1d(tq)
    i = np.clip(np.searchsorted(t, tq) - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]; s = ((tq - t[i]) / (t[i + 1] - t[i]))[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * r[i] + h10 * h * v[i] + h01 * r[i + 1] + h11 * h * v[i + 1]


def crossing(t, y, level):
    """y 由上往下第一次穿越 level 的時刻（線性內插）。"""
    k = np.where((y[:-1] >= level) & (y[1:] < level))[0][0]
    return t[k] + (y[k] - level) / (y[k] - y[k + 1]) * (t[k + 1] - t[k])


def gamma_deg(r, v):
    return np.degrees(np.arcsin(np.sum(r * v, -1) / (np.linalg.norm(r, axis=-1) * np.linalg.norm(v, axis=-1))))


def horiz(r_ref, v_ref, dr):
    """位置差 dr 分解為（沿航向, 橫向, 徑向）[m]：以 r_ref 處的水平速度方向為沿航向。"""
    u = r_ref / np.linalg.norm(r_ref); vh = v_ref - (v_ref @ u) * u; a = vh / np.linalg.norm(vh); c = np.cross(u, a)
    return np.array([dr @ a, -(dr @ c), dr @ u])


def ground_ac(lat0, lon0, lat, lon, hd):
    """兩個地面位置的差 → (沿航向, 橫向) [km]，航向 hd（橫向以航向右側為正，與 s4 相同）。"""
    e, n = local_en(lat0, lon0, lat, lon); h = np.radians(hd)
    return e * np.sin(h) + n * np.cos(h), e * np.cos(h) - n * np.sin(h)


# =====================================================================
# 3. 主流程
# =====================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from s2_deorbit import deorbit3d, orbit_rv, coast_state, DV_NOMINAL
    from geo import ELLIPSOID
    OURS = "wgs84" if ELLIPSOID else "sphere"
    FM_OURS = dict(degree=2, order=0, potential="EGM96.cof") if ELLIPSOID else dict(degree=0)     # EGM96 的 C̄20 即 config 的 J2
    EI_STOP = ("Sat.Earth.Altitude", ENTRY_INTERFACE_ALT / 1e3, "再入介面") if ELLIPSOID else ("Sat.Earth.RMAG", R_EI / 1e3, "再入介面")
    from s3_reentry import simulate3d
    from atmosphere import Z_PERT, base_density
    setup_plot()
    S = np.load(out("s2", "s2_entry_states.npz")); N = np.load(out("s3", "s3_nominal_trajectory.npz"))
    D = {r["情境"]: r for r in csv.DictReader(open(out("s4", "s4_landing_dispersion.csv"), encoding="utf-8-sig"))}["全部誤差"]
    sig_a, sig_c = float(D["沿航向1σ_km"]), float(D["橫向1σ_km"])
    t_dep = float(N["t_drogue"]) if np.isfinite(N["t_drogue"]) else float(N["t_chute"])     # 標稱的第一次開傘
    h_dep = float(np.interp(t_dep, N["t"], N["h"]))
    COMPARE_ALT = (np.floor(h_dep / COMPARE_STEP) + 1) * COMPARE_STEP                           # 比較高度 h_c [m]
    HC = f"{COMPARE_ALT / 1e3:g} km"
    Om, u_b = float(S["Omega"]), float(S["u_b"])
    pitch, yaw = DEORBIT_PITCH_DEG, 0.0
    d = deorbit3d(Om, u_b, DV_NOMINAL, pitch, yaw)
    rI0, vI0 = orbit_rv(Om, u_b)                                   # 點火前（t = 0 時慣性座標與地固座標重合）
    r0, v0 = rI0, vI0 - np.cross([0.0, 0.0, OMEGA_E], rI0)
    al, be = np.radians(pitch), np.radians(yaw)
    burn = DV_NOMINAL * np.array([-np.cos(al) * np.cos(be), np.sin(be), np.sin(al) * np.cos(be)])   # VNB
    k_bo = int(np.argmin(np.abs(N["t"] - float(N["t_bo1"]))))
    e_, n_, _ = enu_basis(N["lat"][k_bo], N["lon"][k_bo])
    hd = float(np.degrees(np.arctan2(N["v"][k_bo] @ e_, N["v"][k_bo] @ n_)) % 360)    # 沿航向軸（與 s4 相同）
    print(f"GMAT 離軌飛行驗證：標稱點火 {MISSION_DATE} UTC，Δv = {DV_NOMINAL:.1f} m/s；沿航向軸 {hd:.1f}°；"
          f"落點散佈 1σ：沿航向 {sig_a:.1f} km、橫向 {sig_c:.2f} km")
    print(f"比較高度 h_c = {HC}（標稱開傘高度 {h_dep / 1e3:.2f} km）；GMAT 地磁指數 Kp = {KP_EQUIV:.3f}（ap = {MSIS_AP:g}）")
    rows = []
    row = lambda *x: rows.append(list(x))
    row("比較設定", "比較高度 h_c（標稱開傘高度之上最近的整數倍）", "", f"{COMPARE_ALT / 1e3:g}", "", "km", "—", "—")
    row("比較設定", "標稱開傘高度（s3）", "", f"{h_dep / 1e3:.3f}", "", "km", "—", "—")
    row("比較設定", "GMAT 地磁指數 Kp（由 ap 換算）", f"{KP_EQUIV:.3f}", f"{MSIS_AP:g}", "", "Kp / ap", "—", "—")

    # ---------- A：同一物理，s2 程式驗證 ----------
    fA, sA, eA = gmat_script("gmat_A_s2_same_physics", r0, v0, 0.0, FM_OURS, OURS, burn,
                             [("Sat.Earth.Altitude", ENTRY_INTERFACE_ALT / 1e3, "再入介面")])
    run_gmat(fA)
    GA, EA = read_report(sA), read_report(eA)
    mA = GA["t"] <= d["t_ei"]                                     # 只比較兩者都還在滑行段的時刻（GMAT 最後一點可能略晚於 s2 的再入介面）
    rK, vK = coast_state(d, GA["t"][mA])
    dA = np.linalg.norm(GA["r"][mA] - rK, axis=1)
    tA = EA["t"][0]
    dtA, drA = tA - d["t_ei"], np.linalg.norm(EA["r"][0] - d["r_ei"])
    dvA = np.linalg.norm(EA["v"][0] - d["v_ei"]); dgA = gamma_deg(EA["r"][0], EA["v"][0]) - np.degrees(d["gamma_rel"])
    okA = dict(dt=abs(dtA) <= CRIT_A["dt"], dr=drA <= CRIT_A["dr"], dg=abs(dgA) <= CRIT_A["dgamma"], co=dA.max() <= CRIT_A["coast"])
    J = lambda ok: "通過" if ok else "未通過"
    row("A 同一物理（s2 程式驗證）", "抵達再入介面的時刻", f"{tA:.4f}", f"{d['t_ei']:.4f}", f"{dtA:+.5f}", "s", f"≤ {CRIT_A['dt']}", J(okA["dt"]))
    row("A 同一物理（s2 程式驗證）", "再入介面位置差", "", "", f"{drA:.3f}", "m", f"≤ {CRIT_A['dr']}", J(okA["dr"]))
    row("A 同一物理（s2 程式驗證）", "再入介面速度差（地固座標）", "", "", f"{dvA:.5f}", "m/s", "—", "—")
    row("A 同一物理（s2 程式驗證）", "再入角（相對地球）", f"{gamma_deg(EA['r'][0], EA['v'][0]):.5f}", f"{np.degrees(d['gamma_rel']):.5f}",
        f"{dgA:+.6f}", "度", f"≤ {CRIT_A['dgamma']}", J(okA["dg"]))
    row("A 同一物理（s2 程式驗證）", "滑行段最大位置差", "", "", f"{dA.max():.3f}", "m", f"≤ {CRIT_A['coast']}", J(okA["co"]))
    print(f"[A] 再入介面時刻差 {dtA:+.5f} s、位置差 {drA:.3f} m、再入角差 {dgA:+.6f}°、滑行段最大位置差 {dA.max():.3f} m"
          f" → {J(all(okA.values()))}")

    # ---------- C：同一物理，s3 程式驗證（同一密度剖面） ----------
    fC, sC, eC = gmat_script("gmat_C_s3_same_physics", d["r_ei"], d["v_ei"], d["t_ei"], dict(FM_OURS, drag=True), OURS, None,
                             [("Sat.Earth.Altitude", COMPARE_ALT / 1e3, HC)], fixed_step=STEP_ATM)
    run_gmat(fC)
    GC, EC = read_report(sC), read_report(eC)
    fH, _, eH = gmat_script("gmat_C_s3_same_physics_halfstep", d["r_ei"], d["v_ei"], d["t_ei"], dict(FM_OURS, drag=True), OURS, None,
                            [("Sat.Earth.Altitude", COMPARE_ALT / 1e3, HC)], fixed_step=STEP_ATM / 2)
    run_gmat(fH)
    EH = read_report(eH)
    conv_t, conv_r = EC["t"][0] - EH["t"][0], np.linalg.norm(EC["r"][0] - EH["r"][0])
    row("GMAT 數值檢查", f"固定步長收斂：{STEP_ATM} s 與 {STEP_ATM / 2} s 抵達 {HC} 的時刻差", "", "", f"{conv_t:+.6f}", "s", "—", "—")
    row("GMAT 數值檢查", f"固定步長收斂：{STEP_ATM} s 與 {STEP_ATM / 2} s 抵達 {HC} 的位置差", "", "", f"{conv_r:.4f}", "m", "—", "—")
    print(f"[GMAT 步長收斂] {STEP_ATM} s 與 {STEP_ATM / 2} s：時刻差 {conv_t:+.2e} s、位置差 {conv_r:.3e} m")
    GC["t"] = GC["t"] + d["t_ei"]; EC["t"] = EC["t"] + d["t_ei"]
    o = np.argsort(GC["alt"])                                                     # GMAT 沿軌跡的密度 → 高度剖面（以基準大氣的比例表示）
    delta = np.interp(Z_PERT, GC["alt"][o], np.log(GC["rho"][o]) - np.log(base_density(GC["alt"][o])))
    sC3 = simulate3d(d["r_ei"], d["v_ei"], d["t_ei"], delta=delta, wind_k=None, dt_out=0.5, dt_chute=10.0, full=True)
    m3 = sC3["t"] < sC3["t_chute"]
    t3, r3, v3, h3 = sC3["t"][m3], sC3["r"][m3], sC3["v"][m3], sC3["h"][m3]
    tC3 = crossing(t3, h3, COMPARE_ALT)
    rC3 = hermite(tC3, t3, r3, v3)[0]
    tCg = EC["t"][0]
    dtC, drC = tCg - tC3, np.linalg.norm(EC["r"][0] - rC3)
    tc = GC["t"][GC["t"] <= min(tCg, tC3)]
    dC = np.linalg.norm(hermite(tc, t3, r3, v3) - hermite(tc, GC["t"], GC["r"], GC["v"]), axis=1)
    dvC = np.abs(np.linalg.norm(np.array([np.interp(tc, t3, v3[:, k]) for k in range(3)]).T, axis=1)
                 - np.linalg.norm(np.array([np.interp(tc, GC["t"], GC["v"][:, k]) for k in range(3)]).T, axis=1))
    cdA = CAPSULE_CD * np.pi * CAPSULE_DIAMETER**2 / 4
    g_g = 0.5 * GC["rho"] * np.sum(GC["v"]**2, 1) * cdA / CAPSULE_MASS / G0
    g_3 = sC3["g_load"][m3]
    gpk_g, gpk_3 = g_g.max(), g_3[t3 <= tC3].max()
    okC = dict(dt=abs(dtC) <= CRIT_C["dt"], dr=drC <= CRIT_C["dr"], g=abs(gpk_3 / gpk_g - 1) <= CRIT_C["gload"])
    row("C 同一物理（s3 程式驗證）", f"抵達 {HC} 的時刻", f"{tCg:.3f}", f"{tC3:.3f}", f"{dtC:+.4f}", "s", f"≤ {CRIT_C['dt']}", J(okC["dt"]))
    row("C 同一物理（s3 程式驗證）", f"抵達 {HC} 的位置差", "", "", f"{drC:.2f}", "m", f"≤ {CRIT_C['dr']:.0f}", J(okC["dr"]))
    row("C 同一物理（s3 程式驗證）", f"同一時刻最大位置差（{HC} 以上）", "", "", f"{dC.max():.2f}", "m", "—", "—")
    row("C 同一物理（s3 程式驗證）", f"同一時刻最大速度差（{HC} 以上）", "", "", f"{dvC.max():.3f}", "m/s", "—", "—")
    row("C 同一物理（s3 程式驗證）", "最大減速過載", f"{gpk_g:.4f}", f"{gpk_3:.4f}", f"{(gpk_3 / gpk_g - 1) * 100:+.3f}", "%",
        f"≤ {CRIT_C['gload'] * 100:.0f}%", J(okC["g"]))
    print(f"[C] 抵達 {HC} 時刻差 {dtC:+.4f} s、位置差 {drC:.2f} m、最大過載 GMAT {gpk_g:.3f} g / s3 {gpk_3:.3f} g"
          f" → {J(all(okC.values()))}")

    # ---------- B：高精度模型，簡化造成的誤差 ----------
    fmB = dict(degree=GRAVITY_DEGREE, potential="JGM3.cof", third=True, drag=True)
    t40, h_n = N["t"], N["h"]
    tN40 = crossing(t40, h_n, COMPARE_ALT)
    rN40 = hermite(tN40, t40, N["r"], N["v"])[0]
    latN, lonN, _ = ecef_to_llh(rN40)
    B = {}
    if ELLIPSOID:
        BCASES = [("B1", "gmat_B1_jgm3_wgs84", fmB, "gmat", "B1 真實地球（JGM-3 8 × 8 + WGS-84、日月引力）"),
                  ("B2", "gmat_B2_j2_wgs84", dict(FM_OURS, drag=True), "wgs84", "B2 診斷：與本研究相同的 J2 + WGS-84，只差大氣模型")]
        DECOMP = [("高階重力場與日月引力（B1 − B2）", "B1", "B2"), ("GMAT 大氣模型（NRLMSISE-00）的影響（B2 − 本研究）", "B2", None)]
        ATM_CASE, EI_LAB = "B2", "抵達再入介面（大地高度 120 km）的時刻差"
    else:
        BCASES = [("B1", "gmat_B1_jgm3_wgs84", fmB, "gmat", "B1 真實地球（JGM-3 + WGS-84 橢球）"),
                  ("B2", "gmat_B2_jgm3_sphere", fmB, "sphere", "B2 診斷：JGM-3 + 正球體"),
                  ("B3", "gmat_B3_pointmass_wgs84", dict(fmB, degree=0), "gmat", "B3 診斷：點質量 + WGS-84 橢球"),
                  ("B4", "gmat_B4_pointmass_sphere", dict(fmB, degree=0), "sphere", "B4 診斷：點質量 + 正球體")]
        DECOMP = [("J2 重力與橢球的合計影響（B1 − B4，同一大氣模型）", "B1", "B4"), ("GMAT 大氣模型（NRLMSISE-00）的影響（B4 − 本研究）", "B4", None)]
        ATM_CASE, EI_LAB = "B4", "抵達 |r| = RE + 120 km 的時刻差"
    for key, name, fmk, ek, lab in BCASES:
        fB, sB, eB = gmat_script(name, r0, v0, 0.0, fmk, ek, burn, [EI_STOP, ("Sat.Earth.Altitude", COMPARE_ALT / 1e3, HC)],
                                 fixed_step=STEP_ATM)
        run_gmat(fB)
        G, E = read_report(sB), read_report(eB)
        B[key] = G
        dtE = E["t"][0] - d["t_ei"]
        a_, c_, rad_ = horiz(d["r_ei"], d["v_ei"], E["r"][0] - d["r_ei"]) / 1e3
        dgE = gamma_deg(E["r"][0], E["v"][0]) - np.degrees(d["gamma_rel"])
        latG, lonG, _ = ecef_to_llh(E["r"][1])
        al4, cr4 = ground_ac(latN, lonN, latG, lonG, hd)
        dt4 = E["t"][1] - tN40
        big = key == "B1" and (abs(al4) > sig_a or abs(cr4) > sig_c)
        B[key + "_res"] = (al4, cr4, latG, lonG); B[key + "_t40"] = E["t"][1]
        row(lab, EI_LAB, f"{E['t'][0]:.3f}", f"{d['t_ei']:.3f}", f"{dtE:+.3f}", "s", "—", "—")
        row(lab, "該處位置差（沿航向 / 橫向）", "", "", f"{a_:+.3f} / {c_:+.3f}", "km", "—", "—")
        row(lab, "該處再入角差（相對地球）", "", "", f"{dgE:+.4f}", "度", "—", "—")
        row(lab, f"抵達 {HC} 的時刻差", f"{E['t'][1]:.3f}", f"{tN40:.3f}", f"{dt4:+.3f}", "s", "—", "—")
        if key == "B1":
            row(lab, f"{HC} 處地面位置差（沿航向）", "", "", f"{al4:+.3f}", "km", f"重大偏差 > 1σ {sig_a:.1f}", "重大偏差" if abs(al4) > sig_a else "無")
            row(lab, f"{HC} 處地面位置差（橫向）", "", "", f"{cr4:+.3f}", "km", f"重大偏差 > 1σ {sig_c:.2f}", "重大偏差" if abs(cr4) > sig_c else "無")
        else:
            row(lab, f"{HC} 處地面位置差（沿航向）", "", "", f"{al4:+.3f}", "km", "診斷", "—")
            row(lab, f"{HC} 處地面位置差（橫向）", "", "", f"{cr4:+.3f}", "km", "診斷", "—")
        print(f"[{key}] 再入介面：時刻差 {dtE:+.3f} s、沿航向 {a_:+.3f} km、橫向 {c_:+.3f} km、再入角差 {dgE:+.4f}°；"
              f"{HC}：時刻差 {dt4:+.3f} s、沿航向 {al4:+.3f} km、橫向 {cr4:+.3f} km" + ("" if key != "B1" else f" → {'重大偏差' if big else '無重大偏差'}"))

    # ---------- B 的分解（皆為 h_c 處） ----------
    for lab, k1, k2 in DECOMP:
        a1, c1 = B[k1 + "_res"][:2]; a2, c2 = (B[k2 + "_res"][:2] if k2 else (0.0, 0.0))
        dtt = B[k1 + "_t40"] - (B[k2 + "_t40"] if k2 else tN40)
        row("B 分解", lab + "：沿航向 / 橫向 / 時刻", "", "", f"{a1 - a2:+.3f} / {c1 - c2:+.3f} / {dtt:+.3f}", "km / km / s",
            f"對照 1σ {sig_a:.1f} / {sig_c:.2f} km", "—")
        print(f"[分解] {lab}：沿航向 {a1 - a2:+.2f} km、橫向 {c1 - c2:+.2f} km、時刻 {dtt:+.2f} s")

    # ---------- 大氣交叉檢查（沿只差大氣模型的診斷組合路徑；pymsis 為本研究使用的套件） ----------
    import atmosphere as ATM
    ATM._msis_table()
    from pymsis import msis
    G4 = B[ATM_CASE]
    mk = (G4["alt"] <= R_EI - RE) & (G4["alt"] >= COMPARE_ALT)
    lat4, lon4, _ = ecef_to_llh(G4["r"][mk])
    dates = np.datetime64(MISSION_DATE) + (G4["t"][mk] * 1e3).astype("timedelta64[ms]")
    kw = dict(f107s=MSIS_F107, f107as=MSIS_F107, aps=[[MSIS_AP] * 7])
    ms = lambda dt, lo, la, al, ver: float(np.squeeze(msis.calculate(dt, lo, la, al / 1e3, version=ver, **kw)[..., msis.Variable.MASS_DENSITY]))
    arows = []
    for hk in np.arange(ENTRY_INTERFACE_ALT / 1e3 - 10, COMPARE_ALT / 1e3 - 1, -5):
        j = int(np.argmin(np.abs(G4["alt"][mk] - hk * 1e3)))
        al, la, lo, dt = G4["alt"][mk][j], lat4[j], lon4[j], dates[j]
        p00, p20 = ms(dt, lo, la, al, 0), ms(dt, lo, la, al, 2.0)
        ours_ = float(base_density(al))
        arows.append([f"{al / 1e3:.1f}", f"{la:.2f}", f"{lo:.2f}", f"{G4['rho'][mk][j] / p00:.4f}", f"{p00 / p20:.4f}", f"{p20 / ours_:.4f}",
                      f"{G4['rho'][mk][j] / ours_:.4f}"])
    with open(out("v4a", "v4a_gmat_atmosphere_check.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["高度_km", "緯度_deg", "經度_deg", "GMAT的NRLMSISE-00 ÷ pymsis的NRLMSISE-00（同路徑、同時刻）",
                    "NRLMSISE-00 ÷ NRLMSIS 2.0（同路徑）", "NRLMSIS 2.0 沿路徑 ÷ 本研究（預定落點上空單一剖面）", "GMAT ÷ 本研究"])
        w.writerows(arows)
    print("已存資料 v4a_gmat_atmosphere_check.csv")

    # ---------- 圖形介面展示用腳本（不執行） ----------
    gmat_script("gmat_view_deorbit", r0, v0, 0.0, fmB, "gmat", burn,
                [EI_STOP, ("Sat.Earth.Altitude", COMPARE_ALT / 1e3, HC)], view=True,
                fixed_step=STEP_ATM)

    # ---------- 精度報告 ----------
    with open(out("v4a", "v4a_gmat_comparison.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["比較", "項目", "GMAT", "本研究", "差異（GMAT − 本研究）", "單位", "標準", "判定"])
        w.writerows(rows)
    print("已存資料 v4a_gmat_comparison.csv")

    # ---------- 圖 ----------
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].plot(GA["t"][mA] / 60, dA, color="C0", lw=1.5)
    ax[0, 0].set_xlabel("點火後時間 (分鐘)"); ax[0, 0].set_ylabel("位置差 (m)")
    ax[0, 0].set_title("(a) 同一物理：GMAT 與 s2 的滑行段位置差"); ax[0, 0].grid(alpha=0.3)
    ax[0, 1].plot((tc - d["t_ei"]), dC, color="C0", lw=1.5, label="位置差 (m)")
    ax[0, 1].plot((tc - d["t_ei"]), dvC, color="C1", lw=1.5, label="速度差 (m/s)")
    ax[0, 1].set_xlabel("再入介面後時間 (s)"); ax[0, 1].set_ylabel("差異")
    ax[0, 1].set_title(f"(b) 同一物理：GMAT 與 s3 的再入段差異（至 {HC}）"); ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3)
    tt = np.linspace(0, d["t_ei"], 400); rr, _ = coast_state(d, tt)
    ours_t = np.r_[tt, N["t"][N["t"] > d["t_ei"]]]; ours_h = np.r_[ecef_to_llh(rr)[2], N["h"][N["t"] > d["t_ei"]]]
    mm = ours_h >= COMPARE_ALT
    ax[1, 0].plot(ours_t[mm] / 60, ours_h[mm] / 1e3, color="k", lw=1.8, label="本研究（s2 + s3）")
    for j, (key, _, _, _, lab) in enumerate(BCASES[:2]):
        ax[1, 0].plot(B[key]["t"] / 60, B[key]["alt"] / 1e3, color=f"C{j}", lw=1.2, ls="--" if j else "-", label="GMAT " + lab)
    ax[1, 0].set_xlabel("點火後時間 (分鐘)"); ax[1, 0].set_ylabel("高度 (km)")
    ax[1, 0].set_title("(c) 高精度模型與本研究的高度歷程"); ax[1, 0].legend(); ax[1, 0].grid(alpha=0.3)
    ax[1, 1].plot(0, 0, "k*", ms=14, zorder=5, label="本研究（s3 標稱）")
    for j, (key, _, _, _, lab) in enumerate(BCASES):
        al4, cr4 = B[key + "_res"][:2]
        ax[1, 1].plot(al4, cr4, "osD^"[j], color=f"C{j}", ms=9, label=lab)
    th = np.linspace(0, 2 * np.pi, 200)
    ax[1, 1].plot(sig_a * np.cos(th), sig_c * np.sin(th), color="0.5", lw=1, ls=":", label="落點散佈 1σ（s4 全部誤差）")
    ax[1, 1].set_xlabel("沿航向 (km)"); ax[1, 1].set_ylabel("橫向 (km)")
    ax[1, 1].set_title(f"(d) 抵達 {HC} 時的地面位置"); ax[1, 1].legend(fontsize=9, loc="lower left"); ax[1, 1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out("v4a", "v4a_gmat_differences.png"), dpi=130)
    print("已存圖 v4a_gmat_differences.png")
