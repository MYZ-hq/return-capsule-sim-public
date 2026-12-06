# =====================================================================
# v4c_step_convergence.py —— 積分步長與儲存解析度的收斂測試（第四階段：解的驗證）
# =====================================================================
# 任務：確認數值設定（積分誤差容許值、最大步長、軌跡的儲存解析度）造成的誤差，小到不影響下游使用的結果。
#   (1) s2 滑行段（DOP853）：誤差容許值（相對誤差 1e-11 與絕對誤差同乘一個倍數）變化；參考解為倍數 0.01。
#       比較再入介面的時刻與位置，並把各設定的再入介面狀態以 s3 預設設定積分至濺落，比較落點。
#   (2) s3 再入段（RK45，相對誤差 1e-8、最大步長 1 s）：誤差容許值倍數與最大步長變化；
#       參考解改用另一種積分法（DOP853、倍數 1e-4、最大步長 0.25 s），避免同一方法自己比自己。
#       比較：落點、黑障結束的時刻與高度與速度、減速傘與主傘展開時刻、濺落時刻、黑障結束當下兩站的頻移。
#   (3) 儲存解析度：s4 以固定間隔儲存軌跡（float32），s7 以線性內插求量測時刻的頻移。
#       各組儲存設定與 0.05 s 連續解直接計算（float64）的頻移比較，分四段：
#       黑障結束至減速傘展開、減速傘段、主傘充氣（展開後 MC_STORE_OPEN_S 秒）、主傘穩定下降至濺落。
#       標稱軌跡依設計落在回收船的位置（距離趨近 0 時頻移變化極快），不代表一般情況，故 (3) 只用蒙地卡羅軌跡。
# 【測試軌跡】標稱 + s4 全部誤差中隨機抽出 N_TEST 條（種子 V4C_SEED；以 s4 的 env_samples() 重建同一組誤差）
# 【判定標準】數值誤差的變異不超過對應不確定度變異的 1%，即誤差 ≤ 該不確定度 1σ 的 10%。
#   在標稱軌跡的快速試算之後、跑完整測試之前訂定（試算發現主傘充氣段的內插誤差，見文件 3.21 節）。
#   第一次完整測試後，依結果把主傘穩定下降段的儲存間隔由 10 s 改為 1 s（標準不變）：
#   落點          ≤ 0.1 × s8 確認驗證最後資料層的估計誤差中位數（最終使用的落點不確定度中最小者）
#   黑障結束時刻  ≤ 0.1 × MEAS_T1_SIG_S（第一個訊號時刻的不確定度）
#   頻移          ≤ 0.1 × s1 頻移模型誤差 RMS（扣線性漂移）的 5 百分位（換算至 F_TX；量測雜訊的下限）
#   儲存內插      各段 RMS 的 95 百分位 ≤ 同上；各段最大值 ≤ s1 的 5 百分位本身
# 輸入：s2_entry_states.npz、s4 的 env_samples()、wind.py；s1_error_model.csv、s8_accuracy_by_scenario.csv（判定標準）
# 輸出（v4c_step_convergence_output/）：
#   v4c_criteria.csv               判定標準的數值與來源、現行設定的判定結果
#   v4c_coast_convergence.csv      滑行段：各誤差容許倍數的再入介面時刻、位置與落點差（中位數、最大）
#   v4c_reentry_convergence.csv    再入段：各設定的各項差異（中位數、最大）與每條軌跡的計算時間
#   v4c_storage_convergence.csv    儲存解析度：各設定、各接收站、各段的內插誤差（RMS 中位數、RMS 95 百分位、最大）
#   v4c_reentry_per_trajectory.csv、v4c_coast_per_trajectory.csv、v4c_storage_per_trajectory.csv
#                                  上列三項的逐條資料（每條測試軌跡、每個設定；儲存解析度另分接收站與階段）
#   v4c_convergence.png            (a) 滑行段與 (b) 再入段的落點差與誤差容許值；(c) 儲存解析度與頻移內插誤差
# 執行： python v4c_step_convergence.py
# 說明文件：《專案記錄和專案內容》第 3.21 節
# =====================================================================
import csv, time
import numpy as np
from config import *
from geo import distance, ecef_to_llh

# ---------- 【需修改】 ----------
N_TEST = 50                         # 蒙地卡羅測試軌跡數（另加標稱）
V4C_SEED = 400                      # 測試軌跡的抽選種子
COAST_TOL = (1000.0, 100.0, 10.0, 1.0, 0.1)        # 滑行段誤差容許倍數（1 = s2 現行）
COAST_REF = 0.01                                     # 參考解的倍數
REENTRY_SET = [("RK45", 100.0, 1.0), ("RK45", 10.0, 1.0), ("RK45", 1.0, 1.0), ("RK45", 0.1, 1.0), ("RK45", 0.01, 1.0),
               ("RK45", 1.0, 2.0), ("RK45", 1.0, 0.5)]   # (積分法, 誤差容許倍數, 最大步長 s)；("RK45", 1, 1) = s3 現行
REENTRY_REF = ("DOP853", 1e-4, 0.25)
STORE_SET = [(1.0, None, 0.0, 10.0), (0.5, None, 0.0, 10.0), (0.5, 0.25, 30.0, 10.0),
             (MC_DT_STORE, MC_DT_STORE_OPEN, MC_STORE_OPEN_S, MC_DT_STORE_CHUTE), (0.25, 0.25, 30.0, 1.0)]
#   (主傘展開前 s, 主傘充氣段 s 或 None, 充氣段長度 s, 其後 s)；第 1 組為 v4 的原設定，第 4 組為現行 config
STORE_REF_DT = 0.05                 # 參考：連續解的取樣間隔 [s]
# --------------------------------
PHASES = ["黑障結束至減速傘展開", "減速傘段", "主傘充氣段", "主傘穩定下降"]


def _integ(method, k, max_step):
    return dict(method=method, rtol=1e-8 * k, atol=[1e-3 * k] * 3 + [1e-6 * k] * 3, max_step=max_step)


def _inputs():
    """標稱（索引 0）與測試軌跡的再入介面狀態與環境誤差（與 s4 相同的重建方式）。"""
    import wind
    from s4_montecarlo import env_samples
    S = dict(np.load(out("s2", "s2_entry_states.npz")))
    N = len(S["t_ei"]) - 1
    _, _, _, _, wdate = wind.profiles()
    E = env_samples(N, len(wdate))
    idx = np.sort(np.random.default_rng(V4C_SEED).choice(np.arange(1, N + 1), N_TEST, replace=False))
    cases = [dict(i=0, delta=None, wk="mean", cd=CAPSULE_CD, ccd=CHUTE_CD, dcd=DROGUE_CD)]
    for i in idx:
        cases.append(dict(i=int(i), q=E["q"][i - 1], wk=int(E["wind_k"][i - 1]), cd=float(E["cd"][i - 1]),
                          ccd=float(E["chute_cd"][i - 1]), dcd=float(E["drogue_cd"][i - 1])))
    return S, cases


def _sim(S, c, ei=None, **kw):
    from atmosphere import perturbation
    from s3_reentry import simulate3d
    r0, v0, t0 = ei if ei is not None else (S["r_ei"][c["i"]], S["v_ei"][c["i"]], float(S["t_ei"][c["i"]]))
    delta = perturbation(c["q"]) if "q" in c else None
    return simulate3d(r0, v0, t0, delta=delta, wind_k=c["wk"], cd=c["cd"], chute_cd=c["ccd"], drogue_cd=c["dcd"], **kw)


def _summary(res, ST):
    from s5_reentry_doppler import geometry
    h = float(ecef_to_llh(res["r_exit"])[2])
    o = dict(lat=res["lat_land"], lon=res["lon_land"], t_bo1=res["t_bo1"], h_exit=h, v_exit=float(np.linalg.norm(res["v_exit"])),
             t_drogue=res["t_drogue"], t_chute=res["t_chute"], t_land=res["t_land"])
    for st in ST:
        o["fd_" + st["name"]] = float(geometry(res["r_exit"], res["v_exit"], st)[2])
    return o


def job_reentry(args):
    """再入段積分設定：一條軌跡、一組設定 → 摘要量與計算時間。"""
    from s5_reentry_doppler import stations
    S, c, setting = args
    t0 = time.time()
    res = _sim(S, c, integ=_integ(*setting), dt_out=5.0, dt_chute=60.0)
    o = _summary(res, stations())
    o.update(i=c["i"], setting=setting, cpu=time.time() - t0)
    return o


def job_coast(args):
    """滑行段誤差容許倍數：一條軌跡 → 各倍數的再入介面狀態與落點。"""
    from s2_deorbit import deorbit3d, _integrate_coast
    S, c, tols = args
    i = c["i"]
    d = deorbit3d(float(S["Omega"]), float(S["u_b"]), float(S["dv"][i]), float(S["pitch"][i]), float(S["yaw"][i]), float(S["dt_ign"][i]))
    tb, rF0, vF0 = d["_conic"]["burn"]
    rows = []
    for k in tols:
        sol = _integrate_coast(tb, rF0, vF0, ENTRY_INTERFACE_ALT, tol=k)
        y = sol.y_events[0][0]; t_ei = float(sol.t_events[0][0])
        res = _sim(S, c, ei=(y[:3], y[3:], t_ei), dt_out=5.0, dt_chute=60.0)
        rows.append(dict(i=i, tol=k, t_ei=t_ei, r=y[:3], v=y[3:], lat=res["lat_land"], lon=res["lon_land"],
                         same_as_s2=float(np.linalg.norm(y[:3] - S["r_ei"][i])) if k == 1.0 else np.nan))
    return rows


def job_storage(args):
    """儲存解析度：一條軌跡 → 各儲存設定、各接收站、各段的頻移內插誤差（RMS、最大）。"""
    from s5_reentry_doppler import stations, geometry
    S, c, sets = args
    ST = stations()
    ref = _sim(S, c, dt_out=STORE_REF_DT, dt_chute=STORE_REF_DT)
    tf = ref["t"]
    edges = [ref["t_bo1"], ref["t_drogue"], ref["t_chute"], ref["t_chute"] + MC_STORE_OPEN_S, ref["t_land"]]
    fd_ref = {st["name"]: geometry(ref["r"], ref["v"], st)[2] for st in ST}
    rows = []
    for (d1, dop, ops, d2) in sets:
        cr = _sim(S, c, dt_out=d1, dt_chute=d2, dt_open=dop, open_s=ops)
        r32 = cr["r"].astype(np.float32).astype(float); v32 = cr["v"].astype(np.float32).astype(float)
        for st in ST:
            fdc = geometry(r32, v32, st)[2].astype(np.float32).astype(float)     # s5 以 float32 儲存頻移
            e = np.interp(tf, cr["t"], fdc) - fd_ref[st["name"]]
            for p, name in enumerate(PHASES):
                m = (tf >= edges[p]) & (tf < edges[p + 1]) if p < 3 else (tf >= edges[3]) & (tf <= edges[4])
                rows.append(dict(i=c["i"], set=(d1, dop, ops, d2), station=st["name"], phase=name,
                                 rms=float(np.sqrt(np.mean(e[m]**2))), max=float(np.abs(e[m]).max()), n_pts=len(cr["t"])))
    return rows


def criteria():
    """判定標準：自 s1、s8 的精度報告讀取。"""
    rows = list(csv.DictReader(open(out("s1", "s1_error_model.csv"), encoding="utf-8-sig")))
    p5_ppb = float(next(r for r in rows if r["項目"] == "誤差RMS（扣線性漂移）")["5百分位"])
    noise = p5_ppb * 1e-9 * F_TX
    rows = list(csv.DictReader(open(out("s8", "s8_accuracy_by_scenario.csv"), encoding="utf-8-sig")))
    l4 = float([r for r in rows if r["情境"] == "同一模型（新種子）" and r["預測方式"].startswith("主要預測鏈")][-1]["估計誤差中位數_km"])   # 最後資料層
    return dict(land_m=0.1 * l4 * 1e3, t_s=0.1 * MEAS_T1_SIG_S, fd_hz=0.1 * noise, fd_max_hz=noise, l4_km=l4, noise_hz=noise, p5_ppb=p5_ppb)


def set_label(s):
    d1, dop, ops, d2 = s
    return f"{d1:g} / {'—' if dop is None else f'{dop:g} s×{ops:g} s'} / {d2:g}"


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import matplotlib.pyplot as plt
    from plasma import ln_ne_ratio
    from s5_reentry_doppler import stations
    setup_plot()
    ln_ne_ratio(np.array([7000.0]), np.array([1e-4]))
    C = criteria()
    S, cases = _inputs()
    ST = stations(); names = [s["name"] for s in ST]
    print(f"測試軌跡：標稱 + {N_TEST} 條（種子 {V4C_SEED}）")
    print(f"判定標準：落點 ≤ {C['land_m']:.0f} m；黑障結束時刻 ≤ {C['t_s']:.2f} s；頻移 ≤ {C['fd_hz']:.2f} Hz（儲存內插最大 ≤ {C['fd_max_hz']:.1f} Hz）")
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        R = list(ex.map(job_reentry, [(S, c, s) for c in cases for s in REENTRY_SET + [REENTRY_REF]], chunksize=4))
        CO = [r for rows in ex.map(job_coast, [(S, c, COAST_TOL + (COAST_REF,)) for c in cases]) for r in rows]
        SO = [r for rows in ex.map(job_storage, [(S, c, STORE_SET) for c in cases if c["i"] != 0]) for r in rows]
    print(f"計算完成（{time.time()-t_all:.0f} s）")

    # ---- 1. 再入段 ----
    ref = {o["i"]: o for o in R if o["setting"] == REENTRY_REF}
    rrows, Rd = [], {}
    for s in REENTRY_SET + [REENTRY_REF]:
        os_ = [o for o in R if o["setting"] == s]
        d = dict(land=np.array([distance(o["lat"], o["lon"], ref[o["i"]]["lat"], ref[o["i"]]["lon"]) for o in os_]))
        for k in ("t_bo1", "h_exit", "v_exit", "t_drogue", "t_chute", "t_land"):
            d[k] = np.array([abs(o[k] - ref[o["i"]][k]) for o in os_])
        d["fd"] = np.array([max(abs(o["fd_" + n] - ref[o["i"]]["fd_" + n]) for n in names) for o in os_])
        d["cpu"] = np.array([o["cpu"] for o in os_])
        d["i"] = np.array([o["i"] for o in os_])
        Rd[s] = d
        base = s == ("RK45", 1.0, 1.0)
        rrows.append([s[0], f"{1e-8*s[1]:.0e}", f"{s[2]:g}", "現行（s3）" if base else ("參考解" if s == REENTRY_REF else ""),
                      *[f"{f_(d[k]):.4g}" for k in ("land", "t_bo1", "h_exit", "v_exit", "t_drogue", "t_chute", "t_land", "fd")
                        for f_ in (np.median, np.max)], f"{d['cpu'].mean():.2f}"])
    with open(out("v4c", "v4c_reentry_convergence.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["積分法", "相對誤差", "最大步長_s", "備註",
                    *[f"{a}_{b}" for a in ("落點差_m", "黑障結束時刻差_s", "黑障結束高度差_m", "黑障結束速度差_mps",
                                           "減速傘展開時刻差_s", "主傘展開時刻差_s", "濺落時刻差_s", "黑障結束頻移差_Hz")
                      for b in ("中位數", "最大")], "每條軌跡計算時間_s"])
        w.writerows(rrows)
    with open(out("v4c", "v4c_reentry_per_trajectory.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["積分法", "相對誤差", "最大步長_s", "測試軌跡i（0 為標稱）", "落點差_m", "黑障結束時刻差_s", "黑障結束高度差_m",
                    "黑障結束速度差_mps", "減速傘展開時刻差_s", "主傘展開時刻差_s", "濺落時刻差_s", "黑障結束頻移差_Hz（兩站最大）", "計算時間_s"])
        for s in REENTRY_SET + [REENTRY_REF]:
            d = Rd[s]
            for j in range(len(d["i"])):
                w.writerow([s[0], f"{1e-8*s[1]:.0e}", f"{s[2]:g}", int(d["i"][j]),
                            *[f"{d[k][j]:.6g}" for k in ("land", "t_bo1", "h_exit", "v_exit", "t_drogue", "t_chute", "t_land", "fd", "cpu")]])
    b = Rd[("RK45", 1.0, 1.0)]
    print("\n再入段（現行 RK45、1e-8、1 s，相對參考解，最大值）："
          f"落點 {b['land'].max():.3g} m、黑障結束時刻 {b['t_bo1'].max():.3g} s、高度 {b['h_exit'].max():.3g} m、"
          f"頻移 {b['fd'].max():.3g} Hz、濺落時刻 {b['t_land'].max():.3g} s")

    # ---- 2. 滑行段 ----
    cref = {o["i"]: o for o in CO if o["tol"] == COAST_REF}
    crows, Cd = [], {}
    for k in COAST_TOL + (COAST_REF,):
        os_ = [o for o in CO if o["tol"] == k]
        d = dict(t=np.array([abs(o["t_ei"] - cref[o["i"]]["t_ei"]) for o in os_]),
                 r=np.array([np.linalg.norm(o["r"] - cref[o["i"]]["r"]) for o in os_]),
                 land=np.array([distance(o["lat"], o["lon"], cref[o["i"]]["lat"], cref[o["i"]]["lon"]) for o in os_]))
        d["i"] = np.array([o["i"] for o in os_])
        d["same"] = np.array([o["same_as_s2"] for o in os_])
        Cd[k] = d
        same = np.nanmax([o["same_as_s2"] for o in os_]) if k == 1.0 else np.nan
        crows.append([f"{1e-11*k:.0e}", f"{k:g}", "現行（s2）" if k == 1.0 else ("參考解" if k == COAST_REF else ""),
                      *[f"{f_(d[x]):.4g}" for x in ("t", "r", "land") for f_ in (np.median, np.max)],
                      "" if np.isnan(same) else f"{same:.3g}"])
    with open(out("v4c", "v4c_coast_convergence.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["相對誤差", "誤差容許倍數", "備註", "再入介面時刻差_s_中位數", "再入介面時刻差_s_最大", "再入介面位置差_m_中位數",
                    "再入介面位置差_m_最大", "落點差_m_中位數", "落點差_m_最大", "與s2輸出的再入介面位置差_m"])
        w.writerows(crows)
    with open(out("v4c", "v4c_coast_per_trajectory.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["相對誤差", "誤差容許倍數", "測試軌跡i（0 為標稱）", "再入介面時刻差_s", "再入介面位置差_m", "落點差_m", "與s2輸出的再入介面位置差_m"])
        for k in COAST_TOL + (COAST_REF,):
            d = Cd[k]
            for j in range(len(d["i"])):
                w.writerow([f"{1e-11*k:.0e}", f"{k:g}", int(d["i"][j]), f"{d['t'][j]:.6g}", f"{d['r'][j]:.6g}", f"{d['land'][j]:.6g}",
                            "" if np.isnan(d["same"][j]) else f"{d['same'][j]:.6g}"])
    cb = Cd[1.0]
    print(f"滑行段（現行 1e-11，相對參考解，最大值）：再入介面時刻 {cb['t'].max():.3g} s、位置 {cb['r'].max():.3g} m、落點 {cb['land'].max():.3g} m")

    # ---- 3. 儲存解析度 ----
    srows, Sd = [], {}
    for s in STORE_SET:
        for n in names:
            for p in PHASES:
                os_ = [o for o in SO if o["set"] == s and o["station"] == n and o["phase"] == p]
                rms = np.array([o["rms"] for o in os_]); mx = np.array([o["max"] for o in os_])
                Sd[(s, n, p)] = (np.median(rms), np.percentile(rms, 95), mx.max())
                cur = s == STORE_SET[3]
                srows.append([set_label(s), "現行（config）" if cur else ("v4 原設定" if s == STORE_SET[0] else ""), n, p,
                              f"{np.median(rms):.4f}", f"{np.percentile(rms, 95):.4f}", f"{mx.max():.3f}",
                              int(np.median([o["n_pts"] for o in os_]))])
    with open(out("v4c", "v4c_storage_per_trajectory.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["儲存間隔_主傘前_s/充氣段/其後_s", "測試軌跡i", "接收站", "階段", "內插誤差RMS_Hz", "內插誤差最大_Hz", "格點數"])
        for o in SO:
            w.writerow([set_label(o["set"]), o["i"], o["station"], o["phase"], f"{o['rms']:.6g}", f"{o['max']:.6g}", o["n_pts"]])
    with open(out("v4c", "v4c_storage_convergence.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["儲存間隔_主傘前_s/充氣段/其後_s", "備註", "接收站", "階段", "內插誤差RMS中位數_Hz", "內插誤差RMS95百分位_Hz",
                    "內插誤差最大_Hz", "每條軌跡格點數中位數"])
        w.writerows(srows)
    for s in (STORE_SET[0], STORE_SET[3]):
        worst = max(((Sd[(s, n, p)][1], n, p) for n in names for p in PHASES))
        wmax = max(((Sd[(s, n, p)][2], n, p) for n in names for p in PHASES))
        print(f"儲存 {set_label(s)}：RMS 95 百分位最大 {worst[0]:.3f} Hz（{worst[1]}，{worst[2]}）；最大 {wmax[0]:.2f} Hz（{wmax[1]}，{wmax[2]}）")

    # ---- 4. 判定 ----
    cur = STORE_SET[3]
    st_rms = max(Sd[(cur, n, p)][1] for n in names for p in PHASES)
    st_max = max(Sd[(cur, n, p)][2] for n in names for p in PHASES)
    old_rms = max(Sd[(STORE_SET[0], n, p)][1] for n in names for p in PHASES)
    old_max = max(Sd[(STORE_SET[0], n, p)][2] for n in names for p in PHASES)
    J = lambda ok: "通過" if ok else "未通過"
    crit = [["落點（再入段積分）", "m", f"{C['land_m']:.0f}", f"0.1 × s8 確認驗證最後資料層估計誤差中位數 {C['l4_km']:.3f} km",
             f"{b['land'].max():.3g}", J(b["land"].max() <= C["land_m"])],
            ["落點（滑行段積分）", "m", f"{C['land_m']:.0f}", "同上", f"{cb['land'].max():.3g}", J(cb["land"].max() <= C["land_m"])],
            ["黑障結束時刻（再入段積分）", "s", f"{C['t_s']:.2f}", f"0.1 × MEAS_T1_SIG_S {MEAS_T1_SIG_S:g} s",
             f"{b['t_bo1'].max():.3g}", J(b["t_bo1"].max() <= C["t_s"])],
            ["黑障結束當下頻移（再入段積分）", "Hz", f"{C['fd_hz']:.2f}",
             f"0.1 × s1 頻移模型誤差 RMS 5 百分位 {C['p5_ppb']:.3f} ppb（{C['noise_hz']:.2f} Hz）", f"{b['fd'].max():.3g}",
             J(b["fd"].max() <= C["fd_hz"])],
            ["頻移內插 RMS 95 百分位（現行儲存）", "Hz", f"{C['fd_hz']:.2f}", "同上", f"{st_rms:.3g}", J(st_rms <= C["fd_hz"])],
            ["頻移內插最大（現行儲存）", "Hz", f"{C['fd_max_hz']:.2f}", "s1 頻移模型誤差 RMS 5 百分位", f"{st_max:.3g}",
             J(st_max <= C["fd_max_hz"])],
            ["頻移內插 RMS 95 百分位（v4 原儲存）", "Hz", f"{C['fd_hz']:.2f}", "同上（對照）", f"{old_rms:.3g}", J(old_rms <= C["fd_hz"])],
            ["頻移內插最大（v4 原儲存）", "Hz", f"{C['fd_max_hz']:.2f}", "同上（對照）", f"{old_max:.3g}", J(old_max <= C["fd_max_hz"])]]
    with open(out("v4c", "v4c_criteria.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["項目", "單位", "標準", "標準來源", "現行設定的結果（測試軌跡中最大）", "判定"])
        w.writerows(crit)
    print("\n判定：")
    for r in crit:
        print(f"  {r[0]}：{r[4]} {r[1]}（標準 ≤ {r[2]}）→ {r[5]}")
    print("已存資料 v4c_criteria.csv、v4c_coast_convergence.csv、v4c_reentry_convergence.csv、v4c_storage_convergence.csv")

    # ---- 5. 圖 ----
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    lg = lambda x: np.log10(np.maximum(x, 1e-9))
    ks = list(COAST_TOL)
    x = np.log10([1e-11 * k for k in ks])
    ax[0].plot(x, lg([Cd[k]["land"].max() for k in ks]), "o-", lw=1.6, ms=6, label="落點差（最大）")
    ax[0].plot(x, lg([np.median(Cd[k]["land"]) for k in ks]), "s--", lw=1.6, ms=6, label="落點差（中位數）")
    ax[0].plot(x, lg([Cd[k]["r"].max() for k in ks]), "^-", lw=1.6, ms=6, label="再入介面位置差（最大）")
    ax[0].axhline(np.log10(C["land_m"]), color="0.4", lw=1.2, ls=":", label="判定標準（落點）")
    ax[0].axvline(np.log10(1e-11), color="0.75", lw=1.0)
    ax[0].set_xlabel("log₁₀ 相對誤差容許值（滑行段 DOP853）"); ax[0].set_ylabel("log₁₀ 差異（m）"); ax[0].set_title("(a) 滑行段")
    ax[0].legend(fontsize=9)
    rk = [s for s in REENTRY_SET if s[2] == 1.0]
    x = np.log10([1e-8 * s[1] for s in rk])
    ax[1].plot(x, lg([Rd[s]["land"].max() for s in rk]), "o-", lw=1.6, ms=6, label="落點差（最大）")
    ax[1].plot(x, lg([np.median(Rd[s]["land"]) for s in rk]), "s--", lw=1.6, ms=6, label="落點差（中位數）")
    for s, mk in ((("RK45", 1.0, 2.0), "v"), (("RK45", 1.0, 0.5), "D")):
        ax[1].plot(np.log10(1e-8), lg(Rd[s]["land"].max()), mk, ms=7, label=f"最大步長 {s[2]:g} s（最大）")
    ax[1].axhline(np.log10(C["land_m"]), color="0.4", lw=1.2, ls=":", label="判定標準（落點）")
    ax[1].axvline(np.log10(1e-8), color="0.75", lw=1.0)
    ax[1].set_xlabel("log₁₀ 相對誤差容許值（再入段 RK45，最大步長 1 s）"); ax[1].set_ylabel("log₁₀ 落點差（m）"); ax[1].set_title("(b) 再入段")
    ax[1].legend(fontsize=9)
    xs = np.arange(len(STORE_SET))
    for p, mk in zip(PHASES, "os^D"):
        ax[2].plot(xs, lg([max(Sd[(s, n, p)][1] for n in names) for s in STORE_SET]), mk + "-", lw=1.6, ms=6, label=p)
    ax[2].axhline(np.log10(C["fd_hz"]), color="0.4", lw=1.2, ls=":", label="判定標準（RMS）")
    ax[2].set_xticks(xs); ax[2].set_xticklabels([set_label(s).replace(" / ", "\n") for s in STORE_SET], fontsize=8)
    ax[2].set_xlabel("儲存間隔：主傘展開前 / 主傘充氣段 / 其後（s）"); ax[2].set_ylabel("log₁₀ 頻移內插誤差 RMS 95 百分位（Hz）")
    ax[2].set_title("(c) 儲存解析度（兩站取大者）"); ax[2].legend(fontsize=9)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out("v4c", "v4c_convergence.png"), dpi=150)
    print("已存圖 v4c_convergence.png")
