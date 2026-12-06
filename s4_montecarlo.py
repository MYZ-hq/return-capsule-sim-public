# =====================================================================
# s4_montecarlo.py —— 蒙地卡羅散佈（第二階段）
# =====================================================================
# 任務：以蒙地卡羅產生「點火誤差 + 環境誤差」下的全部可能軌跡，求落點散佈，並分解各類誤差的貢獻。
#   (1) 全部誤差：第 i 條軌跡 = s2 的第 i 組點火誤差 + 本程式的第 i 組環境誤差，共 MC_SAMPLES 條，互相獨立
#   (2) 單因子散佈：每次只加入一類誤差、其餘取標稱，各 MC_ABLATION_SAMPLES 條，求該類誤差單獨造成的散佈
#       （各類誤差的變異總和與全部誤差的變異相比，可檢查誤差之間是否有交互作用）
# 【環境誤差】（每條軌跡一組）
#   大氣密度：atmosphere.perturbation() 產生隨高度相關的擾動剖面（每條軌跡一組 N(0,1) 亂數，種子 MC_SEED + 3）
#   風場    ：自同季節的實際探空剖面中隨機抽取一筆（wind.py）
#   返回艙阻力係數：常態，1σ = SIG_CD_FRAC；主傘、減速傘阻力係數：均勻分布 ±CHUTE_CD_DISP、±DROGUE_CD_DISP
#   後三者以拉丁超立方抽樣（種子 MC_SEED + 1）
# 【標稱】標稱點火、無密度擾動、平均風剖面、標稱阻力係數（與 s2 落點對準、s3 標稱情況相同）
# 【座標】落點以預定落點為原點，沿航向軸取標稱軌跡在黑障結束時的地面航向（開傘後受風主導，不宜作軸向）
# 輸入：s2_entry_states.npz、s3_nominal_trajectory.npz；config.py 的 MC_*、SIG_CD_FRAC、CHUTE_CD_DISP、DENS_PERT_*、WIND_*、TARGET_*、TRK_*
# 輸出：s4_mc_trajectories.pkl：runs（全部誤差，每條含 t、r、v〔地固座標，float32；主傘展開前每 MC_DT_STORE、主傘展開後
#         MC_STORE_OPEN_S 秒內每 MC_DT_STORE_OPEN、之後每 MC_DT_STORE_CHUTE；解析度依 v4c 的收斂測試〕、
#         黑障進入與結束時刻、黑障結束當下的位置與速度、減速傘與主傘展開、濺落時刻、落點、誤差參數）、ablation（單因子散佈的落點）、
#         nominal、orbit、heading（沿航向軸）；供 s5、s7、s8
#       s4_landing_points.csv：全部誤差每條軌跡一列（誤差參數、事件時刻、落點）
#       s4_ablation_landing_points.csv：單因子散佈每條軌跡一列（該類誤差的取值、落點、黑障結束時刻）
#       s4_landing_dispersion.csv：各情境的落點散佈統計與變異占比（精度報告，含自助法 95% 信賴區間、99% 範圍寬、3σ）
#       timeseries/traj_<i>.csv（EXPORT_TIMESERIES）：全部誤差每條軌跡的逐點資料（儲存格點同上；時刻、地固座標位置與速度、
#         緯度、經度、大地高度、地速與航向、東北風速、相對空氣速度、Mach 數、飛行路徑角、密度、減速過載、熱通量、
#         ln(n_e/n_c)、黑障旗標、飛行階段；以 s3.flight_profile 由同一組密度擾動、風場與阻力參數計算）
#       s4_landing_dispersion.png：(a) 落點位置；(b) 相對預定落點的分布與 99% 橢圓；(c) 各類誤差單獨造成的 1σ 散佈
#       s4_trajectories_3d.png：(a) 離軌前軌道、離軌點火與點火後路徑；(b) 再入段
# 執行： python s4_montecarlo.py（--export：讀取已存的 s4_mc_trajectories.pkl，只重新輸出逐點資料與單因子散佈的逐條資料）
# 說明文件：《專案記錄和專案內容》第 3.7 節
# =====================================================================
import csv, os, pickle, sys, time
import numpy as np
from config import *
from geo import OMEGA_E, ecef_to_llh, enu_basis, local_en, rot_z, to_xyz
from atmosphere import perturbation, Z_PERT
from s3_reentry import simulate3d, flight_profile, profile_table, PROFILE_DIGITS

GROUPS = [("all", "全部誤差"), ("burn", "點火誤差"), ("density", "大氣密度擾動"), ("wind", "風場"),
          ("cd", "返回艙阻力係數"), ("chute", "降落傘阻力係數")]
N_BOOT = 1000
CHI2_99 = 9.2103                      # 自由度 2 的卡方分布 99 百分位（99% 橢圓）


def run_job(job):
    """平行運算用：一條軌跡。job 的第 11 項（可省略）為模型設定，供 s8 的穩健性測試改變模型：
    dict(base=基準大氣, corr=密度擾動相關尺度, pert_scale=擾動倍數, ne_factor=黑障電子密度比, drogue_cd=減速傘阻力係數)。"""
    i, group, r0, v0, t0, q, wk, cd, ccd, store = job[:10]
    opt = job[10] if len(job) > 10 else {}
    delta = None if q is None else perturbation(q, opt.get("corr"), opt.get("pert_scale", 1.0))
    res = simulate3d(r0, v0, t0, delta=delta, wind_k=wk, cd=cd, chute_cd=ccd, drogue_cd=opt.get("drogue_cd", DROGUE_CD), base=opt.get("base"),
                     ne_factor=opt.get("ne_factor"), dt_out=MC_DT_STORE, dt_chute=MC_DT_STORE_CHUTE, dt_open=MC_DT_STORE_OPEN,
                     open_s=MC_STORE_OPEN_S)
    out = {k: res[k] for k in ("t_drogue", "t_chute", "t_land", "lat_land", "lon_land", "t_bo0", "t_bo1", "r_exit", "v_exit")}
    if store:
        out.update(t=res["t"], r=res["r"].astype(np.float32), v=res["v"].astype(np.float32))
    out.update(i=i, group=group)
    return out


def env_samples(n, n_prof, seed_u=MC_SEED + 1, seed_q=MC_SEED + 3):
    """n 組環境誤差：阻力係數、主傘與減速傘阻力係數、風剖面編號（拉丁超立方，種子 seed_u）與密度擾動亂數（種子 seed_q）。"""
    from scipy.stats import norm
    u = mc_uniform(n, 4, seed_u)
    q = np.random.default_rng(seed_q).standard_normal((n, len(Z_PERT)))
    return dict(cd=CAPSULE_CD * (1 + SIG_CD_FRAC * norm.ppf(u[:, 0])),
                chute_cd=CHUTE_CD * (1 + CHUTE_CD_DISP * (2 * u[:, 1] - 1)),
                wind_k=np.minimum((u[:, 2] * n_prof).astype(int), n_prof - 1),
                drogue_cd=DROGUE_CD * (1 + DROGUE_CD_DISP * (2 * u[:, 3] - 1)), q=q)


def stats(a, c, rng):
    """落點散佈統計：平均、1σ（自助法 95% 信賴區間）、0.5～99.5 百分位、99% 橢圓半軸。"""
    B = rng.integers(0, len(a), (N_BOOT, len(a)))
    sa, sc = a[B].std(1), c[B].std(1)
    w = np.sqrt(CHI2_99 * np.linalg.eigvalsh(np.cov(np.vstack([a, c]))))
    return dict(n=len(a), a_mean=a.mean(), a_std=a.std(), a_lo=np.percentile(sa, 2.5), a_hi=np.percentile(sa, 97.5),
                c_mean=c.mean(), c_std=c.std(), c_lo=np.percentile(sc, 2.5), c_hi=np.percentile(sc, 97.5),
                a_p=np.percentile(a, [0.5, 99.5]), c_p=np.percentile(c, [0.5, 99.5]), ell=(w.max(), w.min()))


def ellipse(x, y, k2=CHI2_99):
    w, v = np.linalg.eigh(np.cov(np.vstack([x, y])))
    t = np.linspace(0, 2 * np.pi, 200)
    E = v @ np.diag(np.sqrt(k2 * w)) @ np.vstack([np.cos(t), np.sin(t)])
    return E[0] + x.mean(), E[1] + y.mean()


def _export_traj(args):
    """平行運算用：一條全部誤差軌跡的逐點資料（與積分同一組密度擾動、風場與阻力參數，以 s3.flight_profile 計算）寫成 CSV。"""
    o, q, wk, cd, ccd, dcd = args
    prof = flight_profile(o["t"], o["r"], o["v"], o["t_drogue"], o["t_chute"], o["t_bo0"], o["t_bo1"], delta=perturbation(q),
                          wind_k=int(wk), cd=cd, chute_cd=ccd, drogue_cd=dcd)
    tab = profile_table(o["t"], np.asarray(o["r"], float), np.asarray(o["v"], float), prof, o["t_drogue"], o["t_chute"])
    save_columns(out("s4", os.path.join("timeseries", f"traj_{o['i']:05d}.csv")), tab, PROFILE_DIGITS)
    return o["i"]


def export_timeseries(runs, E):
    """全部誤差的每條軌跡寫成 timeseries/traj_<i>.csv（i 與 s2 的點火情況、s5 的逐點資料相同）。"""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(o, E["q"][o["i"] - 1], E["wind_k"][o["i"] - 1], E["cd"][o["i"] - 1], E["chute_cd"][o["i"] - 1], E["drogue_cd"][o["i"] - 1])
            for o in runs]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        n = sum(1 for _ in ex.map(_export_traj, jobs, chunksize=20))
    print(f"已存資料 timeseries/traj_*.csv（{n} 條軌跡的逐點資料，{time.time()-t0:.0f} s）")


def write_ablation(abl, S, E, wdate):
    """單因子散佈：每條軌跡一列（該類誤差的取值與落點）。abl：{類別: dict(lat, lon, along, cross, t_bo1)}，依 i = 1, 2, … 排列。"""
    rows = []
    for g, name in GROUPS[1:]:
        a = abl[g]
        for j in range(len(a["lat"])):
            i = j + 1
            par = {"burn": f"dv {S['dv'][i]:.4f} m/s、俯仰 {S['pitch'][i]:.4f}°、偏航 {S['yaw'][i]:.4f}°、時刻 {S['dt_ign'][i]:.3f} s",
                   "density": f"密度擾動亂數第 {i} 組（60 km {perturbation(E['q'][j])[np.searchsorted(Z_PERT, 60e3)]:+.4f}）",
                   "wind": f"探空第 {int(E['wind_k'][j])} 筆（{wdate[E['wind_k'][j]]}）",
                   "cd": f"返回艙 C_D {E['cd'][j]:.4f}",
                   "chute": f"主傘 C_D {E['chute_cd'][j]:.4f}、減速傘 C_D {E['drogue_cd'][j]:.4f}"}[g]
            rows.append([name, i, par, f"{a['lat'][j]:.6f}", f"{a['lon'][j]:.6f}", f"{a['along'][j]:.4f}", f"{a['cross'][j]:.4f}",
                         f"{a['t_bo1'][j]:.3f}"])
    with open(out("s4", "s4_ablation_landing_points.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情境", "i", "該類誤差的取值（其餘為標稱）", "落點緯度_deg", "落點經度_deg", "沿航向_km", "橫向_km", "黑障結束時刻_s"])
        w.writerows(rows)
    print("已存資料 s4_ablation_landing_points.csv")


if __name__ == "__main__" and "--export" in sys.argv:
    # 只重新輸出逐點資料與單因子散佈的逐條資料（讀取已存的 s4_mc_trajectories.pkl，不重新模擬）
    import wind
    S = np.load(out("s2", "s2_entry_states.npz"))
    mc = pickle.load(open(out("s4", "s4_mc_trajectories.pkl"), "rb"))
    _, _, _, _, wdate = wind.profiles()
    E = env_samples(len(mc["runs"]), len(wdate))
    write_ablation(mc["ablation"], S, E, wdate)
    if EXPORT_TIMESERIES:
        export_timeseries(mc["runs"], E)
    raise SystemExit

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import matplotlib.pyplot as plt
    import wind
    from plasma import ln_ne_ratio
    from s2_deorbit import deorbit3d, coast_ecef, orbit_rv, N_ORB
    setup_plot()
    ln_ne_ratio(np.array([7000.0]), np.array([1e-4]))          # 先建立（或讀入）電漿查表，再分給平行程序
    S = np.load(out("s2", "s2_entry_states.npz"))
    NOM = dict(np.load(out("s3", "s3_nominal_trajectory.npz")))
    N, NA = len(S["t_ei"]) - 1, min(MC_ABLATION_SAMPLES, len(S["t_ei"]) - 1)
    _, _, _, _, wdate = wind.profiles()
    E = env_samples(N, len(wdate))
    ei = lambda k: (S["r_ei"][k], S["v_ei"][k], float(S["t_ei"][k]))

    # ---- 1. 工作清單 ----
    dro = lambda j: {"drogue_cd": float(E["drogue_cd"][j])}
    jobs = [(i, "all", *ei(i), E["q"][i - 1], int(E["wind_k"][i - 1]), E["cd"][i - 1], E["chute_cd"][i - 1], True, dro(i - 1))
            for i in range(1, N + 1)]
    for i in range(1, NA + 1):
        j = i - 1
        jobs += [(i, "burn", *ei(i), None, "mean", CAPSULE_CD, CHUTE_CD, False),
                 (i, "density", *ei(0), E["q"][j], "mean", CAPSULE_CD, CHUTE_CD, False),
                 (i, "wind", *ei(0), None, int(E["wind_k"][j]), CAPSULE_CD, CHUTE_CD, False),
                 (i, "cd", *ei(0), None, "mean", E["cd"][j], CHUTE_CD, False),
                 (i, "chute", *ei(0), None, "mean", CAPSULE_CD, E["chute_cd"][j], False, dro(j))]
    print(f"全部誤差 {N} 條 + 單因子散佈 {len(GROUPS) - 1} 類 × {NA} 條，共 {len(jobs)} 條軌跡（{MC_SAMPLING}）")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        done = list(ex.map(run_job, jobs, chunksize=20))
    print(f"積分完成（{time.time()-t0:.0f} s）")
    R = {g: [o for o in done if o["group"] == g] for g, _ in GROUPS}
    for g in R:
        R[g].sort(key=lambda o: o["i"])

    # ---- 2. 落點座標：預定落點為原點，沿航向軸 = 標稱軌跡黑障結束時的地面航向（仍為高超音速，即軌道地面軌跡方向） ----
    k = np.searchsorted(NOM["t"], NOM["t_bo1"])
    e_, n_, _ = enu_basis(NOM["lat"][k], NOM["lon"][k])
    hd = float(np.degrees(np.arctan2(NOM["v"][k] @ e_, NOM["v"][k] @ n_)) % 360)
    def ac(rs):
        e, n = local_en(TARGET_LAT, TARGET_LON, np.array([o["lat_land"] for o in rs]), np.array([o["lon_land"] for o in rs]))
        h = np.radians(hd)
        return e * np.sin(h) + n * np.cos(h), e * np.cos(h) - n * np.sin(h)
    AC = {g: ac(R[g]) for g in R}
    rng = np.random.default_rng(MC_SEED + 4)
    ST = {g: stats(*AC[g], rng) for g in R}
    TB = {g: np.array([o["t_bo1"] for o in R[g]]) for g in R}

    # ---- 3. 精度報告 ----
    var_a = {g: ST[g]["a_std"]**2 for g, _ in GROUPS[1:]}; var_c = {g: ST[g]["c_std"]**2 for g, _ in GROUPS[1:]}
    rows = []
    for g, name in GROUPS:
        s = ST[g]
        share_a = var_a[g] / sum(var_a.values()) * 100 if g != "all" else np.nan
        share_c = var_c[g] / sum(var_c.values()) * 100 if g != "all" else np.nan
        rows.append([name, s["n"], f"{s['a_mean']:.3f}", f"{s['a_std']:.3f}", f"{s['a_lo']:.3f}", f"{s['a_hi']:.3f}",
                     f"{s['c_mean']:.3f}", f"{s['c_std']:.3f}", f"{s['c_lo']:.3f}", f"{s['c_hi']:.3f}",
                     f"{s['a_p'][0]:.2f}", f"{s['a_p'][1]:.2f}", f"{s['c_p'][0]:.2f}", f"{s['c_p'][1]:.2f}",
                     f"{s['ell'][0]:.2f}", f"{s['ell'][1]:.2f}", f"{share_a:.2f}", f"{share_c:.2f}",
                     f"{np.nanstd(TB[g]):.3f}", f"{s['a_p'][1] - s['a_p'][0]:.2f}", f"{s['c_p'][1] - s['c_p'][0]:.2f}",
                     f"{3 * s['a_std']:.3f}", f"{3 * s['c_std']:.3f}"])
    rows.append(["單因子變異總和 / 全部誤差變異", "", "", f"{np.sqrt(sum(var_a.values())):.3f}", "", "", "",
                 f"{np.sqrt(sum(var_c.values())):.3f}", "", "", "", "", "", "", "", "",
                 f"{sum(var_a.values())/ST['all']['a_std']**2*100:.1f}", f"{sum(var_c.values())/ST['all']['c_std']**2*100:.1f}", "",
                 "", "", "", ""])
    with open(out("s4", "s4_landing_dispersion.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情境", "樣本數", "沿航向平均_km", "沿航向1σ_km", "沿航向1σ_95CI下_km", "沿航向1σ_95CI上_km",
                    "橫向平均_km", "橫向1σ_km", "橫向1σ_95CI下_km", "橫向1σ_95CI上_km",
                    "沿航向0.5%_km", "沿航向99.5%_km", "橫向0.5%_km", "橫向99.5%_km", "99%橢圓長半軸_km", "99%橢圓短半軸_km",
                    "沿航向變異占比_%", "橫向變異占比_%", "黑障結束時刻1σ_s", "沿航向99%範圍寬_km", "橫向99%範圍寬_km",
                    "沿航向3σ_km", "橫向3σ_km"])
        w.writerows(rows)
    a_all, c_all = AC["all"]
    dz = {z: np.searchsorted(Z_PERT, z * 1e3) for z in (40, 60, 80)}
    D = np.array([perturbation(q)[[dz[40], dz[60], dz[80]]] for q in E["q"]])
    with open(out("s4", "s4_landing_points.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["i", "dv_mps", "pitch_deg", "yaw_deg", "dt_ign_s", "cd", "chute_cd", "drogue_cd", "wind_k", "wind_date",
                    "dens_pert_40km", "dens_pert_60km", "dens_pert_80km", "t_ei_s", "t_bo0_s", "t_bo1_s", "t_drogue_s", "t_chute_s", "t_land_s",
                    "lat_deg", "lon_deg", "along_km", "cross_km"])
        for j, o in enumerate(R["all"]):
            i = o["i"]
            w.writerow([i, f"{S['dv'][i]:.4f}", f"{S['pitch'][i]:.4f}", f"{S['yaw'][i]:.4f}", f"{S['dt_ign'][i]:.3f}",
                        f"{E['cd'][i-1]:.4f}", f"{E['chute_cd'][i-1]:.4f}", f"{E['drogue_cd'][i-1]:.4f}", int(E["wind_k"][i - 1]),
                        wdate[E["wind_k"][i - 1]], *[f"{x:.4f}" for x in D[i - 1]], f"{S['t_ei'][i]:.3f}", f"{o['t_bo0']:.3f}",
                        f"{o['t_bo1']:.3f}", f"{o['t_drogue']:.3f}",
                        f"{o['t_chute']:.3f}", f"{o['t_land']:.3f}", f"{o['lat_land']:.6f}", f"{o['lon_land']:.6f}",
                        f"{a_all[j]:.4f}", f"{c_all[j]:.4f}"])
    print("已存資料 s4_landing_dispersion.csv、s4_landing_points.csv")

    print(f"\n落點散佈（相對預定落點；沿航向軸 = 標稱黑障結束時航向 {hd:.1f}°）")
    print(f"  {'情境':14s}{'樣本':>6s}{'沿航向 1σ (km)':>18s}{'橫向 1σ (km)':>16s}{'沿航向占比':>10s}{'橫向占比':>9s}{'黑障結束 1σ (s)':>15s}")
    for g, name in GROUPS:
        s = ST[g]
        sa = f"{var_a[g]/sum(var_a.values())*100:9.1f}%" if g != "all" else f"{'':>10s}"
        sc = f"{var_c[g]/sum(var_c.values())*100:8.1f}%" if g != "all" else f"{'':>9s}"
        print(f"  {name:14s}{s['n']:6d}{s['a_std']:10.2f} [{s['a_lo']:.2f}, {s['a_hi']:.2f}]"
              f"{s['c_std']:8.2f} [{s['c_lo']:.2f}, {s['c_hi']:.2f}]{sa}{sc}{np.nanstd(TB[g]):12.2f}")
    print(f"  單因子變異總和 / 全部誤差變異：沿航向 {sum(var_a.values())/ST['all']['a_std']**2*100:.1f}%，"
          f"橫向 {sum(var_c.values())/ST['all']['c_std']**2*100:.1f}%")
    print(f"  全部誤差 99% 橢圓：長半軸 {ST['all']['ell'][0]:.1f} km、短半軸 {ST['all']['ell'][1]:.1f} km")

    # ---- 4. 存檔 ----
    params = dict(dv=S["dv"][1:], pitch=S["pitch"][1:], yaw=S["yaw"][1:], dt_ign=S["dt_ign"][1:], cd=E["cd"],
                  chute_cd=E["chute_cd"], drogue_cd=E["drogue_cd"], wind_k=E["wind_k"], dens_pert=D)
    with open(out("s4", "s4_mc_trajectories.pkl"), "wb") as f:
        pickle.dump(dict(runs=R["all"], params=params,
                         ablation={g: dict(lat=np.array([o["lat_land"] for o in R[g]]), lon=np.array([o["lon_land"] for o in R[g]]),
                                           along=AC[g][0], cross=AC[g][1], t_bo1=TB[g]) for g, _ in GROUPS[1:]},
                         nominal=NOM, heading=hd, orbit=dict(alt=float(S["orbit_alt"]), inc=float(S["orbit_inc"]),
                         Omega=float(S["Omega"]), u_b=float(S["u_b"]), burn_lat=float(S["burn_lat"]), burn_lon=float(S["burn_lon"]))), f)
    print("已存資料 s4_mc_trajectories.pkl")
    write_ablation({g: dict(lat=np.array([o["lat_land"] for o in R[g]]), lon=np.array([o["lon_land"] for o in R[g]]),
                            along=AC[g][0], cross=AC[g][1], t_bo1=TB[g]) for g, _ in GROUPS[1:]}, S, E, wdate)
    if EXPORT_TIMESERIES:
        export_timeseries(R["all"], E)

    # ---- 5. 圖：落點散佈 ----
    lat_all = np.array([o["lat_land"] for o in R["all"]]); lon_all = np.array([o["lon_land"] for o in R["all"]])
    fig = plt.figure(figsize=(17, 6))
    try:
        import cartopy.crs as ccrs, cartopy.feature as cf
        ax0 = fig.add_subplot(1, 3, 1, projection=ccrs.PlateCarree())
        ax0.add_feature(cf.LAND, facecolor="#eeeeee"); ax0.add_feature(cf.COASTLINE, lw=0.6)
        ax0.gridlines(draw_labels=True, lw=0.3); kw = dict(transform=ccrs.PlateCarree()); use_map = True
    except Exception:
        ax0 = fig.add_subplot(1, 3, 1); kw = {}; use_map = False; ax0.grid(alpha=0.3)
    ax0.scatter(lon_all, lat_all, s=2, c="C0", alpha=0.3, **kw)
    ea, ec = ellipse(a_all, c_all); h = np.radians(hd)
    ee, nn = ea * np.sin(h) + ec * np.cos(h), ea * np.cos(h) - ec * np.sin(h)
    ax0.plot(TARGET_LON + np.degrees(ee * 1e3 / (RE * np.cos(np.radians(TARGET_LAT)))), TARGET_LAT + np.degrees(nn * 1e3 / RE),
             color="C3", lw=1.3, label="99% 橢圓", **kw)
    ax0.plot(TARGET_LON, TARGET_LAT, "k*", ms=11, label="預定落點（回收船）", **kw)
    ax0.plot(TRK_LON, TRK_LAT, "k^", ms=7, label=f"接收站 {TRK_NAME}", **kw)
    la_, lo_ = np.r_[lat_all, TRK_LAT], np.r_[lon_all, TRK_LON]
    ext = [lo_.min() - 0.7, lo_.max() + 0.7, la_.min() - 0.7, la_.max() + 0.7]
    if use_map: ax0.set_extent(ext)
    else: ax0.set_xlim(ext[:2]); ax0.set_ylim(ext[2:])
    ax0.legend(loc="lower right", fontsize=8); ax0.set_title(f"(a) 落點位置（全部誤差 {N} 條）")
    ax1 = fig.add_subplot(1, 3, 2)
    hb = ax1.hexbin(a_all, c_all, gridsize=45, cmap="Blues", mincnt=1, linewidths=0.2)
    ax1.plot(*ellipse(a_all, c_all), color="k", lw=1.6, label="全部誤差")
    for j, (g, name) in enumerate(GROUPS[1:]):
        ax1.plot(*ellipse(*AC[g]), color=f"C{j+1}", lw=1.1, label=name)
    ax1.plot(0, 0, "k*", ms=10, zorder=4)
    plt.colorbar(hb, ax=ax1, label="落點數（全部誤差）")
    ax1.set_xlabel("沿航向距離 (km)"); ax1.set_ylabel("橫向距離 (km)"); ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8, title="99% 橢圓", title_fontsize=8)
    ax1.set_title("(b) 相對預定落點的分布（兩軸比例不同）")
    ax2 = fig.add_subplot(1, 3, 3)
    yy = np.arange(len(GROUPS))[::-1]
    for j, (key, lab, mk) in enumerate([("a", "沿航向", "o"), ("c", "橫向", "s")]):
        x = np.array([ST[g][f"{key}_std"] for g, _ in GROUPS])
        lo = np.array([ST[g][f"{key}_lo"] for g, _ in GROUPS]); hi = np.array([ST[g][f"{key}_hi"] for g, _ in GROUPS])
        ax2.errorbar(x, yy + (0.12 if j == 0 else -0.12), xerr=[x - lo, hi - x], fmt=mk, color=f"C{j}", ms=6, capsize=3, label=lab)
    ax2.set_yticks(yy); ax2.set_yticklabels([n for _, n in GROUPS]); ax2.set_xlabel("落點 1σ (km)，誤差棒為 95% 信賴區間")
    ax2.set_xscale("log"); ax2.grid(alpha=0.3, which="both"); ax2.legend(fontsize=8)
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax2.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    from matplotlib.ticker import NullFormatter
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_title(f"(c) 各類誤差單獨造成的散佈（單因子各 {NA} 條）")
    fig.tight_layout(); fig.savefig(out("s4", "s4_landing_dispersion.png"), dpi=130); print("已存圖 s4_landing_dispersion.png")

    # ---- 6. 圖：3D ----
    def coast_lines(res):
        try:
            import cartopy.io.shapereader as shp
            for g in shp.Reader(shp.natural_earth(resolution=res, category="physical", name="coastline")).geometries():
                for part in getattr(g, "geoms", [g]):
                    xy = np.asarray(part.coords); yield xy[:, 1], xy[:, 0]
        except Exception:
            return
    EX = 4.0
    ex3 = lambda r: r / np.linalg.norm(r, axis=-1, keepdims=True) * (1 + EX * (np.linalg.norm(r, axis=-1, keepdims=True) - RE) / RE)
    show = R["all"][:: max(1, N // 300)]
    Om, u_b = float(S["Omega"]), float(S["u_b"])
    paths = []
    for o in show:
        i = o["i"]
        d = deorbit3d(Om, u_b, S["dv"][i], S["pitch"][i], S["yaw"][i], S["dt_ign"][i])
        rc, _ = coast_ecef(d, 60)
        paths.append(np.vstack([rc, np.asarray(o["r"][::5], float)]))
    fig = plt.figure(figsize=(17, 8))
    axg = fig.add_subplot(1, 2, 1, projection="3d"); axg.computed_zorder = False
    pb = to_xyz(float(S["burn_lat"]), float(S["burn_lon"]), 0) / RE; pt = to_xyz(TARGET_LAT, TARGET_LON, 0) / RE
    cam = pb + 0.35 * pt; cam /= np.linalg.norm(cam)
    elev, azim = np.degrees(np.arcsin(cam[2])) + 15, np.degrees(np.arctan2(cam[1], cam[0]))
    ce, ca = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(ce) * np.cos(ca), np.cos(ce) * np.sin(ca), np.sin(ce)])
    uu, vv = np.mgrid[0:2 * np.pi:120j, 0:np.pi:60j]
    axg.plot_surface(np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv), color="#dce8f2", lw=0, alpha=1.0, shade=False)
    for la, lo in coast_lines("110m"):
        P = to_xyz(la, lo, 0) / RE * 1.002; P[(P @ view) < 0.05] = np.nan
        axg.plot(P[:, 0], P[:, 1], P[:, 2], color="#7a8a99", lw=0.4)
    tb = np.linspace(-0.5 * 2 * np.pi / N_ORB, 0, 300)                       # 離軌前約半圈軌道
    P = np.array([rot_z(-OMEGA_E * t) @ orbit_rv(Om, u_b + N_ORB * t)[0] for t in tb])
    P = ex3(P); P[(P @ view) < 0] = np.nan
    axg.plot(P[:, 0], P[:, 1], P[:, 2], color="#555555", lw=1.2, ls="--", label="離軌前軌道")
    for pth in paths:
        P = ex3(pth)
        axg.plot(P[:, 0], P[:, 1], P[:, 2], color="C0", lw=0.3, alpha=0.35)
    axg.plot([], [], color="C0", lw=1, label=f"點火後路徑（{len(paths)} 條）")
    P = ex3(orbit_rv(Om, u_b)[0])
    axg.scatter(*P, color="C3", s=40, label="離軌點火", depthshade=False)
    axg.scatter(*(pt * 1.0), color="k", marker="*", s=80, label="預定落點", depthshade=False)
    axg.view_init(elev=elev, azim=azim); axg.set_box_aspect((1, 1, 1))
    lim = 0.95; axg.set_xlim(cam[0] - lim, cam[0] + lim); axg.set_ylim(cam[1] - lim, cam[1] + lim); axg.set_zlim(cam[2] - lim, cam[2] + lim)
    axg.set_axis_off(); axg.legend(loc="lower left", fontsize=9)
    axg.set_title(f"(a) 離軌前軌道、離軌點火與點火後路徑（高度放大 {EX:.0f} 倍）")
    axr = fig.add_subplot(1, 2, 2, projection="3d")
    allx, ally = [], []
    for o in show:
        la, lo, hh = ecef_to_llh(np.asarray(o["r"][::3], float))
        e, n = local_en(TARGET_LAT, TARGET_LON, la, lo)
        axr.plot(e, n, hh / 1e3, color="C0", lw=0.3, alpha=0.4); allx += [e.min(), e.max()]; ally += [n.min(), n.max()]
    tke, tkn = local_en(TARGET_LAT, TARGET_LON, TRK_LAT, TRK_LON)
    xmin, xmax = min(min(allx), tke) - 50, max(max(allx), tke) + 50
    ymin, ymax = min(min(ally), tkn) - 50, max(max(ally), tkn) + 50
    for la, lo in coast_lines("50m"):
        e, n = local_en(TARGET_LAT, TARGET_LON, la, lo)
        m = (e > xmin) & (e < xmax) & (n > ymin) & (n < ymax)
        if m.sum() > 1:
            axr.plot(np.where(m, e, np.nan), np.where(m, n, np.nan), np.zeros_like(e), color="#7a8a99", lw=0.6)
    axr.scatter(0, 0, 0, color="k", marker="*", s=80, depthshade=False)
    axr.scatter(tke, tkn, 0, color="k", marker="^", s=40, depthshade=False)
    axr.plot([], [], color="C0", lw=1, label="全部誤差軌跡")
    axr.plot([], [], "k*", ls="none", label="預定落點（回收船）"); axr.plot([], [], "k^", ls="none", label=f"接收站 {TRK_NAME}")
    axr.set_xlim(xmin, xmax); axr.set_ylim(ymin, ymax); axr.set_zlim(0, ENTRY_INTERFACE_ALT / 1e3)
    axr.set_box_aspect((1, (ymax - ymin) / (xmax - xmin), 0.45))
    axr.set_xlabel("東 (km)"); axr.set_ylabel("北 (km)"); axr.set_zlabel("高度 (km)")
    axr.view_init(elev=28, azim=-60); axr.legend(loc="upper right", fontsize=9)
    axr.set_title("(b) 再入段（120 km 以下至濺落）")
    fig.tight_layout(); fig.savefig(out("s4", "s4_trajectories_3d.png"), dpi=130); print("已存圖 s4_trajectories_3d.png")
    plt.show()
