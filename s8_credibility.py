# =====================================================================
# s8_credibility.py —— 落點估計的確認驗證與穩健性測試（第三階段）
# =====================================================================
# 任務：以從未用於開發的新模擬真值，檢驗 s7 落點估計的可信度。
#   (1) 確認驗證：與資料庫相同的誤差模型、全新的亂數種子產生 ROBUST_N 條真值，以事先訂定的成功標準判定
#       （90% 區域涵蓋率落在 SUCCESS_COVERAGE 內，且 90% 區域面積中位數至少比未修正小 SUCCESS_AREA_RATIO 倍）。
#   (2) 穩健性測試：真值以「與資料庫不同」的模型產生（資料庫不變），檢驗模型假設錯誤時估計是否仍可信：
#       基準大氣改為指數大氣、密度擾動相關尺度改為設定值的 3 倍、密度擾動 2 倍、風場改用與任務相差半年的月份、返回艙阻力係數偏高 10%、
#       天線處電子密度為駐點的 0.1 倍（黑障提早結束）、發射機頻偏與漂移 5 倍。
#   每個情境的真值：點火誤差（s2）、環境誤差（s4 的抽樣方式）、以 s3 的彈道模型積分、以 s7 的量測模型產生量測，
#   再以 s7 的資料庫（不變）逐層估計（DATA_LAYERS）。真值只有收得到的時刻有量測（s5 的可收到旗標）。
#   成功標準以主要預測鏈（只用兩站頻移）逐層判定；加入前一次探空的結果（風場延伸分析）另列。
# 【指標】90% 區域涵蓋率（Wilson 95% 信賴區間）、各信賴水準的涵蓋率、90% 區域面積與縮小倍數、估計誤差（自助法 95% 信賴區間）
# 輸入：s2 的 s2_entry_states.npz、s4 的 s4_mc_trajectories.pkl、s7 的 s7_feature_database.npz、s1 的 s1_pass_errors.csv；
#       config.py 的 ROBUST_N、S8_SEED、SUCCESS_*、EST_*、N_WORKERS
# 輸出（s8_credibility_output/）：
#   s8_success_criteria.csv       成功標準的逐層判定（確認驗證）
#   s8_accuracy_by_scenario.csv      各情境 × 各資料層（主要預測鏈）與風場延伸分析的涵蓋率、面積、估計誤差
#   s8_confirmation_calibration.csv   確認驗證各資料層、各信賴水準的涵蓋率
#   s8_estimates.csv     每條真值在各資料層的估計（主要預測鏈；供 s9）：預測落點、90% 區域、後驗 1σ、真值的馬氏距離與門檻、
#                        是否落在各信賴水準的區域內、估計誤差（s8_accuracy_by_scenario、s8_success_criteria、s8_confirmation_calibration 的逐條資料）
#   s8_estimates_wind_extension.csv  同上，風場延伸分析（加前一次探空）
#   s8_robustness_summary.csv        各情境跨資料層的涵蓋率最低與最高、在標準內的層數、估計誤差中位數與對照之差
#   s8_confirmation.png  確認驗證：(a) 各資料層的 90% 涵蓋率；(b) 90% 區域面積縮小倍數
#   s8_robustness.png    穩健性：(a) 各情境在第一個非零資料層與最後資料層的 90% 涵蓋率；(b) 估計誤差中位數
# 執行： python s8_credibility.py
# 說明文件：《專案記錄和專案內容》第 3.12 節
# =====================================================================
import csv, pickle, time
import numpy as np
from config import *

WRONG_MONTH = (int(MISSION_DATE[5:7]) + 5) % 12 + 1   # 風場季節錯誤：與任務月份相差半年
SCENARIOS = [("same", "同一模型（新種子）", {}),
             ("exp_atm", "基準大氣改為指數大氣", dict(base="exponential")),
             ("corr3x", f"密度擾動相關尺度 {3 * DENS_PERT_CORR / 1e3:g} km", dict(corr=3 * DENS_PERT_CORR)),
             ("pert2", "密度擾動 2 倍", dict(pert_scale=2.0)),
             ("wind_season", f"風場改用 {WRONG_MONTH} 月探空", dict(wind_month=WRONG_MONTH)),
             ("cd110", "返回艙阻力係數偏高 10%", dict(cd_bias=1.10)),
             ("ne01", "天線處電子密度為駐點的 0.1 倍", dict(ne_factor=0.1)),
             ("osc5", "發射機頻偏與漂移 5 倍", dict(osc_scale=5.0, reuse="same"))]


def truth_runs(j, opt, Om, u_b, n=ROBUST_N):
    """第 j 個情境的真值軌跡（新的亂數種子），回傳 (runs, 風剖面編號, 風剖面清單)。"""
    from concurrent.futures import ProcessPoolExecutor
    import wind
    from s2_deorbit import burn_cases
    from s4_montecarlo import env_samples, run_job
    seed = S8_SEED + 10 * j
    cases = burn_cases(Om, u_b, n, seed)[1:]
    prof = wind.profiles(month=opt.get("wind_month"))
    z, U, V, _, _ = prof
    E = env_samples(n, len(U), seed + 1, seed + 2)
    m = {k: opt[k] for k in ("base", "corr", "pert_scale", "ne_factor") if k in opt}
    jobs = [(i, "truth", c["r_ei"], c["v_ei"], c["t_ei"], E["q"][i], (z, U[E["wind_k"][i]], V[E["wind_k"][i]]),
             E["cd"][i] * opt.get("cd_bias", 1.0), E["chute_cd"][i], True, dict(m, drogue_cd=float(E["drogue_cd"][i])))
            for i, c in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        runs = list(ex.map(run_job, jobs, chunksize=10))
    return runs, E["wind_k"], prof


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from plasma import ln_ne_ratio
    import s7_landing_estimation as S7
    from s5_reentry_doppler import stations
    setup_plot()
    ln_ne_ratio(np.array([7000.0]), np.array([1e-4]))
    S7.load_layers()                                   # 資料層時間與特徵取樣時刻：與 s7 的資料庫相同
    WIND_EXT = (S7.LAYERS[1], S7.LAYERS[-1])           # 風場延伸分析（加前一次探空）比較的資料層
    mc = pickle.load(open(out("s4", "s4_mc_trajectories.pkl"), "rb"))
    S2 = np.load(out("s2", "s2_entry_states.npz"))
    DB = np.load(out("s7", "s7_feature_database.npz"))
    db, prior_area = DB["db"], float(DB["prior_area"])
    th_db = DB["th"][db]
    E = S7.s1_errors()
    ST = [s for s in stations() if s["name"] in EST_STATIONS]
    COMBOS = [(f"both_{L}", "both", L, False) for L in S7.LAYERS] + [(f"both_{L}_snd", "both", L, True) for L in WIND_EXT]
    FMdb = {"both": (DB["F_both"], DB["T_both"]), "both_snd": (DB["F_both_snd"], DB["T_both_snd"])}
    S_db = {c: S7.combo_matrix(FMdb, s, L, snd)[db] for c, s, L, snd in COMBOS}
    print(f"資料庫 {len(db)} 條（s7）；每個情境 {ROBUST_N} 條新真值（種子 {S8_SEED} 起）")

    R, cache, est_rows, snd_rows = {}, {}, [], []
    for j, (key, name, opt) in enumerate(SCENARIOS):
        t0 = time.time()
        src = opt.get("reuse")
        if src:
            runs, wk, prof, ent = cache[src]
        else:
            runs, wk, prof = truth_runs(j, opt, float(S2["Omega"]), float(S2["u_b"]))
            ent = [S7.doppler_series(r, ST) for r in runs]
            cache[key] = (runs, wk, prof, ent)
        rng = np.random.default_rng(S8_SEED + 10 * j + 3)
        meas = [S7.measure(e, rng, E, opt.get("osc_scale", 1.0), observed=True) for e in ent]
        SF = S7.sounding_features(wk, prof, mc["nominal"], mc["heading"])
        FM = S7.feature_matrix(meas, SF)
        TH = S7.landing_ac([r["lat_land"] for r in runs], [r["lon_land"] for r in runs], mc["heading"])
        for c, s_, L, snd in COMBOS:
            S = S7.combo_matrix(FM, s_, L, snd)
            R[(key, c)] = r = S7.evaluate(S, TH, S_db[c], th_db, DB[f"scale_{c}"], int(DB[f"nacc_{c}"]))
            for i in range(len(runs)):
                row = [key, L, i, f"{S[i][0]:.3f}", f"{runs[i]['t_land']:.2f}", f"{runs[i]['lat_land']:.6f}",
                       f"{runs[i]['lon_land']:.6f}", f"{TH[i,0]:.4f}", f"{TH[i,1]:.4f}", f"{r['mu'][i][0]:.4f}",
                       f"{r['mu'][i][1]:.4f}", f"{r['area'][i]:.3f}", int(r["inside"][EST_CRED][i]), f"{r['miss'][i]:.4f}",
                       f"{np.sqrt(r['C'][i][0,0]):.4f}", f"{np.sqrt(r['C'][i][1,1]):.4f}", f"{r['m'][i]:.4f}", f"{r['q'][i][EST_CRED]:.4f}",
                       *[int(r["inside"][p][i]) for p in S7.LEVELS]]
                (snd_rows if snd else est_rows).append(row)
        print(f"  {name:22s} 90% 涵蓋率 " + "、".join(f"{L} {R[(key, 'both_' + L)]['inside'][EST_CRED].mean():.3f}" for L in S7.LAYERS)
              + "；誤差中位數 " + "、".join(f"{L} {np.median(R[(key, 'both_' + L)]['miss']):.2f}" for L in WIND_EXT) + " km"
              f"（{time.time()-t0:.0f} s）")

    # ---- 精度報告 ----
    def write_csv(name, header, rows_):
        with open(out("s8", name), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh); w.writerow(header); w.writerows(rows_)
        print("已存資料", name)
    brng = np.random.default_rng(S8_SEED + 1000)
    rows, summ = [], {}
    for key, name, _ in SCENARIOS:
        for c, s_, L, snd in COMBOS:
            r = R[(key, c)]; n = len(r["miss"])
            p, lo, hi = S7.wilson(r["inside"][EST_CRED].sum(), n)
            a, alo, ahi = S7.boot_ci(r["area"], np.median, brng)
            e, el, eh = S7.boot_ci(r["miss"], np.median, brng)
            e9 = np.percentile(r["miss"], 90)
            summ[(key, c)] = (p, lo, hi, e, el, eh, prior_area / a, prior_area / ahi, prior_area / alo)
            rows.append([name, "風場延伸分析（加前一次探空）" if snd else "主要預測鏈（兩站頻移）", f"{L} {S7.LAYER_NAME[L]}", n,
                         f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{a:.2f}", f"{alo:.2f}", f"{ahi:.2f}", f"{prior_area/a:.2f}",
                         f"{e:.3f}", f"{el:.3f}", f"{eh:.3f}", f"{e9:.3f}"])
    write_csv("s8_accuracy_by_scenario.csv", ["情境", "預測方式", "資料層", "真值數", "90%涵蓋率", "涵蓋率95CI下", "涵蓋率95CI上",
                                  "90%區域面積中位數_km2", "面積95CI下", "面積95CI上", "面積縮小倍數",
                                  "估計誤差中位數_km", "中位數95CI下", "中位數95CI上", "估計誤差90百分位_km"], rows)
    srows = []
    for L in S7.LAYERS:
        p, lo, hi, *_, ra, ralo, rahi = summ[("same", f"both_{L}")]
        ok1 = SUCCESS_COVERAGE[0] <= p <= SUCCESS_COVERAGE[1]; ok2 = ra >= SUCCESS_AREA_RATIO
        srows.append([f"{L} {S7.LAYER_NAME[L]}", f"{p:.4f}", f"{lo:.4f}～{hi:.4f}", "通過" if ok1 else "未通過",
                      f"{ra:.2f}", f"{ralo:.2f}～{rahi:.2f}", "通過" if ok2 else "未通過"])
    write_csv("s8_success_criteria.csv", ["資料層（主要預測鏈：兩站頻移；同一模型、新種子）",
                                 f"90%涵蓋率（標準 {SUCCESS_COVERAGE[0]:.2f}～{SUCCESS_COVERAGE[1]:.2f}）", "涵蓋率95CI", "涵蓋率判定",
                                 f"面積縮小倍數（標準 ≥ {SUCCESS_AREA_RATIO:g}，未修正 {prior_area:.0f} km²）", "縮小倍數95CI", "面積判定"], srows)
    write_csv("s8_confirmation_calibration.csv", ["資料層", "名目信賴水準", "實際涵蓋率", "Wilson95CI下", "Wilson95CI上"],
              [[L, f"{p:.2f}", *[f"{x:.4f}" for x in S7.wilson(R[("same", f"both_{L}")]["inside"][p].sum(), ROBUST_N)]]
               for L in S7.LAYERS for p in S7.LEVELS])
    est_head = ["情境", "資料層", "i", "t1量測_s", "濺落_s", "真值緯度", "真值經度", "真值沿航向_km", "真值橫向_km",
                "估計沿航向_km", "估計橫向_km", "90%區域面積_km2", "真值在90%區域內", "估計誤差_km",
                "後驗沿航向1σ_km", "後驗橫向1σ_km", "真值的馬氏距離", "90%區域的馬氏距離門檻", *[f"真值在{p:.0%}區域內" for p in S7.LEVELS]]
    write_csv("s8_estimates.csv", est_head, est_rows)
    write_csv("s8_estimates_wind_extension.csv", est_head, snd_rows)
    # 穩健性摘要：各情境跨資料層的涵蓋率範圍、與對照（同一模型、新種子）的估計誤差中位數差
    rb = []
    for key, name, _ in SCENARIOS:
        cov = {L: summ[(key, f"both_{L}")][0] for L in S7.LAYERS}
        dE = {L: summ[(key, f"both_{L}")][3] - summ[("same", f"both_{L}")][3] for L in S7.LAYERS}
        Lmin, Lmax = min(cov, key=cov.get), max(cov, key=cov.get)
        Ld = max(dE, key=lambda L: abs(dE[L]))
        rb.append([name, f"{cov[Lmin]:.4f}", Lmin, f"{cov[Lmax]:.4f}", Lmax,
                   sum(SUCCESS_COVERAGE[0] <= cov[L] <= SUCCESS_COVERAGE[1] for L in S7.LAYERS), len(S7.LAYERS),
                   f"{dE[Ld]:+.3f}", Ld])
    write_csv("s8_robustness_summary.csv", ["情境", "各層90%涵蓋率最低", "最低的資料層", "各層90%涵蓋率最高", "最高的資料層",
                                            "涵蓋率在標準內的層數", "資料層數", "估計誤差中位數與對照之差（絕對值最大者）_km", "該資料層"], rb)
    print("\n【確認驗證：成功標準（逐層）】")
    for r_ in srows:
        print(f"  {r_[0]:28s} 涵蓋率 {r_[1]} [{r_[2]}] {r_[3]}；面積縮小 {float(r_[4]):.1f} 倍 [{r_[5]}] {r_[6]}")

    # ---- 圖 ----
    xs = np.arange(len(S7.LAYERS))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    P = np.array([summ[("same", f"both_{L}")][:3] for L in S7.LAYERS])
    ax[0].axhspan(*SUCCESS_COVERAGE, color="C2", alpha=0.12, lw=0, label="成功標準範圍")
    ax[0].errorbar(xs, P[:, 0], yerr=[P[:, 0] - P[:, 1], P[:, 2] - P[:, 0]], fmt="o-", color="C0", capsize=3, ms=6, label="確認驗證（兩站頻移）")
    ax[0].set_ylabel(f"{EST_CRED:.0%} 區域的實際涵蓋率（Wilson 95% 信賴區間）"); ax[0].set_title("(a) 涵蓋率")
    Q = np.array([summ[("same", f"both_{L}")][6:] for L in S7.LAYERS])
    ax[1].axhline(SUCCESS_AREA_RATIO, color="C2", ls="--", lw=1, label="成功標準")
    ax[1].errorbar(xs, Q[:, 0], yerr=[Q[:, 0] - Q[:, 1], Q[:, 2] - Q[:, 0]], fmt="o-", color="C0", capsize=3, ms=6, label="確認驗證（兩站頻移）")
    ax[1].set_ylabel(f"{EST_CRED:.0%} 區域面積縮小倍數（相對未修正）"); ax[1].set_title("(b) 面積縮小倍數"); ax[1].set_ylim(bottom=0)
    for a in ax:
        a.set_xticks(xs); a.set_xticklabels([f"{L}\n{S7.LAYER_NAME[L].split('（')[0]}" for L in S7.LAYERS], fontsize=8)
        a.grid(alpha=0.3); a.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out("s8", "s8_confirmation.png"), dpi=130); print("已存圖 s8_confirmation.png")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    yy = np.arange(len(SCENARIOS))[::-1]
    ax[0].axvspan(*SUCCESS_COVERAGE, color="C2", alpha=0.12, lw=0, label="成功標準範圍")
    ax[0].axvline(EST_CRED, color="k", lw=0.8, ls="--")
    for c, L in enumerate(WIND_EXT):
        P = np.array([summ[(key, f"both_{L}")][:3] for key, _, _ in SCENARIOS])
        Q = np.array([summ[(key, f"both_{L}")][3:6] for key, _, _ in SCENARIOS])
        off = 0.12 if c == 0 else -0.12
        ax[0].errorbar(P[:, 0], yy + off, xerr=[P[:, 0] - P[:, 1], P[:, 2] - P[:, 0]], fmt="os"[c], color=f"C{c}", capsize=3, ms=6,
                       label=f"{L} {S7.LAYER_NAME[L]}")
        ax[1].errorbar(Q[:, 0], yy + off, xerr=[Q[:, 0] - Q[:, 1], Q[:, 2] - Q[:, 0]], fmt="os"[c], color=f"C{c}", capsize=3, ms=6,
                       label=f"{L} {S7.LAYER_NAME[L]}")
    for a in ax:
        a.set_yticks(yy); a.set_yticklabels([n for _, n, _ in SCENARIOS]); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left"); ax[1].legend(fontsize=8, loc="lower right")
    ax[0].set_xlabel(f"{EST_CRED:.0%} 區域的實際涵蓋率（誤差棒為 Wilson 95% 信賴區間）"); ax[0].set_title("(a) 涵蓋率（兩站頻移）")
    ax[1].set_xlabel("估計誤差中位數 (km)（誤差棒為 95% 信賴區間）"); ax[1].set_title("(b) 估計誤差（兩站頻移）"); ax[1].set_xlim(left=0)
    fig.tight_layout(); fig.savefig(out("s8", "s8_robustness.png"), dpi=130); print("已存圖 s8_robustness.png")
    plt.show()
