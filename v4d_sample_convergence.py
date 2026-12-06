# =====================================================================
# v4d_sample_convergence.py —— 蒙地卡羅樣本數收斂測試（第四階段：解的驗證）
# =====================================================================
# 任務：確認各處使用的樣本數足夠，報告的統計量不會因樣本數而明顯改變。
#   (1) s4 落點散佈（MC_SAMPLES 條）：沿航向與橫向 1σ、99% 橢圓長短半軸、沿航向 0.5／99.5 百分位。
#       樣本數 N_GRID 各取 N_SUB 個隨機子集合（不重複抽取）求統計量的分布；N = MC_SAMPLES 時以自助法（重複抽取）。
#       子集合不再具有拉丁超立方的分層性質，可視為簡單隨機樣本；另一方面，子集合取自同一組 MC_SAMPLES 條，樣本數接近
#       MC_SAMPLES 時會因有限母體而使區間偏窄（例如半數樣本的區間比全部樣本的自助法窄）。判定只使用 MC_SAMPLES 條的自助法。
#   (2) s5 接收機搜尋範圍：重新收到時頻移的 99.73% 範圍與搜尋寬度（× SEARCH_MARGIN），同 (1) 的方式。
#   (3) s7 資料庫大小：自資料庫隨機取全部的 1/8、1/4、1/2（巢狀子集合，各 N_DB_REP 組）與全部，以同一組開發驗證真值（
#       與 s7 相同的種子重建量測）逐層估計。接受樣本數 n_acc 依資料庫大小等比例縮放（接受比例不變），標準化尺度以子集合重算。
#       資料庫為全部時應完全重現 s7 的結果（自我檢查）。
#   (4) 驗證真值數：開發驗證真值下 90% 涵蓋率的 95% 信賴區間半寬（Wilson），與成功標準的容許範圍比較。
# 【判定標準】（執行前訂定）
#   (1) s4：使用的樣本數下，1σ 的 95% 區間半寬 ≤ 2%，99% 橢圓半軸 ≤ 5%（相對於統計量本身）
#   (2) s5：搜尋寬度 95% 區間半寬 ≤ (SEARCH_MARGIN − 1) / 2，即抽樣誤差不超過安全係數所留餘裕的一半
#   (3) s7：(a) 資料庫為全部的 1/4 以上時，各層 90% 涵蓋率在成功標準 SUCCESS_COVERAGE 內（校準不依賴資料庫大小）；
#           (b) 資料庫由一半增至全部，各層估計誤差中位數的變化 ≤ 10%（精度已接近飽和）。
#           (b) 未通過表示精度仍受資料庫大小限制：增加軌跡數可再改善，但不影響 (a) 的可信度結論。
#   (4) 涵蓋率 95% 信賴區間半寬 ≤ 成功標準範圍的半寬
# 輸入：s4_landing_points.csv、s5_blackout_exit_per_trajectory.csv、s5_doppler_database.pkl、s7_feature_database.npz、
#       s7_dev_accuracy_by_layer.csv（自我檢查）、s1_pass_errors.csv（經 s7.s1_errors）
# 輸出（v4d_sample_convergence_output/）：
#   v4d_criteria.csv               判定標準與結果
#   v4d_dispersion_vs_n.csv        (1) 各樣本數下落點散佈統計量的中位數與 95% 區間
#   v4d_search_range_vs_n.csv      (2) 各樣本數下兩站搜尋範圍的中位數與 95% 區間
#   v4d_database_size.csv          (3) 各資料庫大小、各資料層的涵蓋率、估計誤差中位數、90% 區域面積中位數
#   v4d_sample_convergence.png     (a) 落點散佈統計量的相對 95% 區間半寬；(b) 搜尋寬度；(c) 估計誤差中位數；(d) 涵蓋率與資料庫大小
#   v4d_dispersion_subsets.csv、v4d_search_range_subsets.csv  每個子集合（或自助樣本）的統計量（(1)、(2) 的逐條資料）
#   v4d_database_size_summary.csv  各資料庫大小、各層的平均涵蓋率與估計誤差，及「此條數以上各層涵蓋率皆在標準內」的最小條數
# 執行： python v4d_sample_convergence.py
# 說明文件：《專案記錄和專案內容》第 3.22 節
# =====================================================================
import csv, pickle
import numpy as np
from config import *

# ---------- 【需修改】 ----------
N_GRID = tuple(MC_SAMPLES // k for k in (40, 20, 10, 5, 2))   # 子集合樣本數（另加全部 MC_SAMPLES）
N_SUB = 500                                  # 每個樣本數的子集合數（全部樣本時為自助法次數）
DB_FRAC = (8, 4, 2, 1)                       # 資料庫大小：全部資料庫的 1/8、1/4、1/2、全部
DB_MIN_FRAC = 4                              # (3a) 判定使用的最小資料庫：全部的 1/4 以上
N_DB_REP = 3                                 # 每個資料庫大小（9000 除外）的子集合組數
V4D_SEED = 410
CRIT_SIGMA, CRIT_ELL = 0.02, 0.05            # (1) 的標準
CRIT_ERR = 0.10                              # (3b) 的標準
# --------------------------------
CHI2_99 = 9.2103


def ell_axes(a, c):
    w = np.sqrt(CHI2_99 * np.linalg.eigvalsh(np.cov(np.vstack([a, c]))))
    return w.max(), w.min()


def disp_stats(a, c):
    L, S = ell_axes(a, c)
    return np.array([a.std(), c.std(), L, S, np.percentile(a, 0.5), np.percentile(a, 99.5)])


DISP_NAMES = ["沿航向1σ_km", "橫向1σ_km", "99%橢圓長半軸_km", "99%橢圓短半軸_km", "沿航向0.5百分位_km", "沿航向99.5百分位_km"]


def search_stats(f):
    from s5_reentry_doppler import SEARCH_COVERAGE, SEARCH_MARGIN
    q = [(1 - SEARCH_COVERAGE) / 2 * 100, (1 + SEARCH_COVERAGE) / 2 * 100]
    lo, hi = np.percentile(f, q)
    return np.array([lo / 1e3, hi / 1e3, (hi - lo) * SEARCH_MARGIN / 1e3])


SEARCH_NAMES = ["頻移下界_kHz", "頻移上界_kHz", "搜尋寬度_kHz"]


def subsample(x_list, n, rng, fn):
    """x_list 的各陣列一起取 n 個子集合（n = 全部時為自助法）→ 統計量陣列（N_SUB × k）。"""
    N = len(x_list[0])
    out_ = []
    for _ in range(N_SUB):
        idx = rng.integers(0, N, N) if n >= N else rng.choice(N, n, replace=False)
        out_.append(fn(*[x[idx] for x in x_list]))
    return np.array(out_)


def load_s7():
    """重建 s7 的開發驗證真值特徵（同一種子、同一順序），並讀入資料庫特徵與選定的 n_acc。"""
    import s7_landing_estimation as s7
    s7.load_layers()                                   # 資料層時間與特徵取樣時刻：與 s7 的資料庫相同
    Z = np.load(out("s7", "s7_feature_database.npz"))
    DBF = pickle.load(open(out("s5", "s5_doppler_database.pkl"), "rb"))["runs"]
    E = s7.s1_errors()
    test, db = Z["test"], Z["db"]
    rng_t = np.random.default_rng(EST_SEED + 2)
    meas = [s7.measure(DBF[i], rng_t, E, observed=True) for i in test]
    del DBF
    F_te = np.array([s7.features(m, EST_STATIONS)[0] for m in meas])
    return s7, Z, test, db, F_te


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    setup_plot()
    rng = np.random.default_rng(V4D_SEED)
    NS = list(N_GRID)

    # ---- 1. s4 落點散佈 ----
    rows = list(csv.DictReader(open(out("s4", "s4_landing_points.csv"), encoding="utf-8-sig")))
    a = np.array([float(r["along_km"]) for r in rows]); c = np.array([float(r["cross_km"]) for r in rows])
    Nall = len(a); NS_all = NS + [Nall]
    full = disp_stats(a, c)
    D = {n: subsample([a, c], n, rng, disp_stats) for n in NS_all}
    drows = []
    for n in NS_all:
        lo, med, hi = np.percentile(D[n], [2.5, 50, 97.5], axis=0)
        for k, nm in enumerate(DISP_NAMES):
            drows.append([n, "自助法" if n >= Nall else "隨機子集合", nm, f"{full[k]:.4f}", f"{med[k]:.4f}", f"{lo[k]:.4f}", f"{hi[k]:.4f}",
                          f"{(hi[k]-lo[k])/2/abs(full[k])*100:.2f}"])
    with open(out("v4d", "v4d_dispersion_vs_n.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["樣本數", "方式", "統計量", f"全部{Nall}條的值", "中位數", "95%區間下", "95%區間上", "95%區間半寬_相對_%"])
        w.writerows(drows)
    with open(out("v4d", "v4d_dispersion_subsets.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["樣本數", "方式", "子集合編號", *DISP_NAMES])
        for n in NS_all:
            for k, x in enumerate(D[n]):
                w.writerow([n, "自助法" if n >= Nall else "隨機子集合", k + 1, *[f"{v:.5f}" for v in x]])
    hw_disp = {n: (np.percentile(D[n], 97.5, 0) - np.percentile(D[n], 2.5, 0)) / 2 / np.abs(full) for n in NS_all}
    print(f"(1) s4 落點散佈（{Nall} 條）：1σ 沿航向 {full[0]:.2f} km、橫向 {full[1]:.2f} km；95% 區間半寬 "
          f"{hw_disp[Nall][0]*100:.2f}%、{hw_disp[Nall][1]*100:.2f}%；99% 橢圓長半軸 {hw_disp[Nall][2]*100:.2f}%、短半軸 {hw_disp[Nall][3]*100:.2f}%")

    # ---- 2. s5 搜尋範圍 ----
    rows = list(csv.DictReader(open(out("s5", "s5_blackout_exit_per_trajectory.csv"), encoding="utf-8-sig")))
    from s5_reentry_doppler import SEARCH_MARGIN
    srows, SR, hw_search = [], {}, {}
    for n_st in [s[0] for s in RX_STATIONS]:
        fr = np.array([float(r[f"{n_st}_doppler_reacq_hz"]) for r in rows]); fr = fr[np.isfinite(fr)]
        fs = search_stats(fr)
        for n in NS + [len(fr)]:
            X = subsample([fr], n, rng, search_stats)
            SR[(n_st, n)] = X
            lo, med, hi = np.percentile(X, [2.5, 50, 97.5], axis=0)
            for k, nm in enumerate(SEARCH_NAMES):
                srows.append([n_st, n, "自助法" if n >= len(fr) else "隨機子集合", nm, f"{fs[k]:.3f}", f"{med[k]:.3f}", f"{lo[k]:.3f}",
                              f"{hi[k]:.3f}", f"{(hi[k]-lo[k])/2/fs[2]*100:.2f}"])
        X = SR[(n_st, len(fr))]
        hw_search[n_st] = (np.percentile(X[:, 2], 97.5) - np.percentile(X[:, 2], 2.5)) / 2 / fs[2]
        print(f"(2) s5 {n_st}：搜尋寬度 {fs[2]:.2f} kHz（{len(fr)} 條），95% 區間半寬 {hw_search[n_st]*100:.2f}%")
    with open(out("v4d", "v4d_search_range_subsets.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["接收站", "樣本數", "子集合編號", *SEARCH_NAMES])
        for (n_st, n), X in SR.items():
            for k, x in enumerate(X):
                w.writerow([n_st, n, k + 1, *[f"{v:.5f}" for v in x]])
    with open(out("v4d", "v4d_search_range_vs_n.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["接收站", "樣本數", "方式", "統計量", "全部樣本的值", "中位數", "95%區間下", "95%區間上", "95%區間半寬_相對搜尋寬度_%"])
        w.writerows(srows)

    # ---- 3. s7 資料庫大小 ----
    s7, Z, test, db, F_te = load_s7()
    DB_GRID = tuple(len(db) // k for k in DB_FRAC)
    M_MIN, M_HALF = len(db) // DB_MIN_FRAC, len(db) // 2
    th = Z["th"]; th_test = th[test]
    T = Z["T_both"]; F_db_all = Z["F_both"]
    perm = [np.random.default_rng(V4D_SEED + 1 + r).permutation(len(db)) for r in range(N_DB_REP)]
    brows, B = [], {}
    for M in DB_GRID:
        reps = [np.arange(len(db))] if M >= len(db) else [p[:M] for p in perm]
        for r, sub in enumerate(reps):
            dbi = db[np.sort(sub)]
            for L in s7.LAYERS:
                S_db = s7.select(F_db_all[dbi], T, L); S_te = s7.select(F_te, T, L)
                sc = 1.4826 * np.nanmedian(np.abs(S_db - np.nanmedian(S_db, 0)), 0)
                sc = np.where(sc > 0, sc, np.nanstd(S_db, 0) + 1e-9)
                na = int(round(int(Z[f"nacc_both_{L}"]) * M / len(db)))
                res = s7.evaluate(S_te, th_test, S_db, th[dbi], sc, na)
                p, lo, hi = s7.wilson(res["inside"][EST_CRED].sum(), len(test))
                B[(M, r, L)] = (p, np.median(res["miss"]), np.median(res["area"]))
                brows.append([M, r + 1, L, na, f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{np.median(res['miss']):.4f}",
                              f"{np.median(res['area']):.2f}"])
        print(f"(3) 資料庫 {M} 條：" + "、".join(f"{L} 涵蓋率 {np.mean([B[(M, r, L)][0] for r in range(len(reps))]):.3f}／誤差 "
                                               f"{np.mean([B[(M, r, L)][1] for r in range(len(reps))]):.2f} km" for L in s7.LAYERS))
    with open(out("v4d", "v4d_database_size.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["資料庫條數", "子集合組", "資料層", "n_acc", "90%涵蓋率", "Wilson95CI下", "Wilson95CI上", "估計誤差中位數_km", "90%區域面積中位數_km2"])
        w.writerows(brows)
    ref = {r["資料層"].split()[0]: r for r in csv.DictReader(open(out("s7", "s7_dev_accuracy_by_layer.csv"), encoding="utf-8-sig"))}
    sc_cov = max(abs(B[(len(db), 0, L)][0] - float(ref[L]["90%涵蓋率"])) for L in s7.LAYERS)
    sc_err = max(abs(B[(len(db), 0, L)][1] - float(ref[L]["估計誤差中位數_km"])) for L in s7.LAYERS)
    print(f"    自我檢查：資料庫 {len(db)} 條與 s7 輸出（四捨五入至 0.001 km）相比，涵蓋率差 {sc_cov:.1e}、誤差中位數差 {sc_err:.1e} km")

    # ---- 4. 判定 ----
    J = lambda ok: "通過" if ok else "未通過"
    mean_B = lambda M, L, k: np.mean([B[(M, r, L)][k] for r in range(N_DB_REP if M < len(db) else 1)])
    cov_ok = all(SUCCESS_COVERAGE[0] <= mean_B(M, L, 0) <= SUCCESS_COVERAGE[1] for M in DB_GRID if M >= M_MIN for L in s7.LAYERS)
    cov_rng = [min(mean_B(M, L, 0) for M in DB_GRID if M >= M_MIN for L in s7.LAYERS),
               max(mean_B(M, L, 0) for M in DB_GRID if M >= M_MIN for L in s7.LAYERS)]
    dchg = {L: (mean_B(M_HALF, L, 1) - mean_B(len(db), L, 1)) / mean_B(len(db), L, 1) for L in s7.LAYERS}
    okM = {M: all(SUCCESS_COVERAGE[0] <= mean_B(M, L, 0) <= SUCCESS_COVERAGE[1] for L in s7.LAYERS) for M in DB_GRID}
    M_OK = next((M for M in sorted(DB_GRID) if all(okM[x] for x in DB_GRID if x >= M)), None)   # 此條數以上各層都在標準內
    with open(out("v4d", "v4d_database_size_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["資料庫條數", "子集合組數", *[f"{L}_90%涵蓋率（平均）" for L in s7.LAYERS], *[f"{L}_估計誤差中位數_km（平均）" for L in s7.LAYERS],
                    "各層涵蓋率皆在成功標準內"])
        for M in DB_GRID:
            w.writerow([M, N_DB_REP if M < len(db) else 1, *[f"{mean_B(M, L, 0):.4f}" for L in s7.LAYERS],
                        *[f"{mean_B(M, L, 1):.4f}" for L in s7.LAYERS], "是" if okM[M] else "否"])
        w.writerow([f"此條數以上各層涵蓋率皆在標準內：{M_OK if M_OK else '無'}"])
    wil = s7.wilson(int(round(0.9 * len(test))), len(test))
    crit = [["(1) 落點散佈 1σ 的 95% 區間半寬", f"{Nall} 條", f"≤ {CRIT_SIGMA*100:g}%",
             f"沿航向 {hw_disp[Nall][0]*100:.2f}%、橫向 {hw_disp[Nall][1]*100:.2f}%", J(max(hw_disp[Nall][:2]) <= CRIT_SIGMA)],
            ["(1) 99% 橢圓半軸的 95% 區間半寬", f"{Nall} 條", f"≤ {CRIT_ELL*100:g}%",
             f"長半軸 {hw_disp[Nall][2]*100:.2f}%、短半軸 {hw_disp[Nall][3]*100:.2f}%", J(max(hw_disp[Nall][2:4]) <= CRIT_ELL)],
            ["(2) 搜尋寬度的 95% 區間半寬", "可收到的全部軌跡", f"≤ {(SEARCH_MARGIN-1)/2*100:g}%（安全係數餘裕的一半）",
             "、".join(f"{k} {v*100:.2f}%" for k, v in hw_search.items()), J(max(hw_search.values()) <= (SEARCH_MARGIN - 1) / 2)],
            [f"(3a) 資料庫 ≥ {M_MIN} 條時各層 90% 涵蓋率", f"{len(test)} 條真值", f"{SUCCESS_COVERAGE[0]}～{SUCCESS_COVERAGE[1]}",
             f"{cov_rng[0]:.3f}～{cov_rng[1]:.3f}", J(cov_ok)],
            [f"(3b) 資料庫 {M_HALF} → {len(db)} 條，各層估計誤差中位數的變化", f"{len(test)} 條真值", f"≤ {CRIT_ERR*100:g}%",
             "、".join(f"{L} {v*100:+.1f}%" for L, v in dchg.items()), J(max(abs(v) for v in dchg.values()) <= CRIT_ERR)],
            ["(4) 涵蓋率 0.90 的 Wilson 95% 信賴區間半寬", f"{len(test)} 條真值",
             f"≤ {(SUCCESS_COVERAGE[1]-SUCCESS_COVERAGE[0])/2:.3f}（成功標準範圍的半寬）", f"{(wil[2]-wil[1])/2:.4f}",
             J((wil[2] - wil[1]) / 2 <= (SUCCESS_COVERAGE[1] - SUCCESS_COVERAGE[0]) / 2)],
            [f"自我檢查：資料庫 {len(db)} 條重現 s7", "", "涵蓋率差 0、誤差中位數差 ≤ 0.0005 km（s7 輸出的位數）",
             f"{sc_cov:.1e}、{sc_err:.1e} km", J(sc_cov < 1e-9 and sc_err <= 5e-4 + 1e-12)]]
    with open(out("v4d", "v4d_criteria.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["項目", "樣本", "標準", "結果", "判定"])
        w.writerows(crit)
    print("\n判定：")
    for r in crit:
        print(f"  {r[0]}：{r[3]}（標準 {r[2]}）→ {r[4]}")
    print("已存資料 v4d_criteria.csv、v4d_dispersion_vs_n.csv、v4d_search_range_vs_n.csv、v4d_database_size.csv")

    # ---- 5. 圖 ----
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    def nticks(a_, ns):
        a_.set_xscale("log"); a_.xaxis.set_major_locator(FixedLocator(ns)); a_.xaxis.set_major_formatter(FixedFormatter([str(n) for n in ns]))
        a_.xaxis.set_minor_locator(NullLocator())
    for k, mk in zip(range(4), "os^D"):
        ax[0].plot(NS_all, [hw_disp[n][k] * 100 for n in NS_all], mk + "-", lw=1.6, ms=6, label=DISP_NAMES[k].replace("_km", ""))
    ax[0].axhline(CRIT_SIGMA * 100, color="0.4", ls=":", lw=1.2, label="判定標準（1σ）")
    ax[0].axhline(CRIT_ELL * 100, color="0.6", ls="--", lw=1.2, label="判定標準（99% 橢圓）")
    nticks(ax[0], NS_all); ax[0].set_xlabel("蒙地卡羅樣本數"); ax[0].set_ylabel("95% 區間半寬（相對統計量，%）")
    ax[0].set_title("(a) 落點散佈統計量"); ax[0].legend(fontsize=8)
    for n_st, mk in zip(hw_search, "os"):
        ns = sorted({n for (s_, n) in SR if s_ == n_st})
        med = [np.median(SR[(n_st, n)][:, 2]) for n in ns]
        lo = [np.percentile(SR[(n_st, n)][:, 2], 2.5) for n in ns]; hi = [np.percentile(SR[(n_st, n)][:, 2], 97.5) for n in ns]
        ax[1].plot(ns, med, mk + "-", lw=1.6, ms=6, label=f"{n_st}（中位數）")
        ax[1].fill_between(ns, lo, hi, alpha=0.2, label=f"{n_st}（95% 區間）")
    nticks(ax[1], NS_all); ax[1].set_xlabel("蒙地卡羅樣本數"); ax[1].set_ylabel("搜尋寬度（kHz，不含發射機頻偏）")
    ax[1].set_title("(b) 接收機搜尋寬度"); ax[1].legend(fontsize=8)
    for L, mk in zip(s7.LAYERS, "osv^D"):
        ax[2].plot(DB_GRID, [mean_B(M, L, 1) for M in DB_GRID], mk + "-", lw=1.6, ms=6, label=L)
        ax[3].plot(DB_GRID, [mean_B(M, L, 0) for M in DB_GRID], mk + "-", lw=1.6, ms=6, label=L)
    ax[3].axhspan(*SUCCESS_COVERAGE, color="0.85", alpha=0.6, label="成功標準")
    for a_ in ax[2:]:
        nticks(a_, list(DB_GRID)); a_.set_xlabel("資料庫軌跡數"); a_.legend(fontsize=8)
    ax[2].set_ylabel("估計誤差中位數（km）"); ax[2].set_title("(c) 估計誤差與資料庫大小")
    ax[3].set_ylabel("90% 區域涵蓋率"); ax[3].set_title("(d) 涵蓋率與資料庫大小")
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out("v4d", "v4d_sample_convergence.png"), dpi=150)
    print("已存圖 v4d_sample_convergence.png")
