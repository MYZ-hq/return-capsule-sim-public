# 書面報告用圖與數據：一律讀取模擬程式的輸出檔（CSV、PNG）繪製或轉錄，本檔不做任何模型或統計計算（圖說寫在報告中）
#   (1) 論文專用圖：架構圖、第四章（s1 的代表過境等）、黑障邊界、特徵量測窗、回收船距離
#   (2) 直接採用程式輸出的圖（複製並改為論文的檔名）
#   (3) thesis_data.json：各程式精度報告（CSV）的原始內容、參數表、版本比較，供 build_report.js 引用
# 執行（於專案根目錄）： python 書面報告/_build/make_figures.py [arch s1 figs copy data]
import os, sys, json, csv, shutil, subprocess
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
from config import *

OUT = os.path.join(ROOT, "書面報告", "figures")
os.makedirs(OUT, exist_ok=True)
setup_plot()
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
                     "grid.color": "#dddddd", "grid.linewidth": 0.6, "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.labelcolor": "#222222", "legend.frameon": False})
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # 類別色（依固定順序）
INK = "#2b2b2b"
TAG = "v3.0-phase5.3"          # 本論文對應的版本標籤
PREV = "8200716"               # 前一版（v3：正球體）輸出所在的提交，用於版本比較

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
LOGTICKS = [2, 3, 5, 10, 20, 30, 50, 100]


def plain_log(axis):
    """對數軸以一般數字標示刻度。"""
    axis.set_major_locator(FixedLocator(LOGTICKS)); axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight"); plt.close(fig); print("  ", name)


# =====================================================================
# 圖 3.1：模擬架構（建立資料庫與比對資料庫）
# =====================================================================
def architecture():
    fig, ax = plt.subplots(figsize=(11.5, 7.2)); ax.set_xlim(0, 11.5); ax.set_ylim(-0.65, 6.6); ax.axis("off")
    W, H = 1.95, 0.86
    box = {}
    STAGE = {1: "#e6eefa", 2: "#fdebe2", 3: "#e3f5ee", 0: "white"}

    def node(key, x, y, title, sub, stage, w=W, dashed=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - H / 2), w, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=STAGE[stage], ec="#555555", lw=0.9, ls="--" if dashed else "-"))
        ax.text(x, y + 0.15, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
        ax.text(x, y - 0.19, sub, ha="center", va="center", fontsize=8.6, color="#333333")
        box[key] = (np.array([x, y]), w / 2, H / 2)

    def db(key, x, y, title, sub):
        w, h, e = 2.1, 1.0, 0.22
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#fff4d6", ec="none"))
        ax.add_patch(Ellipse((x, y - h / 2), w, e, fc="#fff4d6", ec="#555555", lw=0.9))
        ax.plot([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], color="#555555", lw=0.9)
        ax.plot([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], color="#555555", lw=0.9)
        ax.add_patch(Ellipse((x, y + h / 2), w, e, fc="#fff4d6", ec="#555555", lw=0.9))
        ax.text(x, y + 0.08, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
        ax.text(x, y - 0.24, sub, ha="center", va="center", fontsize=8.6, color="#333333")
        box[key] = (np.array([x, y]), w / 2, h / 2 + e / 2)

    def edge(k, u):
        c, hw, hh = box[k]
        t = min((hw + 0.04) / abs(u[0]) if u[0] else np.inf, (hh + 0.04) / abs(u[1]) if u[1] else np.inf)
        return c + u * t

    def arrow(a, b, label="", off=(0, 0.16), dashed=False):
        d = box[b][0] - box[a][0]; u = d / np.linalg.norm(d)
        p0, p1 = edge(a, u), edge(b, -u)
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0, ls="--" if dashed else "-"))
        if label:
            m = (p0 + p1) / 2
            ax.text(m[0] + off[0], m[1] + off[1], label, fontsize=8.2, color="#555555", ha="center", va="center", style="italic")

    ax.text(0.15, 6.35, "任務前：建立頻移資料庫", fontsize=11.5, weight="bold", color="#b4532a")
    ax.text(0.15, 2.55, "任務中：比對資料庫", fontsize=11.5, weight="bold", color="#1b7f5a")
    ax.plot([0.1, 11.4], [2.8, 2.8], color="#bbbbbb", lw=0.8, ls=":")
    node("env", 3.6, 5.75, "共用模組", "大氣、探空風、電漿（黑障）", 0, w=2.6)
    node("s2", 1.2, 4.45, "s2 離軌點火", "再入介面狀態", 2)
    node("s3", 3.6, 4.45, "s3 再入彈道", "三維飛行、黑障時段", 2)
    node("s4", 6.0, 4.45, "s4 蒙地卡羅", f"{MC_SAMPLES} 條可能軌跡", 2)
    node("s5", 6.0, 3.3, "s5 再入段頻移", "兩站頻移、可否收到", 2)
    db("db", 9.3, 3.9, "頻移資料庫", "軌跡、兩站頻移、落點")
    node("obs", 1.2, 1.75, "接收站量測", "NCU、回收船（每秒）", 3)
    node("feat", 3.7, 1.75, "特徵", "量測窗內直線擬合", 3)
    node("s7", 6.4, 1.75, "s7 落點估計", "近似貝氏比對（逐層）", 3)
    node("est", 9.3, 1.75, "落點與 90% 區域", "L0～L4 逐層更新", 3)
    node("s9", 9.3, 0.5, "s9 回收船", "駛向估計落點", 3)
    node("s1", 1.2, 0.5, "s1 頻移模型驗證", "SatNOGS 實測頻率", 1)
    node("err", 3.7, 0.5, "量測誤差模型", "頻偏、漂移、雜訊", 1)
    arrow("env", "s3")
    arrow("s2", "s3"); arrow("s3", "s4"); arrow("s4", "s5"); arrow("s5", "db", "存入", off=(0.05, -0.22))
    arrow("s4", "db", "落點", off=(0, 0.18))
    arrow("s1", "err"); arrow("obs", "feat"); arrow("feat", "s7")
    arrow("db", "s7", "比對", off=(0.42, -0.25)); arrow("err", "s7", "", dashed=True)
    arrow("s7", "est"); arrow("est", "s9")
    ax.text(0.2, -0.42, "驗證：s1（SatNOGS 實測頻率）、v4a（GMAT）、v4b（RAM C-II 飛行資料）、s8（確認與穩健性）、v4c 與 v4d（收斂）、v4e（NASA-STD-7009B）",
            fontsize=8.6, color="#555555", ha="left", va="center")
    save(fig, "fig_3_1_architecture.png")


def run_s1():
    """讀取 s1 的輸出（逐次過境、逐量測點、代表過境曲線），整理成每次過境一筆；不重新計算。"""
    rd = lambda n: list(csv.DictReader(open(out("s1", n), encoding="utf-8-sig")))
    pe, mp, cv = rd("s1_pass_errors.csv"), rd("s1_measurement_points.csv"), rd("s1_representative_pass_curves.csv")
    pts, curves = {}, {}
    for r in mp:
        pts.setdefault(r["observation_id"], []).append(r)
    for r in cv:
        curves.setdefault((r["observation_id"], r["曲線"]), []).append((float(r["觀測開始後_s"]), float(r["頻移_Hz"])))
    F = lambda L, k: np.array([float(x[k]) for x in L])
    results = []
    for r in pe:
        P = pts[r["observation_id"]]
        results.append(dict(id=r["observation_id"], sat=r["衛星"], station=r["地面站"], gs=(float(r["緯度_deg"]), float(r["經度_deg"])),
                            t0=r["觀測開始_UTC"], f0=float(r["發射頻率_Hz"]), wf=r["瀑布圖檔"], max_elev=float(r["最高仰角_deg"]),
                            rep=r["該衛星的代表過境（量測點最多者）"] == "1", t=F(P, "觀測開始後_s"), r=F(P, "訊號相對調諧頻率r_Hz"),
                            meas=F(P, "實測頻移_Hz"), model=F(P, "模型頻移_Hz"), err=F(P, "誤差_扣常數頻偏_Hz"),
                            rms=float(r["誤差RMS_扣常數頻偏_Hz"]), offset=float(r["頻偏_Hz"]),
                            curves={k[1]: np.array(v) for k, v in curves.items() if k[0] == r["observation_id"]}))
    return results


def s1_figures(R):
    names = list(dict.fromkeys(r["sat"] for r in R))
    rms = np.array([r["rms"] for r in R]); pts = np.concatenate([r["err"] for r in R])
    rep = next(r for r in R if r["sat"] == "CUTE-1" and r["rep"])          # s1 標記的代表過境（量測點最多者）

    # 4.1 原始瀑布圖
    img = mpimg.imread(rep["wf"])
    fig, ax = plt.subplots(figsize=(6.2, 6.2 * img.shape[0] / img.shape[1])); ax.imshow(img); ax.axis("off")
    save(fig, "fig_4_1_waterfall_raw.png")

    # 4.2 由瀑布圖擷取的訊號位置 r(t)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(rep["t"] / 60, rep["r"], "o", ms=3.2, color=SER[0])
    ax.set_xlabel("觀測開始後時間 (分鐘)"); ax.set_ylabel("訊號相對調諧頻率 r(t) (Hz)"); ax.grid(alpha=1)
    save(fig, "fig_4_2_extracted_r.png")

    # 4.3 實測頻移的組成：調諧頻移 + r(t)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    tg, tune_g = rep["curves"]["地面站調諧頻移"].T
    ax.plot(tg / 60, tune_g / 1e3, color="#888888", lw=1.6, label="地面站調諧頻移")
    ax.plot(rep["t"] / 60, rep["meas"] / 1e3, "o", ms=2.8, color=SER[0], label="實測頻移（調諧頻移 + r(t)）")
    ax.set_xlabel("觀測開始後時間 (分鐘)"); ax.set_ylabel("都卜勒頻移 (kHz)"); ax.grid(alpha=1); ax.legend(loc="upper right")
    save(fig, "fig_4_3_reconstruction.png")

    # 4.4 代表過境：模型 vs 實測 + 誤差
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    tg, fd_g = rep["curves"]["模型頻移"].T
    a1.plot(tg / 60, fd_g / 1e3, color=SER[0], lw=1.6, label="模型")
    a1.plot(rep["t"] / 60, (rep["model"] + rep["err"]) / 1e3, "o", ms=2.8, color=INK, label="實測")        # 實測（扣常數頻偏）
    a1.set_ylabel("都卜勒頻移 (kHz)"); a1.legend(loc="upper right"); a1.grid(alpha=1)
    a2.axhline(0, color="#888888", lw=0.8)
    a2.plot(rep["t"] / 60, rep["err"], "o", ms=2.8, color=SER[0])
    a2.set_ylabel("實測 − 模型 (Hz)"); a2.set_xlabel("觀測開始後時間 (分鐘)"); a2.grid(alpha=1)
    save(fig, "fig_4_4_representative_pass.png")

    # 4.5 四顆衛星代表過境（誤差）
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 5.6), sharey=True); axs = axs.ravel()
    for j, nm in enumerate(names):
        c = next(r for r in R if r["sat"] == nm and r["rep"])
        axs[j].axhline(0, color="#888888", lw=0.8)
        axs[j].plot(c["t"] / 60, c["err"], "o", ms=2.6, color=SER[j])
        axs[j].set_title(f"{nm}｜{c['station'][:18]}", fontsize=9.5, color=INK)
        axs[j].grid(alpha=1)
        if j >= 2: axs[j].set_xlabel("觀測開始後時間 (分鐘)")
        if j % 2 == 0: axs[j].set_ylabel("實測 − 模型 (Hz)")
    fig.tight_layout(); save(fig, "fig_4_5_residual_by_satellite.png")

    # 4.6 各衛星每次過境 RMS
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); rng = np.random.default_rng(0)
    for i, nm in enumerate(names):
        v = np.array([r["rms"] for r in R if r["sat"] == nm])
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=22, color=SER[i], edgecolor="white", lw=0.6, zorder=3)
        ax.hlines(np.median(v), i - 0.28, i + 0.28, color=INK, lw=2, zorder=4)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_yscale("log"); plain_log(ax.yaxis); ax.set_ylim(2.5, 70)
    ax.set_ylabel("每次過境誤差 RMS (Hz)"); ax.grid(alpha=1, axis="y")
    save(fig, "fig_4_6_rms_by_satellite.png")

    # 4.7 RMS 累積分布
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); v = np.sort(rms); p95 = np.percentile(rms, 95)
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=SER[0], lw=2)
    ax.axhline(0.95, color="#888888", ls="--", lw=0.8); ax.axvline(p95, color="#888888", ls="--", lw=0.8)
    ax.axvline(np.median(rms), color="#888888", ls=":", lw=0.8)
    ax.set_xscale("log"); plain_log(ax.xaxis); ax.set_xlim(2.5, 70)
    ax.set_xlabel("每次過境誤差 RMS (Hz)"); ax.set_ylabel("累積比例"); ax.grid(alpha=1)
    save(fig, "fig_4_7_rms_cdf.png")

    # 4.8 全部量測點誤差分布
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); lim = np.percentile(np.abs(pts), 99)
    ax.hist(pts, bins=np.linspace(-lim, lim, 61), color=SER[0], edgecolor="white", lw=0.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("實測 − 模型 (Hz)"); ax.set_ylabel("量測點數"); ax.grid(alpha=1, axis="y")
    save(fig, "fig_4_8_error_histogram.png")

    # 4.9 地面站分布
    try:
        import cartopy.crs as ccrs
        fig = plt.figure(figsize=(8, 4.3)); ax = plt.axes(projection=ccrs.PlateCarree()); ax.set_global()
        ax.coastlines(lw=0.4, color="#777777"); kw = dict(transform=ccrs.PlateCarree())
    except Exception:
        fig, ax = plt.subplots(figsize=(8, 4.3)); ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); kw = {}
    st = list(csv.DictReader(open(out("s1", "s1_station_summary.csv"), encoding="utf-8-sig")))     # s1 的各地面站摘要
    med = np.array([float(x["每次過境誤差RMS中位數_Hz"]) for x in st]); cnt = np.array([int(x["過境數"]) for x in st])
    sc = ax.scatter([float(x["經度_deg"]) for x in st], [float(x["緯度_deg"]) for x in st], c=med, s=18 + 14 * cnt,
                    cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", plt.get_cmap("Blues")(np.linspace(0.3, 1, 256))),
                    norm=matplotlib.colors.LogNorm(vmin=5, vmax=60), edgecolor=INK, lw=0.5, zorder=3, **kw)
    ax.plot(GS_LON, GS_LAT, marker="*", color=SER[1], ms=13, mec=INK, mew=0.5, zorder=4, ls="none", **kw)
    ax.text(GS_LON + 4, GS_LAT - 7, GS_NAME, fontsize=9, color=INK, **kw)
    cb = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02, label="誤差 RMS 中位數 (Hz)")
    cb.set_ticks([5, 10, 20, 30, 50]); cb.set_ticklabels(["5", "10", "20", "30", "50"]); cb.minorticks_off()
    save(fig, "fig_4_9_station_map.png")

    # 供報告引用的數據（皆取自 s1 的輸出）
    al = next(r for r in csv.DictReader(open(out("s1", "s1_satellite_summary.csv"), encoding="utf-8-sig")) if r["衛星"] == "全部")
    stats = dict(n=int(al["過境數"]), n_pts=int(al["量測點數"]), rms_med=float(al["每次過境誤差RMS中位數_Hz"]),
                 rms_p95=float(al["RMS_95百分位_Hz"]), rms_max=float(al["RMS最大_Hz"]), sigma=float(al["全部量測點誤差標準差_Hz"]),
                 nd_med=float(al["數值微分截斷誤差中位數_Hz"]), nd_max=float(al["數值微分截斷誤差最大_Hz"]),
                 rep=dict(sat=rep["sat"], station=rep["station"], t0=rep["t0"][:16].replace("T", " "),
                 elev=rep["max_elev"], rms=rep["rms"], n=len(rep["t"]), offset=rep["offset"], f0=rep["f0"]))
    json.dump(stats, open(os.path.join(OUT, "s1_stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

# =====================================================================
# 論文專用圖（第六、七、九章）
# =====================================================================
def blackout_boundary():
    """圖 6.1：速度–高度平面上不同發射頻率的黑障邊界（n_e = n_c）與標稱軌跡（s5_blackout_boundary.csv、s3_nominal_trajectory.csv）。"""
    G = list(csv.DictReader(open(out("s5", "s5_blackout_boundary.csv"), encoding="utf-8-sig")))
    A = lambda k: np.array([float(r[k]) for r in G])
    hh, vv = np.unique(A("alt_km")), np.unique(A("airspeed_mps"))
    Hm, Vm = A("alt_km").reshape(len(hh), len(vv)), A("airspeed_mps").reshape(len(hh), len(vv))
    N = list(csv.DictReader(open(out("s3", "s3_nominal_trajectory.csv"), encoding="utf-8-sig")))
    B = lambda k: np.array([float(r[k]) for r in N])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for f, c, ls in [(437e6, SER[2], "-."), (F_TX, "#c0392b", "-"), (8.4e9, SER[3], "--")]:
        ax.contour(Vm / 1e3, Hm, A(f"ln_ne_nc_{f/1e9:g}GHz").reshape(Hm.shape), levels=[0], colors=[c], linestyles=[ls], linewidths=1.3)
        ax.plot([], [], color=c, ls=ls, lw=1.3, label=f"n_e = n_c（{f/1e9:g} GHz）")
    m = B("phase") < 2                                        # 主傘展開前
    v, h, b = B("airspeed_mps")[m], B("alt_km")[m] * 1e3, B("blackout")[m] > 0
    ax.plot(v / 1e3, h / 1e3, color=INK, lw=1.0, label="標稱軌跡")
    ax.plot(np.where(b, v, np.nan) / 1e3, np.where(b, h, np.nan) / 1e3, color=INK, lw=3.0, alpha=0.35, label=f"黑障（{F_TX/1e9:g} GHz）")
    ax.axhline(BLACKOUT_TOP / 1e3, color="#888888", lw=0.8, ls=":", label="黑障判定上限")
    ax.set_xlim(1, 8.2); ax.set_ylim(20, 100)
    ax.set_xlabel("速度（相對空氣，km/s）"); ax.set_ylabel("高度 (km)"); ax.grid(True); ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_6_1_blackout_boundary.png")


def feature_windows():
    """圖 7.1：標稱軌跡的回收船（與 NCU）頻移、各特徵的量測窗與資料層（s7_feature_windows_both.csv、s5_nominal_doppler.csv、
    s3_nominal_events.csv、s7_dev_accuracy_by_layer.csv）。"""
    rd = lambda st, n: list(csv.DictReader(open(out(st, n), encoding="utf-8-sig")))
    FW = rd("s7", "s7_feature_windows_both.csv")
    ev = {r["項目"]: float(r["數值"]) for r in rd("s3", "s3_nominal_events.csv")}
    lay = [(r["資料層"].split()[0], float(r["使用第一個訊號後_s"])) for r in rd("s7", "s7_dev_accuracy_by_layer.csv") if r["資料層"] != "未修正（只用先驗）"]
    ND = rd("s5", "s5_nominal_doppler.csv")
    t = np.array([float(r["t_s"]) for r in ND]); t0, tl = ev["黑障結束（自點火）"], ev["濺落時刻（自點火）"]
    m = (t >= t0) & (t <= tl)
    fd = {n: np.array([float(r[f"{n}_doppler_hz"]) for r in ND])[m] / 1e3 for n in (TRK_NAME, SHIP_NAME)}
    tau = t[m] - t0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
    hw, hd, D_ = FEATURE_HALFWIN_S, DESCENT_HALFWIN_S, DESCENT_STEP_S
    for r in FW:                                           # 頻移特徵的量測窗（兩站頻移差的各取樣時刻，含 τ = 0）
        if r["種類"] == "兩站頻移差":
            for ax_ in (a1, a2):
                ax_.axvspan(float(r["量測窗起_s"]), float(r["量測窗迄_s"]), color=SER[0], alpha=0.18, lw=0)
        elif r["種類"].startswith("二階差分"):              # 二階差分的三個量測窗
            x = float(r["取樣時刻τ_s"])
            for k in (-1, 0, 1):
                a2.axvspan(x + k * D_ - hd, x + k * D_ + hd, color=SER[1], alpha=0.10, lw=0)
    t_first = min(T for _, T in lay if T > 0)
    a1.axvspan(np.nan, np.nan, color=SER[0], alpha=0.3, label=f"量測窗（τ ± {hw:g} s）")
    a2.axvspan(np.nan, np.nan, color=SER[0], alpha=0.3, label=f"量測窗（τ ± {hw:g} s）")
    a2.axvspan(np.nan, np.nan, color=SER[1], alpha=0.25, label=f"傘降段量測窗（τ ± {hd:g} s）")
    x1 = 2 * t_first + 4
    w1 = tau <= x1
    a1.plot(tau[w1], fd[SHIP_NAME][w1], color=INK, lw=1.6, label="回收船頻移")
    a1.plot(tau[w1], fd[TRK_NAME][w1], color="#888888", lw=1.6, ls="--", label=f"{TRK_NAME} 頻移")
    a1.set_xlim(0, x1); a1.set_xlabel("自第一個訊號起的時間 τ (s)"); a1.set_ylabel("都卜勒頻移 (kHz)")
    a1.set_title(f"(a) 黑障後 {x1 - 4:g} 秒", fontsize=10); a1.legend(fontsize=8, loc="upper right"); a1.grid(alpha=0.5)
    a2.plot(tau, fd[SHIP_NAME], color=INK, lw=1.4, label="回收船頻移")
    a2.set_xlim(0, max(T for _, T in lay) + 30); a2.set_xlabel("自第一個訊號起的時間 τ (s)")
    a2.set_ylabel("都卜勒頻移 (kHz)"); a2.set_title("(b) 黑障後至濺落", fontsize=10); a2.grid(alpha=0.5)
    for _, T in lay[1:]:
        a2.axvline(T, color="#555555", lw=0.9, ls=":")
    a2.plot([], [], color="#555555", lw=0.9, ls=":", label="資料層的時間邊界")
    top = a2.secondary_xaxis("top"); top.set_xticks([T for _, T in lay[1:]]); top.set_xticklabels([L for L, _ in lay[1:]])
    a2.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); save(fig, "fig_7_1_feature_windows.png")


def ship_distance():
    """圖 9.1：濺落當下回收船與返回艙的距離（三種做法的累積分布）。"""
    rows = list(csv.DictReader(open(out("s9", "s9_recovery_cases.csv"), encoding="utf-8-sig")))
    names = list(dict.fromkeys(r["策略"] for r in rows))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for c, n in enumerate(names):
        x = np.sort([float(r["濺落當下與返回艙的距離_km"]) for r in rows if r["策略"] == n])
        ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", lw=1.8, color=SER[c], label=n)
    ax.set_xlabel("濺落當下回收船與返回艙的距離 (km)"); ax.set_ylabel("累積比例"); ax.grid(True); ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_9_1_ship_distance.png")


# =====================================================================
# 直接採用的程式輸出圖
# =====================================================================
COPY = {"fig_5_1_entry_conditions.png": ("s2", "s2_entry_conditions.png"), "fig_5_2_nominal_profile.png": ("s3", "s3_nominal_profile.png"),
        "fig_5_3_trajectories.png": ("s4", "s4_trajectories_3d.png"), "fig_5_4_landing_dispersion.png": ("s4", "s4_landing_dispersion.png"),
        "fig_6_2_doppler_elevation.png": ("s5", "s5_doppler_and_elevation.png"), "fig_6_3_reacquisition.png": ("s5", "s5_reacquisition_distributions.png"),
        "fig_7_2_accuracy_by_layer.png": ("s7", "s7_dev_accuracy_by_layer.png"), "fig_7_3_median_case.png": ("s7", "s7_dev_median_case.png"),
        "fig_7_4_calibration.png": ("s7", "s7_dev_calibration.png"), "fig_8_1_confirmation.png": ("s8", "s8_confirmation.png"),
        "fig_8_2_robustness.png": ("s8", "s8_robustness.png"), "fig_8_3_gmat.png": ("v4a", "v4a_gmat_differences.png"),
        "fig_8_4_ramc2.png": ("v4b", "v4b_ramc2_electron_density.png"), "fig_8_5_step_convergence.png": ("v4c", "v4c_convergence.png"),
        "fig_8_6_sample_convergence.png": ("v4d", "v4d_sample_convergence.png"), "fig_8_7_nasa7009b.png": ("v4e", "v4e_nasa7009b_levels.png")}


def copy_figures():
    for dst, (step, name) in COPY.items():
        shutil.copyfile(out(step, name), os.path.join(OUT, dst)); print("  ", dst, "←", name)


# =====================================================================
# thesis_data.json：各程式精度報告的原始內容與參數
# =====================================================================
SKIP = {"s4_landing_points.csv", "s5_blackout_exit_per_trajectory.csv", "s7_dev_estimates.csv", "s8_estimates.csv", "s9_recovery_cases.csv",
        "s1_measurement_points.csv", "s1_representative_pass_curves.csv", "s2_entry_states.csv", "s3_nominal_trajectory.csv",
        "s4_ablation_landing_points.csv", "s5_blackout_boundary.csv", "s5_nominal_doppler.csv", "s8_estimates_wind_extension.csv",
        "s9_landing_coast_distance.csv", "v4c_reentry_per_trajectory.csv", "v4c_coast_per_trajectory.csv", "v4c_storage_per_trajectory.csv",
        "v4d_dispersion_subsets.csv", "v4d_search_range_subsets.csv"}               # 逐條、逐點資料：論文不直接引用
SKIP_PREFIX = ("s7_features_",)
STEPS = ["s1", "s2", "s3", "s4", "s5", "s7", "s8", "s9", "v4a", "v4b", "v4c", "v4d", "v4e"]


def _rows(path_or_text, text=False):
    import io
    f = io.StringIO(path_or_text) if text else open(path_or_text, encoding="utf-8-sig")
    return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def data():
    import glob, wind
    D = {"csv": {}}
    for st in STEPS:
        d = os.path.dirname(out(st, "x"))
        for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
            if os.path.basename(p) not in SKIP and not os.path.basename(p).startswith(SKIP_PREFIX):
                D["csv"][os.path.splitext(os.path.basename(p))[0]] = _rows(p)
    _, _, _, _, wdate = wind.profiles()
    from geo import distance
    D["cfg"] = dict(f_tx=F_TX, min_elev=MIN_ELEV_DEG, ncu_lat=TRK_LAT, ncu_lon=TRK_LON, ncu_alt=TRK_ALT, tgt_lat=TARGET_LAT, tgt_lon=TARGET_LON,
                    ship_alt=SHIP_ANT_ALT, gt_ncu=RX_GT_NCU, gt_ship=RX_GT_SHIP, dt_store=MC_DT_STORE, dt_open=MC_DT_STORE_OPEN,
                    open_s=MC_STORE_OPEN_S, dt_chute=MC_DT_STORE_CHUTE, test_n=EST_TEST_N, tune_n=EST_TUNE_N, robust_n=ROBUST_N,
                    cov_lo=SUCCESS_COVERAGE[0], cov_hi=SUCCESS_COVERAGE[1], area_ratio=SUCCESS_AREA_RATIO,
                    orbit_alt_km=ORBIT_ALT / 1e3, inc=ORBIT_INC, dv=DEORBIT_DV, thrust=DEORBIT_THRUST, m_burn=SAT_MASS_AT_BURN,
                    ei_alt_km=ENTRY_INTERFACE_ALT / 1e3, capsule_mass=CAPSULE_MASS, capsule_d=CAPSULE_DIAMETER, capsule_cd=CAPSULE_CD,
                    nose_r=NOSE_RADIUS, drogue_mach=DROGUE_DEPLOY_MACH, drogue_d=DROGUE_DIAMETER, drogue_cd=DROGUE_CD,
                    drogue_inflate=DROGUE_INFLATE_TIME, chute_inflate=CHUTE_INFLATE_TIME,
                    chute_alt_km=CHUTE_DEPLOY_ALT / 1e3, chute_d=CHUTE_DIAMETER, chute_cd=CHUTE_CD, mission_date=MISSION_DATE, f107=MSIS_F107,
                    wind_months=WIND_MONTH_WINDOW, n_wind=len(wdate), sig_dv=SIG_DV_FRAC, sig_point=SIG_POINT_DEG, sig_tign=SIG_TIGN_S,
                    dens_corr_km=DENS_PERT_CORR / 1e3, sig_cd=SIG_CD_FRAC, chute_cd_disp=CHUTE_CD_DISP, n_ablation=MC_ABLATION_SAMPLES,
                    bo_top_km=BLACKOUT_TOP / 1e3, acq_pd=ACQ_PD, tx_tol_ppm=TX_FREQ_TOL_PPM, tx_power=TX_POWER_W, tx_gain=TX_ANT_GAIN_DBI,
                    tx_loss=TX_LINE_LOSS_DB, pol_loss=POL_LOSS_DB, atm_loss=ATM_LOSS_DB, obs_rate=OBS_RATE_HZ, t1_sig=MEAS_T1_SIG_S,
                    halfwin=FEATURE_HALFWIN_S, descent_halfwin=DESCENT_HALFWIN_S, descent_step=DESCENT_STEP_S, n_accept=list(EST_N_ACCEPT),
                    snd_age=list(SOUNDING_AGE_H), ship_kmh=RECOVERY_SHIP_SPEED_KMH, decision_s=RECOVERY_DECISION_S,
                    recovery_h=RECOVERY_TIME_LIMIT_H, mc_seed=MC_SEED, est_seed=EST_SEED, s8_seed=S8_SEED,
                    ncu_target_km=float(distance(TRK_LAT, TRK_LON, TARGET_LAT, TARGET_LON)) / 1e3)
    D["s4"] = dict(n_all=MC_SAMPLES)
    rd = lambda st, n: f"{os.path.basename(os.path.dirname(out(st, 'x')))}/{n}"
    s1csv = "、".join(rd("s1", n) for n in ("s1_measurement_points.csv", "s1_pass_errors.csv", "s1_representative_pass_curves.csv"))
    D["fig_src"] = {**{dst: rd(st, n) for dst, (st, n) in COPY.items()},          # 論文圖的來源（供依據對照表）
                    "fig_3_1_architecture.png": "make_figures.py 繪製的架構示意（無資料）",
                    "fig_4_1_waterfall_raw.png": "SatNOGS 瀑布圖（" + rd("s1", "s1_pass_errors.csv") + " 的瀑布圖檔欄）",
                    **{f: "make_figures.py 讀取 " + s1csv for f in ("fig_4_2_extracted_r.png", "fig_4_3_reconstruction.png",
                       "fig_4_4_representative_pass.png", "fig_4_5_residual_by_satellite.png", "fig_4_6_rms_by_satellite.png",
                       "fig_4_7_rms_cdf.png", "fig_4_8_error_histogram.png")},
                    "fig_4_9_station_map.png": "make_figures.py 讀取 " + rd("s1", "s1_station_summary.csv"),
                    "fig_6_1_blackout_boundary.png": "make_figures.py 讀取 " + rd("s5", "s5_blackout_boundary.csv") + "、" + rd("s3", "s3_nominal_trajectory.csv"),
                    "fig_7_1_feature_windows.png": "make_figures.py 讀取 " + "、".join([rd("s7", "s7_feature_windows_both.csv"), rd("s5", "s5_nominal_doppler.csv"),
                                                   rd("s3", "s3_nominal_events.csv"), rd("s7", "s7_dev_accuracy_by_layer.csv")]),
                    "fig_9_1_ship_distance.png": "make_figures.py 讀取 " + rd("s9", "s9_recovery_cases.csv")}
    import s7_landing_estimation as S7
    S7.load_layers()
    D["cfg"].update(layers=S7.LAYERS, layer_t=[S7.LAYER_T[L] for L in S7.LAYERS], layer_name=[S7.LAYER_NAME[L] for L in S7.LAYERS],
                    layer_spec=[S7.LAYER_SPEC[L] for L in S7.LAYERS],
                    taus_ref=list(S7.TAUS[EST_REF_STATION]), desc_taus=list(S7.DESC_TAUS), feature_later=list(FEATURE_LATER_TAUS),
                    dense_step=FEATURE_DENSE_STEP_S, desc_every=DESCENT_EVERY_S, ship_name=SHIP_NAME, trk_name=TRK_NAME,
                    mission_month=int(MISSION_DATE[5:7]), dens_corr_m=DENS_PERT_CORR)
    import s8_credibility as S8
    import s5_reentry_doppler as S5
    sid = wind.station(); st = {k: (n, la, lo) for k, n, la, lo in wind._stations()}
    ZH = {"TWM00059362": "花蓮", "TWM00046780": "綠島"}                       # 已知站的中文名；其他站用 IGRA 名稱
    D["cfg"].update(wind_mode=WIND_STATION_MODE, wind_id=sid,
                    wind_label=f"{ZH[sid]}探空站" if sid in ZH else f"{st[sid][0].title()} 探空站（IGRA {sid}）",
                    wind_dist_km=float(wind._dist_km(TARGET_LAT, TARGET_LON, st[sid][1], st[sid][2])))
    D["cfg"].update(wrong_month=S8.WRONG_MONTH, s8_scen={k: name for k, name, _ in S8.SCENARIOS}, search_margin=S5.SEARCH_MARGIN)
    hc = next(r for r in D["csv"]["v4a_gmat_comparison"] if r["比較"] == "比較設定" and r["項目"].startswith("比較高度"))["本研究"]
    D["v4a"] = dict(hc=f"{hc} km", hc_km=float(hc))
    # 第四章：s1 的精度報告
    sat = D["csv"]["s1_satellite_summary"]; em = {r["項目"]: r for r in D["csv"]["s1_error_model"]}
    allr = next(r for r in sat if r["衛星"] == "全部")
    D["s1"] = dict(n=int(allr["過境數"]), n_ant=int(allr["天線數"]),
                   n_sites=int(allr["地面站位置數"]), n_pts=int(allr["量測點數"]), med=float(allr["每次過境誤差RMS中位數_Hz"]),
                   p95=float(allr["RMS_95百分位_Hz"]), max=float(allr["RMS最大_Hz"]), sigma=float(allr["全部量測點誤差標準差_Hz"]),
                   f0_med=float(allr["發射頻率中位數_Hz"]),
                   sats=[dict(name=r["衛星"], n=int(r["過境數"]), med=float(r["每次過境誤差RMS中位數_Hz"]), p95=float(r["RMS_95百分位_Hz"]),
                              max=float(r["RMS最大_Hz"])) for r in sat if r["衛星"] != "全部"],
                   em=dict(rms_lin_med=float(em["誤差RMS（扣線性漂移）"]["中位數"]), rms_lin_p5=float(em["誤差RMS（扣線性漂移）"]["5百分位"]),
                           rms_lin_p95=float(em["誤差RMS（扣線性漂移）"]["95百分位"]), off_med=float(em["|頻偏|"]["中位數"]),
                           off_p5=float(em["|頻偏|"]["5百分位"]), off_p95=float(em["|頻偏|"]["95百分位"]),
                           drift_sd=float(em["漂移"]["標準差"]), drift_p5=float(em["漂移"]["5百分位"]), drift_p95=float(em["漂移"]["95百分位"])))
    # 版本比較：前一版（正球體）的輸出，取自 git 歷史
    git = lambda p: subprocess.run(["git", "show", f"{PREV}:{p}"], capture_output=True, text=True, check=True).stdout.lstrip("﻿")
    prev = _rows(git("s1_doppler_validation_output/s1_satellite_summary.csv"), text=True)
    D["s1_prev"] = dict(commit=PREV, med=float(next(r for r in prev if r["衛星"] == "全部")["每次過境誤差RMS中位數_Hz"]),
                        rep_rms=json.loads(git("書面報告/figures/s1_stats.json"))["rep"]["rms"])
    g3 = _rows(git("v4a_gmat_deorbit_validation_output/v4a_gmat_comparison.csv"), text=True)
    pick = lambda tag: float(next(r for r in g3 if r["比較"].startswith(tag) and r["項目"].startswith("40 km 處地面位置差（沿航向）"))["差異（GMAT − 本研究）"])   # 前一版固定的輸出
    b1, b4 = pick("B1"), pick("B4")
    D["v4a_prev"] = dict(commit=PREV, B1=f"{b1:+.1f}".replace("-", "−"), atm=f"{b4:+.1f}".replace("-", "−"), gravity=f"{b1 - b4:+.1f}".replace("-", "−"))
    # RAM C-II 後段天線（第 2～4 站）電子密度升至 0.63 n_c 時隱含的天線處 ÷ 駐點比例
    k = [float(r["1/R（天線處÷駐點的隱含比例）"]) for r in D["csv"]["v4b_ramc2_comparison"]
         if r["位置"] in ("第 2 站", "第 3 站", "第 4 站") and r["事件"].startswith("升至")]
    D["v4b"] = dict(k_lo=f"{min(k):.4f}", k_hi=f"{max(k):.2f}")
    import scipy, skyfield, pymsis
    D["env"] = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                    skyfield=skyfield.__version__, pymsis=pymsis.__version__, tag=TAG)
    json.dump(D, open(os.path.join(OUT, "thesis_data.json"), "w"), ensure_ascii=False, indent=0, default=float)
    print("   thesis_data.json：", len(D["csv"]), "個精度報告")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["arch", "s1", "figs", "copy", "data"]
    if "arch" in todo:
        architecture()
    if "s1" in todo:
        s1_figures(run_s1())
    if "figs" in todo:
        blackout_boundary(); feature_windows(); ship_distance()
    if "copy" in todo:
        copy_figures()
    if "data" in todo:
        data()
