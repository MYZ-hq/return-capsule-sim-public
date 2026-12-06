# =====================================================================
# s7_landing_estimation.py —— 以黑障後的頻移資料逐層估計落點（第三階段）
# =====================================================================
# 任務：以兩個接收站（NCU、在預定落點待命的回收船）在黑障結束後收到的頻率，估計返回艙的落點與 90% 信賴區域，
#   並「逐層加入資料」（DATA_LAYERS，預設：第一個訊號時刻 → 黑障後 30 秒 → 至主傘展開 → 主傘傘降前 5 分鐘 → 至濺落；
#   以事件定義的層由資料庫的時間線自動換算成秒數，見 resolve_layers()），
#   比較資料量增加時精度提升多少。以「不進入資料庫的模擬真值」做開發驗證；確認驗證與穩健性測試在 s8。
#
# 【資料庫】s5 的頻移資料庫：s4 的每條軌跡、每個時刻、每個接收站的頻移（不論可否收到都計算）。
#   扣除開發驗證真值（EST_TEST_N 條）後的其餘軌跡為資料庫；資料庫的誤差模型即為先驗。
# 【量測模型】（每條軌跡、每個接收站）
#   第一個訊號的時刻 t1 = 重新收到訊號的時刻（s5）+ N(0, MEAS_T1_SIG_S)
#   量測頻率 f(t) = F_TX·ε0 + F_TX·ε1·(t − t1) + f_d(t) + n(t)，每 1/OBS_RATE_HZ 秒一點
#     ε0、ε1：發射機頻偏與漂移（兩站共同），自 s1 實測的（頻偏, 漂移）組合中隨機抽取；
#     n：白雜訊，1σ = √(s1 實測的頻移模型誤差² + 熱雜訊 CRLB²)，模型誤差自 s1 各次過境的誤差 RMS 隨機抽取，兩站各自抽取。
#   真值：量測自 t1 開始（t1 與模型黑障結束時刻的差代表電漿衰減漸變的不確定），之後只有可收到的時刻有量測
#         （s5 的可收到旗標：仰角、無線電地平線、黑障、鏈路、濺落），收不到的時刻不參與比對。
#   資料庫：每個時刻都有值（同一量測模型、獨立的雜訊）；濺落後頻移為 0。
# 【特徵】（不受發射機頻偏影響）每個取樣時刻 τ 取窗內量測的直線擬合在 τ 的值：窗為 τ ± 半寬，τ = 0 為 0～2·半寬
#   （第一個訊號之前沒有量測）。窗內的量測必須全部收得到，否則該特徵視為沒有量測：資料庫與真值因此使用完全相同的窗，
#   不會因窗被截斷而在頻移曲率大處產生系統差異。
#   (1) t1；(2) 參考站（EST_REF_STATION）的頻移變化 f_ref(τ) − f_ref(0)；(3) 其他站與參考站同一時刻的頻移差；
#   (4) 傘降段：參考站頻移的二階差分 f(τ−Δ) − 2f(τ) + f(τ+Δ)（同時消去頻偏與線性漂移）
#   取樣時刻由 set_layers() 依資料層自動產生（各站相同；某站在該窗收不到時，該特徵視為沒有量測）。
#   每個特徵記錄其用到的量測窗的結束時刻，資料層 L 只使用結束時刻 ≤ L 的特徵；時間為 0 的層只用 t1。
#   【僅風場延伸分析】(5) 前一次探空預估的傘降漂移（沿航向、橫向）。
# 【估計】近似貝氏計算 + 局部線性迴歸修正 [Beaumont et al. 2002]：
#   (a) 特徵以資料庫的中位數絕對差標準化；只用觀測具有的特徵；取最接近的 n_acc 條，Epanechnikov 核權重；
#   (b) 加權最小平方擬合 落點 = α + β·(特徵 − 觀測)，修正後的樣本即後驗樣本；
#   (c) 後驗平均 μ、共變異 Σ；信賴水準 p 的區域 = {x : (x−μ)ᵀΣ⁻¹(x−μ) ≤ q_p²}，q_p 為後驗樣本馬氏距離的加權 p 分位數。
#   n_acc：每個資料層各自以資料庫內的留一法（EST_TUNE_N 條）選定，取 90% 涵蓋率點估計最接近 0.90 者；
#          留一法的觀測以真值型量測產生（只有收得到的時刻、獨立雜訊），使選定條件與驗證條件一致。
# 【開發驗證】自 s4 隨機留出 EST_TEST_N 條作為真值（量測雜訊另以獨立亂數產生），不進入資料庫、不參與選定 n_acc。
# 輸入：s4 的 s4_mc_trajectories.pkl；s5 的 s5_doppler_database.pkl；s1 的 s1_pass_errors.csv；wind.py 的探空；
#       config.py 的 EST_*、DATA_LAYERS、FEATURE_*、DESCENT_*、OBS_RATE_HZ、MEAS_T1_SIG_S、SOUNDING_AGE_H
# 輸出（s7_landing_estimation_output/）：
#   s7_feature_database.npz     資料庫與開發驗證真值的特徵、特徵時刻、落點、標準化尺度、各組合的 n_acc、資料層時間（供 s8、s9、v4d）
#   s7_n_accept_tuning.csv       各資料層 n_acc 候選的留一法結果
#   s7_dev_accuracy_by_layer.csv       精度報告（主要預測鏈，兩站）：各資料層的涵蓋率、90% 區域面積、估計誤差、後驗沿航向與橫向 1σ
#   s7_dev_accuracy_by_station.csv     接收站組合（兩站、僅回收船、僅 NCU）在各資料層的精度
#   s7_dev_wind_extension.csv         風場延伸分析：加入前一次探空的精度（第二層與最後一層）
#   s7_dev_calibration.csv  各資料層、各信賴水準的涵蓋率
#   s7_dev_estimates.csv    每條開發驗證真值在各組合（未修正、各接收站組合 × 資料層、加探空）的估計：預測落點、後驗 1σ、
#                           真值的馬氏距離與 90% 門檻、90% 區域面積、是否落在各信賴水準的區域內、估計誤差
#                           （s7_dev_accuracy_by_*、s7_dev_wind_extension、s7_dev_calibration 的逐條資料）
#   s7_features_database_<組合>.csv  特徵資料庫：每條軌跡一列（用途 0 = 資料庫、1 = 開發驗證真值），每個特徵一欄（資料庫型量測）
#   s7_features_dev_truth_<組合>.csv 開發驗證真值實際觀測到的特徵（真值型量測：只有收得到的時刻、獨立雜訊；空白為沒有量測）
#   s7_feature_windows_<組合>.csv    各特徵的接收站、種類、取樣時刻、量測窗與可用的第一個資料層
#   s7_dev_accuracy_by_layer.png       (a) 估計誤差與資料層；(b) 90% 區域面積與資料層；(c) 後驗沿航向、橫向 1σ 與資料層
#   s7_dev_median_case.png      同一條真值在第一、二層與最後一層：資料庫落點、與量測相符的路徑落點、預測落點、90% 區域與真值
#   s7_dev_calibration.png  名目信賴水準與實際涵蓋率
#   函式 doppler_series()、measure()、features()、sounding_features()、estimate()、evaluate()、load_layers()：供 s8、s9、v4d 呼叫
# 執行： python s7_landing_estimation.py
# 說明文件：《專案記錄和專案內容》第 3.11 節
# =====================================================================
import csv, pickle
import numpy as np
from config import *
from geo import local_en

LEVELS = (0.50, 0.68, 0.80, 0.90, 0.95, 0.99)
_SHOW = {SHIP_NAME: "回收船"}
STATION_SETS = [("both", "兩站" if len(EST_STATIONS) == 2 else "全部接收站", tuple(EST_STATIONS))] + \
               [(n.lower(), f"僅{_SHOW[n]}" if n in _SHOW else f"僅 {n}", (n,)) for n in EST_STATIONS[::-1]]
LAYERS = [k for k, _, _ in DATA_LAYERS]
LAYER_BASE = {k: n for k, n, _ in DATA_LAYERS}
LAYER_SPEC = {k: t for k, _, t in DATA_LAYERS}
LAYER_NAME, LAYER_T = {}, {}          # 由 set_layers() 依資料庫的時間線決定（resolve_layers()，或讀 s7 輸出的 load_layers()）
TAUS = {}                             # 各站頻移特徵的取樣時刻（第一個訊號後 [s]），set_layers() 產生
DESC_TAUS = ()                        # 傘降段二階差分的取樣時刻
WIND_LAYERS = (LAYERS[1], LAYERS[-1])
N_BOOT = 1000


# ---------------------------------------------------------------- 量測
def s1_errors():
    """s1 的實測統計：每次過境扣除線性漂移後的誤差 RMS [ppb]、頻偏 [ppm]、漂移 [ppb/s]。"""
    rows = list(csv.DictReader(open(out("s1", "s1_pass_errors.csv"), encoding="utf-8-sig")))
    f0 = np.array([float(r["發射頻率_Hz"]) for r in rows])
    return dict(rms_ppb=np.array([float(r["誤差RMS_扣線性漂移_Hz"]) for r in rows]) / f0 * 1e9,
                offset_ppm=np.array([float(r["頻偏_ppm"]) for r in rows]),
                drift_ppbps=np.array([float(r["漂移_ppb_per_s"]) for r in rows]))


def doppler_series(run, ST):
    """一條軌跡的頻移時間序列（格式同 s5 的頻移資料庫）：供 s8 為新的真值軌跡計算。"""
    from s5_reentry_doppler import track, reacquire
    run = dict(run, t=np.asarray(run["t"], float))
    e = dict(t=run["t"], t_bo1=run["t_bo1"], t_chute=run["t_chute"], t_land=run["t_land"])
    for st in ST:
        d = track(run, st); rq = reacquire(run, d, st)
        e[st["name"]] = dict(fd=d["fd"].astype(np.float32), cn0=d["cn0"].astype(np.float32), vis=d["visible"],
                             t_reacq=np.nan if rq is None else rq["t"])
    return e


def resolve_layers(DBF):
    """資料層的時間（第一個訊號後 [s]），依資料庫軌跡的事件時刻自動換算（config.DATA_LAYERS）：
    數字直接採用；"chute" 為主傘展開的中位數，向下取整到 10 s；"land" 為全部軌跡濺落的最晚者，向上取整到 10 s；
    (事件, 秒) 為該事件時刻再加秒數。"""
    t1 = np.array([np.nanmin([e[n]["t_reacq"] for n in EST_STATIONS]) for e in DBF])
    ev = {"chute": np.floor(np.nanmedian(np.array([e["t_chute"] for e in DBF]) - t1) / 10.0) * 10.0,
          "land": np.ceil(np.nanmax(np.array([e["t_land"] for e in DBF]) - t1) / 10.0) * 10.0}
    res = {}
    for k in LAYERS:
        sp = LAYER_SPEC[k]
        res[k] = float(sp) if isinstance(sp, (int, float)) else float(ev[sp]) if isinstance(sp, str) else float(ev[sp[0]] + sp[1])
    return res


def set_layers(times):
    """設定各資料層的時間與名稱，並由此產生特徵的取樣時刻：
    第一個非零資料層之前每 FEATURE_DENSE_STEP_S 一點（最後一點使量測窗恰好結束於該層）、其後為 FEATURE_LATER_TAUS（各站相同）；
    傘降段二階差分自「最後一個頻移變化取樣 + Δ」起，每 DESCENT_EVERY_S 一點，至量測窗結束於最後資料層為止。"""
    global DESC_TAUS, OFFSETS
    LAYER_T.clear(); LAYER_T.update({k: float(times[k]) for k in LAYERS})
    LAYER_NAME.clear()
    LAYER_NAME.update({k: LAYER_BASE[k] if isinstance(LAYER_SPEC[k], (int, float)) else f"{LAYER_BASE[k]}（黑障後 {LAYER_T[k] / 60:.1f} 分鐘）"
                       for k in LAYERS})
    hw = FEATURE_HALFWIN_S
    t_first = min(t for t in LAYER_T.values() if t > 0)
    dense = [float(x) for x in np.arange(0.0, t_first - hw + 1e-9, FEATURE_DENSE_STEP_S)]
    if t_first - hw - dense[-1] > 1e-9:
        dense.append(float(t_first - hw))
    later = [float(x) for x in FEATURE_LATER_TAUS if x > dense[-1]]
    taus = tuple(dense + later)
    TAUS.clear(); TAUS.update({n: taus for n in EST_STATIONS})
    d0 = taus[-1] + DESCENT_STEP_S
    d1 = max(LAYER_T.values()) - DESCENT_STEP_S - DESCENT_HALFWIN_S
    DESC_TAUS = tuple(float(x) for x in np.arange(d0, d1 + 1e-9, DESCENT_EVERY_S))
    OFFSETS = None


def load_layers():
    """讀取 s7 輸出的資料層時間並設定（供 s8、s9、v4d 與書面報告使用，確保與資料庫一致）。"""
    Z = np.load(out("s7", "s7_feature_database.npz"))
    set_layers({str(k): float(t) for k, t in zip(Z["layer_keys"], Z["layer_t"])})


def window(tau, hw):
    """取樣時刻 τ 的量測窗 [起, 迄]（相對 t1 [s]）：τ ± hw；τ = 0 為 [0, 2·hw]（第一個訊號之前沒有量測）。"""
    return (0.0, 2.0 * hw) if tau == 0 else (tau - hw, tau + hw)


def _sample_offsets():
    """量測需要的取樣時刻（相對 t1 [s]）：各特徵的量測窗。"""
    dt = 1.0 / OBS_RATE_HZ
    taus = sorted({t for n in EST_STATIONS for t in TAUS[n]})
    dts = sorted({t + s * DESCENT_STEP_S for t in DESC_TAUS for s in (-1, 0, 1)})
    wins = [window(t, FEATURE_HALFWIN_S) for t in taus] + [window(t, DESCENT_HALFWIN_S) for t in dts]
    return np.unique(np.round(np.concatenate([np.arange(a, b + 1e-9, dt) for a, b in wins]), 9))


OFFSETS = None


def measure(entry, rng, E, osc_scale=1.0, observed=True):
    """模擬一條軌跡的量測：回傳 (t1, {站名: 量測頻率（對應 OFFSETS 的時刻）})。
    observed=True（真值）：收不到的時刻為 NaN；False（資料庫）：每個時刻都有值。osc_scale：頻偏與漂移倍數（穩健性測試）。"""
    global OFFSETS
    if OFFSETS is None:
        OFFSETS = _sample_offsets()
    t1_true = np.nanmin([entry[n]["t_reacq"] for n in EST_STATIONS])
    t1 = t1_true + rng.normal(0.0, MEAS_T1_SIG_S)
    j = rng.integers(len(E["offset_ppm"]))
    e0, e1 = osc_scale * E["offset_ppm"][j] * 1e-6, osc_scale * E["drift_ppbps"][j] * 1e-9
    ts = t1 + OFFSETS
    t = entry["t"]
    M = {}
    for n in EST_STATIONS:
        d = entry[n]
        fd = np.where(ts <= entry["t_land"], np.interp(ts, t, d["fd"]), 0.0)
        sig_model = E["rms_ppb"][rng.integers(len(E["rms_ppb"]))] * 1e-9 * F_TX
        cn0_lin = 10 ** (np.interp(ts, t, d["cn0"]) / 10)
        sig_th = np.sqrt(12.0 / ((2 * np.pi)**2 * cn0_lin * (1.0 / OBS_RATE_HZ)**3))
        f = F_TX * e0 + F_TX * e1 * (ts - t1) + fd + np.sqrt(sig_model**2 + sig_th**2) * rng.standard_normal(ts.size)
        if observed:                       # 該站的資料自「第一個訊號 + 該站相對第一個訊號的延遲」開始，之後依 s5 的可收到旗標
            if not np.isfinite(d["t_reacq"]):
                f = np.full(ts.size, np.nan)
            else:
                start = t1 + (d["t_reacq"] - t1_true)
                # 可收到旗標在格點上：格點之間兩端都可收到才算可收到；重新收到時刻（s5 精確求得）至下一個格點之間也可收到
                k = min(np.searchsorted(t, d["t_reacq"], side="right"), len(t) - 1)
                t_next = t[k] if d["vis"][k] else d["t_reacq"]
                vis = (ts >= start) & ((np.interp(ts, t, d["vis"].astype(float)) > 0.999) | (ts <= t_next)) & (ts <= entry["t_land"])
                f = np.where(vis, f, np.nan)
        M[n] = f
    return t1, M


def features(meas, used, sfeat=None):
    """由量測求特徵向量與各特徵量測窗的結束時刻（相對 t1 [s]）。
    [t1, (探空漂移 2 個), 參考站頻移變化 …, 其他站與參考站的頻移差 …, 參考站傘降段二階差分 …]"""
    t1, M = meas
    F, T = [t1], [0.0]
    if sfeat is not None:
        F += list(sfeat); T += [0.0, 0.0]
    if not used:
        return np.array(F), np.array(T)
    ref = EST_REF_STATION if EST_REF_STATION in used else used[0]
    def at(n, tau, hw):
        """窗內量測以直線擬合，取 τ 的值；窗內有任何時刻收不到則回傳 NaN（資料庫與真值使用相同的窗）。"""
        a, b = window(tau, hw)
        m = (OFFSETS >= a - 1e-9) & (OFFSETS <= b + 1e-9)
        y = M[n][m]
        if np.isnan(y).any():
            return np.nan
        x = OFFSETS[m] - tau
        k = x.size; sx, sy, sxx, sxy = x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
        return (sy * sxx - sx * sxy) / (k * sxx - sx * sx)
    hw = FEATURE_HALFWIN_S
    end = lambda tau, h: window(tau, h)[1]                     # 量測窗的結束時刻
    for tau in TAUS[ref][1:]:
        F.append(at(ref, tau, hw) - at(ref, 0, hw)); T.append(max(end(tau, hw), end(0, hw)))
    for n in used:
        if n != ref:
            for tau in TAUS[n]:
                F.append(at(n, tau, hw) - at(ref, tau, hw)); T.append(end(tau, hw))
    hd, D = DESCENT_HALFWIN_S, DESCENT_STEP_S
    for tau in DESC_TAUS:
        F.append(at(ref, tau - D, hd) - 2 * at(ref, tau, hd) + at(ref, tau + D, hd)); T.append(end(tau + D, hd))
    return np.array(F), np.array(T)


def feature_info(used, snd=False):
    """features() 輸出的各特徵：(名稱, 接收站, 種類, 取樣時刻 τ, 量測窗起, 量測窗迄)，順序與 features() 相同（時刻相對 t1 [s]）。"""
    info = [("t1_s", "", "第一個訊號時刻", 0.0, 0.0, 0.0)]
    if snd:
        info += [("snd_drift_along_km", "", "前一次探空預估的傘降漂移（沿航向）", 0.0, 0.0, 0.0),
                 ("snd_drift_cross_km", "", "前一次探空預估的傘降漂移（橫向）", 0.0, 0.0, 0.0)]
    if not used:
        return info
    ref = EST_REF_STATION if EST_REF_STATION in used else used[0]
    hw, hd, D = FEATURE_HALFWIN_S, DESCENT_HALFWIN_S, DESCENT_STEP_S
    for tau in TAUS[ref][1:]:
        a, b = window(tau, hw)
        info.append((f"{ref}_df_tau{tau:g}s", ref, "頻移變化 f(τ) − f(0)", tau, 0.0, max(b, window(0, hw)[1])))
    for n in used:
        if n != ref:
            for tau in TAUS[n]:
                a, b = window(tau, hw)
                info.append((f"{n}_minus_{ref}_tau{tau:g}s", f"{n}、{ref}", "兩站頻移差", tau, a, b))
    for tau in DESC_TAUS:
        info.append((f"{ref}_d2_tau{tau:g}s", ref, f"二階差分 f(τ−{D:g}) − 2f(τ) + f(τ+{D:g})", tau, window(tau - D, hd)[0], window(tau + D, hd)[1]))
    return info


def sounding_features(wind_k, prof, nominal, hd, age=SOUNDING_AGE_H):
    """各軌跡（風剖面編號 wind_k，取自探空清單 prof）在估計時可取得的「前一次探空」所預估的傘降漂移（沿航向, 橫向）[km]。
    漂移 = 沿標稱軌跡在風場範圍（30 km）以下的高度歷程 h(t) 對風速積分（含減速傘段與主傘段）；
    前一次探空 = 同一站、早於實際風剖面 age[0]～age[1] 小時內最近的一筆。"""
    import datetime as _dt
    z, U, V, _, dates = prof
    m = nominal["h"] <= z[-1]
    hh, dtt = nominal["h"][m], np.gradient(nominal["t"][m])
    Dr = np.array([[(np.interp(hh, z, U[k]) * dtt).sum(), (np.interp(hh, z, V[k]) * dtt).sum()] for k in range(len(U))]) / 1e3
    T = np.array([_dt.datetime.strptime(d, "%Y-%m-%dT%H").timestamp() / 3600 for d in dates])
    h = np.radians(hd)
    outf = np.full((len(wind_k), 2), np.nan)
    for i, k in enumerate(wind_k):
        dh = T[k] - T
        c = np.where((dh >= age[0]) & (dh <= age[1]))[0]
        if c.size:
            e, n = Dr[c[np.argmin(dh[c])]]
            outf[i] = e * np.sin(h) + n * np.cos(h), e * np.cos(h) - n * np.sin(h)
    return outf


def select(F, T, layer, snd=False):
    """資料層 layer 使用的特徵欄位（L0 只用 t1；有探空時加探空的 2 欄）。"""
    keep = np.zeros(F.shape[-1], bool)
    keep[0] = True
    if snd:
        keep[1:3] = True
    if LAYER_T[layer] > 0:
        keep |= (T <= LAYER_T[layer] + 1e-9) & (np.arange(F.shape[-1]) >= (3 if snd else 1))
    return F[..., keep]


# ---------------------------------------------------------------- 估計
def landing_ac(lat, lon, hd):
    """落點 → 相對預定落點的（沿航向, 橫向）[km]。"""
    e, n = local_en(TARGET_LAT, TARGET_LON, np.asarray(lat), np.asarray(lon))
    h = np.radians(hd)
    return np.column_stack([e * np.sin(h) + n * np.cos(h), e * np.cos(h) - n * np.sin(h)])


def wquantile(x, w, p):
    o = np.argsort(x); c = np.cumsum(w[o]); c = (c - 0.5 * w[o]) / c[-1]
    return np.interp(p, c, x[o])


def mahal(x, mu, C):
    d = np.atleast_2d(x) - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(C), d))


def region(samples, w):
    """加權樣本 → (μ, Σ, 各信賴水準的馬氏半徑 q)。"""
    mu = np.average(samples, axis=0, weights=w)
    C = np.cov(samples.T, aweights=w)
    m = mahal(samples, mu, C)
    return mu, C, {p: wquantile(m, w, p) for p in LEVELS}


def estimate(s_obs, S_db, th_db, scale, n_acc, exclude=None):
    """近似貝氏計算 + 局部線性迴歸修正：回傳 (μ, Σ, q, 後驗樣本, 權重)。只用觀測具有的特徵。"""
    av = ~np.isnan(s_obs)
    if not av.any():                                   # 沒有任何可用量測：退回先驗
        w = np.ones(len(th_db)); mu, C, q = region(th_db, w)
        return mu, C, q, th_db, w
    S = S_db[:, av]
    ok = ~np.isnan(S).any(1)
    if exclude is not None:
        ok[exclude] = False
    Z = (S[ok] - s_obs[av]) / scale[av]
    d = np.sqrt((Z**2).sum(1))
    idx = np.argpartition(d, n_acc)[:n_acc]
    h = d[idx].max() * 1.0001
    w = 1 - (d[idx] / h)**2
    X, th = Z[idx], th_db[ok][idx]
    A = np.column_stack([np.ones(n_acc), X]); sw = np.sqrt(w)[:, None]
    beta = np.linalg.lstsq(A * sw, th * sw, rcond=None)[0]
    adj = th - X @ beta[1:]
    mu, C, q = region(adj, w)
    return mu, C, q, adj, w


def area(C, q):
    return np.pi * q**2 * np.sqrt(np.linalg.det(C))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, c - h, c + h


def boot_ci(x, f, rng, n=N_BOOT):
    B = np.array([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return f(x), np.percentile(B, 2.5), np.percentile(B, 97.5)


def evaluate(S_obs, TH, S_db, th_db, scale, n_acc, exclude=None):
    """對一組真值逐條估計：回傳 μ、Σ、q、是否落在各信賴水準區域內、90% 面積、估計誤差。"""
    res = dict(mu=[], C=[], q=[], m=[], inside={p: [] for p in LEVELS}, area=[], miss=[])
    for k, (s, t) in enumerate(zip(S_obs, TH)):
        mu, C, q, _, _ = estimate(s, S_db, th_db, scale, n_acc, None if exclude is None else exclude[k])
        m = mahal(t, mu, C)[0]
        res["mu"].append(mu); res["C"].append(C); res["q"].append(q); res["m"].append(m)
        for p in LEVELS:
            res["inside"][p].append(m <= q[p])
        res["area"].append(area(C, q[EST_CRED])); res["miss"].append(np.hypot(*(mu - t)))
    for k in ("mu", "C", "m", "area", "miss"):
        res[k] = np.array(res[k])
    res["inside"] = {p: np.array(v) for p, v in res["inside"].items()}
    return res


def prior_eval(th_db, TH):
    """未修正（只用先驗）：資料庫全部落點的分布。"""
    mu, C, q = region(th_db, np.ones(len(th_db)))
    m = mahal(TH, mu, C)
    return dict(mu=mu, C=C, q=q, m=m, inside={p: m <= q[p] for p in LEVELS}, area=np.full(len(TH), area(C, q[EST_CRED])),
                miss=np.hypot(*(TH - mu).T))


def combos():
    """所有估計組合：(代號, 接收站組合, 資料層, 是否加探空)。"""
    c = [(f"{s}_{L}", s, L, False) for s, _, _ in STATION_SETS for L in LAYERS]
    return c + [(f"both_{L}_snd", "both", L, True) for L in WIND_LAYERS]


def feature_matrix(meas, SF):
    """各接收站組合（含 / 不含探空）的完整特徵矩陣與特徵時刻。"""
    outF = {}
    for s, _, used in STATION_SETS:
        FT = [features(m, used) for m in meas]
        outF[s] = (np.array([f for f, _ in FT]), FT[0][1])
    FT = [features(m, tuple(EST_STATIONS), SF[j]) for j, m in enumerate(meas)]
    outF["both_snd"] = (np.array([f for f, _ in FT]), FT[0][1])
    return outF


def combo_matrix(FM, s, L, snd):
    F, T = FM["both_snd"] if snd else FM[s]
    return select(F, T, L, snd)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    import wind
    setup_plot()
    mc = pickle.load(open(out("s4", "s4_mc_trajectories.pkl"), "rb"))
    DBF = pickle.load(open(out("s5", "s5_doppler_database.pkl"), "rb"))["runs"]
    E = s1_errors()
    N = len(mc["runs"])
    print(f"s1 實測：{len(E['rms_ppb'])} 次過境；模型誤差 RMS 中位數 {np.median(E['rms_ppb'])*1e-9*F_TX:.0f} Hz、"
          f"|頻偏| 中位數 {np.median(np.abs(E['offset_ppm']))*1e-6*F_TX:.0f} Hz（換算至 {F_TX/1e9:.1f} GHz）")

    # ---- 1. 資料庫與開發驗證真值 ----
    SF_all = sounding_features(mc["params"]["wind_k"], wind.profiles(), mc["nominal"], mc["heading"])
    TH_all = landing_ac([r["lat_land"] for r in mc["runs"]], [r["lon_land"] for r in mc["runs"]], mc["heading"])
    rng = np.random.default_rng(EST_SEED)
    test = np.sort(rng.choice(N, EST_TEST_N, replace=False))
    db = np.setdiff1d(np.arange(N), test)
    set_layers(resolve_layers([DBF[i] for i in db]))           # 資料層時間由資料庫的時間線決定
    print("資料層：" + "、".join(f"{L} {LAYER_T[L]:.0f} s" for L in LAYERS) + f"；頻移變化取樣 {len(TAUS[EST_REF_STATION])} 點、"
          f"傘降段二階差分 {len(DESC_TAUS)} 點（{DESC_TAUS[0]:.0f}～{DESC_TAUS[-1]:.0f} s）" if DESC_TAUS else "")
    rng = np.random.default_rng(EST_SEED + 1)
    FM_all = feature_matrix([measure(e, rng, E, observed=False) for e in DBF], SF_all)       # 資料庫：每個時刻都有值
    rng_t = np.random.default_rng(EST_SEED + 2)                                               # 真值：獨立雜訊、只有收得到的時刻
    FM_test = feature_matrix([measure(DBF[i], rng_t, E, observed=True) for i in test], SF_all[test])
    th_db, th_test = TH_all[db], TH_all[test]
    C = combos()
    S_db = {c: combo_matrix(FM_all, s, L, snd)[db] for c, s, L, snd in C}
    S_te = {c: combo_matrix(FM_test, s, L, snd) for c, s, L, snd in C}
    scale = {c: 1.4826 * np.nanmedian(np.abs(S_db[c] - np.nanmedian(S_db[c], 0)), 0) for c in S_db}
    scale = {c: np.where(v > 0, v, np.nanstd(S_db[c], 0) + 1e-9) for c, v in scale.items()}   # 中位數絕對差為 0 時改用標準差
    print(f"資料庫 {len(db)} 條；開發驗證真值 {len(test)} 條（不進入資料庫）；前一次探空可取得 {np.mean(~np.isnan(SF_all[:, 0]))*100:.1f}%")
    print("兩站特徵數：" + "、".join(f"{L} {S_db['both_' + L].shape[1]}" for L in LAYERS))
    print("真值在各資料層實際有量測的特徵比例（兩站）：" + "、".join(f"{L} {np.mean(~np.isnan(S_te['both_' + L]))*100:.1f}%" for L in LAYERS))

    # ---- 2. 各組合以資料庫內的留一法選定 n_acc ----
    tune = np.sort(np.random.default_rng(EST_SEED + 3).choice(len(db), EST_TUNE_N, replace=False))
    rng_u = np.random.default_rng(EST_SEED + 5)            # 留一法的觀測以真值型量測產生（只有收得到的時刻、獨立雜訊），與驗證條件一致
    FM_tune = feature_matrix([measure(DBF[db[i]], rng_u, E, observed=True) for i in tune], SF_all[db[tune]])
    S_tu = {c: combo_matrix(FM_tune, s, L, snd) for c, s, L, snd in C}
    n_acc, trows = {}, []
    for c, s, L, snd in C:
        cov = {}
        for na in EST_N_ACCEPT:
            if c != "both_" + L and not (s == "both" and snd):     # 只對兩站組合比較候選；其他組合沿用同一資料層的選定值
                continue
            r = evaluate(S_tu[c], th_db[tune], S_db[c], th_db, scale[c], na, exclude=tune)
            p, lo, hi = wilson(r["inside"][EST_CRED].sum(), len(tune))
            cov[na] = p
            trows.append([c, na, len(tune), f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{np.median(r['area']):.2f}", f"{np.median(r['miss']):.3f}"])
        if cov:
            n_acc[c] = min(EST_N_ACCEPT, key=lambda na: (abs(cov[na] - EST_CRED), na))
    for c, s, L, snd in C:
        n_acc.setdefault(c, n_acc["both_" + L])
    print("選定 n_acc：" + "、".join(f"{L} {n_acc['both_' + L]}" for L in LAYERS))
    def write_csv(name, header, rows_):
        with open(out("s7", name), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh); w.writerow(header); w.writerows(rows_)
        print("已存資料", name)
    write_csv("s7_n_accept_tuning.csv", ["組合", "n_acc", "留一法條數", "90%涵蓋率", "Wilson95CI下", "Wilson95CI上", "90%區域面積中位數_km2",
                                "估計誤差中位數_km"], trows + [[c, "選定", n_acc[c], "", "", "", "", ""] for c, _, _, _ in C])

    # ---- 3. 開發驗證 ----
    R = {"prior": prior_eval(th_db, th_test)}
    for c, s, L, snd in C:
        R[c] = evaluate(S_te[c], th_test, S_db[c], th_db, scale[c], n_acc[c])
    brng = np.random.default_rng(EST_SEED + 4)
    prior_area = R["prior"]["area"][0]
    sd_prior = np.sqrt(np.diag(R["prior"]["C"]))
    def summary(r):
        p, lo, hi = wilson(r["inside"][EST_CRED].sum(), len(r["miss"]))
        a, alo, ahi = boot_ci(r["area"], np.median, brng)
        e, el, eh = boot_ci(r["miss"], np.median, brng)
        e9, e9l, e9h = boot_ci(r["miss"], lambda x: np.percentile(x, 90), brng)
        sd = np.median([np.sqrt(np.diag(Cm)) for Cm in r["C"]], 0) if np.ndim(r["C"]) == 3 else np.sqrt(np.diag(r["C"]))
        return [f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{a:.2f}", f"{alo:.2f}", f"{ahi:.2f}", f"{prior_area/a:.2f}",
                f"{e:.3f}", f"{el:.3f}", f"{eh:.3f}", f"{e9:.3f}", f"{e9l:.3f}", f"{e9h:.3f}", f"{sd[0]:.3f}", f"{sd[1]:.3f}"]
    head = ["90%涵蓋率", "涵蓋率95CI下", "涵蓋率95CI上", "90%區域面積中位數_km2", "面積95CI下", "面積95CI上", "面積縮小倍數",
            "估計誤差中位數_km", "中位數95CI下", "中位數95CI上", "估計誤差90百分位_km", "90百分位95CI下", "90百分位95CI上",
            "後驗沿航向1σ中位數_km", "後驗橫向1σ中位數_km"]
    SUM = {k: summary(R[k]) for k in R}
    shrink = lambda k: f"{float(SUM['prior'][13]) / float(SUM[k][13]):.2f}"            # 後驗沿航向 1σ 相對未修正的縮小倍數
    lrows = [["未修正（只用先驗）", "—", 0, len(test)] + SUM["prior"] + [shrink("prior")]]
    lrows += [[f"{L} {LAYER_NAME[L]}", LAYER_T[L], S_db["both_" + L].shape[1], len(test)] + SUM["both_" + L] + [shrink("both_" + L)]
              for L in LAYERS]
    write_csv("s7_dev_accuracy_by_layer.csv", ["資料層", "使用第一個訊號後_s", "特徵數", "真值數"] + head + ["後驗沿航向1σ縮小倍數"], lrows)
    write_csv("s7_dev_accuracy_by_station.csv", ["接收站", "資料層", "真值數"] + head,
              [[sn, f"{L} {LAYER_NAME[L]}", len(test)] + SUM[f"{s}_{L}"] for s, sn, _ in STATION_SETS for L in LAYERS])
    write_csv("s7_dev_wind_extension.csv", ["組合", "真值數"] + head,
              sum([[[f"{L} {LAYER_NAME[L]}（只用頻移）", len(test)] + SUM[f"both_{L}"],
                    [f"{L} {LAYER_NAME[L]} + 前一次探空", len(test)] + SUM[f"both_{L}_snd"]] for L in WIND_LAYERS], []))
    crow = []
    for k in ["prior"] + [f"both_{L}" for L in LAYERS]:
        for p in LEVELS:
            c_, lo, hi = wilson(R[k]["inside"][p].sum(), len(test))
            crow.append([k, f"{p:.2f}", f"{c_:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
    write_csv("s7_dev_calibration.csv", ["組合", "名目信賴水準", "實際涵蓋率", "Wilson95CI下", "Wilson95CI上"], crow)
    with open(out("s7", "s7_dev_estimates.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["組合", "資料層", "i", "s4軌跡編號", "真值沿航向_km", "真值橫向_km", "估計沿航向_km", "估計橫向_km",
                    "後驗沿航向1σ_km", "後驗橫向1σ_km", "真值的馬氏距離", "90%區域的馬氏距離門檻", "90%區域面積_km2",
                    *[f"真值在{p:.0%}區域內" for p in LEVELS], "估計誤差_km"])
        for k in ["prior"] + [c for c, _, _, _ in C]:
            r = R[k]
            for j, i in enumerate(test):
                mu = r["mu"][j] if np.ndim(r["mu"]) == 2 else r["mu"]
                Cm = r["C"][j] if np.ndim(r["C"]) == 3 else r["C"]
                qj = r["q"][j] if isinstance(r["q"], list) else r["q"]
                w.writerow([k, "未修正" if k == "prior" else k.split("_")[1], i, mc["runs"][i]["i"], f"{th_test[j,0]:.4f}", f"{th_test[j,1]:.4f}",
                            f"{mu[0]:.4f}", f"{mu[1]:.4f}", f"{np.sqrt(Cm[0,0]):.4f}", f"{np.sqrt(Cm[1,1]):.4f}",
                            f"{float(np.atleast_1d(r['m'])[j]):.4f}", f"{qj[EST_CRED]:.4f}", f"{r['area'][j]:.3f}",
                            *[int(r["inside"][p][j]) for p in LEVELS], f"{r['miss'][j]:.4f}"])
    print("已存資料 s7_dev_estimates.csv（各組合、各信賴水準的逐條結果）")
    # 特徵資料庫與真值的觀測特徵（近似貝氏計算實際比對的數值）
    for k, used, snd in [(s_, u_, False) for s_, _, u_ in STATION_SETS] + [("both_snd", tuple(EST_STATIONS), True)]:
        info = feature_info(used, snd)
        assert len(info) == FM_all[k][0].shape[1]
        cols = {"i": np.arange(N), "s4軌跡編號": np.array([r_["i"] for r_ in mc["runs"]]),
                "用途": np.where(np.isin(np.arange(N), test), 1, 0), "真值沿航向_km": TH_all[:, 0], "真值橫向_km": TH_all[:, 1]}
        save_columns(out("s7", f"s7_features_database_{k}.csv"), {**cols, **{f[0]: FM_all[k][0][:, j] for j, f in enumerate(info)}}, 9)
        save_columns(out("s7", f"s7_features_dev_truth_{k}.csv"), {"i": test, "s4軌跡編號": cols["s4軌跡編號"][test],
                     "真值沿航向_km": th_test[:, 0], "真值橫向_km": th_test[:, 1], **{f[0]: FM_test[k][0][:, j] for j, f in enumerate(info)}}, 9)
        with open(out("s7", f"s7_feature_windows_{k}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["特徵", "接收站", "種類", "取樣時刻τ_s", "量測窗起_s", "量測窗迄_s", "可用的第一個資料層"])
            for f in info:
                first = next((L for L in LAYERS if LAYER_T[L] >= f[5] - 1e-9), "—") if f[0] != "t1_s" else LAYERS[0]
                w.writerow([*f[:3], f"{f[3]:g}", f"{f[4]:g}", f"{f[5]:g}", first])
    print("已存資料 s7_features_database_*.csv、s7_features_dev_truth_*.csv、s7_feature_windows_*.csv")
    np.savez(out("s7", "s7_feature_database.npz"), test=test, db=db, th=TH_all, prior_area=prior_area,
             layer_keys=np.array(LAYERS), layer_t=np.array([LAYER_T[L] for L in LAYERS]),
             **{f"F_{k}": v[0] for k, v in FM_all.items()}, **{f"T_{k}": v[1] for k, v in FM_all.items()},
             **{f"scale_{c}": scale[c] for c in scale}, **{f"nacc_{c}": n_acc[c] for c in n_acc})
    print("已存資料 s7_feature_database.npz")

    print(f"\n【開發驗證：逐層加入資料（兩站）】{len(test)} 條真值；未修正 90% 面積 {prior_area:.0f} km²，1σ 沿航向 {sd_prior[0]:.1f}、橫向 {sd_prior[1]:.1f} km")
    print(f"  {'資料層':26s}{'涵蓋率':>8s}{'面積 km²':>10s}{'縮小倍數':>9s}{'誤差中位數':>10s}{'沿航向1σ':>9s}{'橫向1σ':>8s}")
    for row in lrows:
        print(f"  {row[0]:26s}{float(row[4]):8.3f}{float(row[7]):10.1f}{float(row[10]):9.1f}{float(row[11]):10.2f}"
              f"{float(row[17]):9.2f}{float(row[18]):8.2f}")
    print("【風場延伸分析】")
    for L in WIND_LAYERS:
        a, b = SUM[f"both_{L}"], SUM[f"both_{L}_snd"]
        print(f"  {L}：只用頻移 誤差 {float(a[7]):.2f} km、橫向 1σ {float(a[14]):.2f} km；加前一次探空 誤差 {float(b[7]):.2f} km、"
              f"橫向 1σ {float(b[14]):.2f} km、涵蓋率 {float(b[0]):.3f}")

    # ---- 4. 圖 ----
    xs = np.arange(len(LAYERS) + 1); lab = ["未修正"] + LAYERS
    keys = ["prior"] + [f"both_{L}" for L in LAYERS]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for c, (s, sn, _) in enumerate(STATION_SETS):
        kk = ["prior"] + [f"{s}_{L}" for L in LAYERS]
        V = np.array([[float(SUM[k][7]), float(SUM[k][8]), float(SUM[k][9])] for k in kk])
        ax[0].errorbar(xs + (c - 1) * 0.08, V[:, 0], yerr=[V[:, 0] - V[:, 1], V[:, 2] - V[:, 0]], fmt="o-", color=f"C{c}", capsize=3, ms=5, label=sn)
        A_ = np.array([[float(SUM[k][3]), float(SUM[k][4]), float(SUM[k][5])] for k in kk])
        ax[1].errorbar(xs + (c - 1) * 0.08, A_[:, 0], yerr=[A_[:, 0] - A_[:, 1], A_[:, 2] - A_[:, 0]], fmt="o-", color=f"C{c}", capsize=3, ms=5, label=sn)
    SD = np.array([[float(SUM[k][13]), float(SUM[k][14])] for k in keys])
    ax[2].plot(xs, SD[:, 0], "o-", color="C0", label="沿航向"); ax[2].plot(xs, SD[:, 1], "s-", color="C3", label="橫向")
    for a in ax:
        a.set_xticks(xs); a.set_xticklabels(lab); a.grid(alpha=0.3, which="both"); a.legend(fontsize=8)
        a.set_xlabel("資料層")
    for a in ax[:2]:
        a.set_yscale("log"); a.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_minor_formatter(NullFormatter())
    ax[0].set_ylabel("估計誤差中位數 (km)"); ax[0].set_title("(a) 估計誤差（誤差棒為 95% 信賴區間）")
    ax[1].set_ylabel(f"{EST_CRED:.0%} 區域面積中位數 (km²)"); ax[1].set_title(f"(b) {EST_CRED:.0%} 區域面積")
    ax[2].set_ylabel("後驗 1σ 中位數 (km)"); ax[2].set_yscale("log")
    ax[2].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5))); ax[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[2].yaxis.set_minor_formatter(NullFormatter()); ax[2].set_title("(c) 沿航向與橫向的不確定度（兩站）")
    fig.tight_layout(); fig.savefig(out("s7", "s7_dev_accuracy_by_layer.png"), dpi=130); print("已存圖 s7_dev_accuracy_by_layer.png")

    def ell(mu, Cm, q, n=200):
        w_, v_ = np.linalg.eigh(Cm); a = np.linspace(0, 2 * np.pi, n)
        P = v_ @ np.diag(q * np.sqrt(w_)) @ np.vstack([np.cos(a), np.sin(a)])
        return P[0] + mu[0], P[1] + mu[1]
    show_L = [LAYERS[0], LAYERS[1], LAYERS[-1]]
    j = int(np.argsort(R[f"both_{show_L[1]}"]["miss"])[len(test) // 2])   # 第一個非零資料層估計誤差為中位數的一條真值
    est = {L: estimate(S_te[f"both_{L}"][j], S_db[f"both_{L}"], th_db, scale[f"both_{L}"], n_acc[f"both_{L}"]) for L in show_L}
    ex0, ey0 = ell(est[show_L[0]][0], est[show_L[0]][1], est[show_L[0]][2][EST_CRED]); pad = 0.25 * max(np.ptp(ex0), np.ptp(ey0))
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.8), sharex=True, sharey=True)
    for a, L in zip(ax, show_L):
        mu, Cm, q, smp, wt = est[L]
        a.scatter(th_db[:, 0], th_db[:, 1], s=2, c="#c8c8c8", alpha=0.5, label="資料庫的全部落點（先驗）")
        a.scatter(smp[:, 0], smp[:, 1], s=4, c=wt, cmap="Blues", vmin=0, vmax=1, label="與量測相符的資料庫路徑落點（顏色越深越相符）")
        a.plot(*ell(R["prior"]["mu"], R["prior"]["C"], R["prior"]["q"][EST_CRED]), color="k", lw=1.2, ls="--", label="未修正 90% 區域")
        a.plot(*ell(mu, Cm, q[EST_CRED]), color="C3", lw=1.8, label="修正後 90% 區域")
        a.plot(*mu, "X", color="C3", ms=11, mec="w", mew=1.2, label="預測落點（相符路徑的加權平均）")
        a.plot(*th_test[j], "k*", ms=14, label="真值落點")
        a.set_xlim(ex0.min() - pad, ex0.max() + pad); a.set_ylim(ey0.min() - pad, ey0.max() + pad)
        a.set_xlabel("沿航向距離 (km)"); a.grid(alpha=0.3)
        a.set_title(f"({'abc'[show_L.index(L)]}) {L} {LAYER_NAME[L]}")
    ax[0].set_ylabel("橫向距離 (km)")
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=9, markerscale=1.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out("s7", "s7_dev_median_case.png"), dpi=130); print("已存圖 s7_dev_median_case.png")

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.plot([0.45, 1.0], [0.45, 1.0], color="k", lw=0.8, ls="--", label="理想校準")
    for c, k in enumerate(["prior"] + [f"both_{L}" for L in (LAYERS[1], LAYERS[len(LAYERS) // 2], LAYERS[-1])]):
        P = np.array([wilson(R[k]["inside"][p].sum(), len(test)) for p in LEVELS])
        ax.errorbar(np.array(LEVELS) + (c - 1.5) * 0.004, P[:, 0], yerr=[P[:, 0] - P[:, 1], P[:, 2] - P[:, 0]], fmt="o-",
                    ms=4, lw=1, capsize=2, color=f"C{c}", label="未修正" if k == "prior" else f"{k[5:]} {LAYER_NAME[k[5:]]}")
    ax.set_xlabel("名目信賴水準"); ax.set_ylabel("實際涵蓋率（誤差棒為 Wilson 95% 信賴區間）")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out("s7", "s7_dev_calibration.png"), dpi=130); print("已存圖 s7_dev_calibration.png")
    plt.show()
