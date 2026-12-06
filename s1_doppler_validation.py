# =====================================================================
# s1_doppler_validation.py —— 都卜勒頻移模型驗證（第一階段）
# =====================================================================
# 任務：以過去真實衛星過境時地面站實際收到的頻率，驗證 s5 所用的頻移模型。
#
# 【受驗證的頻移模型】一階都卜勒 f_d = −f0·Ṙ/c，位置以 config.EARTH_MODEL 的地球換算（與 s5_reentry_doppler.py 相同；v4 起為 WGS 84 橢球）
#   輸入：飛行器位置時間序列（緯度、經度、高度）、地面站位置、發射頻率 f0
#   (1) 經緯高 → 地固直角座標（geo.to_xyz；v4 起為 WGS 84 大地座標，v3 以前為半徑 RE 的正球體）
#   (2) 距離 R(t) = |飛行器位置 − 地面站位置|
#   (3) 距離變化率 Ṙ = dR/dt（np.gradient 中央差分，步長 1 s）
#   (4) 都卜勒頻移 f_d = −f0 · Ṙ / c
#   輸出：每一時刻的 f_d [Hz] 與仰角 [度]
#   與 s5 的差別只在 Ṙ 的求法：s5 有積分得到的速度 v，直接以 Ṙ = (r − r_站)·v / |r − r_站| 計算；
#   s1 只有位置序列，故以數值微分求 Ṙ。數值微分的截斷誤差另以步長 0.1 s 的結果比較，逐次過境輸出。
#
# 【驗證方法】對每一筆過去的過境觀測：
#   (1) 取得觀測資料（SatNOGS 公開資料庫）：地面站座標、觀測起訖時間、
#       衛星發射頻率、地面站當時使用的軌道資料（TLE）、頻譜瀑布圖
#   (2) 實測頻移：由瀑布圖讀出地面站實際收到的頻率，減去發射頻率
#   (3) 模型頻移：同一份 TLE 以 SGP4 推算衛星位置 → 代入上述頻移模型
#   (4) 誤差 = 實測 − 模型（扣除常數的發射機頻偏），逐筆計算 RMS
#   實測頻移的還原：瀑布圖中心為地面站的調諧頻率 f0 + f_tune(t)，訊號位置 r(t) = f_r(t) − [f0 + f_tune(t)]，
#   故 f_r(t) − f0 = f_tune(t) + r(t)（即「收到 − 發出」，f0 相減時消去）
#   (5) 統計全部觀測，作圖
#
# 【輸入】 config.py：C_LIGHT、MIN_ELEV_DEG、F_TX、GS_*（僅地圖標示）
#          網路：SatNOGS 觀測資料（首次執行下載至 s1_cache/，之後離線可用）
# 【輸出】（s1_doppler_validation_output/）
#          s1_measured_vs_model.png  每顆衛星一次過境：實測與模型比較
#          s1_error_statistics.png   全部觀測的誤差統計
#          s1_pass_errors.csv           每次過境一列：誤差 RMS、頻偏（Hz、ppm）、一次過境內的線性漂移、數值微分的截斷誤差、是否為代表過境、瀑布圖檔
#          s1_satellite_summary.csv    各衛星與全部觀測的誤差統計（過境數、天線數、地面站位置數、量測點數、誤差 RMS、量測點誤差標準差、
#                                      換算至 F_TX 的各統計量、數值微分截斷誤差的中位數與最大值）
#          s1_error_model.csv             精度報告：誤差 RMS、頻偏、漂移的分布（以相對值表示，可換算至任何發射頻率；供 s7 的量測誤差模型）
#          s1_measurement_points.csv      每個量測點一列：訊號相對調諧頻率 r(t)、地面站調諧頻移、實測與模型頻移、仰角、誤差
#                                          （扣常數頻偏、扣線性漂移）；上列統計的逐點資料
#          s1_station_summary.csv         各地面站位置的過境數與誤差 RMS 中位數
#          s1_representative_pass_curves.csv  各衛星代表過境（量測點最多者）的地面站調諧頻移與模型頻移（每 2 s）
#
# 執行： python s1_doppler_validation.py
# 說明文件：《專案記錄和專案內容》第 5 節
# =====================================================================
import os, json, time, urllib.request, urllib.error
from datetime import datetime, timedelta
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy.spatial import cKDTree
from skyfield.api import load, wgs84, EarthSatellite
from config import *
from geo import to_xyz

# ---------- 【需修改】 ----------
PERIOD_END = "2026-11-23T13:00:00Z"   # 驗證資料期間的結束時刻（UTC）；固定期間可確保結果可重現
DAYS = 10.0                           # 驗證資料期間長度 [天]
SATELLITES = {                        # 驗證用衛星（NORAD 編號: 名稱），皆有 UHF CW 信標
    27844: "CUTE-1",                  # 436.8358 MHz
    32791: "SEEDS",                   # 437.4857 MHz
    36122: "XIWANG-1",                # 435.791 MHz
    33499: "KKS-1",                   # 437.385 MHz
}
MAX_OBS_PER_SAT = 15                  # 每顆衛星最多採用幾筆觀測
MIN_MAX_ELEV = 30.0                   # 只採用最高仰角 ≥ 此值的過境 [度]
USE_ONLINE = True                     # False：只使用 s1_cache/ 內已下載的資料
# --------------------------------

CACHE = "s1_cache"
UA = {"User-Agent": "return-capsule-sim-edu/1.0"}
ts = load.timescale()
T_END = datetime.fromisoformat(PERIOD_END.replace("Z", "+00:00"))
T_START = T_END - timedelta(days=DAYS)


# =====================================================================
# 1. 受驗證的頻移模型（與 s5 track() 相同）
# =====================================================================
def doppler_model(t, lat, lon, alt, gs_lat, gs_lon, gs_alt, f0):
    """飛行器位置序列 → (頻移 f_d [Hz], 仰角 [度])。"""
    p = to_xyz(lat, lon, alt)                          # 飛行器位置
    g = to_xyz(gs_lat, gs_lon, gs_alt)                 # 地面站位置
    los = p - g
    rng = np.linalg.norm(los, axis=1)
    up = g / np.linalg.norm(g)
    elev = np.degrees(np.arcsin(los @ up / rng))
    rr = np.gradient(rng, t)                           # 距離變化率 [m/s]
    fd = -f0 * rr / C_LIGHT                            # 都卜勒頻移 [Hz]
    return fd, elev


# =====================================================================
# 2. 衛星位置：TLE + SGP4 → 緯度、經度、高度（模型的輸入）
# =====================================================================
def _times(t0_dt, secs):
    secs = np.asarray(secs, float)
    return ts.utc(t0_dt.year, t0_dt.month, t0_dt.day, t0_dt.hour, t0_dt.minute, t0_dt.second + secs)


def satellite_track(sat, t0_dt, secs):
    gp = wgs84.geographic_position_of(sat.at(_times(t0_dt, secs)))
    return gp.latitude.degrees, gp.longitude.degrees, gp.elevation.m


def model_doppler(sat, gs, t0_dt, t_eval, f0, step=1.0):
    """在 step 秒（預設 1 s）的格點上執行頻移模型（數值微分），再內插到量測時刻。"""
    grid = np.arange(np.floor(t_eval.min()) - 5, np.ceil(t_eval.max()) + 6, step)
    fd, elev = doppler_model(grid, *satellite_track(sat, t0_dt, grid), *gs, f0)
    return np.interp(t_eval, grid, fd), np.interp(t_eval, grid, elev)


# =====================================================================
# 3. 實測頻移
# =====================================================================
# SatNOGS 地面站收訊時，會依當時的 TLE 預測都卜勒並即時調整接收頻率，
# 因此瀑布圖上的訊號位置 r(t) = 實際接收頻率 − 地面站調諧頻率。
# 實際收到的頻移 = 地面站調諧的頻移（以同一份 TLE 重建）+ r(t)。
def station_tuning_doppler(sat, gs, t0_dt, secs, f0):
    """重建 SatNOGS 地面站收訊時所調諧的頻移（WGS84 地球、解析速度，與地面站軟體相同的算法）。"""
    station = wgs84.latlon(gs[0], gs[1], elevation_m=gs[2])
    topo = (sat - station).at(_times(t0_dt, secs))
    return -f0 * topo.frame_latlon_and_rates(station)[5].m_per_s / C_LIGHT


def measured_doppler(sat, gs, t0_dt, t_rel, r_hz, f0):
    return station_tuning_doppler(sat, gs, t0_dt, t_rel, f0) + r_hz


# ---------- 瀑布圖 → r(t) ----------
_LUT = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3]
_TREE = cKDTree(_LUT)
BIN_S = 5.0          # 每 5 秒平均成一點（提高訊雜比）
SEARCH_HZ = 6000     # 訊號應在中心 ±6 kHz 內（發射機頻偏 + 軌道誤差）
SNR_MIN = 6.0


def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]: j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def parse_waterfall(path, duration_s):
    """SatNOGS 瀑布圖 PNG → (相對時間 s, r(t) Hz)。讀取失敗或品質不足時丟出 ValueError。
    圖的格式：viridis 色階，橫軸 ±24 kHz，縱軸時間由下往上。
    做法：色階反查功率 → 找座標軸框與刻度 → 像素換算成 (時間, 頻率) → 每 5 秒找訊號峰值。"""
    img = mpimg.imread(path)[:, :, :3].astype(float)
    H, W, _ = img.shape
    dist, idx = _TREE.query(img.reshape(-1, 3), distance_upper_bound=0.05)
    dist, idx = dist.reshape(H, W), idx.reshape(H, W)
    vir = dist < 0.02
    cr = [r for r in _runs(vir.mean(0) > 0.8) if r[1] - r[0] > 300]
    if not cr: raise ValueError("找不到瀑布圖區域")
    cr = max(cr, key=lambda r: r[1] - r[0])
    rr_ = max(_runs(vir[:, cr[0]:cr[1]].mean(1) > 0.8), key=lambda r: r[1] - r[0])
    gray = img.mean(2); ym, xm = (rr_[0] + rr_[1]) // 2, (cr[0] + cr[1]) // 2
    xl = cr[0] - 4 + np.argmin(gray[ym, cr[0] - 4:cr[0] + 1]); xr = cr[1] - 1 + np.argmin(gray[ym, cr[1] - 1:cr[1] + 4])
    yt = rr_[0] - 4 + np.argmin(gray[rr_[0] - 4:rr_[0] + 1, xm]); yb = rr_[1] - 1 + np.argmin(gray[rr_[1] - 1:rr_[1] + 4, xm])
    # 頻率軸：刻度間距 / 軸寬 應為 10/48（±24 kHz 時刻度在 -20,-10,0,10,20）
    xt = [(a + b - 1) / 2 + xl + 1 for a, b in _runs(gray[yb + 2:yb + 6, xl + 1:xr].min(0) < 0.5)]
    if len(xt) < 3 or abs(np.diff(xt).mean() / (xr - xl) - 10 / 48) > 0.006:
        raise ValueError("頻率軸不是 ±24 kHz 格式")
    half_bw = 24000.0
    # 時間軸：刻度間距對應整數秒數，取與觀測時長最吻合者
    ytk = [(a + b - 1) / 2 + yt + 1 for a, b in _runs(gray[yt + 1:yb, xl - 5:xl - 1].min(1) < 0.5)]
    if len(ytk) < 2: raise ValueError("讀不到時間刻度")
    sp = np.diff(ytk).mean()
    cands = [(abs((yb - yt) * s / sp - duration_s), s / sp) for s in (10, 20, 25, 30, 50, 60, 100, 120, 200, 250, 300, 500)]
    err, s_per_px = min(cands)
    if err / duration_s > 0.1: raise ValueError("時間軸與觀測時長對不起來")
    # 功率矩陣（列 = 時間，由早到晚；欄 = 頻率）
    P = idx[yt + 1:yb, xl + 1:xr].astype(float)
    P[P >= 256] = np.nan; P /= 255.0
    P = P[::-1]
    t_row = (yb - np.arange(yt + 1, yb)[::-1]) * s_per_px
    f_col = (np.arange(xl + 1, xr) - (xl + xr) / 2) / (xr - xl) * 2 * half_bw
    keep = np.abs(f_col) <= 20000                       # 去除濾波器邊緣
    P, f_col = P[:, keep], f_col[keep]
    P = P - np.nanpercentile(P, 10, axis=0)             # 去除固定干擾（各頻率的底噪）
    P = P - np.nanmedian(P, axis=1)[:, None]            # 去除增益變化（各時刻的底噪）
    P = np.nan_to_num(P)
    nb = max(1, int(round(BIN_S / s_per_px)))
    nblk = P.shape[0] // nb
    B = P[:nblk * nb].reshape(nblk, nb, -1).mean(1)
    tb = t_row[:nblk * nb].reshape(nblk, nb).mean(1)
    df = f_col[1] - f_col[0]
    med = np.median(B, axis=1)
    sig = 1.4826 * np.median(np.abs(B - med[:, None]), axis=1) + 1e-9

    def peak(k, c, w):
        """第 k 個時間格，在頻率 c±w 內找峰值 → (頻率, 訊雜比)；以拋物線內插取次像素精度。"""
        win = np.where(np.abs(f_col - c) <= w)[0]
        win = win[(win > 0) & (win < len(f_col) - 1)]
        if len(win) == 0: return c, 0.0
        j = win[np.argmax(B[k, win])]
        y0, y1, y2 = B[k, j - 1], B[k, j], B[k, j + 1]
        den = y0 - 2 * y1 + y2
        frac = np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) if den < 0 else 0.0
        return f_col[j] + frac * df, (y1 - med[k]) / sig[k]

    # (a) 找目標訊號：已由地面站修正都卜勒的訊號，會長時間停留在同一頻率附近；
    #     其他未修正的衛星訊號是斜線，在單一頻率只短暫出現
    Z = (B - med[:, None]) / sig[:, None]
    det = (Z > 4) & (Z >= np.roll(Z, 1, axis=1)) & (Z >= np.roll(Z, -1, axis=1))
    prof = np.convolve(det.sum(0).astype(float), np.ones(3), mode="same")
    prof[np.abs(f_col) > SEARCH_HZ] = -1
    f_ref = f_col[np.argmax(prof)]
    if prof.max() < 6: raise ValueError("訊號太弱（沒有持續出現的訊號線）")
    first = [peak(k, f_ref, 300) for k in range(nblk)]
    k0 = int(np.argmax([s for _, s in first]))
    if first[k0][1] < SNR_MIN: raise ValueError("訊號太弱（找不到起點）")
    # (b) 由最強點向前、向後沿訊號線追蹤：下一點只能落在上一點附近
    acc = {k0: first[k0]}
    for step in (1, -1):
        c, t_last, k = first[k0][0], tb[k0], k0 + step
        while 0 <= k < nblk:
            w = min(150 + 3 * abs(tb[k] - t_last), 400)
            f_k, s_k = peak(k, c, w)
            if s_k >= SNR_MIN and abs(f_k - f_ref) <= 500:
                acc[k] = (f_k, s_k); c, t_last = f_k, tb[k]
            k += step
    ks = sorted(acc)
    t_o, f_o = tb[ks], np.array([acc[k][0] for k in ks])
    # (c) 局部斜率超過 4 Hz/s 的點屬於其他衛星的斜線，剔除
    for _ in range(2):
        if len(t_o) < 5: break
        slope = np.zeros(len(t_o))
        for i, t in enumerate(t_o):
            nb_ = np.abs(t_o - t) <= 30
            if nb_.sum() >= 4: slope[i] = np.polyfit(t_o[nb_], f_o[nb_], 1)[0]
        ok = np.abs(slope) <= 4.0
        t_o, f_o = t_o[ok], f_o[ok]
    # (d) 剔除與前後 ±30 秒中位數差距過大的單點
    if len(t_o) >= 5:
        loc = np.array([np.median(f_o[np.abs(t_o - t) <= 30]) for t in t_o])
        dev = f_o - loc
        ok = np.abs(dev) < max(4 * 1.4826 * np.median(np.abs(dev)), 150.0)
        t_o, f_o = t_o[ok], f_o[ok]
    # (e) 品質門檻（只依資料本身，不參考模型）
    if len(t_o) < 10 or t_o.max() - t_o.min() < 90:
        raise ValueError(f"訊號太弱（可用點 {len(t_o)}）")
    span = np.percentile(f_o, 95) - np.percentile(f_o, 5)
    if span > 1500:
        raise ValueError(f"訊號線擺動 {span:.0f} Hz，非目標訊號")
    return t_o, f_o


# ---------- SatNOGS 資料下載（含快取） ----------
def http_get(url, binary=False, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
                return (data if binary else data.decode()), r.headers.get("Link")
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 0) or 5 * (k + 1)
            if e.code in (429, 500, 502, 503, 504) and k < tries - 1 and wait <= 60:
                time.sleep(wait); continue
            if e.code == 429:
                raise RuntimeError(f"SatNOGS 限制下載頻率，要求等候 {wait // 60} 分鐘")
            raise
        except urllib.error.URLError:
            if k < tries - 1: time.sleep(5 * (k + 1)); continue
            raise


def fetch_observations(norad):
    """指定衛星在驗證期間內、標記為有訊號的觀測清單。期間固定，下載一次後即使用快取。"""
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    fn = os.path.join(CACHE, f"obs_{norad}_{T_START:%Y%m%dT%H%MZ}_{T_END:%Y%m%dT%H%MZ}.json")
    if not os.path.exists(fn) and USE_ONLINE:
        url = ("https://network.satnogs.org/api/observations/?format=json&waterfall_status=1"
               f"&norad_cat_id={norad}&start={T_START.strftime(fmt)}&end={T_END.strftime(fmt)}")
        allobs = []
        for _ in range(10):                                  # 分頁，每頁 25 筆
            txt, link = http_get(url); allobs += json.loads(txt); time.sleep(0.5)
            nxt = [p.split(";")[0].strip(" <>") for p in (link or "").split(",") if 'rel="next"' in p]
            if not nxt: break
            url = nxt[0]
        json.dump(allobs, open(fn, "w"))
    return json.load(open(fn)) if os.path.exists(fn) else []


def select_observations(obs):
    """只用 CW 信標、最高仰角 ≥ MIN_MAX_ELEV 的觀測；輪流從不同地面站挑選，避免集中於少數地點。"""
    ok = [o for o in obs if o.get("waterfall") and o.get("tle1") and o.get("tle2")
          and (o.get("max_altitude") or 0) >= MIN_MAX_ELEV and o.get("transmitter_mode") == "CW"]
    ok.sort(key=lambda o: -o["max_altitude"])
    by_st = {}
    for o in ok: by_st.setdefault(o["ground_station"], []).append(o)
    picked = []
    while len(picked) < MAX_OBS_PER_SAT and any(by_st.values()):
        for st in list(by_st):
            if by_st[st] and len(picked) < MAX_OBS_PER_SAT: picked.append(by_st[st].pop(0))
    return picked


def transmit_frequency(o):
    """地面站設定的接收中心頻率 = 衛星標稱發射頻率 f0。"""
    try:
        return float(json.loads(o["client_metadata"])["radio"]["parameters"]["rx-freq"])
    except Exception:
        return float(o["transmitter_downlink_low"])


def waterfall_file(o):
    fn = os.path.join(CACHE, f"wf_{o['id']}.png")
    if not os.path.exists(fn):
        if not USE_ONLINE: raise ValueError("離線且無快取")
        open(fn, "wb").write(http_get(o["waterfall"], binary=True)[0])
    return fn


def parse_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# =====================================================================
# 4. 主流程
# =====================================================================
if __name__ == "__main__":
    setup_plot()
    os.makedirs(CACHE, exist_ok=True)
    print(f"頻移模型驗證：SatNOGS 實測，{T_START:%Y-%m-%d %H:%M} ～ {T_END:%Y-%m-%d %H:%M} UTC")

    results, rejected = [], 0
    for norad, name in SATELLITES.items():
        try:
            obs = select_observations(fetch_observations(norad))
        except Exception as e:
            print(f"\n[{name}] 觀測清單取得失敗：{e}"); continue
        print(f"\n[{name}] {len(obs)} 筆觀測")
        for o in obs:
            t0 = parse_utc(o["start"])
            try:
                t_rel, r_hz = parse_waterfall(waterfall_file(o), (parse_utc(o["end"]) - t0).total_seconds())
            except Exception as e:
                rejected += 1
                print(f"   ✗ #{o['id']} {o['station_name'][:24]:24s} 不採用：{e}")
                continue
            sat = EarthSatellite(o["tle1"], o["tle2"], name, ts)
            gs = (o["station_lat"], o["station_lng"], o["station_alt"] or 0.0)
            f0 = transmit_frequency(o)
            fd_meas = measured_doppler(sat, gs, t0, t_rel, r_hz, f0)     # 實測
            fd_mod, elev = model_doppler(sat, gs, t0, t_rel, f0)          # 模型
            nd_err = np.abs(fd_mod - model_doppler(sat, gs, t0, t_rel, f0, step=0.1)[0]).max()   # 數值微分的截斷誤差
            e = fd_meas - fd_mod
            offset = e.mean()                                             # 發射機頻偏（常數）
            err = e - offset
            drift, _ = np.polyfit(t_rel - t_rel.mean(), e, 1)             # 頻偏在一次過境內的線性漂移 [Hz/s]
            err_lin = e - np.polyval(np.polyfit(t_rel - t_rel.mean(), e, 1), t_rel - t_rel.mean())
            rec = dict(id=o["id"], sat=name, station=o["station_name"], gs=gs, t0=t0,
                       max_elev=o["max_altitude"], f0=f0, satobj=sat, t=t_rel,
                       fd_meas=fd_meas - offset, err=err, rms=np.sqrt(np.mean(err ** 2)),
                       offset=offset, drift=drift, rms_lin=np.sqrt(np.mean(err_lin ** 2)), nd_err=nd_err,
                       duration=(parse_utc(o["end"]) - t0).total_seconds(),
                       r=r_hz, tune=fd_meas - r_hz, raw=fd_meas, model=fd_mod, elev=elev, err_lin=err_lin, wf=waterfall_file(o))
            results.append(rec)
            print(f"   ✓ #{o['id']} {o['station_name'][:24]:24s} 仰角 {o['max_altitude']:4.0f}°  "
                  f"{len(t_rel):3d} 點  誤差 RMS {rec['rms']:6.1f} Hz")

    if not results:
        raise SystemExit("\n沒有可用的實測資料（請檢查網路，或調低 MIN_MAX_ELEV、調高 MAX_OBS_PER_SAT）")

    # ---------- 5. 統計 ----------
    rms = np.array([r["rms"] for r in results])
    pts = np.concatenate([r["err"] for r in results])
    f0_typ = np.median([r["f0"] for r in results])
    locs = {(round(r["gs"][0], 2), round(r["gs"][1], 2)) for r in results}
    print("\n" + "=" * 70); print("驗證結果"); print("=" * 70)
    print(f"採用 {len(results)} 次過境（{len({r['station'] for r in results})} 支天線、{len(locs)} 個地點、"
          f"{len({r['sat'] for r in results})} 顆衛星、{len(pts)} 個量測點），不採用 {rejected} 筆")
    print(f"每次過境誤差 RMS：中位數 {np.median(rms):.1f} Hz，95 百分位 {np.percentile(rms, 95):.1f} Hz，最大 {rms.max():.1f} Hz")
    print(f"全部量測點誤差標準差：{pts.std():.1f} Hz（相當於距離變化率 {pts.std() * C_LIGHT / f0_typ:.1f} m/s）")
    print(f"\n{'衛星':10s}{'過境數':>6s}{'RMS 中位數 (Hz)':>18s}{'RMS 最大 (Hz)':>16s}")
    for nm in SATELLITES.values():
        v = [r["rms"] for r in results if r["sat"] == nm]
        if v: print(f"{nm:10s}{len(v):>6d}{np.median(v):>18.1f}{max(v):>16.1f}")
    k = F_TX / f0_typ
    print(f"\n換算至 s5 發射頻率 F_TX = {F_TX/1e9:.2f} GHz（誤差與頻率成正比，×{k:.2f}）：")
    print(f"  每次過境誤差 RMS 中位數 {np.median(rms)*k:.0f} Hz，95 百分位 {np.percentile(rms, 95)*k:.0f} Hz")
    import csv
    srows = []
    for nm in list(SATELLITES.values()) + ["全部"]:
        R_ = [r for r in results if nm == "全部" or r["sat"] == nm]
        if not R_:
            continue
        v = np.array([r["rms"] for r in R_]); p_ = np.concatenate([r["err"] for r in R_])
        f0m = np.median([r["f0"] for r in R_]); kk = F_TX / f0m; nd_ = np.array([r["nd_err"] for r in R_])
        srows.append([nm, len(R_), len({r["station"] for r in R_}), len(p_), f"{np.median(v):.2f}", f"{np.percentile(v, 95):.2f}",
                      f"{v.max():.2f}", f"{p_.std():.2f}", f"{f0m:.0f}",
                      f"{np.median(v / np.array([r['f0'] for r in R_])) * F_TX:.1f}",
                      len({(round(r["gs"][0], 2), round(r["gs"][1], 2)) for r in R_}), f"{kk:.4f}",
                      f"{np.median(v) * kk:.1f}", f"{np.percentile(v, 95) * kk:.1f}", f"{v.max() * kk:.1f}", f"{p_.std() * kk:.1f}",
                      f"{np.median(nd_):.4f}", f"{nd_.max():.4f}"])
    with open(out("s1", "s1_satellite_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["衛星", "過境數", "天線數", "量測點數", "每次過境誤差RMS中位數_Hz", "RMS_95百分位_Hz", "RMS最大_Hz",
                    "全部量測點誤差標準差_Hz", "發射頻率中位數_Hz", "RMS中位數換算至F_TX_Hz",
                    "地面站位置數", "換算倍數F_TX÷發射頻率中位數", "RMS中位數×換算倍數_Hz", "RMS_95百分位×換算倍數_Hz",
                    "RMS最大×換算倍數_Hz", "量測點誤差標準差×換算倍數_Hz", "數值微分截斷誤差中位數_Hz", "數值微分截斷誤差最大_Hz"])
        w.writerows(srows)
    print(f"已存資料 s1_satellite_summary.csv（不採用 {rejected} 筆）")

    # ---------- 精度報告：每次過境的誤差、頻偏與漂移（相對值 ppm 可換算至任何發射頻率） ----------
    with open(out("s1", "s1_pass_errors.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["observation_id", "衛星", "地面站", "緯度_deg", "經度_deg", "觀測開始_UTC", "最高仰角_deg", "發射頻率_Hz",
                    "量測點數", "時長_s", "誤差RMS_扣常數頻偏_Hz", "誤差RMS_扣線性漂移_Hz", "頻偏_Hz", "頻偏_ppm", "漂移_Hzps", "漂移_ppb_per_s",
                    "數值微分截斷誤差最大_Hz", "該衛星的代表過境（量測點最多者）", "瀑布圖檔"])
        rep_ids = {max([r for r in results if r["sat"] == nm], key=lambda r: len(r["t"]))["id"] for nm in {r["sat"] for r in results}}
        for r in results:
            w.writerow([r["id"], r["sat"], r["station"], f"{r['gs'][0]:.4f}", f"{r['gs'][1]:.4f}", f"{r['t0']:%Y-%m-%dT%H:%M:%S}",
                        f"{r['max_elev']:.1f}", f"{r['f0']:.0f}", len(r["t"]), f"{r['duration']:.0f}", f"{r['rms']:.3f}",
                        f"{r['rms_lin']:.3f}", f"{r['offset']:.2f}", f"{r['offset']/r['f0']*1e6:.4f}", f"{r['drift']:.5f}",
                        f"{r['drift']/r['f0']*1e9:.5f}", f"{r['nd_err']:.4f}", int(r["id"] in rep_ids), os.path.relpath(r["wf"])])
    ppm = np.array([r["offset"] / r["f0"] * 1e6 for r in results]); ppb = np.array([r["drift"] / r["f0"] * 1e9 for r in results])
    rel = np.array([r["rms"] / r["f0"] * 1e9 for r in results]); rel_l = np.array([r["rms_lin"] / r["f0"] * 1e9 for r in results])
    q = lambda x: [f"{np.median(x):.4g}", f"{np.percentile(x, 5):.4g}", f"{np.percentile(x, 95):.4g}", f"{x.std():.4g}"]
    with open(out("s1", "s1_error_model.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["項目", "單位", "中位數", "5百分位", "95百分位", "標準差", "換算至F_TX中位數_Hz", "說明", "換算至F_TX標準差_Hz"])
        for name, unit, x, note in [("誤差RMS（扣常數頻偏）", "ppb", rel, "頻移模型誤差，相對發射頻率"),
                                    ("誤差RMS（扣線性漂移）", "ppb", rel_l, "扣除頻偏與一次過境內的線性漂移後"),
                                    ("頻偏", "ppm", ppm, "發射機與接收機振盪器頻偏之和"),
                                    ("|頻偏|", "ppm", np.abs(ppm), "同上，絕對值"),
                                    ("漂移", "ppb/s", ppb, "一次過境內頻偏的線性變化率")]:
            k = 1e-9 if unit.startswith("ppb") else 1e-6
            w.writerow([name, unit, *q(x), f"{np.median(x)*k*F_TX:.4g}", note, f"{x.std()*k*F_TX:.4g}"])
    print(f"頻偏：|頻偏| 中位數 {np.median(np.abs(ppm)):.2f} ppm（95 百分位 {np.percentile(np.abs(ppm), 95):.2f} ppm）；"
          f"漂移標準差 {ppb.std():.3f} ppb/s")
    nd = np.array([r["nd_err"] for r in results])
    print(f"數值微分（步長 1 s 與 0.1 s 之差）：每次過境最大值的中位數 {np.median(nd):.3f} Hz，全部最大 {nd.max():.3f} Hz")
    print("已存資料 s1_pass_errors.csv、s1_error_model.csv")
    with open(out("s1", "s1_measurement_points.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["observation_id", "衛星", "觀測開始後_s", "訊號相對調諧頻率r_Hz", "地面站調諧頻移_Hz", "實測頻移_Hz", "模型頻移_Hz",
                    "仰角_deg", "實測−模型_Hz", "誤差_扣常數頻偏_Hz", "誤差_扣線性漂移_Hz"])
        for r in results:
            for k in range(len(r["t"])):
                w.writerow([r["id"], r["sat"], f"{r['t'][k]:.6f}", *[f"{x:.6f}" for x in (r["r"][k], r["tune"][k], r["raw"][k], r["model"][k],
                            r["elev"][k], r["raw"][k] - r["model"][k], r["err"][k], r["err_lin"][k])]])
    st_ = {}
    for r in results:
        st_.setdefault((round(r["gs"][0], 2), round(r["gs"][1], 2)), []).append(r)
    with open(out("s1", "s1_station_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["緯度_deg", "經度_deg", "地面站名稱", "過境數", "每次過境誤差RMS中位數_Hz"])
        for (la, lo), R_ in st_.items():                  # 依各站第一次出現的順序（論文圖 4.9 的繪製順序）
            w.writerow([la, lo, "、".join(sorted({r["station"] for r in R_})), len(R_), f"{np.median([r['rms'] for r in R_]):.6f}"])
    with open(out("s1", "s1_representative_pass_curves.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["observation_id", "衛星", "曲線", "觀測開始後_s", "頻移_Hz"])
        for r in results:
            if r["id"] not in rep_ids:
                continue
            tg = np.arange(r["t"].min(), r["t"].max() + 1, 2.0)                   # 地面站調諧頻移（每 2 s）
            for t_, y_ in zip(tg, station_tuning_doppler(r["satobj"], r["gs"], r["t0"], tg, r["f0"])):
                w.writerow([r["id"], r["sat"], "地面站調諧頻移", f"{t_:.6f}", f"{y_:.6f}"])
            tg = np.arange(r["t"].min() - 30, r["t"].max() + 30, 2.0)             # 模型頻移（量測範圍前後各 30 s，每 2 s）
            for t_, y_ in zip(tg, model_doppler(r["satobj"], r["gs"], r["t0"], tg, r["f0"])[0]):
                w.writerow([r["id"], r["sat"], "模型頻移", f"{t_:.6f}", f"{y_:.6f}"])
    print("已存資料 s1_measurement_points.csv、s1_station_summary.csv、s1_representative_pass_curves.csv")

    # ---------- 6. 圖：每顆衛星一次過境（取量測點最多者） ----------
    pick = []
    for nm in SATELLITES.values():
        c = [r for r in results if r["sat"] == nm]
        if c: pick.append(max(c, key=lambda r: len(r["t"])))
    fig, axs = plt.subplots(2, len(pick), figsize=(4.3 * len(pick), 7.2), squeeze=False, sharex="col",
                            gridspec_kw=dict(height_ratios=[2, 1]))
    for j, r in enumerate(pick):
        a1, a2 = axs[0, j], axs[1, j]
        tg = np.arange(r["t"].min() - 30, r["t"].max() + 30, 2.0)
        fd_g, _ = model_doppler(r["satobj"], r["gs"], r["t0"], tg, r["f0"])
        a1.plot(tg / 60, fd_g / 1e3, color="C0", lw=1.4, label="模型")
        a1.plot(r["t"] / 60, r["fd_meas"] / 1e3, "k.", ms=4, label="實測")
        a2.plot(r["t"] / 60, r["err"], ".-", color="C3", ms=3, lw=0.7)
        a2.axhline(0, c="gray", lw=0.6)
        a1.set_title(f"{r['sat']}｜{r['station'][:20]}\n{r['t0']:%Y-%m-%d %H:%M} UTC｜最高仰角 {r['max_elev']:.0f}°", fontsize=9)
        a2.set_title(f"誤差 RMS {r['rms']:.1f} Hz", fontsize=8, loc="right")
        a2.set_xlabel("觀測開始後 (分鐘)")
        if j == 0:
            a1.set_ylabel("都卜勒頻移 (kHz)"); a2.set_ylabel("實測 − 模型 (Hz)")
        a1.legend(fontsize=8, loc="upper right"); a1.grid(alpha=0.3); a2.grid(alpha=0.3)
    fig.suptitle("都卜勒頻移：模型與實測比較")
    fig.tight_layout(); fig.savefig(out("s1", "s1_measured_vs_model.png"), dpi=130); plt.close(fig)
    print("\n已存圖 s1_measured_vs_model.png")

    # ---------- 6. 圖：統計 ----------
    fig = plt.figure(figsize=(14, 9.5))
    gs_ = fig.add_gridspec(2, 2)
    names = [nm for nm in SATELLITES.values() if any(r["sat"] == nm for r in results)]
    jit = np.random.default_rng(0)
    ax = fig.add_subplot(gs_[0, 0])                                   # (a) 各衛星每次過境 RMS
    for i, nm in enumerate(names):
        v = np.array([r["rms"] for r in results if r["sat"] == nm])
        ax.scatter(i + jit.uniform(-0.15, 0.15, len(v)), v, s=18, color=f"C{i}", alpha=0.8)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_yscale("log"); ax.set_ylabel("誤差 RMS (Hz)"); ax.set_title("(a) 各衛星每次過境誤差 RMS")
    ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs_[0, 1])                                   # (b) 累積分布
    v = np.sort(rms); p95 = np.percentile(rms, 95)
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color="C0", lw=2)
    ax.axhline(0.95, color="gray", ls="--", lw=0.8); ax.axvline(p95, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("誤差 RMS (Hz)"); ax.set_ylabel("累積比例")
    ax.set_title(f"(b) 誤差 RMS 累積分布（中位數 {np.median(rms):.1f} Hz，95% ≤ {p95:.1f} Hz）")
    ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs_[1, 0])                                   # (c) 全部量測點
    lim = np.percentile(np.abs(pts), 99)
    ax.hist(pts, bins=np.linspace(-lim, lim, 61), color="C0", alpha=0.8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("實測 − 模型 (Hz)"); ax.set_ylabel("量測點數")
    ax.set_title(f"(c) 全部量測點誤差分布（n = {len(pts)}，σ = {pts.std():.1f} Hz）")
    ax.grid(alpha=0.3)
    try:                                                              # (d) 地面站分布
        import cartopy.crs as ccrs
        ax = fig.add_subplot(gs_[1, 1], projection=ccrs.PlateCarree()); ax.set_global()
        ax.coastlines(lw=0.5); kw = dict(transform=ccrs.PlateCarree())
    except Exception:
        ax = fig.add_subplot(gs_[1, 1]); ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); kw = {}
        ax.set_xlabel("經度 (度)"); ax.set_ylabel("緯度 (度)"); ax.grid(alpha=0.3)
    st = {}
    for r in results: st.setdefault((round(r["gs"][1], 2), round(r["gs"][0], 2)), []).append(r["rms"])
    med = np.array([np.median(x) for x in st.values()]); cnt = np.array([len(x) for x in st.values()])
    sc = ax.scatter([q[0] for q in st], [q[1] for q in st], c=med, s=20 + 15 * cnt, cmap="viridis",
                    edgecolor="k", lw=0.5, zorder=3,
                    norm=matplotlib.colors.LogNorm(vmin=max(med.min(), 1), vmax=max(med.max(), 2)), **kw)
    ax.plot(GS_LON, GS_LAT, "r*", ms=12, zorder=4, **kw)
    ax.text(GS_LON + 5, GS_LAT - 8, GS_NAME, color="r", fontsize=9, **kw)
    plt.colorbar(sc, ax=ax, shrink=0.65, label="誤差 RMS 中位數 (Hz)")
    ax.set_title(f"(d) 實測地面站（{len(locs)} 個地點）")
    t_first = min(r["t0"] for r in results); t_last = max(r["t0"] for r in results)
    fig.suptitle(f"都卜勒頻移模型驗證｜SatNOGS 實測 {len(results)} 次過境｜"
                 f"{t_first:%Y-%m-%d} ～ {t_last:%Y-%m-%d}｜約 {f0_typ/1e6:.0f} MHz", fontsize=13)
    fig.tight_layout(); fig.savefig(out("s1", "s1_error_statistics.png"), dpi=120); plt.close(fig)
    print("已存圖 s1_error_statistics.png")
