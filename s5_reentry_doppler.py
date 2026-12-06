# =====================================================================
# s5_reentry_doppler.py —— 再入段的頻移、鏈路與黑障後重新收到訊號（第二階段）
# ---------------------------------------------------------------------
# 任務：對 s4 的每一條軌跡，同時計算各接收站（config 的 RX_STATIONS：中央大學 NCU、在預定落點待命的回收船 SHIP）
#   所見的仰角、都卜勒頻移、頻移變化率與載波雜訊密度比 C/N0，求黑障結束後各站「重新收到訊號」的時刻與頻率，
#   統計各站接收機的搜尋範圍（頻率、時間窗）。
# 【頻移】f_d = −F_TX·Ṙ/c，Ṙ = (r − r_站)·v / |r − r_站|（地固座標的位置、速度直接計算，不用數值微分）；
#         模型已由 s1 以實測資料驗證。頻移變化率以數值微分求得。
# 【鏈路】C/N0 = EIRP − 自由空間損失 − 極化損失 − 大氣損失 + G/T + 228.6 [dB-Hz]
#         EIRP = 10·log10(TX_POWER_W) + TX_ANT_GAIN_DBI − TX_LINE_LOSS_DB；自由空間損失 = 20·log10(4πRf/c)
# 【擷取】以 FFT 頻格偵測載波：同調積分時間 T = min(ACQ_TC_MAX, 1/√|ḟ|)（頻移在 T 內的變化不超過一個頻格），
#         所需單頻格訊雜比由 Albersheim 公式（偵測機率 ACQ_PD、誤警率 ACQ_PFA）求得，所需 C/N0 = 所需訊雜比 − 10·log10(T)
# 【可收到】仰角 ≥ 該站的最低仰角（NCU：MIN_ELEV_DEG = 5°，地形遮蔽；回收船：不設，SHIP_MIN_ELEV_DEG = None）、
#           在無線電地平線內（大圓距離 ≤ √(2kR·h_站) + √(2kR·h_艙)，k = RADIO_K_FACTOR：海上平台受天線高度與地球曲率限制）、
#           不在黑障內、C/N0 ≥ 所需 C/N0、尚未濺落
# 【重新收到】黑障結束後第一個可收到的時刻（黑障結束當下即可收到者，取黑障結束時刻）
# 【搜尋範圍】重新收到時頻移的 SEARCH_COVERAGE 範圍 × SEARCH_MARGIN；單向模式下發射機振盪器的頻率誤差也會使訊號偏離，
#           另列兩端各加 TX_FREQ_TOL_PPM·F_TX 的寬度 [CCSDS 401.0-B-32, 2.3.3A]
# 【時間基準】自標稱離軌點火指令時刻起算（文件 2.4 節第 6 條）
# 輸入：s4 的 s4_mc_trajectories.pkl；config.py 的 F_TX、RX_STATIONS、TX_*、POL_LOSS_DB、ATM_LOSS_DB、ACQ_*、MIN_ELEV_DEG、
#       SHIP_MIN_ELEV_DEG、RADIO_K_FACTOR
# 輸出（s5_reentry_doppler_output/）：
#   s5_doppler_database.pkl     頻移資料庫：每條軌跡、每個時刻（s4 的儲存格點）、每個接收站的頻移、C/N0 與可收到旗標
#                               （頻移不論可否收到都計算；可收到旗標供驗證時決定真值有哪些量測），供 s7、s8
#   s5_blackout_exit_summary.csv         黑障結束時刻、高度、速度與減速傘、主傘展開、濺落時刻的統計（最小、99.73% 範圍與其寬度、中位數、最大、1σ）
#   s5_visibility.csv           各站可觀測性：重新收到比例、可追蹤時間、失去訊號時的高度與原因、追蹤至濺落的比例
#   s5_blackout_exit_per_trajectory.csv        每條軌跡一列：黑障結束時的飛行狀態，及各站的仰角、距離、頻移、C/N0、重新收到的時刻與頻移；
#                               黑障後可追蹤時間、失去訊號時的高度與原因、主傘展開前的最大頻移變化率、最低 C/N0 與鏈路餘裕、
#                               各鏈路偏移下的重新收到延遲（s5_visibility、s5_receiver_search_range、s5_link_sensitivity 的逐條資料）
#   s5_receiver_search_range.csv         精度報告：各站黑障後可收到的比例、頻移範圍（含自助法抽樣誤差）、搜尋中心與寬度
#                               （只含頻移，及另加發射機頻率容許誤差）、時間窗、
#                               最大頻移變化率、最低 C/N0 與鏈路餘裕
#   s5_link_budget.csv          各站鏈路預算（逐項列出數值與來源；設計假設者標明）
#   s5_link_sensitivity.csv     鏈路敏感度：設計假設整體偏移 ΔdB 時，各站黑障後可收到的比例與延遲
#   s5_nominal_blackout_sensitivity.csv 標稱軌跡在不同發射頻率、不同固定黑障結束高度下的黑障結束狀態與各站頻移
#   s5_nominal_stagnation.csv   標稱軌跡上的駐點溫度、壓力與電子密度
#   s5_blackout_boundary.csv    速度–高度格點上的駐點電子密度與各頻率的 ln(n_e/n_c)（= 0 為黑障邊界）
#   s5_nominal_doppler.csv      標稱軌跡在各接收站的距離、頻移與仰角（逐點）
#   timeseries/traj_<i>.csv     （EXPORT_TIMESERIES）每條軌跡、每個接收站的逐點資料：距離、距離變化率、頻移、頻移變化率、仰角、
#                               C/N0、所需 C/N0、是否在無線電地平線內、是否可收到（時刻與 s4 的逐點資料相同）
#   s5_doppler_and_elevation.png      各站的頻移與仰角歷程（黑障結束前後）
#   s5_reacquisition_distributions.png        各站重新收到時的頻移、黑障結束當下的仰角、重新收到時的 C/N0
#   函式 stations()、track()：供 s7、s8 呼叫
# 說明文件：《專案記錄和專案內容》第 3.8 節
# =====================================================================
import csv, os, pickle
import numpy as np
from config import *
from geo import to_xyz, ecef_to_llh, enu_basis
from plasma import ln_ne_ratio

# ---------- 【需修改】 ----------
SEARCH_COVERAGE = 0.9973  # 搜尋範圍要涵蓋的機率（0.9973 相當於常態分布的 ±3σ）；兩端各留 (1 − 值)/2
SEARCH_MARGIN = 1.2       # 搜尋範圍的安全係數（在統計範圍外再多留 20%）
TX_TOL_HZ = TX_FREQ_TOL_PPM * 1e-6 * F_TX   # 發射機頻率容許誤差 [Hz]：單向模式下搜尋範圍兩端各再加此值 [CCSDS 401.0-B-32, 2.3.3A]
N_BOOT = 500              # 以自助法（bootstrap）估計範圍邊界的抽樣不確定度
LINK_SHIFTS_DB = [-30, -20, -10, 0, 10]   # 鏈路敏感度：設計假設整體偏移量 [dB]
# --------------------------------
K_BOLTZ_DB = 228.6        # −10·log10(波茲曼常數) [dB(W/K/Hz)]


def stations():
    """接收站清單：名稱、緯度、經度、高度、G/T、最低仰角、地固座標位置與天頂方向。"""
    out_ = []
    for name, lat, lon, alt, gt, mask in RX_STATIONS:
        g = to_xyz(lat, lon, alt)
        out_.append(dict(name=name, lat=lat, lon=lon, alt=alt, gt=gt, mask=-90.0 if mask is None else mask, g=g,
                         up=enu_basis(lat, lon)[2]))                     # 天頂：橢球法線（正球體即徑向）
    return out_


def horizon_ok(r, st):
    """返回艙是否在接收站的無線電地平線內（等效地球半徑 k·RE；返回艙高度為大地高度，地面距離以球面近似）。"""
    r = np.asarray(r, float)
    rn = np.linalg.norm(r, axis=-1)
    gu = st["g"] / np.linalg.norm(st["g"])
    ang = np.arccos(np.clip(np.sum(r * gu, axis=-1) / rn, -1, 1))
    h = ecef_to_llh(r)[2]
    k = RADIO_K_FACTOR * RE
    return RE * ang <= np.sqrt(2 * k * max(st["alt"], 0.0)) + np.sqrt(2 * k * np.maximum(h, 0.0))


def snr_required(pd=ACQ_PD, pfa=ACQ_PFA):
    """Albersheim 公式（單次觀測）：偵測機率 pd、誤警率 pfa 所需訊雜比 [dB]。"""
    A, B = np.log(0.62 / pfa), np.log(pd / (1 - pd))
    return (6.2 + 4.54 / np.sqrt(1.44)) * np.log10(A + 0.12 * A * B + 1.7 * B)


SNR_REQ = snr_required()
EIRP_DBW = 10 * np.log10(TX_POWER_W) + TX_ANT_GAIN_DBI - TX_LINE_LOSS_DB


def fspl_db(R, f=F_TX):
    return 20 * np.log10(4 * np.pi * np.maximum(R, 1.0) * f / C_LIGHT)


def cn0(R, gt, shift=0.0):
    """載波雜訊密度比 [dB-Hz]；shift 為設計假設的整體偏移（敏感度分析用）。"""
    return EIRP_DBW - fspl_db(R) - POL_LOSS_DB - ATM_LOSS_DB + gt + K_BOLTZ_DB + shift


def cn0_required(fd_rate):
    """擷取所需 C/N0 [dB-Hz]：同調積分時間受頻移變化率限制。"""
    tc = np.minimum(ACQ_TC_MAX, 1.0 / np.sqrt(np.maximum(np.abs(fd_rate), 1e-12)))
    return SNR_REQ - 10 * np.log10(tc)


def geometry(r, v, st):
    """位置、速度（地固座標，n × 3 或 3）→ 距離、距離變化率、頻移、仰角。"""
    los = np.asarray(r, float) - st["g"]
    R = np.linalg.norm(los, axis=-1)
    rr = np.sum(los * np.asarray(v, float), axis=-1) / R
    return R, rr, -F_TX * rr / C_LIGHT, np.degrees(np.arcsin(np.sum(los * st["up"], axis=-1) / R))


def track(run, st, shift=0.0):
    """單一條軌跡在接收站 st 所見的仰角、頻移、頻移變化率、C/N0 與可收到旗標。"""
    t = run["t"]
    R, rr, fd, elev = geometry(run["r"], run["v"], st)
    rate = np.gradient(fd, t)
    c, creq = cn0(R, st["gt"], shift), cn0_required(rate)
    bo = (t >= run["t_bo0"]) & (t <= run["t_bo1"])
    hz = horizon_ok(run["r"], st)
    return dict(t=t, range=R, range_rate=rr, fd=fd, fd_rate=rate, elev=elev, cn0=c, cn0_req=creq, horizon=hz,
                visible=(elev >= st["mask"]) & hz & ~bo & (c >= creq) & (t <= run["t_land"]))


def _exit(run):
    """黑障結束的時刻與狀態；沒有黑障時（例如改用較低頻率以外的設定）以再入介面為起點。"""
    if np.isfinite(run["t_bo1"]):
        return run["t_bo1"], np.asarray(run["r_exit"], float), np.asarray(run["v_exit"], float)
    return float(run["t"][0]), np.asarray(run["r"][0], float), np.asarray(run["v"][0], float)


def reacquire(run, d, st, shift=0.0):
    """黑障結束後第一個可收到的時刻與當時的狀態；收不到回傳 None。"""
    tx, r_x, v_x = _exit(run)
    R, rr, fd, el = geometry(r_x, v_x, st)
    rate_x = float(np.interp(tx, d["t"], d["fd_rate"]))
    c_x = float(cn0(R, st["gt"], shift))
    if el >= st["mask"] and c_x >= cn0_required(rate_x) and bool(horizon_ok(r_x, st)):
        return dict(t=tx, elev=float(el), fd=float(fd), rate=rate_x, cn0=c_x)
    t = d["t"]
    k = np.where((t > tx) & d["visible"])[0]
    if not k.size:
        return None
    k = k[0]
    tr = t[k]
    if t[k - 1] > tx and d["elev"][k - 1] < st["mask"] <= d["elev"][k]:       # 仰角升過遮蔽角：內插
        a, b = d["elev"][k - 1], d["elev"][k]
        tr = t[k - 1] + (st["mask"] - a) / (b - a) * (t[k] - t[k - 1])
    at = lambda y: float(np.interp(tr, t, y))
    return dict(t=tr, elev=at(d["elev"]), fd=at(d["fd"]), rate=at(d["fd_rate"]), cn0=at(d["cn0"]))


def exit_state(run):
    """黑障結束當下的飛行狀態（取自 s3 連續解）。"""
    tx, r, v = _exit(run)
    lat, lon, h = ecef_to_llh(r)
    e, n, u = enu_basis(lat, lon)
    sp = np.linalg.norm(v)
    return dict(t_exit_s=tx, alt_km=h / 1e3, speed_mps=sp, fpa_deg=np.degrees(np.arcsin(v @ u / sp)),
                heading_deg=np.degrees(np.arctan2(v @ e, v @ n)) % 360, lat_deg=float(lat), lon_deg=float(lon))


def band(x, rng):
    q = [(1 - SEARCH_COVERAGE) / 2 * 100, (1 + SEARCH_COVERAGE) / 2 * 100]
    lo, hi = np.percentile(x, q)
    B = np.array([np.percentile(rng.choice(x, x.size), q) for _ in range(N_BOOT)])
    return lo, hi, B.std(0).max()


def write_csv(name, header, rows):
    with open(out("s5", name), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    print("已存資料", name)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    setup_plot()
    mc = pickle.load(open(out("s4", "s4_mc_trajectories.pkl"), "rb"))
    runs, P = mc["runs"], mc["params"]
    ST = stations()
    names = [s["name"] for s in ST]
    print(f"發射頻率 {F_TX/1e9:.2f} GHz，EIRP {EIRP_DBW:.1f} dBW；擷取所需訊雜比 {SNR_REQ:.2f} dB（P_d {ACQ_PD}、P_fa {ACQ_PFA:g}）；"
          f"無線電地平線 k = {RADIO_K_FACTOR:.3f}；軌跡 {len(runs)} 條")
    for s in ST:
        mk = f"最低仰角 {s['mask']:.0f}°" if s["mask"] > -90 else "不設最低仰角（只受無線電地平線限制）"
        print(f"  接收站 {s['name']}：({s['lat']:.3f}°, {s['lon']:.3f}°, {s['alt']:.0f} m)，G/T {s['gt']:.1f} dB/K，{mk}")

    # ---- 1. 每條軌跡、每個接收站 ----
    records, vis_rate, vis_cn0, vis_margin, sens = [], {n: [] for n in names}, {n: [] for n in names}, {n: [] for n in names}, \
        {(n, dl): [] for n in names for dl in LINK_SHIFTS_DB}
    show = {n: [] for n in names}
    dbase, trk = [], {n: [] for n in names}
    TS_DIGITS = {"t_s": 10, **{f"{n}_{k}": 10 for n in names for k in ("doppler_hz", "range_km", "range_rate_mps")}}
    for j, run in enumerate(runs):
        ts, extra = dict(t_s=np.asarray(run["t"], float)), {}
        run = dict(run, t=np.asarray(run["t"], float))
        dbe = dict(i=run["i"], t=run["t"], t_bo1=run["t_bo1"], t_chute=run["t_chute"], t_land=run["t_land"])
        tx_run = _exit(run)[0]
        rec = dict(i=run["i"], dv_mps=P["dv"][j], pitch_deg=P["pitch"][j], yaw_deg=P["yaw"][j], dt_ign_s=P["dt_ign"][j],
                   cd=P["cd"][j], chute_cd=P["chute_cd"][j], wind_k=int(P["wind_k"][j]), dens_pert_60km=P["dens_pert"][j, 1],
                   **exit_state(run), t_drogue_s=run["t_drogue"], t_chute_s=run["t_chute"], t_land_s=run["t_land"])
        for st in ST:
            n = st["name"]
            d = track(run, st)
            tx_, rx_, vx_ = _exit(run)
            R, _, fd, el = geometry(rx_, vx_, st)
            rate_x = float(np.interp(tx_, d["t"], d["fd_rate"]))
            rq = reacquire(run, d, st)
            dbe[n] = dict(fd=d["fd"].astype(np.float32), cn0=d["cn0"].astype(np.float32), vis=d["visible"],
                          t_reacq=np.nan if rq is None else rq["t"])
            ts.update({f"{n}_range_km": d["range"] / 1e3, f"{n}_range_rate_mps": d["range_rate"], f"{n}_doppler_hz": d["fd"],
                       f"{n}_doppler_rate_hzps": d["fd_rate"], f"{n}_elev_deg": d["elev"], f"{n}_cn0_dbhz": d["cn0"],
                       f"{n}_cn0_req_dbhz": d["cn0_req"], f"{n}_horizon": d["horizon"].astype(int), f"{n}_visible": d["visible"].astype(int)})
            after = (d["t"] >= tx_run) & d["visible"]
            if after.any():                                  # 最後一次收到訊號：時刻、高度、原因
                kk = np.where(after)[0][-1]
                if d["t"][kk] >= run["t_land"] - 1.01 * MC_DT_STORE_CHUTE or kk + 1 >= len(d["t"]):
                    why = "濺落"
                elif not d["horizon"][kk + 1]:
                    why = "無線電地平線"
                elif d["elev"][kk + 1] < st["mask"]:
                    why = "最低仰角"
                else:
                    why = "鏈路"
                trk[n].append((d["t"][kk] - tx_run, float(ecef_to_llh(run["r"][kk])[2]), why))
            else:
                trk[n].append((np.nan, np.nan, "未收到"))
            extra.update({f"{n}_track_after_exit_s": trk[n][-1][0], f"{n}_alt_lost_km": trk[n][-1][1] / 1e3, f"{n}_lost_reason": trk[n][-1][2]})
            rec.update({f"{n}_elev_exit_deg": float(el), f"{n}_range_exit_km": float(R) / 1e3, f"{n}_doppler_exit_hz": float(fd),
                        f"{n}_doppler_rate_exit_hzps": rate_x, f"{n}_cn0_exit_dbhz": float(cn0(R, st["gt"]))})
            if rq is not None:
                rec.update({f"{n}_t_reacq_s": rq["t"], f"{n}_delay_reacq_s": rq["t"] - tx_run, f"{n}_elev_reacq_deg": rq["elev"],
                            f"{n}_doppler_reacq_hz": rq["fd"], f"{n}_doppler_rate_reacq_hzps": rq["rate"], f"{n}_cn0_reacq_dbhz": rq["cn0"],
                            f"{n}_margin_reacq_db": rq["cn0"] - float(cn0_required(rq["rate"]))})
            else:
                rec.update({f"{n}_{k}": np.nan for k in ["t_reacq_s", "delay_reacq_s", "elev_reacq_deg", "doppler_reacq_hz",
                                                          "doppler_rate_reacq_hzps", "cn0_reacq_dbhz", "margin_reacq_db"]})
            m = d["visible"] & (d["t"] > tx_run) & (d["t"] < run["t_chute"])
            if m.any():
                vis_rate[n].append(np.abs(d["fd_rate"][m]).max()); vis_cn0[n].append(d["cn0"][m].min())
                vis_margin[n].append((d["cn0"][m] - d["cn0_req"][m]).min())
            extra.update({f"{n}_max_doppler_rate_prechute_hzps": vis_rate[n][-1] if m.any() else np.nan,
                          f"{n}_min_cn0_prechute_dbhz": vis_cn0[n][-1] if m.any() else np.nan,
                          f"{n}_min_margin_prechute_db": vis_margin[n][-1] if m.any() else np.nan})
            for dl in LINK_SHIFTS_DB:
                if dl == 0:
                    sens[(n, dl)].append(np.nan if rq is None else rq["t"] - tx_run)
                else:
                    ds = track(run, st, dl); rs = reacquire(run, ds, st, dl)
                    sens[(n, dl)].append(np.nan if rs is None else rs["t"] - tx_run)
                extra[f"{n}_delay_reacq_shift{dl:+d}dB_s"] = sens[(n, dl)][-1]
            if j < 60:
                show[n].append(d)
        rec.update(extra)
        records.append(rec)
        dbase.append(dbe)
        if EXPORT_TIMESERIES:
            save_columns(out("s5", os.path.join("timeseries", f"traj_{run['i']:05d}.csv")), ts, TS_DIGITS)
    pickle.dump(dict(stations=names, runs=dbase), open(out("s5", "s5_doppler_database.pkl"), "wb"))
    print("已存資料 s5_doppler_database.pkl（頻移資料庫）" + ("、timeseries/traj_*.csv（每條軌跡、每個接收站的逐點資料）" if EXPORT_TIMESERIES else ""))
    vrows = []
    for n in names:
        dur = np.array([x[0] for x in trk[n]]); alt = np.array([x[1] for x in trk[n]]); why = np.array([x[2] for x in trk[n]])
        ok = ~np.isnan(dur)
        vrows.append([n, f"{ok.mean()*100:.2f}", f"{np.nanmedian(dur):.0f}", f"{np.nanpercentile(dur, 1):.0f}",
                      f"{np.nanmedian(alt)/1e3:.2f}", f"{np.nanpercentile(alt, 95)/1e3:.2f}",
                      *[f"{np.mean(why == w)*100:.2f}" for w in ("濺落", "無線電地平線", "最低仰角", "鏈路")]])
        print(f"  {n}：黑障後可追蹤時間中位數 {np.nanmedian(dur)/60:.1f} 分鐘；失去訊號時高度中位數 {np.nanmedian(alt)/1e3:.2f} km；"
              f"原因 濺落 {np.mean(why == '濺落')*100:.1f}%、無線電地平線 {np.mean(why == '無線電地平線')*100:.1f}%、"
              f"最低仰角 {np.mean(why == '最低仰角')*100:.1f}%")
    write_csv("s5_visibility.csv", ["接收站", "黑障後收到訊號_%", "可追蹤時間中位數_s", "可追蹤時間1百分位_s",
                                     "失去訊號時高度中位數_km", "失去訊號時高度95百分位_km",
                                     "原因_濺落_%", "原因_無線電地平線_%", "原因_最低仰角_%", "原因_鏈路_%"], vrows)
    cols = list(records[0].keys())
    write_csv("s5_blackout_exit_per_trajectory.csv", cols, [[(f"{r[c]:.6g}" if isinstance(r[c], (float, np.floating)) else r[c]) for c in cols]
                                             for r in records])
    G = lambda c: np.array([r[c] for r in records], float)

    # ---- 2. 搜尋範圍（精度報告） ----
    rng = np.random.default_rng(MC_SEED + 2)
    rows = []
    print(f"\n黑障結束：自點火 {G('t_exit_s').min()/60:.2f}～{G('t_exit_s').max()/60:.2f} 分鐘，"
          f"高度 {G('alt_km').min():.1f}～{G('alt_km').max():.1f} km，速度 {G('speed_mps').min():.0f}～{G('speed_mps').max():.0f} m/s")
    write_csv("s5_blackout_exit_summary.csv", ["項目", "單位", "最小", "0.135百分位", "中位數", "99.865百分位", "最大", "1σ", "99.73%範圍寬"],
              [[nm, u, *[f"{f_(G(c)):.5g}" for f_ in (np.min, lambda x: np.percentile(x, 0.135), np.median,
                                                    lambda x: np.percentile(x, 99.865), np.max, np.std,
                                                    lambda x: np.percentile(x, 99.865) - np.percentile(x, 0.135))]]
               for nm, u, c in [("黑障結束時刻（自點火）", "s", "t_exit_s"), ("黑障結束高度", "km", "alt_km"),
                                ("黑障結束速度（相對地球）", "m/s", "speed_mps"), ("黑障結束飛行路徑角", "deg", "fpa_deg"),
                                ("減速傘展開時刻（自點火）", "s", "t_drogue_s"), ("主傘展開時刻（自點火）", "s", "t_chute_s"),
                                ("濺落時刻（自點火）", "s", "t_land_s")]]
              + [["黑障結束的軌跡比例", "%", "", "", f"{np.mean(np.isfinite([r['t_bo1'] for r in runs]))*100:.2f}", "", "", "", ""]])
    for n in names:
        fr, tr, dl = G(f"{n}_doppler_reacq_hz"), G(f"{n}_t_reacq_s"), G(f"{n}_delay_reacq_s")
        ok = ~np.isnan(fr); pre = ok & (tr < G("t_chute_s"))
        flo, fhi, fse = band(fr[ok], rng); tlo, thi, tse = band(tr[ok], rng)
        rows.append([n, len(records), f"{ok.mean()*100:.2f}", f"{pre.mean()*100:.2f}", f"{np.mean(G(f'{n}_elev_exit_deg') >= dict((x['name'], x['mask']) for x in ST)[n])*100:.2f}",
                     f"{np.median(dl[ok]):.1f}", f"{np.percentile(dl[ok], 99.865):.1f}",
                     f"{flo/1e3:.3f}", f"{fhi/1e3:.3f}", f"{fse:.0f}", f"{(flo+fhi)/2e3:.3f}", f"{(fhi-flo)*SEARCH_MARGIN/1e3:.3f}",
                     f"{TX_TOL_HZ/1e3:.1f}", f"{((fhi-flo)*SEARCH_MARGIN + 2*TX_TOL_HZ)/1e3:.3f}",
                     f"{thi-tlo:.1f}", f"{tse:.2f}", f"{max(vis_rate[n]):.0f}", f"{min(vis_cn0[n]):.1f}", f"{min(vis_margin[n]):.1f}"])
        mk = dict((x["name"], x["mask"]) for x in ST)[n]
        print(f"\n【{n}】黑障後可收到 {ok.mean()*100:.2f}%（主傘展開前 {pre.mean()*100:.2f}%）；黑障結束當下仰角 ≥ 最低仰角（{mk:.0f}°）的比例 "
              f"{np.mean(G(f'{n}_elev_exit_deg') >= mk)*100:.1f}%")
        print(f"  黑障結束至重新收到：中位數 {np.median(dl[ok]):.1f} s，99.865 百分位 {np.percentile(dl[ok], 99.865):.1f} s")
        print(f"  重新收到時頻移 {SEARCH_COVERAGE*100:.2f}% 範圍 {flo/1e3:+.2f}～{fhi/1e3:+.2f} kHz（抽樣誤差 ±{fse:.0f} Hz）；"
              f"建議搜尋中心 {(flo+fhi)/2e3:+.2f} kHz、寬 {(fhi-flo)*SEARCH_MARGIN/1e3:.1f} kHz；時間窗 {thi-tlo:.0f} s")
        print(f"  加上發射機頻率容許誤差 ±{TX_FREQ_TOL_PPM:g} ppm（±{TX_TOL_HZ/1e3:.1f} kHz）：搜尋寬 {((fhi-flo)*SEARCH_MARGIN + 2*TX_TOL_HZ)/1e3:.1f} kHz")
        print(f"  可收到期間（主傘展開前）：最大頻移變化率 {max(vis_rate[n]):.0f} Hz/s，最低 C/N0 {min(vis_cn0[n]):.1f} dB-Hz，最低鏈路餘裕 {min(vis_margin[n]):.1f} dB")
    write_csv("s5_receiver_search_range.csv", ["接收站", "軌跡數", "黑障後可收到_%", "主傘展開前可收到_%", "黑障結束當下仰角足夠_%",
                                       "重新收到延遲中位數_s", "重新收到延遲99.865%_s", "頻移下界_kHz", "頻移上界_kHz", "邊界抽樣誤差_Hz",
                                       "搜尋中心_kHz", "搜尋寬度_kHz", "發射機頻率容許誤差_正負kHz", "含發射機頻偏的搜尋寬度_kHz",
                                       "時間窗_s", "時間窗抽樣誤差_s", "最大頻移變化率_Hzps",
                                       "最低CN0_dBHz", "最低鏈路餘裕_dB"], rows)

    # ---- 3. 鏈路預算與敏感度 ----
    lb = [["發射功率", "dBW", *[f"{10*np.log10(TX_POWER_W):.1f}"] * len(ST), "設計假設（TX_POWER_W）"],
          ["發射天線增益", "dBi", *[f"{TX_ANT_GAIN_DBI:.1f}"] * len(ST), "設計假設（TX_ANT_GAIN_DBI）"],
          ["發射端饋線損失", "dB", *[f"{-TX_LINE_LOSS_DB:.1f}"] * len(ST), "設計假設（TX_LINE_LOSS_DB）"],
          ["EIRP", "dBW", *[f"{EIRP_DBW:.1f}"] * len(ST), "計算"]]
    Rr = [np.nanmax(G(f"{s['name']}_range_exit_km")) * 1e3 for s in ST]
    lb += [["距離（黑障結束時的最大值）", "km", *[f"{x/1e3:.0f}" for x in Rr], "s4 軌跡"],
           ["自由空間損失", "dB", *[f"{-fspl_db(x):.1f}" for x in Rr], "計算：20·log10(4πRf/c)"],
           ["極化損失", "dB", *[f"{-POL_LOSS_DB:.1f}"] * len(ST), "標準值（線極化對圓極化）"],
           ["大氣吸收", "dB", *[f"{-ATM_LOSS_DB:.1f}"] * len(ST), "ITU-R P.676 數量級"],
           ["接收 G/T", "dB/K", *[f"{s['gt']:.1f}" for s in ST], "設計假設（RX_GT_*）"],
           ["−10·log10(k)", "dB", *[f"{K_BOLTZ_DB:.1f}"] * len(ST), "物理常數"],
           ["C/N0", "dB-Hz", *[f"{cn0(x, s['gt']):.1f}" for x, s in zip(Rr, ST)], "計算"],
           ["所需訊雜比（單頻格）", "dB", *[f"{SNR_REQ:.2f}"] * len(ST), f"Albersheim 公式，P_d = {ACQ_PD}、P_fa = {ACQ_PFA:g}"],
           ["最大頻移變化率（可收到期間）", "Hz/s", *[f"{max(vis_rate[s['name']]):.0f}" for s in ST], "s4 軌跡"],
           ["同調積分時間", "s", *[f"{min(ACQ_TC_MAX, 1/np.sqrt(max(vis_rate[s['name']]))):.3f}" for s in ST], "T = min(ACQ_TC_MAX, 1/√|ḟ|)"],
           ["所需 C/N0", "dB-Hz", *[f"{cn0_required(max(vis_rate[s['name']])):.1f}" for s in ST], "所需訊雜比 − 10·log10(T)"],
           ["鏈路餘裕（上列最差組合）", "dB", *[f"{cn0(x, s['gt']) - cn0_required(max(vis_rate[s['name']])):.1f}" for x, s in zip(Rr, ST)],
            "C/N0 − 所需 C/N0"]]
    write_csv("s5_link_budget.csv", ["項目", "單位", *names, "來源或性質"], lb)
    srows = []
    for n in names:
        for dl in LINK_SHIFTS_DB:
            x = np.array(sens[(n, dl)])
            okk = ~np.isnan(x)
            srows.append([n, dl, f"{okk.mean()*100:.2f}", f"{np.median(x[okk]) if okk.any() else np.nan:.1f}",
                          f"{np.percentile(x[okk], 99.865) if okk.any() else np.nan:.1f}"])
    write_csv("s5_link_sensitivity.csv", ["接收站", "設計假設偏移_dB", "黑障後可收到_%", "重新收到延遲中位數_s", "重新收到延遲99.865%_s"], srows)

    # ---- 4. 標稱軌跡：不同發射頻率與固定黑障結束高度 ----
    import plasma as PL
    from scipy.optimize import brentq
    NOM = mc["nominal"]
    tn, hn, vn = NOM["t"], NOM["h"], NOM["va"]
    tc = float(NOM["t_chute"])
    def nominal_state(tx, f):
        r = np.array([np.interp(tx, tn, NOM["r"][:, k]) for k in range(3)])
        v = np.array([np.interp(tx, tn, NOM["v"][:, k]) for k in range(3)])
        row = [f"{tx:.2f}", f"{np.interp(tx, tn, hn)/1e3:.2f}", f"{np.interp(tx, tn, vn):.0f}"]
        for st in ST:
            _, _, fd, el = geometry(r, v, st)
            row += [f"{el:.2f}", f"{fd*f/F_TX/1e3:.3f}"]
        return row
    brows = []
    pre = (tn < tc) & (hn <= BLACKOUT_TOP)
    for f in sorted({437e6, 2.2e9, 8.4e9, float(F_TX)}):                  # UHF、S、X 頻段的代表頻率與本任務的發射頻率
        y = ln_ne_ratio(vn, NOM["rho"], f)
        ins = np.where(pre & (y > 0))[0]
        if not ins.size:
            print(f"  {f/1e9:g} GHz：標稱軌跡無黑障，不列入"); continue
        i1 = ins[-1]
        tx = brentq(lambda tt: np.interp(tt, tn, y), tn[i1], tn[i1 + 1])
        brows.append(["發射頻率", f"{f/1e9:g} GHz（n_c = {PL.n_crit(f):.2e} m^-3）"] + nominal_state(tx, f))
    for hb in [60e3, 55e3, 50e3, 45e3, 40e3, 35e3, 30e3]:
        k = np.where(hn <= hb)[0][0]
        tx = tn[k - 1] + (hb - hn[k - 1]) / (hn[k] - hn[k - 1]) * (tn[k] - tn[k - 1])
        brows.append(["固定黑障結束高度", f"{hb/1e3:.0f} km"] + nominal_state(tx, F_TX))
    write_csv("s5_nominal_blackout_sensitivity.csv", ["類別", "條件", "黑障結束時刻_s", "高度_km", "速度_mps"]
              + sum([[f"{n}仰角_deg", f"{n}頻移_kHz"] for n in names], []), brows)
    m = tn < tc
    vv, hh, rr_ = vn[m], hn[m], NOM["rho"][m]
    prows = []
    for vt in [x for x in (7500, 6500, 5500, 4500, 3500) if vv.min() <= x <= vv.max()]:
        k = np.where(vv <= vt)[0][0]
        s_ = PL.stagnation(np.array([vv[k]]), np.array([rr_[k]]))
        prows.append([f"{vv[k]:.0f}", f"{hh[k]/1e3:.2f}", f"{s_['T2'][0]:.0f}", f"{s_['T0'][0]:.0f}", f"{s_['p0'][0]:.0f}", f"{s_['ne0'][0]:.3e}"])
    write_csv("s5_nominal_stagnation.csv", ["速度_mps", "高度_km", "震波後溫度_K", "駐點溫度_K", "駐點壓力_Pa", "駐點電子密度_m-3"], prows)
    # 黑障邊界：速度–高度平面上的駐點電子密度（基準大氣、天線位置比例 BLACKOUT_NE_FACTOR），各頻率的 ln(n_e/n_c) = 0 即邊界
    from atmosphere import base_density
    Hm, Vm = np.meshgrid(np.linspace(20e3, 100e3, 161), np.linspace(1000, 8200, 145), indexing="ij")
    lne = PL.ln_ne(Vm, base_density(Hm)) + np.log(BLACKOUT_NE_FACTOR)
    fb = sorted({437e6, 2.2e9, 8.4e9, float(F_TX)})
    save_columns(out("s5", "s5_blackout_boundary.csv"), {"alt_km": Hm.ravel() / 1e3, "airspeed_mps": Vm.ravel(), "ln_ne_m3": lne.ravel(),
                 **{f"ln_ne_nc_{f/1e9:g}GHz": (lne - np.log(PL.n_crit(f))).ravel() for f in fb}})
    # 標稱軌跡在各接收站的頻移與仰角（s3 標稱軌跡的輸出格點）
    gm = {s_["name"]: geometry(NOM["r"], NOM["v"], s_) for s_ in ST}
    save_columns(out("s5", "s5_nominal_doppler.csv"), {"t_s": NOM["t"], **{f"{n}_{k}": gm[n][j] * f_ for n in names
                 for k, j, f_ in (("range_km", 0, 1e-3), ("doppler_hz", 2, 1), ("elev_deg", 3, 1))}}, {"t_s": 10})
    print("已存資料 s5_blackout_boundary.csv、s5_nominal_doppler.csv")

    # ---- 5. 圖：各站頻移與仰角歷程（前 60 條） ----
    fig, ax = plt.subplots(2, len(ST), figsize=(6.5 * len(ST), 7), sharex=True, squeeze=False)
    x0 = G("t_exit_s").min() / 60 - 1.0
    for c, st in enumerate(ST):
        n = st["name"]
        x1 = (np.nanmax(G("t_chute_s")) / 60 + 0.5) if st["mask"] > 0 else np.nanmax(G("t_land_s")) / 60 + 0.5
        for d in show[n]:
            tm = d["t"] / 60; w = (tm >= x0) & (tm <= x1)
            ax[0, c].plot(tm[w], np.where(d["visible"], d["fd"], np.nan)[w] / 1e3, c="C0", lw=0.5, alpha=0.5)
            ax[1, c].plot(tm[w], d["elev"][w], c="gray", lw=0.4, alpha=0.5)
        ax[0, c].scatter(G(f"{n}_t_reacq_s")[:600] / 60, G(f"{n}_doppler_reacq_hz")[:600] / 1e3, s=5, c="C3", zorder=3, label="黑障後重新收到")
        ax[0, c].set_ylabel(f"{n} 都卜勒頻移 (kHz)"); ax[0, c].legend(loc="upper right", fontsize=8)
        if st["mask"] > -90:
            ax[1, c].axhline(st["mask"], c="C3", ls="--", lw=0.8, label=f"最低仰角 {st['mask']:.0f}°")
        else:
            ax[1, c].axhline(0, c="k", lw=0.6)
        ax[1, c].set_ylabel(f"{n} 仰角 (度)")
        if st["mask"] > -90:
            ax[1, c].legend(loc="upper right", fontsize=8)
        ax[1, c].set_xlabel("自標稱離軌點火起算 (分鐘)")
        ax[0, c].set_title(f"({'ab'[c]}) {n}")
        for a in ax[:, c]: a.grid(alpha=0.3); a.set_xlim(x0, x1)
    fig.tight_layout(); fig.savefig(out("s5", "s5_doppler_and_elevation.png"), dpi=130); print("已存圖 s5_doppler_and_elevation.png")

    # ---- 6. 圖：重新收到時的狀態 ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for c, n in enumerate(names):
        fr, el, cr = G(f"{n}_doppler_reacq_hz"), G(f"{n}_elev_exit_deg"), G(f"{n}_cn0_reacq_dbhz")
        ok = ~np.isnan(fr)
        ax[0].hist(fr[ok] / 1e3, bins=80, color=f"C{c}", alpha=0.45, density=True, label=f"{n}（{ok.sum()}）")
        ax[1].hist(el, bins=60, color=f"C{c}", alpha=0.45, density=True, label=n)
        ax[2].hist(cr[ok], bins=60, color=f"C{c}", alpha=0.45, density=True, label=n)
    ax[0].set_xlabel("重新收到時的頻移 (kHz)"); ax[0].set_ylabel("機率密度"); ax[0].set_title("(a) 重新收到時的頻移")
    for c, st in enumerate(ST):
        if st["mask"] > -90:
            ax[1].axvline(st["mask"], color=f"C{c}", ls="--", lw=0.9, label=f"{st['name']} 最低仰角 {st['mask']:.0f}°")
    ax[1].set_xlabel("黑障結束當下的仰角 (度)"); ax[1].set_ylabel("機率密度"); ax[1].set_title("(b) 黑障結束當下的仰角")
    ax[2].set_xlabel("重新收到時的 C/N0 (dB-Hz)"); ax[2].set_ylabel("機率密度"); ax[2].set_title("(c) 重新收到時的 C/N0")
    for a in ax: a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out("s5", "s5_reacquisition_distributions.png"), dpi=130); print("已存圖 s5_reacquisition_distributions.png")
    plt.show()
