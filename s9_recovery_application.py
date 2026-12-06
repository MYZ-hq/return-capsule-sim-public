# =====================================================================
# s9_recovery_application.py —— 回收應用（第三階段）
# ---------------------------------------------------------------------
# 任務：把落點估計（s7 的方法、s8 確認驗證的真值）用於回收作業，量化「有頻移估計」與「只知道預定落點」的差別。
#   (1) 回收船在預定落點待命，比較三種做法：
#       逐層更新：每個資料層的估計完成後（第一個訊號 + 該層時間 + RECOVERY_DECISION_S），回收船改駛向最新的估計落點；
#       只用第二層（DATA_LAYERS 的第二層，預設為黑障後 30 秒）：該層的估計完成後駛向估計落點，不再更新；
#       無估計：在預定落點等到濺落。
#       濺落後回收船駛向返回艙（信標定位）。比較濺落當下回收船與返回艙的距離、抵達返回艙的時刻（相對濺落）、
#       濺落當下可用的最新估計的搜尋範圍（90% 區域面積）。
#   (2) 落點與陸地的距離：s4 全部落點到 Natural Earth 10 m 海岸線的距離，統計不足 LAND_CLEARANCE_KM 的比例。
# 假設：回收船以 RECOVERY_SHIP_SPEED_KMH 直線航行，每次更新後改駛向新的估計落點；
#       濺落後以信標得知返回艙位置（兩種做法相同）；不計海流。
# 輸入：s8 的 s8_estimates.csv（確認驗證：同一模型、新種子；主要預測鏈，各資料層）；s4 的 s4_landing_points.csv；
#       s7 的 s7_feature_database.npz（未修正面積）；config.py 的 RECOVERY_*、LAND_CLEARANCE_KM、DATA_LAYERS、TARGET_*
# 輸出（s9_recovery_application_output/）：
#   s9_recovery_summary.csv  回收時程與陸地距離的統計（精度報告；含與「無估計」相比的搜尋範圍縮小倍數與抵達時間縮短）
#   s9_recovery_cases.csv    每條真值、每種做法的濺落當下距離、抵達時間與搜尋範圍
#   s9_landing_coast_distance.csv  s4 每個落點到最近海岸線的距離與是否落在陸地上（陸地距離統計的逐條資料）
#   s9_ship_distance_and_land.png          (a) 濺落當下回收船與返回艙的距離；(b) 落點與陸地
# 執行： python s9_recovery_application.py
# 說明文件：《專案記錄和專案內容》第 3.17 節
# =====================================================================
import csv
import numpy as np
from config import *
from geo import unit_vec

BOX_MARGIN_DEG = 12.0                     # 讀取海岸線的範圍：落點分布的經緯度範圍再向外延伸的度數


def coast(box):
    """Natural Earth 10 m 海岸線頂點與陸地多邊形（只取 box 範圍內）。"""
    import cartopy.io.shapereader as shp
    import shapely
    from shapely.geometry import box as sbox
    b = sbox(box[0], box[2], box[1], box[3])
    pts = []
    for g in shp.Reader(shp.natural_earth(resolution="10m", category="physical", name="coastline")).geometries():
        if g.intersects(b):
            for part in getattr(g, "geoms", [g]):
                pts.append(np.asarray(part.coords))
    land = [g.intersection(b) for g in shp.Reader(shp.natural_earth(resolution="10m", category="physical", name="land")).geometries()
            if g.intersects(b)]
    if not pts:                                    # 範圍內沒有海岸線：距離視為無限遠
        return np.array([]), np.array([]), shapely.Polygon()
    xy = np.vstack(pts)
    return xy[:, 1], xy[:, 0], shapely.union_all(land)


def dist_to_coast(lat, lon, clat, clon):
    """各點到最近海岸線頂點的大圓距離 [km]。"""
    from scipy.spatial import cKDTree
    if np.size(clat) == 0:
        return np.full(np.shape(lat), np.inf)
    tree = cKDTree(unit_vec(clat, clon))
    chord, _ = tree.query(unit_vec(np.asarray(lat), np.asarray(lon)))
    return 2 * RE * np.arcsin(np.minimum(chord / 2, 1.0)) / 1e3


def ship_track(t_land, truth, updates, v_kms):
    """回收船時程（座標以預定落點為原點 [km]）。updates：[(決策時刻 [s], 估計落點 (2,)), ...]，依時間排序。
    回傳（濺落當下與返回艙的距離 [km]、濺落後抵達返回艙的時間 [s]、濺落當下可用的最新更新索引（-1 表示沒有））。"""
    pos, t, goal, last = np.zeros(2), -np.inf, None, -1
    for k, (td, mu) in enumerate(updates + [(t_land, None)]):
        if td > t_land:
            td = t_land
        if goal is not None and td > t:
            d = goal - pos; dist = np.hypot(*d)
            step = min(dist, (td - t) * v_kms)
            if dist > 0:
                pos = pos + d / dist * step
        t = max(t, td)
        if mu is None or td >= t_land:
            break
        goal, last = np.asarray(mu, float), k
    gap = float(np.hypot(*(truth - pos)))
    return gap, gap / v_kms, last


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    setup_plot()
    import s7_landing_estimation as S7
    S7.load_layers()
    L0, L1, LN = S7.LAYERS[0], S7.LAYERS[1], S7.LAYERS[-1]
    rows = [r for r in csv.DictReader(open(out("s8", "s8_estimates.csv"), encoding="utf-8-sig")) if r["情境"] == "same"]
    by = {}
    for r in rows:
        by.setdefault(int(r["i"]), {})[r["資料層"]] = r
    ids = sorted(by)
    g = lambda i, L, k: float(by[i][L][k])
    v = RECOVERY_SHIP_SPEED_KMH / 3600.0
    prior_area = float(np.load(out("s7", "s7_feature_database.npz"))["prior_area"])
    STRAT = [("seq", f"逐層更新（{L0}～{LN}）", S7.LAYERS), ("l1", f"只用 {L1}（{S7.LAYER_NAME[L1]}）", (L1,)), ("none", "無估計（原地待命）", ())]
    gap, late, last_area = {k: [] for k, _, _ in STRAT}, {k: [] for k, _, _ in STRAT}, {k: [] for k, _, _ in STRAT}
    for i in ids:
        t1, tl = g(i, L0, "t1量測_s"), g(i, L0, "濺落_s")
        truth = np.array([g(i, L0, "真值沿航向_km"), g(i, L0, "真值橫向_km")])
        for k, _, Ls in STRAT:
            ups = [(t1 + S7.LAYER_T[L] + RECOVERY_DECISION_S, np.array([g(i, L, "估計沿航向_km"), g(i, L, "估計橫向_km")])) for L in Ls]
            gp, lt, last = ship_track(tl, truth, ups, v)
            gap[k].append(gp); late[k].append(lt)
            last_area[k].append(g(i, Ls[last], "90%區域面積_km2") if last >= 0 else prior_area)
    gap = {k: np.array(x) for k, x in gap.items()}; late = {k: np.array(x) for k, x in late.items()}
    last_area = {k: np.array(x) for k, x in last_area.items()}
    tl_all = np.array([g(i, L0, "濺落_s") for i in ids]); t1_all = np.array([g(i, L0, "t1量測_s") for i in ids])
    avail = {L: np.mean(t1_all + S7.LAYER_T[L] + RECOVERY_DECISION_S <= tl_all) * 100 for L in S7.LAYERS}
    print(f"確認驗證真值 {len(ids)} 條；回收船航速 {RECOVERY_SHIP_SPEED_KMH} km/h；每次估計完成後 {RECOVERY_DECISION_S:.0f} s 更新航向")
    print("  濺落前可取得該層估計的比例：" + "、".join(f"{L} {avail[L]:.1f}%" for L in S7.LAYERS))

    # ---- 陸地距離 ----
    L = list(csv.DictReader(open(out("s4", "s4_landing_points.csv"), encoding="utf-8-sig")))
    lat, lon = np.array([float(r["lat_deg"]) for r in L]), np.array([float(r["lon_deg"]) for r in L])
    box = (lon.min() - BOX_MARGIN_DEG, lon.max() + BOX_MARGIN_DEG, max(lat.min() - BOX_MARGIN_DEG, -90.0), min(lat.max() + BOX_MARGIN_DEG, 90.0))
    clat, clon, land = coast(box)
    dc = dist_to_coast(lat, lon, clat, clon)
    d_target = float(dist_to_coast(TARGET_LAT, TARGET_LON, clat, clon))
    import shapely
    on_land = shapely.contains_xy(land, lon, lat)

    q = lambda x, p: np.percentile(x, p)
    summary = [[f"濺落前可取得 {L} 估計的比例", "%", f"{avail[L]:.2f}", S7.LAYER_NAME[L]] for L in S7.LAYERS]
    for k, name, _ in STRAT:
        summary += [[f"濺落當下與返回艙的距離：{name}（中位數）", "km", f"{np.median(gap[k]):.2f}", ""],
                    [f"濺落當下與返回艙的距離：{name}（99 百分位）", "km", f"{q(gap[k], 99):.2f}", ""],
                    [f"濺落後抵達返回艙：{name}（中位數）", "h", f"{np.median(late[k])/3600:.2f}", ""],
                    [f"濺落後抵達返回艙：{name}（99 百分位）", "h", f"{q(late[k], 99)/3600:.2f}", ""],
                    [f"濺落當下的搜尋範圍：{name}（90% 區域面積中位數）", "km2", f"{np.median(last_area[k]):.1f}", ""]]
    for k, name, _ in STRAT[:-1]:                     # 與「無估計」相比（中位數之比、之差）
        summary += [[f"濺落當下的搜尋範圍縮小倍數：無估計 ÷ {name}（中位數之比）", "倍",
                     f"{np.median(last_area['none']) / np.median(last_area[k]):.2f}", ""],
                    [f"濺落後抵達返回艙的時間縮短：無估計 − {name}（中位數之差）", "min",
                     f"{(np.median(late['none']) - np.median(late[k])) / 60:.1f}", ""]]
    l4 = np.array([g(i, LN, "90%區域面積_km2") for i in ids])
    summary += [[f"濺落後（{LN} 至濺落）的搜尋範圍（90% 區域面積中位數）", "km2", f"{np.median(l4):.1f}", ""],
                ["回收時限", "h", f"{RECOVERY_TIME_LIMIT_H:.0f}", "[Saito et al. 2024]"],
                ["預定落點距最近陸地", "km", f"{d_target:.1f}", "Natural Earth 10 m"],
                [f"落點距陸地不足 {LAND_CLEARANCE_KM:.0f} km 的比例（s4 全部落點）", "%", f"{np.mean(dc < LAND_CLEARANCE_KM)*100:.2f}",
                 f"需求 [Saito et al. 2024]：≥ {LAND_CLEARANCE_KM:.0f} km"],
                ["落點距陸地最近", "km", f"{dc.min():.1f}", ""],
                ["落在陸地上的比例", "%", f"{on_land.mean()*100:.3f}", ""]]
    with open(out("s9", "s9_recovery_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["項目", "單位", "數值", "說明"]); w.writerows(summary)
    with open(out("s9", "s9_recovery_cases.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["i", "策略", "濺落當下與返回艙的距離_km", "濺落後抵達返回艙_h", "濺落當下的搜尋範圍_km2"])
        for k, name, _ in STRAT:
            for j, i in enumerate(ids):
                w.writerow([i, name, f"{gap[k][j]:.4f}", f"{late[k][j]/3600:.4f}", f"{last_area[k][j]:.2f}"])
    for name, unit, val, _ in summary:
        print(f"  {name}：{val} {unit}")
    with open(out("s9", "s9_landing_coast_distance.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["i", "落點緯度_deg", "落點經度_deg", "距最近海岸線_km", "落在陸地上"])
        for r_, d_, o_ in zip(L, dc, on_land):
            w.writerow([r_["i"], r_["lat_deg"], r_["lon_deg"], f"{d_:.3f}", int(o_)])
    print("已存資料 s9_recovery_summary.csv、s9_recovery_cases.csv、s9_landing_coast_distance.csv")

    # ---- 圖 ----
    fig = plt.figure(figsize=(14, 5.6))
    ax = fig.add_subplot(1, 2, 1)
    for c, (k, name, _) in enumerate(STRAT):
        xs = np.sort(gap[k]); ax.step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", lw=1.6, color=f"C{c}", label=name)
    ax.set_xlabel("濺落當下回收船與返回艙的距離 (km)"); ax.set_ylabel("累積比例"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"(a) 濺落當下的距離（{len(ids)} 條確認驗證真值）")
    try:
        import cartopy.crs as ccrs, cartopy.feature as cf
        ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
        ax2.add_feature(cf.LAND.with_scale("10m"), facecolor="#eeeeee"); ax2.add_feature(cf.COASTLINE.with_scale("10m"), lw=0.6)
        ax2.gridlines(draw_labels=True, lw=0.3); kw = dict(transform=ccrs.PlateCarree())
    except Exception:
        ax2 = fig.add_subplot(1, 2, 2); kw = {}; ax2.grid(alpha=0.3)
    near = dc < LAND_CLEARANCE_KM
    ax2.scatter(lon[~near], lat[~near], s=2, c="C0", alpha=0.3, label=f"距陸地 ≥ {LAND_CLEARANCE_KM:.0f} km", **kw)
    ax2.scatter(lon[near], lat[near], s=4, c="C3", alpha=0.6, label=f"距陸地 < {LAND_CLEARANCE_KM:.0f} km", **kw)
    ax2.plot(TARGET_LON, TARGET_LAT, "k*", ms=11, label="預定落點（回收船）", **kw)
    ax2.plot(TRK_LON, TRK_LAT, "k^", ms=7, label=f"接收站 {TRK_NAME}", **kw)
    if kw:
        ax2.set_extent([lon.min() - 1.0, lon.max() + 1.0, lat.min() - 0.7, max(lat.max(), TRK_LAT) + 0.5])
    ax2.legend(fontsize=8, loc="lower right"); ax2.set_title(f"(b) s4 落點與陸地（{len(lat)} 條）")
    fig.tight_layout(); fig.savefig(out("s9", "s9_ship_distance_and_land.png"), dpi=130); print("已存圖 s9_ship_distance_and_land.png")
    plt.show()
