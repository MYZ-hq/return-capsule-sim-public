# =====================================================================
# wind.py —— 實測探空風場（共用工具）
# ---------------------------------------------------------------------
# 任務：提供再入與傘降段使用的水平風剖面。
#   資料：NOAA IGRA v2（Integrated Global Radiosonde Archive）探空觀測。探空站由 config.WIND_STATION_MODE 選擇：
#         "custom"：使用 config.WIND_STATION 指定的站；
#         "auto"  ：依 IGRA 站點清單，由近而遠找出第一個在任務季節、WIND_YEARS 內有 MIN_PROFILES 筆以上合格探空的站。
#         （WIND_STATION = None 視同 "auto"。）使用的站距預定落點超過 WARN_DIST_KM 時提出警告。
#   方法：篩選任務月份前後 WIND_MONTH_WINDOW 個月、WIND_YEARS 年間、風資料涵蓋至 WIND_MIN_TOP 以上的探空，
#         將每筆探空的風向、風速換算為東向 u、北向 v 分量，內插至固定高度格點。
#         蒙地卡羅中，每條軌跡抽取一筆實際探空的完整剖面（保留真實的風速、風向與垂直相關）。
#   高於該筆探空最高觀測高度的部分，風速取 0（30 km 以上的風對再入段影響可忽略）。
# 輸入：config.py 的 WIND_STATION_MODE、WIND_STATION、MISSION_DATE、WIND_MONTH_WINDOW、WIND_YEARS、WIND_MIN_TOP
# 輸出：data_cache/<站>-data.txt.zip（原始資料快取，自動下載）、data_cache/wind_<站>_<月>.npz（處理後剖面）、
#       data_cache/igra2-station-list.txt（站點清單，自動選站時下載）
#       函式 station()、profiles()、wind_en()：供 s3、s4、s7、s8 呼叫
# 單獨執行：列出剖面數量與各高度風速統計
# 說明文件：《專案記錄和專案內容》第 3.18 節
# =====================================================================
import os, zipfile, urllib.request
import numpy as np
from config import *

CACHE = "data_cache"
Z_GRID = np.arange(0.0, 30001.0, 100.0)       # 高度格點 [m]
URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/{}-data.txt.zip"
LIST_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt"
MIN_PROFILES = 100            # 自動選站：任務季節內至少要有的合格探空筆數
WARN_DIST_KM = 500.0          # 探空站距預定落點超過此距離時警告
_PROF, _STATION = {}, []


def _stations():
    """IGRA 站點清單：[(站號, 名稱, 緯度, 經度), ...]。"""
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, "igra2-station-list.txt")
    if not os.path.exists(fn):
        req = urllib.request.Request(LIST_URL, headers={"User-Agent": "Mozilla/5.0 (research-sim)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(fn, "wb") as f:
            f.write(r.read())
    out_ = []
    for l in open(fn, encoding="ascii", errors="replace"):
        try:
            out_.append((l[0:11], l[41:71].strip(), float(l[12:20]), float(l[21:30])))
        except ValueError:
            continue
    return out_


def _dist_km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return 6371.0 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


def station():
    """使用的探空站代號：WIND_STATION_MODE = "custom" 時為 config.WIND_STATION；"auto"（或 WIND_STATION = None）時
    自動選擇離預定落點最近、資料足夠的站。"""
    if _STATION:
        return _STATION[0]
    if WIND_STATION_MODE not in ("custom", "auto"):
        raise ValueError(f'WIND_STATION_MODE 須為 "custom" 或 "auto"，目前為 {WIND_STATION_MODE!r}')
    auto = WIND_STATION_MODE == "auto" or WIND_STATION is None
    lst = {sid: (name, la, lo) for sid, name, la, lo in _stations()} if auto else None
    if not auto:
        sid = WIND_STATION
    else:
        order = sorted(lst, key=lambda k: _dist_km(TARGET_LAT, TARGET_LON, lst[k][1], lst[k][2]))
        sid = None
        for k in order[:30]:
            try:
                if len(profiles(k)[1]) >= MIN_PROFILES:
                    sid = k; break
            except Exception:
                continue
        if sid is None:
            raise RuntimeError('預定落點附近 30 個 IGRA 站都沒有足夠的探空資料，請改用 WIND_STATION_MODE = "custom" 並指定 WIND_STATION')
        print(f"自動選擇探空站 {sid}（{lst[sid][0]}），距預定落點 {_dist_km(TARGET_LAT, TARGET_LON, lst[sid][1], lst[sid][2]):.0f} km")
    try:
        info = {k: (n, la, lo) for k, n, la, lo in _stations()}.get(sid)
        if info and _dist_km(TARGET_LAT, TARGET_LON, info[1], info[2]) > WARN_DIST_KM:
            print(f"警告：探空站 {sid}（{info[0]}）距預定落點 {_dist_km(TARGET_LAT, TARGET_LON, info[1], info[2]):.0f} km，"
                  f"風場可能不代表落點附近；可設 WIND_STATION_MODE = \"auto\" 自動選站")
    except OSError:
        pass
    _STATION.append(sid)
    return sid


def _raw(station):
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"{station}-data.txt.zip")
    if not os.path.exists(fn):
        print(f"下載 IGRA 探空資料 {station} …")
        req = urllib.request.Request(URL.format(station), headers={"User-Agent": "Mozilla/5.0 (research-sim)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(fn, "wb") as f:
            f.write(r.read())
    z = zipfile.ZipFile(fn)
    return z.read(z.namelist()[0]).decode("ascii", "replace")


def _parse(text, months, years):
    """IGRA v2 固定欄寬格式 → [(年, 月, 日, 時, 高度[m] 陣列, u 陣列, v 陣列), ...]"""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("#"):
            if cur and len(cur[4]) >= 5:
                out.append(cur)
            y, m = int(line[13:17]), int(line[18:20])
            cur = (y, m, int(line[21:23]), int(line[24:26]), [], [], []) if (m in months and years[0] <= y <= years[1]) else None
            continue
        if cur is None:
            continue
        gph, wdir, wspd = int(line[16:21]), int(line[40:45]), int(line[46:51])
        if gph < -8000 or wdir < 0 or wspd < 0 or wdir > 360:
            continue
        s, d = wspd / 10.0, np.radians(wdir)          # 風速 [m/s]；風向為「風的來向」
        cur[4].append(float(gph)); cur[5].append(-s * np.sin(d)); cur[6].append(-s * np.cos(d))
    if cur and len(cur[4]) >= 5:
        out.append(cur)
    return out


def profiles(station=None, month=None):
    """符合條件的實測風剖面：回傳 (高度格點 [m], U [n×nz], V [n×nz], 最高觀測高度 [m], 日期字串)。
    station 預設為 station() 選定的站；month 預設為任務日期的月份（穩健性測試可指定其他月份）。"""
    station = station or globals()["station"]()
    month = int(MISSION_DATE[5:7]) if month is None else int(month)
    if (station, month) in _PROF:
        return _PROF[(station, month)]
    months = sorted({((month - 1 + k) % 12) + 1 for k in range(-WIND_MONTH_WINDOW, WIND_MONTH_WINDOW + 1)})
    key = f"wind_{station}_m{month:02d}_w{WIND_MONTH_WINDOW}_{WIND_YEARS[0]}-{WIND_YEARS[1]}_top{int(WIND_MIN_TOP)}.npz"
    fn = os.path.join(CACHE, key)
    if os.path.exists(fn):
        d = np.load(fn)
        _PROF[(station, month)] = (d["z"], d["U"], d["V"], d["top"], d["date"])
        return _PROF[(station, month)]
    U, V, top, date = [], [], [], []
    for y, m, dd, hh, z, u, v in _parse(_raw(station), months, WIND_YEARS):
        z, u, v = np.array(z), np.array(u), np.array(v)
        o = np.argsort(z); z, u, v = z[o], u[o], v[o]
        keep = np.r_[True, np.diff(z) > 0]; z, u, v = z[keep], u[keep], v[keep]
        if z.max() < WIND_MIN_TOP or z.min() > 500.0:
            continue
        U.append(np.interp(Z_GRID, z, u, right=0.0)); V.append(np.interp(Z_GRID, z, v, right=0.0))
        top.append(z.max()); date.append(f"{y:04d}-{m:02d}-{dd:02d}T{hh:02d}")
    P = (Z_GRID, np.array(U, np.float32), np.array(V, np.float32), np.array(top), np.array(date))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(fn, z=P[0], U=P[1], V=P[2], top=P[3], date=P[4])
    _PROF[(station, month)] = P
    return P


def wind_en(k, h):
    """第 k 筆剖面在高度 h [m] 的（東向, 北向）風速 [m/s]；k 為 None 時無風，"mean" 為全部剖面的平均（標稱情況用）。"""
    if k is None or not WIND_ON:
        return 0.0 * h, 0.0 * h
    z, U, V, _, _ = profiles()
    if isinstance(k, str):
        return np.interp(h, z, U.mean(0), right=0.0), np.interp(h, z, V.mean(0), right=0.0)
    return np.interp(h, z, U[k], right=0.0), np.interp(h, z, V[k], right=0.0)


if __name__ == "__main__":
    z, U, V, top, date = profiles()
    print(f"站 {station()}；任務日期 {MISSION_DATE[:10]}，前後 {WIND_MONTH_WINDOW} 個月，{WIND_YEARS[0]}–{WIND_YEARS[1]}；"
          f"符合條件的探空 {len(U)} 筆（{date[0]} ～ {date[-1]}）")
    print(f"  {'高度 km':>7s}{'u 平均':>8s}{'u 標準差':>9s}{'v 平均':>8s}{'v 標準差':>9s}{'風速 95%':>9s}")
    for hk in [0.5, 1, 2, 3, 5, 7, 10, 12, 15, 20, 25]:
        i = int(hk * 10)
        sp = np.hypot(U[:, i], V[:, i])
        print(f"  {hk:7.1f}{U[:, i].mean():8.1f}{U[:, i].std():9.1f}{V[:, i].mean():8.1f}{V[:, i].std():9.1f}{np.percentile(sp, 95):9.1f}")
