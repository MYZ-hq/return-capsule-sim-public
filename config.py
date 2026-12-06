# ═══════════════════════════════════════════════════════════════════════════════
#  config.py ── 參數表（所有程式共用，參數只在這裡修改）
# ───────────────────────────────────────────────────────────────────────────────
#  模擬其他任務：只需修改「A. 任務情境」。B～E 為誤差、模型、估計與數值設定，通常不改。
#  單位：SI（m、s、kg、Hz），角度為度；另有標示者除外。
#  來源：[Saito24] 等為文獻，清單見《專案記錄》第 10 章；[假設] 為設計假設，已做敏感度分析。
#  修改紀錄：《專案記錄》9.4 節。
# ═══════════════════════════════════════════════════════════════════════════════
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  A. 任務情境
# ═══════════════════════════════════════════════════════════════════════════════

# ── A1 在軌軌道與離軌點火 ──────────────────────────────────────────────────────
ORBIT_ALT           = 447e3              # 在軌高度（近圓軌道）                 [Saito24]
ORBIT_INC           = 97.0               # 軌道傾角                             [Saito24]
ORBIT_TLE           = None               # 真實衛星的兩行根數 ("第 1 行", "第 2 行")；給定時取代上兩項
DEORBIT_MODE        = "dv"               # "dv"：給點火量；"gamma"：給再入角，反求點火量
DEORBIT_DV          = 140.0              # 點火量 [m/s]                         [Saito24]
ENTRY_GAMMA_DEG     = -1.93              # 目標再入角（"gamma" 模式）
DEORBIT_PITCH_DEG   = 0.0                # 推力俯仰角：0 = 沿速度反方向
SAT_MASS_AT_BURN    = 220.0              # 點火時衛星質量 [kg]                  [Saito24]
DEORBIT_THRUST      = 172.0              # 推力 [N]                             [Saito24]
ENTRY_INTERFACE_ALT = 120e3              # 再入介面高度                         [Burkhardt02]
ENTRY_CORRIDOR_DEG  = (-2.5, -1.5)       # 受控再入的再入角範圍（檢查用）       [Burkhardt02]

# ── A2 返回艙與降落傘 ──────────────────────────────────────────────────────────
CAPSULE_MASS        = 30.0               # 質量 [kg]                            [Saito24]
CAPSULE_DIAMETER    = 0.903              # 等效直徑（截面積 0.64 m²）           [Saito24]
CAPSULE_CD          = 1.3                # 阻力係數                             [Saito24]
NOSE_RADIUS         = 0.3                # 熱盾曲率半徑（只影響熱通量）         [Sannino25]

DROGUE_ON           = True               # 使用減速傘；False 時主傘直接於 CHUTE_DEPLOY_ALT 展開
DROGUE_DEPLOY_MACH  = 1.4                # 減速傘展開 Mach 數                   [Desai08]
DROGUE_DEPLOY_ALT   = None               # 改以高度觸發減速傘；None = 以 Mach 數觸發
DROGUE_DIAMETER     = 0.903              # 減速傘直徑                           [假設]
DROGUE_CD           = 0.55               # 減速傘阻力係數（盤隙帶傘）           [Knacke91]
DROGUE_INFLATE_TIME = 1.0                # 減速傘充氣時間                       [假設]
CHUTE_DEPLOY_ALT    = 3e3                # 主傘展開高度                         [Desai08]
CHUTE_DIAMETER      = 6.0                # 主傘直徑                             [假設]
CHUTE_CD            = 0.8                # 主傘阻力係數（平面圓形傘）           [Knacke91]
CHUTE_INFLATE_TIME  = 4.0                # 主傘充氣時間                         [假設]

# ── A3 任務日期與環境 ──────────────────────────────────────────────────────────
MISSION_DATE        = "2027-03-01T00:00" # 任務日期（UTC），決定大氣與風場的季節
MSIS_F107           = 150.0              # 太陽 F10.7 指數（平靜約 70、活躍約 200）
MSIS_AP             = 4                  # 地磁 Ap 指數（4 = 平靜）             [假設]
WIND_STATION_MODE   = "custom"           # 探空站："custom" 使用 WIND_STATION；"auto" 自動選離預定落點最近、資料足夠的站
WIND_STATION        = "TWM00059362"      # 自訂探空站：花蓮（24.02°N, 121.62°E） [IGRA]
WIND_MONTH_WINDOW   = 1                  # 取任務月份前後幾個月的探空
WIND_YEARS          = (1973, 2023)       # 探空年份範圍

# ── A4 預定落點與接收站 ────────────────────────────────────────────────────────
TARGET_LAT, TARGET_LON = 22.5, 123.0     # 預定落點（臺灣東南外海）
PASS_DIRECTION      = "descending"       # 抵達方向："descending"（北→南）或 "ascending"（南→北）

#    陸地接收站：國立中央大學太空科學與工程學系 S 頻段接收站（科學四館頂樓）
TRK_NAME            = "NCU"
TRK_LAT, TRK_LON    = 24.9713, 121.1918  # 科學四館建物中心                     [OSM]
TRK_ALT             = 160.0              # 天線高度：地面約 127 m + 頂樓約 33 m  [假設]
MIN_ELEV_DEG        = 5.0                # 最低可用仰角（地形與建物遮蔽）       [假設]
RX_GT_NCU           = -12.0              # 接收 G/T [dB/K]                      [假設]

#    回收船：於預定落點待命，船載天線同時接收
SHIP_NAME           = "SHIP"
SHIP_LAT, SHIP_LON  = TARGET_LAT, TARGET_LON
SHIP_ANT_ALT        = 20.0               # 天線高度                             [假設]
SHIP_MIN_ELEV_DEG   = None               # 最低仰角；None = 只受無線電地平線限制
RX_GT_SHIP          = -15.0              # 接收 G/T [dB/K]                      [假設]

EXTRA_STATIONS      = []                 # 其他接收站：[("名稱", 緯度, 經度, 高度, G/T, 最低仰角), ...]

# ── A5 通訊 ────────────────────────────────────────────────────────────────────
F_TX                = 2.2e9              # 發射頻率（S 頻段；UHF 可設 437e6）
TX_POWER_W          = 1.0                # 發射功率 [W]                         [假設]
TX_ANT_GAIN_DBI     = -6.0               # 發射天線增益 [dBi]（姿態不受控）     [假設]
TX_LINE_LOSS_DB     = 1.0                # 饋線損失 [dB]                        [假設]
TX_FREQ_TOL_PPM     = 20.0               # 發射機頻率容許誤差 [ppm]             [CCSDS401][ECSS5005]

# ── A6 回收作業 ────────────────────────────────────────────────────────────────
RECOVERY_SHIP_SPEED_KMH = 18.9           # 回收船航速 [km/h]                    [Saito24]
RECOVERY_TIME_LIMIT_H   = 72.0           # 濺落後須完成回收的時間 [h]           [Saito24]
LAND_CLEARANCE_KM       = 100.0          # 落點與陸地的最小距離 [km]            [Saito24]
RECOVERY_DECISION_S     = 60.0           # 估計完成至回收船改航的作業時間       [假設]


# ═══════════════════════════════════════════════════════════════════════════════
#  B. 不確定性（蒙地卡羅；常態誤差以 1σ 表示，文獻的 3σ 或最大值除以 3）
# ═══════════════════════════════════════════════════════════════════════════════
SIG_DV_FRAC         = 0.01 / 3           # 點火量（±1%）                        [Sannino25]
SIG_POINT_DEG       = 1.0 / 3            # 推力方向，俯仰與偏航各自（≤ 1°）     [Saito24]
SIG_TIGN_S          = 10.0 / 3           # 點火時刻（±10 s）                    [Sannino25]
SIG_CD_FRAC         = 0.1 / 3            # 返回艙阻力係數（±10%）               [Sannino25]
CHUTE_CD_DISP       = 0.10               # 主傘阻力係數，均勻分布 ±             [Desai08]
DROGUE_CD_DISP      = 0.10               # 減速傘阻力係數，均勻分布 ±           [Desai08]
DENS_PERT_3SIG      = ((20e3, 0.05), (100e3, 0.25))  # 密度擾動 3σ：(高度, 相對值)，其間線性內插 [Desai08]
DENS_PERT_CORR      = 10e3               # 密度擾動的垂直相關尺度               [假設]

MC_SAMPLES          = 10000              # 全部誤差的軌跡數（另含 1 條標稱）
MC_ABLATION_SAMPLES = 2000               # 單因子散佈每類誤差的軌跡數
MC_SAMPLING         = "lhs"              # "lhs"：拉丁超立方；"random"：簡單隨機
MC_SEED             = 42                 # 點火誤差的種子（環境誤差用 +1、+3）


# ═══════════════════════════════════════════════════════════════════════════════
#  C. 模型設定（通常不改）
# ═══════════════════════════════════════════════════════════════════════════════
EARTH_MODEL         = "wgs84_j2"         # "wgs84_j2"：WGS 84 橢球 + J2；"sphere"：正球體 + 點質量（舊版）
WGS84_A             = 6378137.0          # 橢球赤道半徑                         [NIMA]
WGS84_F             = 1 / 298.257223563  # 橢球扁率                             [NIMA]
J2_EARTH            = 1.08262668e-3      # 二階帶諧係數                         [NIMA]

ATM_BASE            = "msis"             # 基準大氣："msis"（NRLMSIS 2.0）或 "exponential"
RHO0                = 1.225              # 指數大氣的海平面密度 [kg/m³]（"exponential"）
SCALE_HEIGHT        = 7200.0             # 指數大氣的尺度高度（"exponential"）
ATM_T_INF           = 250.0              # 來流溫度 [K]（電漿模型）
WIND_ON             = True               # False：不計風
WIND_MIN_TOP        = 15e3               # 探空至少涵蓋到此高度才採用

BLACKOUT_MODEL      = "plasma"           # "plasma"：駐點平衡電子密度；"altitude"：固定高度範圍
BLACKOUT_TOP        = 90e3               # 黑障判定的最高高度
BLACKOUT_BOTTOM     = 40e3               # 黑障結束高度（僅 "altitude"）
BLACKOUT_NE_FACTOR  = 1.0                # 天線處 ÷ 駐點電子密度（1 = 駐點，保守）

POL_LOSS_DB         = 3.0                # 極化損失 [dB]（線極化發射、圓極化接收）
ATM_LOSS_DB         = 0.5                # 大氣吸收 [dB]                        [ITU-R P.676]
ACQ_PD, ACQ_PFA     = 0.9, 1e-6          # 訊號擷取的偵測機率、每頻格誤警率
ACQ_TC_MAX          = 1.0                # 擷取的最長同調積分時間
RADIO_K_FACTOR      = 4.0 / 3.0          # 無線電地平線的等效地球半徑係數       [ITU-R P.834]


# ═══════════════════════════════════════════════════════════════════════════════
#  D. 落點估計與驗證
# ═══════════════════════════════════════════════════════════════════════════════
EST_STATIONS        = (TRK_NAME, SHIP_NAME)   # 用於估計的接收站
EST_REF_STATION     = SHIP_NAME          # 參考站（頻移差的基準，可追蹤最久者）
OBS_RATE_HZ         = 1.0                # 頻率量測輸出率
MEAS_T1_SIG_S       = 1.0                # 第一個訊號時刻的不確定度（1σ）       [假設]
DATA_LAYERS         = [("L0", "第一個訊號時刻", 0),          # (代號, 名稱, 時間)；時間為第一個訊號後的秒數，或下列事件：
                       ("L1", "黑障後 30 秒", 30),            #   "chute"：主傘展開（資料庫中位數，向下取整到 10 s）
                       ("L2", "至主傘展開", "chute"),          #   "land" ：全部軌跡濺落（資料庫最晚者，向上取整到 10 s）
                       ("L3", "主傘傘降前 5 分鐘", ("chute", 300)),   #   (事件, 秒)：事件後再加秒數
                       ("L4", "至濺落", "land")]                #   由 s7 依資料庫自動換算，名稱自動加上分鐘數
FEATURE_HALFWIN_S   = 2.0                # 量測窗半寬（τ = 0 時取 0～2 倍半寬）
FEATURE_DENSE_STEP_S = 5                 # 第一個非零資料層之前的取樣間隔（最後一點對齊該層結束）
FEATURE_LATER_TAUS  = (45, 60, 90, 120, 180, 240, 300, 360)   # 其後的頻移變化取樣時刻（各站相同，收得到才使用）
DESCENT_STEP_S      = 120                # 傘降段二階差分的間隔 Δ
DESCENT_EVERY_S     = 60                 # 二階差分的取樣間隔（自最後一個頻移變化取樣 + Δ 起，至最後資料層）
DESCENT_HALFWIN_S   = 10.0               # 傘降段量測窗半寬
SOUNDING_AGE_H      = (6.0, 24.0)        # 前一次探空與實際風場的時間差（延伸分析）
EST_CRED            = 0.90               # 落點區域的信賴水準
EST_N_ACCEPT        = (500, 1000, 2000, 3000, 4500)   # 接受樣本數候選（留一法選定）
EST_TEST_N          = 1000               # 開發驗證真值數（不進入資料庫）
EST_TUNE_N          = 2000               # 留一法的條數
EST_SEED            = 52                 # 開發驗證的種子
ROBUST_N            = 1000               # 確認驗證與每個穩健性情境的真值數
S8_SEED             = 270                # 確認驗證的種子（方法修改後更換：70 → 170 → 270）
SUCCESS_COVERAGE    = (0.87, 0.93)       # 成功標準：90% 區域涵蓋率
SUCCESS_AREA_RATIO  = 10.0               # 成功標準：90% 區域面積縮小倍數


# ═══════════════════════════════════════════════════════════════════════════════
#  E. 數值設定（v4c、v4d 收斂測試已確認）
# ═══════════════════════════════════════════════════════════════════════════════
MC_DT_STORE         = 0.5                # 軌跡儲存間隔：主傘展開前
MC_DT_STORE_OPEN    = 0.25               #               主傘充氣段
MC_STORE_OPEN_S     = 30.0               #               充氣段長度（主傘展開後）
MC_DT_STORE_CHUTE   = 1.0                #               其後
N_WORKERS           = None               # 平行程序數；None = 全部核心
EXPORT_TIMESERIES   = True               # s2、s4、s5 另存每條軌跡的逐點資料 CSV（約 10 GB，不納入版本控制）
EXPORT_COAST_DT     = 10.0               # s2 滑行段逐點資料的間隔 [s]（點火至再入介面）


# ═══════════════════════════════════════════════════════════════════════════════
#  F. 物理常數（不要改）
# ═══════════════════════════════════════════════════════════════════════════════
MU                  = 3.986004418e14     # 地球重力參數 [m³/s²]                 [NIMA]
RE                  = 6371e3             # 地球平均半徑（小範圍距離與正球體模型）
G0                  = 9.80665            # 標準重力加速度
C_LIGHT             = 299792458.0        # 光速


# ═══════════════════════════════════════════════════════════════════════════════
#  以下自動產生，不用改
# ═══════════════════════════════════════════════════════════════════════════════
RX_STATIONS = [(TRK_NAME, TRK_LAT, TRK_LON, TRK_ALT, RX_GT_NCU, MIN_ELEV_DEG),
               (SHIP_NAME, SHIP_LAT, SHIP_LON, SHIP_ANT_ALT, RX_GT_SHIP, SHIP_MIN_ELEV_DEG)] + list(EXTRA_STATIONS)
GS_NAME, GS_LAT, GS_LON, GS_ALT = TRK_NAME, TRK_LAT, TRK_LON, TRK_ALT   # 在軌過境分析的地面站（與陸地接收站同一站）


def out(step, name):
    """子程式 step（如 "s4"）的輸出檔路徑：<子程式檔名>_output/<name>，資料夾不存在時自動建立。"""
    import os, glob
    here = os.path.dirname(os.path.abspath(__file__))
    prog = sorted(glob.glob(os.path.join(here, f"{step}_*.py")))
    if not prog:
        raise FileNotFoundError(f"找不到子程式 {step}_*.py")
    d = os.path.splitext(prog[0])[0] + "_output"
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def setup_plot():
    """讓 matplotlib 圖表能顯示中文。"""
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Heiti TC",
                                       "Noto Sans CJK TC", "Noto Sans CJK JP", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


def mc_uniform(n, d, seed):
    """n 組 d 維的 (0, 1) 均勻亂數；MC_SAMPLING = "lhs" 時為拉丁超立方抽樣。"""
    if MC_SAMPLING == "lhs":
        from scipy.stats import qmc
        return qmc.LatinHypercube(d=d, rng=np.random.default_rng(seed)).random(n)
    return np.random.default_rng(seed).random((n, d))


def mc_normal(n, d, seed):
    """n 組 d 維的標準常態亂數；抽樣方式同 mc_uniform()。"""
    from scipy.stats import norm
    return norm.ppf(mc_uniform(n, d, seed))


def save_columns(path, cols, digits=7):
    """數值欄位寫成 CSV（UTF-8 BOM，Excel 可直接開啟）：cols 為 {欄名: 等長陣列}；浮點數取 digits 位有效數字
    （digits 可為 {欄名: 位數}，未列者 7 位），整數與布林原樣輸出。"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = list(cols)
    arrs = [np.asarray(cols[k]) for k in names]
    dg = (lambda k: digits.get(k, 7)) if isinstance(digits, dict) else (lambda k: digits)
    fmts = ["%d" if a.dtype.kind in "biu" else f"%.{dg(k)}g" for k, a in zip(names, arrs)]
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(names) + "\n")
        np.savetxt(f, np.column_stack([a.astype(float) for a in arrs]), fmt=fmts, delimiter=",")
