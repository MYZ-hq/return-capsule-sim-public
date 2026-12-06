# =====================================================================
# v4b_ramc2_blackout_validation.py —— RAM C-II 黑障驗證（第四階段）
# =====================================================================
# 任務：以 NASA RAM C-II 再入飛行的實測資料，檢驗本研究的黑障模型（plasma.py：駐點平衡電子密度 n_e 與臨界電子密度 n_c 比較）。
#
# 【飛行資料】Grantham, NASA TN D-6062 (1970)。RAM C-II：1968-08-22 自 Wallops 發射，於百慕達附近再入，約 7.6 km/s；
#   半球錐體，鼻錐半徑 0.1524 m、半錐角 9°、底徑 D = 0.3048 m；鼻錐為不燒蝕的鈹蓋（56.39 km 拋棄），流場乾淨。
#   (1) 表 IX：再入軌跡（高度、速度）。
#   (2) 表 X：四個位置（x/D = 0.15、0.76、2.30、3.48）的微波反射計，在 L（1116 MHz）、S（3348 MHz）、X（10 044 MHz）、
#       Ka（35 000 MHz）各頻率下，峰值電子密度升至與降至 0.63 n_c 的高度（反射係數 20% 的判據）。
#       第 1 站（x/D = 0.15，鼻端半球上）最接近本研究以駐點判斷黑障的設定。
#   (3) 圖 24（讀圖）：遙測與信標的訊號中斷：VHF（259.7 MHz，x/D = 3.20）、C（5800 MHz，3.50）、X（9210 MHz，2.65）。
#   報告指出：30.48 km 以下的反射計資料受碰撞頻率與天線燒蝕影響，誤差較大；鼻端的計算值一貫高於量測值。
# 【本研究的模型】對軌跡的每一點，以 NRLMSIS 2.0（1968-08-22、百慕達、飛行當日的太陽與地磁指數）的來流密度與溫度，
#   呼叫 plasma.stagnation() 求駐點平衡電子密度 n_e（與 s3、s5 的黑障判斷相同的計算，未經查表內插）。
# 【比較】每一個飛行資料點：模型 n_e ÷ 飛行判據的電子密度（反射計為 0.63 n_c，訊號中斷為 n_c），記為 R。
#   R = 1 表示模型在該高度恰好達到判據；R > 1 表示模型高估（黑障判斷偏保守、結束較晚）。
#   另求模型 n_e 越過 0.63 n_c 的高度（升、降），與第 1 站比較。
# 【事先訂定的判定標準】（計算前訂定）
#   一致：第 1 站的可靠資料點（30.48 km 以上、報告未標註誤差）0.1 ≤ R ≤ 10（一個數量級內，再入電漿預測的常見精度）。
#   重大偏差：任一可靠點的 R 超出 0.1～10。出現時依序檢查：(1) 驗證方法；(2) plasma.py；(3) 模型修正。
#   後段天線（第 2～4 站、遙測）不做判定：R 的倒數即「天線處電子密度 ÷ 駐點電子密度」，供 BLACKOUT_NE_FACTOR 參考。
# 輸入：本檔內的飛行資料與飛行當日的太陽、地磁指數（均註明出處）；config.py 的 F_TX、BLACKOUT_TOP；plasma.py、pymsis
# 輸出（v4b_ramc2_blackout_validation_output/）：
#   v4b_ramc2_flight_data.csv            轉錄的飛行資料與出處（表 IX、表 X、圖 24）
#   v4b_ramc2_model_profile.csv          沿 RAM C-II 軌跡的來流條件與模型駐點電子密度
#   v4b_ramc2_comparison.csv             精度報告：每個飛行資料點的 R、可靠度與判定
#   v4b_ramc2_crossing_altitudes.csv     模型越過 0.63 n_c 的高度與第 1 站量測的比較
#   v4b_capsule_blackout_sensitivity.csv 對本研究的意義：返回艙標稱軌跡（s3）在不同天線位置比例 k（天線處 ÷ 駐點電子密度）
#                                        與黑障判斷上限高度下的黑障起訖；k 的範圍參考 RAM C-II 後段天線的隱含比例
#   v4b_ramc2_electron_density.png       (a) RAM C-II：模型駐點電子密度與飛行資料；(b) 返回艙標稱軌跡的 n_e / n_c 與各 k 的判斷門檻
# 執行： python v4b_ramc2_blackout_validation.py
# 說明文件：《專案記錄和專案內容》第 3.20 節
# =====================================================================
import csv
import numpy as np
from config import *
import plasma

# ---------- 【需修改】 ----------
FLIGHT_DATE = "1968-08-22T12:00"     # 發射日（報告未給再入時刻，取正午；90 km 以下的密度對時刻不敏感）
FLIGHT_LAT, FLIGHT_LON = 32.3, -64.8 # 再入區（百慕達附近，報告圖 2）
FLIGHT_F107  = 155.0                # 前一日（1968-08-21）F10.7 觀測值          [GFZ Kp]
FLIGHT_F107A = 141.2                # 1968-08-22 前後 81 日 F10.7 觀測值平均     [GFZ Kp]
FLIGHT_AP    = 5                    # 1968-08-22 的 Ap                            [GFZ Kp]
K_FACTORS = (1.0, 0.1, 0.01, 0.001)  # 返回艙敏感度分析的天線位置比例
R_OK = (0.1, 10.0)                   # 判定標準：模型與飛行判據的電子密度比 R 的一致範圍
RELIABLE_MIN_ALT = 30.48             # 報告：此高度 [km] 以下反射計資料誤差較大
# --------------------------------
FT = 0.3048
FREQ = {"L": 1116e6, "S": 3348e6, "X": 10044e6, "Ka": 35000e6, "VHF": 259.7e6, "C": 5800e6, "Xtm": 9210e6}

# 表 IX：高度 [千 ft]、速度 [km/s]
TRAJ = [(450, 7.59), (440, 7.59), (430, 7.59), (420, 7.59), (410, 7.59), (400, 7.59), (395, 7.62), (390, 7.62), (380, 7.62),
        (370, 7.62), (360, 7.62), (350, 7.62), (340, 7.62), (330, 7.62), (320, 7.62), (315, 7.65), (310, 7.65), (305, 7.65),
        (300, 7.65), (295, 7.65), (290, 7.65), (285, 7.65), (280, 7.65), (275, 7.65), (270, 7.65), (265, 7.65), (260, 7.65),
        (255, 7.65), (250, 7.65), (245, 7.65), (240, 7.65), (235, 7.65), (230, 7.65), (225, 7.65), (220, 7.65), (215, 7.65),
        (210, 7.65), (205, 7.65), (200, 7.65), (195, 7.65), (190, 7.65), (185, 7.65), (180, 7.65), (175, 7.62), (170, 7.62),
        (165, 7.62), (160, 7.59), (155, 7.59), (150, 7.56), (145, 7.53), (140, 7.47), (135, 7.44), (130, 7.38), (125, 7.32),
        (120, 7.22), (115, 7.10), (110, 6.95), (105, 6.80), (100, 6.55), (95, 6.31), (90, 6.00), (85, 5.61), (80, 5.12),
        (75, 4.60), (70, 3.93), (65, 3.29), (60, 2.56), (55, 1.86), (50, 1.28), (45, 0.76), (40, 0.39)]

# 表 X：(站, x/D, 頻段, 升至 0.63 n_c 的高度 [千 ft], 註記, 降至 0.63 n_c 的高度 [千 ft], 註記)
#   註記（報告）：b 天線失諧，以反射調變停止判斷；c 非 20% 反射判據；d 天線失諧與鈹蓋拋棄使時刻不確定；e 迎風背風振盪，取平均
TABLE_X = [(1, 0.15, "S", 277, "", 72.6, "b"), (1, 0.15, "X", 264, "", 90.3, ""), (1, 0.15, "Ka", 236, "c", 95.0, "b,c"),
           (2, 0.76, "L", 277, "", 74.7, ""), (2, 0.76, "S", 254.8, "", 79.6, ""), (2, 0.76, "X", 229, "", 93.7, "b"),
           (2, 0.76, "Ka", 125, "", 102, ""),
           (3, 2.30, "L", 269, "", 81.8, ""), (3, 2.30, "S", 242, "", 86.3, ""), (3, 2.30, "X", 170, "e", 102, "e"),
           (4, 3.48, "L", 262, "", 85, ""), (4, 3.48, "S", 234.8, "", 92, ""), (4, 3.48, "X", 164, "e", 117, "e")]
# 圖 24（讀圖，±3 km）：訊號中斷 n_e > n_c 的起訖高度 [km]；None 為報告無資料（追蹤困難延後重新收到）
FIG24 = [("VHF 遙測", "VHF", 3.20, 79.3, 25.5), ("C 頻段信標", "C", 3.50, 49.6, None), ("X 頻段遙測", "Xtm", 2.65, 37.4, None)]
# 返回艙敏感度分析的黑障判斷上限高度 [m]：config 的 BLACKOUT_TOP，以及第 1 站在最接近發射頻率 F_TX 的頻段量測到的起始高度（取 5 km 整數倍）
_ST1 = min((x for x in TABLE_X if x[0] == 1), key=lambda x: abs(np.log(FREQ[x[2]] / F_TX)))
TOP_ALT = tuple(dict.fromkeys((float(BLACKOUT_TOP), float(np.ceil(_ST1[3] * FT / 5) * 5e3))))


def n_crit(f):
    return plasma.n_crit(f)


def freestream(h_km):
    """NRLMSIS 2.0：1968-08-22、百慕達上空的來流密度 [kg/m³] 與溫度 [K]。"""
    import atmosphere as ATM
    ATM._msis_table()
    from pymsis import msis
    o = msis.calculate(np.datetime64(FLIGHT_DATE), FLIGHT_LON, FLIGHT_LAT, np.asarray(h_km, float),
                       f107s=FLIGHT_F107, f107as=FLIGHT_F107A, aps=[[FLIGHT_AP] * 7])
    return np.squeeze(o[..., msis.Variable.MASS_DENSITY]), np.squeeze(o[..., msis.Variable.TEMPERATURE])


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    setup_plot()
    h = np.array([a for a, _ in TRAJ]) * FT          # km
    V = np.array([v for _, v in TRAJ]) * 1e3          # m/s
    m = h <= 125.0
    h, V = h[m], V[m]
    rho, T = freestream(h)
    ne = np.array([float(plasma.stagnation(np.array([v]), np.array([r]), T1=t)["ne0"][0]) for v, r, t in zip(V, rho, T)])
    lne = np.log(np.maximum(ne, 1.0))
    at = lambda hq: float(np.exp(np.interp(hq, h[::-1], lne[::-1])))       # 模型 n_e 在高度 hq [km]（對數內插）
    vat = lambda hq: float(np.interp(hq, h[::-1], V[::-1]))
    print(f"RAM C-II 軌跡 {len(h)} 點（{h.min():.1f}～{h.max():.1f} km）；模型駐點 n_e 最大 {ne.max():.2e} m⁻³（{h[np.argmax(ne)]:.1f} km）")

    with open(out("v4b", "v4b_ramc2_model_profile.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["高度_km", "速度_mps", "來流密度_kgm3", "來流溫度_K", "模型駐點電子密度_m-3"])
        for r_ in zip(h, V, rho, T, ne):
            w.writerow([f"{r_[0]:.2f}", f"{r_[1]:.0f}", f"{r_[2]:.4e}", f"{r_[3]:.1f}", f"{r_[4]:.4e}"])
    with open(out("v4b", "v4b_ramc2_flight_data.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["資料", "出處", "內容"])
        for a, v in TRAJ:
            w.writerow(["軌跡", "Grantham 1970 表 IX", f"高度 {a} 千 ft（{a * FT:.2f} km）、速度 {v} km/s"])
        for st, xd, b, on, fo, de, fd in TABLE_X:
            w.writerow(["反射計", "Grantham 1970 表 X", f"第 {st} 站 x/D = {xd}、{b} 頻段（{FREQ[b] / 1e6:.0f} MHz）：升至 0.63 n_c 於 {on} 千 ft"
                        f"（{on * FT:.1f} km）{('註 ' + fo) if fo else ''}；降至 0.63 n_c 於 {de} 千 ft（{de * FT:.1f} km）{('註 ' + fd) if fd else ''}"])
        for name, b, xd, on, en in FIG24:
            w.writerow(["訊號中斷", "Grantham 1970 圖 24（讀圖 ±3 km）", f"{name}（{FREQ[b] / 1e6:.1f} MHz，x/D = {xd}）：中斷始於 {on} km"
                        + (f"，結束於 {en} km" if en else "，結束點無資料")])
    print("已存資料 v4b_ramc2_flight_data.csv、v4b_ramc2_model_profile.csv")

    # ---------- 每個飛行資料點的 R ----------
    rows, pts = [], []
    for st, xd, b, on, fo, de, fd in TABLE_X:
        for ev, alt_kft, note in (("升至 0.63 n_c", on, fo), ("降至 0.63 n_c", de, fd)):
            hk = alt_kft * FT; lvl = 0.63 * n_crit(FREQ[b]); R = at(hk) / lvl
            reliable = st == 1 and hk >= RELIABLE_MIN_ALT and not note
            judge = ("一致" if R_OK[0] <= R <= R_OK[1] else "重大偏差") if reliable else ("參考（30.48 km 以下或有註記）" if st == 1 else "不判定（後段天線）")
            rows.append([f"第 {st} 站", xd, f"{b}（{FREQ[b] / 1e6:.0f} MHz）", ev, f"{hk:.1f}", f"{vat(hk):.0f}", f"{lvl:.3e}", f"{at(hk):.3e}",
                         f"{R:.3g}", f"{1 / R:.3g}", note or "—", judge])
            pts.append((st, b, ev, hk, lvl, reliable))
    for name, b, xd, on, en in FIG24:
        for ev, hk in (("中斷開始", on), ("中斷結束", en)):
            if hk is None:
                continue
            lvl = n_crit(FREQ[b]); R = at(hk) / lvl
            rows.append([name, xd, f"{FREQ[b] / 1e6:.1f} MHz", ev + "（n_c）", f"{hk:.1f}", f"{vat(hk):.0f}", f"{lvl:.3e}", f"{at(hk):.3e}",
                         f"{R:.3g}", f"{1 / R:.3g}", "讀圖", "不判定（後段天線）"])
            pts.append(("tm", b, ev, hk, lvl, False))
    with open(out("v4b", "v4b_ramc2_comparison.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["位置", "x/D", "頻率", "事件", "高度_km", "速度_mps", "飛行判據電子密度_m-3", "模型駐點電子密度_m-3",
                    "R（模型÷判據）", "1/R（天線處÷駐點的隱含比例）", "報告註記", "判定"])
        w.writerows(rows)
    print("已存資料 v4b_ramc2_comparison.csv")
    for r_ in rows:
        if r_[0] == "第 1 站":
            print(f"  第 1 站 {r_[2]:16s} {r_[3]}：{r_[4]} km、{r_[5]} m/s；R = {r_[8]} → {r_[11]}")
    big = [r_ for r_ in rows if r_[11] == "重大偏差"]
    print(f"判定：{'重大偏差 ' + str(len(big)) + ' 點' if big else '第 1 站可靠資料點皆在一個數量級內'}")

    # ---------- 模型越過 0.63 n_c 的高度 ----------
    crows = []
    for b in ("S", "X", "Ka"):
        lvl = np.log(0.63 * n_crit(FREQ[b]))
        above = lne > lvl
        ks = np.where(np.diff(above.astype(int)) != 0)[0]
        cr = [h[k] + (lvl - lne[k]) / (lne[k + 1] - lne[k]) * (h[k + 1] - h[k]) for k in ks]
        on_m = max(cr) if cr else np.nan; de_m = min(cr) if len(cr) > 1 else np.nan
        fl = [x for x in TABLE_X if x[0] == 1 and x[2] == b][0]
        crows.append([f"{b}（{FREQ[b] / 1e6:.0f} MHz）", f"{on_m:.1f}", f"{fl[3] * FT:.1f}", f"{on_m - fl[3] * FT:+.1f}",
                      f"{de_m:.1f}", f"{fl[5] * FT:.1f}", f"{de_m - fl[5] * FT:+.1f}"])
    with open(out("v4b", "v4b_ramc2_crossing_altitudes.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["頻率", "模型升至0.63n_c_km", "第1站量測_km", "差_km", "模型降至0.63n_c_km", "第1站量測_km", "差_km"])
        w.writerows(crows)
    for c in crows:
        print(f"  {c[0]}：模型升 {c[1]} km（量測 {c[2]}，差 {c[3]}）；模型降 {c[4]} km（量測 {c[5]}，差 {c[6]}）")
    print("已存資料 v4b_ramc2_crossing_altitudes.csv")

    # ---------- 對本研究的意義：返回艙標稱軌跡的黑障起訖對天線位置比例的敏感度 ----------
    N = np.load(out("s3", "s3_nominal_trajectory.npz"))
    tN, hN, vN, lrN, tei = N["t"], N["h"], N["va"], N["lnratio"], float(N["t_ei"])
    ok = np.isfinite(lrN)
    tN, hN, vN, lrN = tN[ok], hN[ok], vN[ok], lrN[ok]
    def bounds(k, top):
        g = np.minimum(lrN + np.log(k), (top - hN) / 1e3)                 # > 0 為黑障（與 s3 的判斷相同）
        ins = np.where(g > 0)[0]
        if not ins.size:
            return [np.nan] * 6
        i0, i1 = ins[0], ins[-1]
        c = lambda i: (g[i] / (g[i] - g[i + 1]))                           # 線性內插越過 0 的位置
        f0 = c(i0 - 1) if i0 > 0 else 0.0; f1 = c(i1)
        lin = lambda y, i, f: y[i] + f * (y[i + 1] - y[i])
        return [lin(tN, i0 - 1, f0) - tei, lin(hN, i0 - 1, f0) / 1e3, lin(tN, i1, f1) - tei, lin(hN, i1, f1) / 1e3, lin(vN, i1, f1),
                lin(tN, i1, f1) - lin(tN, i0 - 1, f0)]
    aft = [1 / float(r_[8]) for r_ in rows if r_[0] in ("第 2 站", "第 3 站", "第 4 站") and r_[3].startswith("升")]
    srows = []
    ref = bounds(1.0, TOP_ALT[0])
    for top in TOP_ALT:
        for k in K_FACTORS:
            b_ = bounds(k, top)
            srows.append([f"{k:g}", f"{top / 1e3:.0f}", *[f"{x:.1f}" for x in b_[:2]], f"{b_[2]:.1f}", f"{b_[3]:.2f}", f"{b_[4]:.0f}",
                          f"{b_[5]:.1f}", f"{b_[2] - ref[2]:+.1f}"])
    with open(out("v4b", "v4b_capsule_blackout_sensitivity.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["天線位置比例k", "黑障判斷上限_km", "黑障開始_再入介面後s", "黑障開始高度_km", "黑障結束_再入介面後s", "黑障結束高度_km",
                    "黑障結束速度_mps", "黑障長度_s", f"黑障結束時刻變化_s（相對 k=1、上限 {TOP_ALT[0] / 1e3:g} km）"])
        w.writerows(srows)
        w.writerow([])
        w.writerow([f"RAM C-II 第 2～4 站（x/D 0.76～3.48）電子密度升至 0.63 n_c 時的隱含比例：{min(aft):.2g}～{max(aft):.2g}（中位數 {np.median(aft):.2g}）"])
    for r_ in srows:
        print(f"  k = {r_[0]:>5s}、上限 {r_[1]} km：黑障 {r_[3]}→{r_[5]} km，結束於再入介面後 {r_[4]} s（{r_[6]} m/s），結束時刻變化 {r_[8]} s")
    print(f"  RAM C-II 後段天線的隱含比例 {min(aft):.2g}～{max(aft):.2g}（中位數 {np.median(aft):.2g}）")
    print("已存資料 v4b_capsule_blackout_sensitivity.csv")

    # ---------- 圖 ----------
    fig, axs = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    ax.plot(np.log10(ne), h, color="k", lw=2, label="本研究：駐點平衡電子密度（RAM C-II 軌跡）")
    sty = {1: ("o", "C0", "第 1 站 x/D = 0.15（鼻端）"), 2: ("s", "C1", "第 2 站 x/D = 0.76"), 3: ("D", "C2", "第 3 站 x/D = 2.30"),
           4: ("^", "C3", "第 4 站 x/D = 3.48"), "tm": ("v", "C4", "遙測與信標中斷（讀圖，n_c）")}
    used = set()
    for st, b, ev, hk, lvl, rel in pts:
        mk, col, lab = sty[st]
        ax.plot(np.log10(lvl), hk, mk, ms=8, color=col, mfc=col if (st != 1 or rel) else "white",
                label=None if st in used else lab)
        used.add(st)
    ax.plot([], [], "o", color="C0", mfc="white", label="第 1 站 30.48 km 以下或有註記（報告：誤差較大）")
    ax.axhspan(0, RELIABLE_MIN_ALT, color="0.9", lw=0, zorder=0)
    ax.set_xlabel("log₁₀ 電子數密度（1/m³）"); ax.set_ylabel("高度 (km)")
    ax.set_xlim(13, 23); ax.set_ylim(10, 100); ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("(a) RAM C-II：模型駐點電子密度與飛行量測")
    ax = axs[1]
    m_ = hN <= max(100e3, TOP_ALT[0] + 10e3)
    ax.plot(lrN[m_] / np.log(10), hN[m_] / 1e3, color="k", lw=2, label="返回艙標稱軌跡：log₁₀(駐點 n_e / n_c)")
    for j, k in enumerate(K_FACTORS):
        ax.axvline(-np.log10(k), color=f"C{j}", lw=1.3, ls="--", label=f"k = {k:g} 的黑障門檻")
    ax.axhline(TOP_ALT[0] / 1e3, color="0.5", lw=1, ls=":", label=f"黑障判斷上限 {TOP_ALT[0] / 1e3:g} km")
    ax.set_xlabel(f"log₁₀(駐點 n_e / n_c)，n_c 為 {F_TX / 1e9:g} GHz 的臨界密度"); ax.set_ylabel("高度 (km)")
    x_lo, x_hi = -4.0, max(-np.log10(min(K_FACTORS)), float(np.nanmax(lrN[m_])) / np.log(10)) + 0.5
    y_hi = max(100.0, TOP_ALT[0] / 1e3 + 10)
    sel = (hN <= y_hi * 1e3) & (lrN / np.log(10) >= x_lo)
    y_lo = 10 * np.floor(hN[sel].min() / 1e4) if sel.any() else 0.0
    ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("(b) 返回艙：天線位置比例 k 與黑障範圍")
    fig.tight_layout(); fig.savefig(out("v4b", "v4b_ramc2_electron_density.png"), dpi=130)
    print("已存圖 v4b_ramc2_electron_density.png")
