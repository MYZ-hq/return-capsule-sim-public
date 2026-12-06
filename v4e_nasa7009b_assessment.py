# =====================================================================
# v4e_nasa7009b_assessment.py —— 依 NASA-STD-7009B 的可信度自評（第四階段）
# =====================================================================
# 任務：依 NASA-STD-7009B（2024）附錄 E，評定本研究模擬的「模型能力」（開發階段，5 個因子）與「結果」（使用階段，6 個因子）
#   的等級（0～4），列出每個因子的證據、未達下一級的原因與提升方式。
#   等級是作者依標準的等級定義所做的判斷（寫在本程式的 FACTORS，附判斷理由）；證據中的數字一律自各程式的精度報告讀取，
#   程式結果改變時，證據與判定隨之更新。
# 【標準的規定】（NASA-STD-7009B, App. E）
#   - 每個因子的等級是階梯式的：要達到某一級，該級的所有條件都須滿足，沒有部分給分。
#   - 各因子互相獨立，不加總、不平均、不互相比較。
#   - 標準只要求評定並報告等級；應達到的門檻由使用結果的單位依決策的重要性訂定。本研究為學術可行性研究，沒有外部決策單位，
#     故不訂門檻，只報告等級與差距。
#   - 本評估為作者自評，不屬於標準所稱的同儕審查。
# 輸入：s1_satellite_summary.csv、s4_landing_dispersion.csv、s5_link_sensitivity.csv、s8_success_criteria.csv、
#       s8_accuracy_by_scenario.csv、v4a_gmat_comparison.csv、v4b_ramc2_comparison.csv、v4c_criteria.csv、v4d_criteria.csv
# 輸出（v4e_nasa7009b_assessment_output/）：
#   v4e_nasa7009b_assessment.csv   各因子的等級、證據、未達下一級的原因、提升方式
#   v4e_nasa7009b_levels.png       各因子等級的長條圖（模型能力評估、結果評估分列）
# 執行： python v4e_nasa7009b_assessment.py
# 說明文件：《專案記錄和專案內容》第 3.23 節
# =====================================================================
import csv
import numpy as np
from config import *


def rows(step, name):
    return list(csv.DictReader(open(out(step, name), encoding="utf-8-sig")))


def evidence():
    """自各程式的精度報告讀取證據數字。"""
    E = {}
    s1 = {r["衛星"]: r for r in rows("s1", "s1_satellite_summary.csv")}
    E["s1"] = (int(s1["全部"]["過境數"]), float(s1["全部"]["每次過境誤差RMS中位數_Hz"]), float(s1["全部"]["RMS中位數換算至F_TX_Hz"]))
    g = rows("v4a", "v4a_gmat_comparison.csv")
    A = [r for r in g if r["比較"].startswith("A") and r["判定"] in ("通過", "未通過")]
    Cc = [r for r in g if r["比較"].startswith("C") and r["判定"] in ("通過", "未通過")]
    pos = lambda tag, item: float(next(r for r in g if r["比較"].startswith(tag) and r["項目"].startswith(item))["差異（GMAT − 本研究）"].split()[0])
    hc = next(r for r in g if r["比較"] == "比較設定" and r["項目"].startswith("比較高度"))["本研究"] + " km"     # v4a 的比較高度 h_c
    E["gmat"] = dict(A_pass=all(r["判定"] == "通過" for r in A), C_pass=all(r["判定"] == "通過" for r in Cc), hc=hc,
                     A_pos=pos("A", "再入介面位置差"), C_pos=pos("C", f"抵達 {hc} 的位置差"),
                     B1=pos("B1", f"{hc} 處地面位置差（沿航向）"), B1_ok=all(r["判定"] != "重大偏差" for r in g if r["比較"].startswith("B1")))
    ev = {r["項目"]: float(r["數值"]) for r in rows("s3", "s3_nominal_events.csv")}
    E["bo_end"] = (ev["黑障結束速度（相對空氣）"] / 1e3, ev["黑障結束高度"])
    b = rows("v4b", "v4b_ramc2_comparison.csv")
    rel = [r for r in b if r["判定"] in ("一致", "重大偏差")]
    E["ramc"] = dict(n_rel=len(rel), n_ok=sum(r["判定"] == "一致" for r in rel),
                     R_ok=[(float(r["高度_km"]), float(r["R（模型÷判據）"])) for r in rel if r["判定"] == "一致"],
                     R_bad=[(float(r["高度_km"]), float(r["R（模型÷判據）"])) for r in rel if r["判定"] == "重大偏差"])
    c = rows("v4c", "v4c_criteria.csv")
    E["v4c"] = [(r["項目"], r["判定"]) for r in c if "v4 原儲存" not in r["項目"]]
    d = rows("v4d", "v4d_criteria.csv")
    E["v4d"] = [(r["項目"], r["判定"]) for r in d]
    sc = rows("s8", "s8_success_criteria.csv")
    E["s8"] = dict(cov_pass=sum(r["涵蓋率判定"] == "通過" for r in sc), area_pass=sum(r["面積判定"] == "通過" for r in sc), n=len(sc))
    sa = rows("s8", "s8_accuracy_by_scenario.csv")
    main = [r for r in sa if r["預測方式"].startswith("主要預測鏈") and r["情境"] != "同一模型（新種子）"]
    E["robust"] = dict(n_scen=len({r["情境"] for r in main}),
                       ok=sorted({r["情境"] for r in main if all(SUCCESS_COVERAGE[0] <= float(x["90%涵蓋率"]) <= SUCCESS_COVERAGE[1]
                                                               for x in main if x["情境"] == r["情境"])}))
    ld = {r["情境"]: r for r in rows("s4", "s4_landing_dispersion.csv")}
    E["n_single"] = sum(k != "全部誤差" and not k.startswith("單因子") for k in ld)
    E["s4"] = (float(ld["全部誤差"]["沿航向1σ_km"]), float(ld["全部誤差"]["沿航向1σ_95CI下_km"]), float(ld["全部誤差"]["沿航向1σ_95CI上_km"]),
               float(ld["單因子變異總和 / 全部誤差變異"]["沿航向變異占比_%"]), float(ld["單因子變異總和 / 全部誤差變異"]["橫向變異占比_%"]))
    ls = rows("s5", "s5_link_sensitivity.csv")
    E["link_db"] = min(float(r["設計假設偏移_dB"]) for r in ls)
    E["link"] = min(float(r["黑障後可收到_%"]) for r in ls if float(r["設計假設偏移_dB"]) == E["link_db"])
    return E


def factors(E):
    """(評估, 因子, 英文, 等級, 證據, 未達下一級的原因, 提升方式)。等級依 NASA-STD-7009B 表 7～11、15～20 的定義判斷。"""
    g, r = E["gmat"], E["ramc"]
    npass = lambda L: f"{sum(j == '通過' for _, j in L)}/{len(L)} 項通過"
    return [
        ("模型能力", "資料來源", "M&S Data Pedigree", 2,
         "參數集中於 config.py，逐項註明文獻（ELS-R100、Sannino、Stardust/Desai、Knacke、NRLMSIS 2.0、IGRA、WGS 84、CCSDS/ECSS）；"
         "無文獻者標為設計假設並做敏感度分析；誤差參數皆有數值估計",
         "鏈路參數、減速傘與主傘直徑、密度擾動相關尺度為設計假設，未能追溯到具代表性的參考系統（3 級要求全部資料可追溯）",
         "以實際任務的發射機、天線與降落傘規格取代設計假設"),
        ("模型能力", "驗證", "M&S Verification", 2,
         f"GMAT 同一物理比對（事先訂定標準）：s2 再入介面位置差 {g['A_pos']:.1f} m、s3 抵達 {g['hc']} 位置差 {g['C_pos']:.0f} m，"
         f"{'皆通過' if g['A_pass'] and g['C_pass'] else '未全部通過'}；"
         f"積分步長與儲存解析度收斂 {npass(E['v4c'])}；樣本數收斂 {npass(E['v4d'])}；座標轉換與 J2 重力以單元測試核對",
         "落點估計（近似貝氏計算）、鏈路預算與電漿查表內插未以獨立實作逐一核對，未涵蓋「所有元件與耦合」的嚴謹驗證（3 級）",
         "以第二套獨立程式（或公開的 ABC 套件）重算估計，並為各模組建立回歸測試"),
        ("模型能力", "確認", "M&S Validation", 2,
         f"頻移模型以 SatNOGS {E['s1'][0]} 次真實過境確認（RMS 中位數 {E['s1'][1]:.1f} Hz）；飛行模型與 GMAT 真實地球（B1）比較，"
         f"{g['hc']} 處沿航向差 {g['B1']:.1f} km，{'未超過' if g['B1_ok'] else '超過'}落點 1σ；黑障模型以 RAM C-II 鼻端反射計確認："
         + "、".join(f"{h:.1f} km 處 R = {x:.1f}" for h, x in r["R_ok"]) + " 在一個數量級內"
         + ("，" + "、".join(f"{h:.1f} km 處 R = {x:.1f}" for h, x in r["R_bad"]) + " 因高空化學非平衡而偏高（只影響黑障開始）" if r["R_bad"] else ""),
         f"比較對象為代表系統（在軌衛星、RAM C-II），不是本研究的返回艙；黑障結束（標稱約 {E['bo_end'][0]:.1f} km/s、{E['bo_end'][1]:.0f} km）與落點估計都沒有飛行資料涵蓋，"
         "確認點未「大幅涵蓋」實際操作範圍（3 級）",
         "取得同級返回艙的再入追蹤資料（黑障結束時刻、頻率紀錄、落點），直接確認黑障結束與落點估計"),
        ("模型能力", "開發技術審查", "M&S Development Technical Review", 0,
         "開發期間沒有書面紀錄的同儕審查（作者自行檢查不屬於標準所稱的同儕審查）",
         "1 級要求非正式的內部同儕審查，且範圍涵蓋資料來源、驗證與確認",
         "請指導老師或同儕依本表逐項審查並留下紀錄，可達 1 級；由課程或系所正式審查可達 2 級"),
        ("模型能力", "開發流程管理", "M&S Development Process/Product Management", 1,
         "以專案記錄文件記載各程式的規格、資料流與修改紀錄（參數表的修改紀錄另列一節）；以 git 版本控制並於各階段加上標籤；成功標準事先訂定",
         "流程未經組織正式核准，需求文件也非正式核准（2 級）",
         "由指導單位核准開發流程與需求文件"),
        ("結果", "使用評估", "M&S Use Assessment", 1,
         "模型類型、應用領域與目的符合本研究的使用（返回艙再入、黑障後通訊與落點估計）；納入與排除的項目已逐條列出",
         "本研究是此模擬的第一次使用，沒有先前的使用紀錄（2 級要求與先前使用只有中度差異）",
         "累積其他任務設定（不同軌道、落點、頻率）的使用紀錄"),
        ("結果", "輸入來源", "M&S Input Pedigree", 2,
         "大部分輸入可追溯至正式文件或公開資料（論文、標準、NOAA IGRA、NRLMSIS 2.0）；重要輸入的不確定度皆有估計",
         "部分輸入為設計假設（鏈路、傘徑、相關尺度），未全部追溯到具代表性的參考（3 級）",
         "同資料來源因子"),
        ("結果", "不確定性描述", "M&S Uncertainty Characterization", 2,
         f"點火、大氣密度、風、阻力係數、量測雜訊、發射機頻偏與漂移以 {MC_SAMPLES} 條蒙地卡羅完整傳遞；統計量附自助法 95% 信賴區間"
         f"（如沿航向 1σ {E['s4'][0]:.1f} km，{E['s4'][1]:.1f}～{E['s4'][2]:.1f} km）；落點區域的校準以 {ROBUST_N} 條新真值確認",
         "模型形式的不確定性（大氣模型版本、黑障模型、導航誤差）未納入抽樣傳遞，只以情境測試或量級分析處理，不符「傳遞所有已知不確定性」（3 級）",
         "把大氣模型版本與黑障天線比例當作抽樣參數納入資料庫，並以量級分析之外的方式納入導航誤差"),
        ("結果", "結果穩健性", "M&S Results Robustness", 3,
         f"單因子散佈量化 {E['n_single']} 類誤差的貢獻；{E['robust']['n_scen']} 種模型假設錯誤的情境以新真值測試；鏈路設計假設偏移 {E['link_db']:+.0f} dB 時仍有 {E['link']:.2f}% 軌跡可收到；"
         f"另有發射頻率、黑障結束高度、天線位置比例、降落傘設計的敏感度；全部誤差與單因子變異總和之比 {E['s4'][3]:.0f}%（沿航向）、{E['s4'][4]:.0f}%（橫向）顯示交互作用小",
         "參數組合的敏感度只在全部誤差的蒙地卡羅中隱含呈現，未系統性量化「許多參數組合」（4 級）",
         "以全域敏感度分析（如 Sobol 指標）量化參數之間的交互作用"),
        ("結果", "使用技術審查", "M&S Use/Analysis Technical Review", 0,
         "結果尚未經同儕審查",
         "1 級要求非正式的內部同儕審查，範圍涵蓋輸入來源、不確定性描述與結果穩健性",
         "同開發技術審查"),
        ("結果", "使用流程管理", "M&S Use Process/Product Management", 1,
         "固定亂數種子、run_all 整合測試、各程式輸出精度報告；資料分組（開發、確認、穩健性）與成功標準事先訂定並記錄",
         "流程未經組織正式核准（2 級）",
         "同開發流程管理"),
    ]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    setup_plot()
    E = evidence()
    F = factors(E)
    with open(out("v4e", "v4e_nasa7009b_assessment.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["評估", "因子", "英文名稱", "等級", "主要證據", "未達下一級的原因", "提升方式"])
        w.writerows(F)
    print("NASA-STD-7009B 自評（0～4 級）：")
    for a, n, en, lv, *_ in F:
        print(f"  {a:6s} {n:10s} {lv}")
    print("已存資料 v4e_nasa7009b_assessment.csv")

    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(F))[::-1]
    col = ["#2a78d6" if a == "模型能力" else "#eb6834" for a, *_ in F]
    ax.barh(y, [f[3] for f in F], color=col, height=0.6)
    for yy, f_ in zip(y, F):
        ax.text(f_[3] + 0.05, yy, str(f_[3]), va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([f"{f_[1]}" for f_ in F])
    ax.set_xlim(0, 4.3); ax.set_xticks(range(5)); ax.set_xlabel("等級（NASA-STD-7009B 附錄 E）")
    ax.axhline(len(F) - 5 - 0.5, color="0.6", lw=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a78d6", label="模型能力評估（開發）"), Patch(color="#eb6834", label="結果評估（使用）")],
              loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out("v4e", "v4e_nasa7009b_levels.png"), dpi=150)
    print("已存圖 v4e_nasa7009b_levels.png")
