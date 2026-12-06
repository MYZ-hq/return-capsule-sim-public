// 附錄 B 程式與重現方式
module.exports = (X) => {
  const { P, H1, H2, TABLE, D, AlignmentType } = X;
  const L = AlignmentType.LEFT, CT = AlignmentType.CENTER;
  const g = D.cfg, e = D.env;
  return [
    H1("附錄 B　程式與重現方式"),
    H2("B.1 程式一覽與執行順序"),
    P("全部程式以 Python 撰寫，每支程式只負責一項任務，輸出存於與程式同名、加上 _output 的資料夾。參數集中於 config.py，共用的模型放在 geo.py（地球模型與座標）、atmosphere.py（大氣）、wind.py（探空風）與 plasma.py（電漿與黑障）。"),
    ...TABLE("B", "程式一覽", ["程式", "任務", "主要輸出"], [
      ["s0_check_env", "檢查執行環境", "—"],
      ["s1_doppler_validation", "以 SatNOGS 實測頻率驗證頻移模型", "誤差、頻偏與漂移統計"],
      ["s2_deorbit", "離軌點火、再入介面狀態、落點對準", "再入介面狀態"],
      ["s3_reentry", "三維再入彈道與標稱情況", "標稱軌跡與事件"],
      ["s4_montecarlo", "蒙地卡羅散佈與單因子散佈", "軌跡集合、落點散佈"],
      ["s5_reentry_doppler", "兩站頻移、鏈路、重新收到訊號、搜尋範圍", "頻移資料庫、搜尋範圍"],
      ["s7_landing_estimation", "逐層落點估計與開發驗證", "特徵資料庫、開發驗證精度"],
      ["s8_credibility", "確認驗證與穩健性測試", "成功標準判定、穩健性"],
      ["s9_recovery_application", "回收船時程", "回收時程統計"],
      ["v4a_gmat_deorbit_validation", "以 GMAT 驗證離軌與再入", "比較與分解"],
      ["v4b_ramc2_blackout_validation", "以 RAM C-II 驗證黑障模型", "電子密度比較"],
      ["v4c_step_convergence", "積分步長與儲存解析度收斂", "收斂判定"],
      ["v4d_sample_convergence", "樣本數收斂", "收斂判定"],
      ["v4e_nasa7009b_assessment", "NASA-STD-7009B 可信度自評", "各因子等級"],
    ], [5.2, 6, 4.3], { align: [L, L, L] }),
    P("執行順序為 s0 → s1 → s2 → s3 → s4 → s5 → s7 → s8 → s9，之後依序執行 v4a 至 v4e。s1 需要網路下載 SatNOGS 資料，已下載的資料會快取；s2 至 s9 可由 run_all.py 一次執行。v4a 需要另外安裝 GMAT。"),
    H2("B.2 亂數種子"),
    P(`所有隨機抽樣都使用固定種子，重新執行可得到完全相同的結果。點火誤差的種子為 ${g.mc_seed}，環境誤差為 ${g.mc_seed + 1} 與 ${g.mc_seed + 3}。開發驗證真值的抽選與量測雜訊從 ${g.est_seed} 起，確認驗證的真值從 ${g.s8_seed} 起，穩健性測試再依情境加 10、20 等。確認驗證的種子在方法每次修改後都更換，確保判定用的真值從未用於開發。`),
    H2("B.3 執行環境"),
    P(`本論文的結果以 Python ${e.python} 執行，主要套件版本為 NumPy ${e.numpy}、SciPy ${e.scipy}、Matplotlib ${e.matplotlib}、Skyfield ${e.skyfield}、pymsis ${e.pymsis}。完整的套件清單記錄於 requirements.txt。程式與輸出以 git 管理，本論文對應的版本標籤為 ${e.tag}。`),
  ];
};
