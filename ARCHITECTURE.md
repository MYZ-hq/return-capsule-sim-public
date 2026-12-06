# 架構地圖

```mermaid
%%{init: {"flowchart": {"curve": "step", "nodeSpacing": 60, "rankSpacing": 60, "wrappingWidth": 400}}}%%
flowchart TD
    SN["SatNOGS 實測過境紀錄<br/>（快取 s1_cache/）"]
    S1["<b>s1_doppler_validation.py</b><br/>頻移模型驗證；模型誤差、頻偏、漂移統計<br/>▸ s1_doppler_validation_output/"]
    S2["<b>s2_deorbit.py</b><br/>離軌點火、再入介面狀態<br/>落點對準（呼叫 s3 的 simulate3d()）<br/>▸ s2_deorbit_output/"]
    S3["<b>s3_reentry.py</b><br/>三維再入彈道模型 simulate3d()、標稱情況<br/>▸ s3_reentry_output/"]
    S4["<b>s4_montecarlo.py</b><br/>蒙地卡羅散佈、各類誤差貢獻<br/>▸ s4_montecarlo_output/"]
    S5["<b>s5_reentry_doppler.py</b><br/>NCU 與回收船：頻移資料庫（每條路徑、每個時刻）<br/>可觀測性（仰角、無線電地平線）、鏈路<br/>▸ s5_reentry_doppler_output/"]
    MS["NRLMSIS 2.0 大氣模型（pymsis）<br/>NOAA IGRA 探空（快取 data_cache/）"]
    LIB["<b>atmosphere.py</b>　大氣密度與擾動<br/><b>wind.py</b>　實測風剖面與探空<br/><b>plasma.py</b>　電漿與黑障判斷"]
    S7["<b>s7_landing_estimation.py</b><br/>逐層落點估計 L0～L4（近似貝氏計算）、開發驗證<br/>（風場延伸分析：前一次探空取自 wind.py）<br/>▸ s7_landing_estimation_output/"]
    S8["<b>s8_credibility.py</b><br/>逐層確認驗證（成功標準）、穩健性測試<br/>（呼叫 s2、s4、s5 產生新真值）<br/>▸ s8_credibility_output/"]
    S9["<b>s9_recovery_application.py</b><br/>回收應用：逐層更新的回收船時程、陸地距離<br/>（另讀 s4 落點、s7 未修正面積）<br/>▸ s9_recovery_application_output/"]
    CFG["<b>所有程式共用</b><br/>config.py　參數表、輸出路徑 out()<br/>geo.py　地球模型（WGS 84 + J2）與座標轉換<br/>run_all.py　依序執行 s2 → s9"]
    SN --> S1
    S1 ~~~ S3
    S2 -- "s2_entry_states.npz" --> S4
    S2 -- "s2_entry_states.npz" --> S3
    S3 -- "s3_nominal_trajectory.npz" --> S4
    S4 -- "s4_mc_trajectories.pkl" --> S7
    S4 -- "s4_mc_trajectories.pkl" --> S5
    S5 -- "s5_doppler_database.pkl" --> S7
    S1 -- "s1_pass_errors.csv" --> S7
    MS --> LIB
    LIB -- "密度、風、黑障" --> S3
    LIB -- "密度擾動、風剖面抽樣" --> S4
    LIB -- "駐點電漿" --> S5
    S7 -- "s7_feature_database.npz" --> S8
    S8 -- "s8_estimates.csv" --> S9
```

## 第四階段：驗證程式（另行執行，不在 run_all 內）

```mermaid
%%{init: {"flowchart": {"curve": "step", "nodeSpacing": 60, "rankSpacing": 60, "wrappingWidth": 400}}}%%
flowchart TD
    GM["NASA GMAT R2026a<br/>（命令列版 GmatConsole）"]
    IA["s2_deorbit_output/s2_entry_states.npz<br/>s3_reentry_output/s3_nominal_trajectory.npz<br/>s4_montecarlo_output/s4_landing_dispersion.csv"]
    V4A["<b>v4a_gmat_deorbit_validation.py</b><br/>GMAT 驗證離軌飛行（s2）與再入段至開傘前的比較高度（s3）<br/>▸ v4a_gmat_deorbit_validation_output/"]
    RC["RAM C-II 飛行資料<br/>（Grantham 1970，NASA TN D-6062）"]
    IB["plasma.py、atmosphere.py（NRLMSIS 2.0）<br/>s3_reentry_output/s3_nominal_trajectory.npz"]
    V4B["<b>v4b_ramc2_blackout_validation.py</b><br/>RAM C-II 驗證黑障模型<br/>▸ v4b_ramc2_blackout_validation_output/"]
    IC["s2、s3（simulate3d()）、s4 的 env_samples()<br/>s1、s8 的精度報告（判定標準）"]
    V4C["<b>v4c_step_convergence.py</b><br/>積分誤差容許值、最大步長、儲存解析度的收斂<br/>▸ v4c_step_convergence_output/"]
    ID["s4_landing_points.csv、s5 的搜尋範圍輸入<br/>s5_doppler_database.pkl、s7_feature_database.npz"]
    V4D["<b>v4d_sample_convergence.py</b><br/>蒙地卡羅樣本數、資料庫大小的收斂<br/>▸ v4d_sample_convergence_output/"]
    IE["s1、s4、s5、s8、v4a～v4d 的精度報告"]
    V4E["<b>v4e_nasa7009b_assessment.py</b><br/>NASA-STD-7009B 可信度自評（11 個因子）<br/>▸ v4e_nasa7009b_assessment_output/"]
    GM --> V4A
    IA --> V4A
    RC --> V4B
    IB --> V4B
    IC --> V4C
    ID --> V4D
    IE --> V4E
```

執行順序：v4a、v4b 可隨時執行；v4c、v4d 須在 s8 之後（判定標準與資料庫取自 s1、s7、s8）；v4e 最後執行。


```
return_capsule_sim/
├── ARCHITECTURE.md
├── config.py                      參數表；out(step, name) → <子程式檔名>_output/<name>
├── geo.py                         地球模型（WGS 84 + J2，可切換正球體）與座標轉換
├── atmosphere.py                  大氣密度與擾動
├── wind.py                        實測風剖面
├── plasma.py                      電漿與黑障判斷
├── s0_check_env.py                環境檢查（無輸出）
├── s1_doppler_validation.py
├── s1_doppler_validation_output/        s1_pass_errors.csv  s1_error_model.csv  s1_satellite_summary.csv  s1_measured_vs_model.png  s1_error_statistics.png
├── s2_deorbit.py
├── s2_deorbit_output/             s2_entry_states.npz  s2_targeting.csv  s2_entry_dispersion.csv  s2_entry_conditions.png
├── s3_reentry.py
├── s3_reentry_output/             s3_nominal_trajectory.npz  s3_nominal_events.csv  s3_nominal_profile.png
├── s4_montecarlo.py
├── s4_montecarlo_output/          s4_mc_trajectories.pkl  s4_landing_dispersion.csv  s4_landing_points.csv  s4_landing_dispersion.png  s4_trajectories_3d.png
├── s5_reentry_doppler.py
├── s5_reentry_doppler_output/     s5_doppler_database.pkl  s5_visibility.csv  s5_blackout_exit_summary.csv  s5_blackout_exit_per_trajectory.csv  s5_receiver_search_range.csv  s5_link_budget.csv  s5_link_sensitivity.csv
│                                  s5_nominal_blackout_sensitivity.csv  s5_nominal_stagnation.csv  s5_doppler_and_elevation.png  s5_reacquisition_distributions.png
├── s7_landing_estimation.py
├── s7_landing_estimation_output/  s7_feature_database.npz  s7_n_accept_tuning.csv  s7_dev_accuracy_by_layer.csv  s7_dev_accuracy_by_station.csv  s7_dev_wind_extension.csv  s7_dev_calibration.csv
│                                  s7_dev_estimates.csv  s7_dev_accuracy_by_layer.png  s7_dev_median_case.png  s7_dev_calibration.png
├── s8_credibility.py
├── s8_credibility_output/         s8_success_criteria.csv  s8_accuracy_by_scenario.csv  s8_confirmation_calibration.csv  s8_estimates.csv  s8_confirmation.png  s8_robustness.png
├── s9_recovery_application.py
├── s9_recovery_application_output/       s9_recovery_summary.csv  s9_recovery_cases.csv  s9_ship_distance_and_land.png
├── v4a_gmat_deorbit_validation.py
├── v4a_gmat_deorbit_validation_output/   v4a_gmat_comparison.csv  v4a_gmat_atmosphere_check.csv  v4a_gmat_differences.png
│                                  gmat_*.script（GMAT 腳本；gmat_view_deorbit.script 為圖形介面展示用）  gmat_*_events.txt  gmat_*_steps.txt
├── v4b_ramc2_blackout_validation.py
├── v4b_ramc2_blackout_validation_output/ v4b_ramc2_flight_data.csv  v4b_ramc2_model_profile.csv  v4b_ramc2_comparison.csv
│                                  v4b_ramc2_crossing_altitudes.csv  v4b_capsule_blackout_sensitivity.csv  v4b_ramc2_electron_density.png
├── v4c_step_convergence.py
├── v4c_step_convergence_output/  v4c_criteria.csv  v4c_coast_convergence.csv  v4c_reentry_convergence.csv  v4c_storage_convergence.csv  v4c_convergence.png
├── v4d_sample_convergence.py
├── v4d_sample_convergence_output/ v4d_criteria.csv  v4d_dispersion_vs_n.csv  v4d_search_range_vs_n.csv  v4d_database_size.csv  v4d_sample_convergence.png
├── v4e_nasa7009b_assessment.py
├── v4e_nasa7009b_assessment_output/ v4e_nasa7009b_assessment.csv  v4e_nasa7009b_levels.png
├── run_all.py                     依序執行 s2 → s9（s1 需要網路資料，v4a～v4e 為驗證程式，另行執行）
├── data_cache/  s1_cache/         外部資料快取
├── 書面報告/                      論文（docx、PDF）；_build/：build_report.js（組裝）、chapters/（各章）、make_figures.py（圖與 thesis_data.json）
└── 專案記錄和專案內容.md          正式技術文件
```
