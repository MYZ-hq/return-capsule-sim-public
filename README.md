# 低軌返回艙再入黑障後的都卜勒頻移與落點估計模擬

小型在軌實驗返回艙再入大氣時，電漿層會造成通訊黑障。本專案模擬離軌點火、三維再入、蒙地卡羅散佈與黑障判定。在此基礎上求出黑障後接收機需要搜尋的頻率範圍與時間窗，再以重新收到的都卜勒頻移逐層估計落點與 90% 信賴區域。模型另以 SatNOGS 實測頻率、NASA GMAT 與 RAM C-II 飛行資料檢驗，並依 NASA-STD-7009B 評估可信度。

- 論文：[`書面報告/書面報告.pdf`](書面報告/書面報告.pdf)
- 詳細規格、結果與修改紀錄：[`專案記錄和專案內容.md`](專案記錄和專案內容.md)
- 程式架構與資料流：[`ARCHITECTURE.md`](ARCHITECTURE.md)

## 資料夾結構

| 檔案 | 任務 |
|---|---|
| `config.py` | 參數表（所有程式共用）；模擬其他任務時只需修改「A. 任務情境」 |
| `geo.py`、`atmosphere.py`、`wind.py`、`plasma.py` | 共用工具：地球模型（WGS 84 + J2）、大氣密度與擾動、探空風場、再入電漿與黑障判定 |
| `s0_check_env.py` | 環境檢查 |
| `s1_doppler_validation.py` | 以 SatNOGS 真實衛星過境驗證都卜勒頻移模型 |
| `s2_deorbit.py` | 離軌點火、落點對準與點火誤差的再入介面狀態 |
| `s3_reentry.py` | 三維再入彈道模型與標稱情況 |
| `s4_montecarlo.py` | 蒙地卡羅落點散佈與各類誤差的貢獻 |
| `s5_reentry_doppler.py` | 各接收站的頻移、鏈路、黑障後重新收到訊號與搜尋範圍 |
| `s7_landing_estimation.py` | 以黑障後的頻移資料逐層估計落點（近似貝氏計算） |
| `s8_credibility.py` | 確認驗證與穩健性測試 |
| `s9_recovery_application.py` | 回收應用 |
| `v4a`～`v4e_*.py` | GMAT 比對、RAM C-II 黑障驗證、積分步長與儲存解析度收斂、樣本數收斂、NASA-STD-7009B 自評 |
| `run_all.py` | 依序執行 s2～s9 |
| `書面報告/_build/` | 論文用圖（`make_figures.py`，只讀程式輸出繪圖）與論文建置腳本 |

每支程式的輸出存在與它同名的 `<程式名>_output/` 資料夾。

## 執行

```
pip install -r requirements.txt
python s0_check_env.py
python s1_doppler_validation.py      # 需要網路（SatNOGS 公開資料，第一次執行時下載）
python run_all.py                    # s2 → s3 → s4 → s5 → s7 → s8 → s9
python v4b_ramc2_blackout_validation.py
python v4c_step_convergence.py
python v4d_sample_convergence.py
python v4e_nasa7009b_assessment.py
python v4a_gmat_deorbit_validation.py   # 需要 NASA GMAT R2026a（安裝路徑見檔頭）
```

- 環境：Python 3.14，套件版本見 `requirements.txt`。
- 所有亂數都有固定種子，重新執行會得到相同的結果。
- 蒙地卡羅 10000 條軌跡（s4）在 8 核心上約需 1 小時，確認驗證（s8）約 20 分鐘。
- 探空風場資料（NOAA IGRA）會在第一次執行時自動下載。

## 不含的資料

公開版只放程式、文件與論文 PDF，不含程式執行後產生的資料。`*_output/` 資料夾是空的，依上列順序執行程式即可重新產生。這些資料包括：
- 精度報告與逐條資料（CSV）
- 圖表
- 模擬資料庫
- 每條軌跡的逐點資料（`config.EXPORT_TIMESERIES`，約 9 GB）

各統計結果與其計算依據的對照見專案記錄 2.8 節。
