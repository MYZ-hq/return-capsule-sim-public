# =====================================================================
# run_all.py —— 端對端整合測試（第三階段）
# ---------------------------------------------------------------------
# 依序執行 s2 → s9，任何一支出錯就停下來並告訴你是哪一支（s1 需要網路資料，另行執行；其輸出已存於 s1_doppler_validation_output/）。
# 圖不會跳出視窗，全部存成 png。改完 config.py 後跑一次，確認整條鏈還是通的。
# 執行： python run_all.py
# =====================================================================
import os, subprocess, sys, time
steps = ["s2_deorbit.py", "s3_reentry.py", "s4_montecarlo.py", "s5_reentry_doppler.py",
         "s7_landing_estimation.py", "s8_credibility.py", "s9_recovery_application.py"]
env = dict(os.environ, MPLBACKEND="Agg")
for s in steps:
    t0 = time.time()
    print(f"\n==================== {s} ====================")
    r = subprocess.run([sys.executable, s], env=env)
    if r.returncode != 0:
        sys.exit(f"\n[失敗] {s} 出錯，請看上面的錯誤訊息。後面的步驟沒有執行。")
    print(f"[完成] {s}（{time.time()-t0:.0f} 秒）")
print("\n全部完成！請檢查各子程式的 *_output 資料夾裡的 png 圖，並確認各段數字互相合理。")
