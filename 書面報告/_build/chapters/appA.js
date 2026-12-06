// 附錄 A 參數依據
module.exports = (X) => {
  const { P, H1, H2, TABLE, tabRef, C, D, fx, AlignmentType } = X;
  const L = AlignmentType.LEFT, CT = AlignmentType.CENTER;
  const g = D.cfg;
  const DA = "設計假設";
  return [
    H1("附錄 A　參數依據"),
    P(`本附錄列出模擬使用的主要參數與依據。有文獻依據者註明出處；找不到公開值、由本研究自行設定者標為「設計假設」，並說明如何檢驗其影響。所有參數集中在程式的參數表（config.py），修改時記錄日期與理由。`),
    H2("A.1 任務、返回艙與降落傘"),
    P(`返回艙的質量、截面積與阻力係數決定彈道係數 β = m/(C_{D}A)，進而決定減速歷程與黑障結束的狀態。降落傘則在黑障結束之後才展開，只影響下降時間與風漂移。同級返回艙的降落傘規格少有公開資料，本研究仿照 Stardust 的兩段式設計 ${C("desai")}，尺寸未公開的部分以設計假設補足，並以終端速度積分比較不同設計（5.3 節）。`),
    ...TABLE("A", "任務、返回艙與降落傘參數", ["參數", "本研究採用", "依據"], [
      ["在軌高度、傾角", `${fx(g.orbit_alt_km, 0)} km、${fx(g.inc, 1)}°`, `ELS-R100 ${C("saito")}`],
      ["離軌點火量、推力、點火時質量", `${fx(g.dv, 0)} m/s、${fx(g.thrust, 0)} N、${fx(g.m_burn, 0)} kg`, `ELS-R100 ${C("saito")}`],
      ["再入介面高度", `${fx(g.ei_alt_km, 0)} km`, C("burkhardt")],
      ["返回艙質量、截面積、C_{D}", `${fx(g.capsule_mass, 0)} kg、${fx(Math.PI * g.capsule_d ** 2 / 4, 2)} m^{2}、${g.capsule_cd}`, `ELS-R100 ${C("saito")}`],
      ["熱盾曲率半徑", `${g.nose_r} m（只影響熱通量）`, `同為約 30 kg 級的返回艙 ${C("sannino")}`],
      ["減速傘展開條件、C_{D}", `Mach ${g.drogue_mach}、${g.drogue_cd}`, `Stardust 約 Mach 1.37 ${C("desai")}；盤隙帶傘 ${C("knacke")}`],
      ["減速傘直徑", `${g.drogue_d} m（取返回艙直徑）`, DA],
      ["主傘展開高度、C_{D}", `${fx(g.chute_alt_km, 0)} km、${g.chute_cd}`, `Stardust 約 3.1 km ${C("desai")}；平面圓形傘 ${C("knacke")}`],
      ["主傘直徑", `${g.chute_d} m（海平面終端速度約 4.6 m/s）`, DA],
      ["減速傘、主傘充氣時間", `${g.drogue_inflate} s、${g.chute_inflate} s`, DA],
    ], [4.6, 5.2, 4.7], { align: [L, L, L] }),
    H2("A.2 環境與誤差"),
    ...TABLE("A", "環境與誤差參數", ["參數", "本研究採用", "依據"], [
      ["基準大氣", `NRLMSIS 2.0，${g.mission_date.slice(0, 10)}，F10.7 = ${g.f107}`, C("emmert")],
      ["密度擾動大小（3σ）", "20 km 以下 5%，線性增至 100 km 的 25%", `Stardust 分析中 GRAM 的 ±5%～±25% ${C("desai")}`],
      ["密度擾動相關尺度", `${fx(g.dens_corr_km, 0)} km`, `${DA}（GRAM 未公開；第八章以 30 km 檢驗）`],
      ["風場", `${g.wind_label}，前後各 ${g.wind_months} 個月，${g.n_wind} 筆`, `NOAA IGRA ${C("igra")}`],
      ["點火量誤差", `1σ ${fx(g.sig_dv * 100, 2)}%`, C("sannino")],
      ["推力方向誤差", `1σ ${fx(g.sig_point, 2)}°（俯仰、偏航各自）`, C("saito")],
      ["點火時刻誤差", `1σ ${fx(g.sig_tign, 2)} s`, C("sannino")],
      ["返回艙阻力係數誤差", `1σ ${fx(g.sig_cd * 100, 1)}%`, C("sannino")],
      ["降落傘阻力係數誤差", `均勻 ±${fx(g.chute_cd_disp * 100, 0)}%`, C("desai")],
    ], [4.6, 5.2, 4.7], { align: [L, L, L] }),
    H2("A.3 通訊、接收與估計"),
    P(`鏈路參數沒有同級返回艙的公開值，因此以設計假設設定，並以整體偏移 −30 至 +10 dB 的敏感度分析檢驗（6.3 節）。估計方法的參數中，第一個訊號時刻的不確定度與量測窗長度屬設計假設；接受樣本數則由資料庫內的留一法選定，不是人為指定。`),
    ...TABLE("A", "通訊、接收與估計參數", ["參數", "本研究採用", "依據"], [
      ["發射頻率", `${(g.f_tx / 1e9).toFixed(1)} GHz（S 頻段）`, `福爾摩沙衛星五號的遙測與遙控採 S 頻段 ${C("eoportal")}`],
      ["發射機頻率容許誤差", `±${g.tx_tol_ppm} ppm`, `${C("ccsds401", "ecss5005")}`],
      ["發射功率、天線增益、饋線損失", `${g.tx_power} W、${g.tx_gain} dBi、${g.tx_loss} dB`, DA],
      ["極化損失、大氣吸收", `${g.pol_loss} dB、${g.atm_loss} dB`, "線極化對圓極化的標準值；ITU-R P.676 的量級"],
      ["接收 G/T（NCU、回收船）", `${g.gt_ncu}、${g.gt_ship} dB/K`, DA],
      ["NCU 天線位置", `${g.ncu_lat}°N、${g.ncu_lon}°E（科學四館建物中心）`, C("osm")],
      ["NCU 天線高度", `${g.ncu_alt} m（地面約 127 m 加頂樓約 33 m）`, `${DA}（估計）`],
      ["NCU 最低仰角、船載天線高度", `${g.min_elev}°、${g.ship_alt} m`, DA],
      ["擷取的偵測機率、誤警率", `${g.acq_pd}、10^{−6}`, "Albersheim 公式"],
      ["量測輸出率", `${g.obs_rate} Hz`, DA],
      ["第一個訊號時刻的不確定度", `${g.t1_sig} s（1σ）`, `${DA}（電漿衰減為漸變）`],
      ["量測窗半寬（一般、傘降段）", `${g.halfwin} s、${g.descent_halfwin} s`, DA],
      ["接受樣本數候選", g.n_accept.join("、"), "以留一法選定"],
      ["成功標準", `涵蓋率 ${g.cov_lo}～${g.cov_hi}；面積縮小 ≥ ${g.area_ratio} 倍`, "確認驗證前訂定"],
      ["回收船航速、回收時限", `${g.ship_kmh} km/h、${fx(g.recovery_h, 0)} h`, `ELS-R100 ${C("saito")}`],
    ], [4.6, 5.2, 4.7], { align: [L, L, L] }),
  ];
};
