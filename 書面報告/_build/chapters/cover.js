// 封面
module.exports = (X) => {
  const { Paragraph, TextRun, AlignmentType } = X;
  const center = (t, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: o.before || 0, after: o.after || 0, line: 360 },
    children: [new TextRun({ text: t, size, bold: o.bold })] });
  return [
    center("期末專題報告", 32, { before: 1800, after: 1200 }),
    center("在軌實驗返回艙再入通訊之", 40, { bold: true }),
    center("都卜勒頻移預測與回收規劃模擬", 40, { bold: true, after: 400 }),
    center("Simulation of Doppler Frequency Prediction and Recovery Planning", 26, { after: 0 }),
    center("for Re-entry Communication of an In-Orbit Experiment Return Capsule", 26, { after: 2400 }),
    center("作者：馬允中", 28, { after: 2400 }),
    center("中華民國一一五年十二月", 28),
  ];
};
