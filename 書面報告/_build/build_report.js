// 書面報告產生器（docx）
// 執行： NODE_PATH=<含 docx 套件的 node_modules> node 書面報告/_build/build_report.js
// 圖檔來源：書面報告/figures（由 make_figures.py 產生）
const fs = require("fs");
const path = require("path");
const D = require("docx");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, HeadingLevel, TabStopType, PageBreak, Footer, PageNumber, NumberFormat,
  TableOfContents, ShadingType, VerticalAlign, SectionType,
  MathRun, MathFraction, MathRadical, MathSubScript, MathSuperScript, MathSubSuperScript,
} = D;
const DMath = D.Math;

// ---------- 交互參照（Word 內建：書籤 + REF 欄位 \h，Ctrl+點擊可跳至被引用處） ----------
class RefAttr extends D.XmlAttributeComponent { constructor(o) { super(o); this.xmlKeys = { instr: "w:instr" }; } }
class RefField extends D.XmlComponent {
  constructor(bm, run) { super("w:fldSimple"); this.root.push(new RefAttr({ instr: `REF ${bm} \\h` })); this.root.push(run); }
}
const XR = (bm, text) => `\u0001${bm}\u0003${text}\u0002`;     // 參照（連到書籤）
const BM = (bm, text) => `\u0004${bm}\u0003${text}\u0002`;     // 書籤（被參照的位置）
const REFS_USED = new Set(), BMS_MADE = new Set();
const LOF = [], LOT = [];                                       // 圖目錄、表目錄的條目
const plain = (t) => String(t).replace(/[\u0001\u0004][^\u0003]*\u0003([^\u0002]*)\u0002/g, "$1");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "figures");
const OUT = process.env.OUT || path.join(ROOT, "書面報告.docx");

// ---------- 版面 ----------
const CM = 567;                         // 1 cm = 567 twips
const PAGE_W = 11906, PAGE_H = 16838;   // A4
const M_LEFT = 3 * CM, M_RIGHT = Math.round(2.5 * CM), M_TOP = Math.round(2.5 * CM), M_BOTTOM = Math.round(2.5 * CM);
const TEXT_W = PAGE_W - M_LEFT - M_RIGHT;
const FONT = { ascii: "Times New Roman", hAnsi: "Times New Roman", eastAsia: "標楷體", cs: "Times New Roman" };
const BODY = 24;                        // 12 pt
const LINE = 360;                       // 1.5 倍行距

// ---------- 引用 ----------
const REFS = {
  rybak: 'J. P. Rybak and R. J. Churchill, "Progress in reentry communications," IEEE Trans. Aerosp. Electron. Syst., vol. AES-7, no. 5, pp. 879–894, Sep. 1971.',
  hartunian: 'R. A. Hartunian, G. E. Stewart, S. D. Fergason, T. J. Curtiss, and R. W. Seibold, "Causes and mitigation of radio frequency (RF) blackout during reentry of reusable launch vehicles," The Aerospace Corporation, El Segundo, CA, USA, Rep. ATR-2007(5309)-1, Jan. 2007.',
  hatakenaka: 'R. Hatakenaka, K. Miyazaki, Y. Watanabe, T. Imada, R. Nakamura, T. Nagata, K. Fujimoto, and K. Tanabe, "Thermal design of HTV small re-entry capsule," in Proc. 47th Int. Conf. Environmental Systems (ICES), Charleston, SC, USA, 2017.',
  saito: 'T. Saito, T. Kuwahara, Y. Ishihara, S. Fujita, Y. Saito, N. Sugimura, Y. Sato, and K. Nakura, "Simulation evaluation of re-entry control technique for small satellite ELS-R100," J. Evolving Space Activities, vol. 2, Art. no. 216, 2024, doi: 10.57350/jesa.216.',
  ali: 'I. Ali, N. Al-Dhahir, and J. E. Hershey, "Doppler characterization for LEO satellites," IEEE Trans. Commun., vol. 46, no. 3, pp. 309–313, Mar. 1998.',
  hoots: 'F. R. Hoots and R. L. Roehrich, "Models for propagation of NORAD element sets," Spacetrack Rep. No. 3, Aerospace Defense Command, Peterson AFB, CO, USA, Dec. 1980.',
  vallado06: 'D. A. Vallado, P. Crawford, R. Hujsak, and T. S. Kelso, "Revisiting Spacetrack Report #3," in Proc. AIAA/AAS Astrodynamics Specialist Conf., Keystone, CO, USA, 2006, AIAA 2006-6753.',
  wgs84: 'National Imagery and Mapping Agency, "Department of Defense World Geodetic System 1984: Its definition and relationships with local geodetic systems," NIMA TR8350.2, 3rd ed., Amendment 1, Jan. 2000.',
  curtis: 'H. D. Curtis, Orbital Mechanics for Engineering Students, 3rd ed. Oxford, U.K.: Butterworth-Heinemann, 2014.',
  vallado13: 'D. A. Vallado, Fundamentals of Astrodynamics and Applications, 4th ed. Hawthorne, CA, USA: Microcosm Press, 2013.',
  burkhardt: 'H. Burkhardt, M. Sippel, G. Krülle, R. Janovsky, M. Kassebom, H. Lübberstedt, O. Romberg, and B. Fritsche, "Evaluation of propulsion systems for satellite end-of-life de-orbiting," in Proc. 38th AIAA/ASME/SAE/ASEE Joint Propulsion Conf., Indianapolis, IN, USA, Jul. 2002, AIAA 2002-4208.',
  allen: 'H. J. Allen and A. J. Eggers, Jr., "A study of the motion and aerodynamic heating of ballistic missiles entering the earth\'s atmosphere at high supersonic speeds," NACA Rep. 1381, 1958.',
  vinh: 'N. X. Vinh, A. Busemann, and R. D. Culp, Hypersonic and Planetary Entry Flight Mechanics. Ann Arbor, MI, USA: Univ. of Michigan Press, 1980.',
  sutton: 'K. Sutton and R. A. Graves, Jr., "A general stagnation-point convective heating equation for arbitrary gas mixtures," NASA TR R-376, Nov. 1971.',
  emmert: 'J. T. Emmert et al., "NRLMSIS 2.0: A whole-atmosphere empirical model of temperature and neutral species densities," Earth Space Sci., vol. 8, no. 3, Art. no. e2020EA001321, 2021, doi: 10.1029/2020EA001321.',
  metropolis: 'N. Metropolis and S. Ulam, "The Monte Carlo method," J. Amer. Statist. Assoc., vol. 44, no. 247, pp. 335–341, 1949.',
  ssncu: '國立中央大學太空科學與工程學系，「國立中央大學太空科學與工程學系」。[Online]. Available: https://www.ss.ncu.edu.tw (accessed Dec. 4, 2026).',
  osm: 'OpenStreetMap contributors, "科學四館," OpenStreetMap, way 202691135. [Online]. Available: https://www.openstreetmap.org/way/202691135 (accessed Dec. 4, 2026).',
  satnogs: 'Libre Space Foundation, "SatNOGS Network." [Online]. Available: https://network.satnogs.org (accessed Nov. 23, 2026).',
  satnogsdb: 'Libre Space Foundation, "SatNOGS DB." [Online]. Available: https://db.satnogs.org (accessed Nov. 23, 2026).',
  skyfield: 'B. Rhodes, "Skyfield: High precision research-grade positions for planets and Earth satellites generator," Astrophysics Source Code Library, ascl:1907.024, 2019.',
  numpy: 'C. R. Harris et al., "Array programming with NumPy," Nature, vol. 585, pp. 357–362, 2020, doi: 10.1038/s41586-020-2649-2.',
  scipy: 'P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," Nat. Methods, vol. 17, pp. 261–272, 2020, doi: 10.1038/s41592-019-0686-2.',
  sannino: 'A. Sannino, D. De Prisco, S. Cassese, S. Mungiguerra, A. Cecere, and R. Savino, "Re-entry comparison of a spacecraft in low Earth orbit: Propulsion-assisted vs. non-propulsive configurations," Aerospace, vol. 12, no. 2, Art. no. 79, 2025, doi: 10.3390/aerospace12020079.',
  knacke: 'T. W. Knacke, Parachute Recovery Systems Design Manual, NWC TP 6575. China Lake, CA, USA: Naval Weapons Center, 1991.',
  jaxahy2: 'Japan Aerospace Exploration Agency, "Overview: Capsule recovery," Hayabusa2 Project Topics, Dec. 4, 2020. [Online]. Available: https://www.hayabusa2.jaxa.jp/en/topics/20201204_ts3 (accessed Dec. 1, 2026).',
  anderson: 'J. D. Anderson, Jr., Hypersonic and High-Temperature Gas Dynamics, 2nd ed. Reston, VA, USA: AIAA, 2006.',
  nist: 'P. J. Linstrom and W. G. Mallard, Eds., NIST Chemistry WebBook, NIST Standard Reference Database 69. Gaithersburg, MD, USA: National Institute of Standards and Technology, doi: 10.18434/T4D303.',
  chen: 'F. F. Chen, Introduction to Plasma Physics and Controlled Fusion, 3rd ed. Cham, Switzerland: Springer, 2016.',
  mckay: 'M. D. McKay, R. J. Beckman, and W. J. Conover, "A comparison of three methods for selecting values of input variables in the analysis of output from a computer code," Technometrics, vol. 21, no. 2, pp. 239–245, 1979, doi: 10.1080/00401706.1979.10489755.',
  saltelli: 'A. Saltelli et al., Global Sensitivity Analysis: The Primer. Chichester, U.K.: Wiley, 2008.',
  efron: 'B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.',
  desai: 'P. N. Desai, D. T. Lyons, J. Tooley, and J. Kangas, "Entry, descent, and landing operations analysis for the Stardust entry capsule," J. Spacecraft Rockets, vol. 45, no. 6, pp. 1262–1268, 2008, doi: 10.2514/1.37090.',
  earthgram: 'NASA Marshall Space Flight Center, "Earth Global Reference Atmospheric Model (Earth-GRAM) user guide," NASA/TM-20210022157, 2021.',
  igra: 'I. Durre, R. S. Vose, and D. B. Wuertz, "Overview of the Integrated Global Radiosonde Archive," J. Climate, vol. 19, no. 1, pp. 53–68, 2006, doi: 10.1175/JCLI3594.1.',
  beaumont: 'M. A. Beaumont, W. Zhang, and D. J. Balding, "Approximate Bayesian computation in population genetics," Genetics, vol. 162, no. 4, pp. 2025–2035, 2002, doi: 10.1093/genetics/162.4.2025.',
  wilson: 'E. B. Wilson, "Probable inference, the law of succession, and statistical inference," J. Amer. Statist. Assoc., vol. 22, no. 158, pp. 209–212, 1927, doi: 10.1080/01621459.1927.10502953.',
  nasa7009: 'National Aeronautics and Space Administration, "Standard for models and simulations," NASA-STD-7009B, Washington, DC, USA, Mar. 2024.',
  gmat: 'NASA Goddard Space Flight Center, General Mission Analysis Tool (GMAT), version R2026a, 2026. [Online]. Available: https://software.nasa.gov',
  jgm3: 'B. D. Tapley et al., "The Joint Gravity Model 3," J. Geophys. Res. Solid Earth, vol. 101, no. B12, pp. 28029–28049, 1996, doi: 10.1029/96JB01645.',
  nrlmsise00: 'J. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues," J. Geophys. Res. Space Phys., vol. 107, no. A12, Art. no. 1468, 2002, doi: 10.1029/2002JA009430.',
  grantham: 'W. L. Grantham, "Flight results of a 25 000-foot-per-second reentry experiment using microwave reflectometers to measure plasma electron density and standoff distance," NASA TN D-6062, Dec. 1970.',
  gfzkp: 'J. Matzka, O. Bronkalla, K. Tornow, K. Elger, and C. Stolle, "Geomagnetic Kp index," V. 1.0, GFZ Data Services, Potsdam, Germany, 2021, doi: 10.5880/Kp.0001.',
  ccsds401: 'Consultative Committee for Space Data Systems, "Radio frequency and modulation systems—Part 1: Earth stations and spacecraft," CCSDS 401.0-B-32, Blue Book, Washington, DC, USA, 2021.',
  ecss5005: 'European Cooperation for Space Standardization, "Space engineering: Radio frequency and modulation," ECSS-E-ST-50-05C, Noordwijk, The Netherlands, Jul. 2008.',
  eoportal: 'European Space Agency, "FORMOSAT-5," eoPortal Satellite Missions Directory. [Online]. Available: https://www.eoportal.org/satellite-missions/formosat-5 (accessed Dec. 2, 2026).',
  montenbruck: 'O. Montenbruck and P. Ramos-Bosch, "Precision real-time navigation of LEO satellites using global positioning system measurements," GPS Solutions, vol. 12, no. 3, pp. 187–198, 2008, doi: 10.1007/s10291-007-0080-x.',
  matplotlib: 'J. D. Hunter, "Matplotlib: A 2D graphics environment," Comput. Sci. Eng., vol. 9, no. 3, pp. 90–95, 2007, doi: 10.1109/MCSE.2007.55.',
};
const order = [];
function C(...keys) {
  const n = keys.map((k) => {
    if (!REFS[k]) throw new Error("unknown ref " + k);
    if (!order.includes(k)) order.push(k);
    return order.indexOf(k) + 1;
  });
  return n.map((i) => XR(`_Ref_cite_${i}`, `[${i}]`)).join(", ");
}

// ---------- 文字（_{下標}、^{上標}） ----------
function runs(text, o = {}) {
  const out = [];
  for (const seg of String(text).split(/([\u0001\u0004][^\u0003]*\u0003[^\u0002]*\u0002)/)) {
    if (seg === "") continue;
    if (seg[0] === "\u0001" || seg[0] === "\u0004") {
      const [bm, t] = seg.slice(1, -1).split("\u0003");
      if (seg[0] === "\u0001") { REFS_USED.add(bm); out.push(new RefField(bm, new TextRun({ text: t, ...o }))); }
      else { BMS_MADE.add(bm); out.push(new D.Bookmark({ id: bm, children: [new TextRun({ text: t, ...o })] })); }
      continue;
    }
    for (const p of seg.split(/(_\{[^}]*\}|\^\{[^}]*\})/)) {
      if (p === "") continue;
      if (p.startsWith("_{")) out.push(new TextRun({ text: p.slice(2, -1), subScript: true, ...o }));
      else if (p.startsWith("^{")) out.push(new TextRun({ text: p.slice(2, -1), superScript: true, ...o }));
      else out.push(new TextRun({ text: p, ...o }));
    }
  }
  return out;
}
const P = (text, o = {}) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED,
  indent: o.noIndent ? undefined : { firstLine: 480 }, spacing: { line: LINE, after: 0 }, ...o.p,
});
function bullets(items) {
  return items.map((t) => new Paragraph({
    children: runs(t.replace(/^•\s*/, "")), alignment: AlignmentType.JUSTIFIED,
    numbering: { reference: "bul", level: 0 }, spacing: { line: LINE, after: 0 },
  }));
}
const numbered = (items) => items.map((t, i) => new Paragraph({
  children: runs(`(${i + 1}) ${t}`), alignment: AlignmentType.JUSTIFIED,
  indent: { left: 840, hanging: 420 }, spacing: { line: LINE, after: 0 },
}));
// 依據對照（環境變數 PROV = 輸出檔路徑時啟用）：記錄每一節讀取了哪個程式輸出檔的哪些欄位、哪些圖檔；不影響文件內容
const PROV = process.env.PROV ? new Map() : null;
const POS = { ch: "", sec: "", sub: "" };
const prov = (file, col) => { if (!PROV) return; const k = [POS.ch, POS.sec, POS.sub, file, col].join("\u0001"); PROV.set(k, (PROV.get(k) || 0) + 1); };
const H1 = (t) => { POS.ch = t; POS.sec = POS.sub = ""; return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], pageBreakBefore: true, alignment: AlignmentType.CENTER }); };
const H2 = (t) => { POS.sec = t; POS.sub = ""; return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] }); };
const H3 = (t) => { POS.sub = t; return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] }); };

// ---------- 數學式 ----------
function mparse(s) {
  const out = [];
  let i = 0, buf = "";
  const flush = () => { if (buf) { out.push({ t: "run", s: buf }); buf = ""; } };
  const group = () => {           // s[i] === '{'
    let d = 0, j = i;
    for (; j < s.length; j++) { if (s[j] === "{") d++; else if (s[j] === "}") { d--; if (d === 0) break; } }
    const g = s.slice(i + 1, j); i = j + 1; return g;
  };
  const lastBase = () => {
    flush();
    const last = out.pop();
    if (last && last.t === "run" && last.s.length > 1) { out.push({ t: "run", s: last.s.slice(0, -1) }); return { t: "run", s: last.s.slice(-1) }; }
    return last;
  };
  while (i < s.length) {
    if (s.startsWith("\\frac", i)) { flush(); i += 5; const a = group(), b = group(); out.push({ t: "frac", a, b }); }
    else if (s.startsWith("\\sqrt", i)) { flush(); i += 5; out.push({ t: "sqrt", a: group() }); }
    else if (s.startsWith("\\hat", i)) { flush(); i += 4; out.push({ t: "hat", a: group() }); }
    else if (s.startsWith("\\name", i)) { flush(); i += 5; out.push({ t: "run", s: group(), keep: true }); }
    else if (s[i] === "_" || s[i] === "^") {
      const kind = s[i]; i++; const g = group(); let base = lastBase();
      if (base && base.t === "sub" && kind === "^") out.push({ t: "subsup", base: base.base, sub: base.g, sup: g });
      else out.push({ t: kind === "_" ? "sub" : "sup", base, g });
    } else { buf += s[i]; i++; }
  }
  flush();
  return out.map(mbuild);
}
function mbuild(n) {
  const kids = (x) => (x.t ? [mbuild(x)] : mparse(x));
  switch (n.t) {
    case "run": return new MathRun(n.s);
    case "frac": return new MathFraction({ numerator: mparse(n.a), denominator: mparse(n.b) });
    case "sqrt": return new MathRadical({ children: mparse(n.a) });
    case "hat": return new D.BuilderElement({ name: "m:acc", children: [                 // 重音（帽號）：Word 原生的 m:acc 元素
      new D.BuilderElement({ name: "m:accPr", children: [D.createMathAccentCharacter({ accent: "\u0302" })] }),
      D.createMathBase({ children: mparse(n.a) })] });
    case "sub": return new MathSubScript({ children: [mbuild(n.base)], subScript: mparse(n.g) });
    case "sup": return new MathSuperScript({ children: [mbuild(n.base)], superScript: mparse(n.g) });
    case "subsup": return new MathSubSuperScript({ children: [mbuild(n.base)], subScript: mparse(n.sub), superScript: mparse(n.sup) });
  }
}
let eqNo = {};
function EQ(chapter, tex) {
  eqNo[chapter] = (eqNo[chapter] || 0) + 1;
  const tag = `(${chapter}.${eqNo[chapter]})`;
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 120, after: 120, line: LINE },
    children: [new TextRun("\t"), new DMath({ children: mparse(tex) }), new TextRun("\t"), ...runs(BM(`_Ref_eq_${chapter}_${eqNo[chapter]}`, tag))],
  });
}
const eqRef = (chapter, k) => `式 ${XR(`_Ref_eq_${chapter}_${k}`, `(${chapter}.${k})`)}`;

// ---------- 圖 ----------
let figNo = {};
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function FIGURE(chapter, file, caption, widthCm = 15) {
  prov("圖檔 " + file, (DATA_RAW.fig_src || {})[file] || "");
  figNo[chapter] = (figNo[chapter] || 0) + 1;
  LOF.push({ bm: `_Ref_fig_${chapter}_${figNo[chapter]}`, label: `圖 ${chapter}.${figNo[chapter]}`, caption: plain(caption) });
  const f = path.join(FIG, file);
  const { w, h } = pngSize(f);
  const wpx = Math.round(widthCm / 2.54 * 96), hpx = Math.round(wpx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: wpx, height: hpx },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240, line: 300 },
      children: runs(`${BM(`_Ref_fig_${chapter}_${figNo[chapter]}`, `圖 ${chapter}.${figNo[chapter]}`)}　${caption}`, { size: 21 }) }),
  ];
}
const figRef = (chapter, k) => XR(`_Ref_fig_${chapter}_${k}`, `圖 ${chapter}.${k}`);

// ---------- 表（三線表） ----------
let tabNo = {};
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const THICK = { style: BorderStyle.SINGLE, size: 12, color: "000000" };
const THIN = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function TABLE(chapter, caption, header, rows, widthsCm, o = {}) {
  tabNo[chapter] = (tabNo[chapter] || 0) + 1;
  LOT.push({ bm: `_Ref_tab_${chapter}_${tabNo[chapter]}`, label: `表 ${chapter}.${tabNo[chapter]}`, caption: plain(caption) });
  const total = widthsCm.reduce((a, b) => a + b, 0);
  const widths = widthsCm.map((w) => Math.round(w / total * TEXT_W));
  widths[widths.length - 1] = TEXT_W - widths.slice(0, -1).reduce((a, b) => a + b, 0);
  const cell = (t, j, isHead, isLast) => new TableCell({
    width: { size: widths[j], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    borders: { top: NONE, left: NONE, right: NONE, bottom: isHead ? THIN : NONE },
    children: String(t).split("\n").map((line) => new Paragraph({
      alignment: (o.align && o.align[j]) || (j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER),
      spacing: { line: 276 }, keepNext: !isLast, children: runs(line, { size: 21, bold: isHead }) })),
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 80 }, keepNext: true,
      children: runs(`${BM(`_Ref_tab_${chapter}_${tabNo[chapter]}`, `表 ${chapter}.${tabNo[chapter]}`)}　${caption}`, { size: 21 }) }),
    new Table({
      width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
      borders: { top: THICK, bottom: THICK, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
      rows: [new TableRow({ tableHeader: true, children: header.map((t, j) => cell(t, j, true)) }),
        ...rows.map((r, i) => new TableRow({ cantSplit: true, children: r.map((t, j) => cell(t, j, false, i === rows.length - 1)) }))],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}
const tabRef = (chapter, k) => XR(`_Ref_tab_${chapter}_${k}`, `表 ${chapter}.${k}`);

// ---------- 數據 ----------
// 所有數字取自程式輸出：make_figures.py 把各程式的精度報告（CSV）原樣轉入 thesis_data.json，s1_stats.json 為第四章的代表過境
// thesis_data.json、s1_stats.json 由 make_figures.py 自下列來源轉錄（不另做計算）
const SRC = [["cfg.", "config.py 參數"], ["s4.n_all", "config.py MC_SAMPLES"], ["s1_prev.", "前一版（git 8200716）s1 的輸出"],
  ["s1.em.", "s1_error_model.csv"], ["s1.sats", "s1_satellite_summary.csv"], ["s1.", "s1_satellite_summary.csv"],
  ["v4a_prev.", "前一版（git 8200716）的 v4a_gmat_comparison.csv"], ["v4a.", "v4a_gmat_comparison.csv"], ["v4b.", "v4b_ramc2_comparison.csv"],
  ["env.", "執行環境（套件版本、版本標籤）"], ["rep.", "s1_pass_errors.csv（代表過境）"], ["", "s1_satellite_summary.csv"]];
const src = (file, p) => (file === "s1_stats.json" ? "s1 的輸出（經 s1_stats.json）：" : "經 thesis_data.json：") + SRC.find(([k]) => p.startsWith(k))[1];
const watch = (obj, file, base = "") => (!PROV || obj === null || typeof obj !== "object") ? obj : new Proxy(obj, {   // 記錄讀取的路徑（PROV 模式）
  get: (o, k) => { const v = o[k]; if (typeof k !== "string" || !(k in o) || (k === "csv" && !base)) return v;
    const p = base ? `${base}.${k}` : k;
    if (v !== null && typeof v === "object" && !Array.isArray(v)) return watch(v, file, p);
    prov(src(file, p), p); return v; } });
const S1 = watch(JSON.parse(fs.readFileSync(path.join(FIG, "s1_stats.json"), "utf8")), "s1_stats.json");
const DATA_RAW = JSON.parse(fs.readFileSync(path.join(FIG, "thesis_data.json"), "utf8"));
const DATA = PROV ? Object.assign(watch({ ...DATA_RAW, csv: undefined }, "thesis_data.json"), { csv: DATA_RAW.csv }) : DATA_RAW;
const f1 = (x) => Number(x).toFixed(1);
const fx = (x, d = 1) => Number(x).toFixed(d);
const sg = (x, d = 2) => (Number(x) >= 0 ? "+" : "−") + Math.abs(Number(x)).toFixed(d);
const sci = (x) => { const e = Math.floor(Math.log10(x)); return `${(x / 10 ** e).toFixed(1)}×10^{${e}}`; };
const minus = (t) => String(t).replace(/-/g, "−");
// CSV 查詢：T(檔名) 全部列；R(檔名, 欄, 值) 該欄等於（或以值開頭）的列；V(檔名, 項目, 欄) 數值
const PROXY = {};
function T(name) {
  const t = DATA.csv[name]; if (!t) throw new Error("沒有輸出檔 " + name);
  if (!PROV) return t;
  PROXY[name] = PROXY[name] || t.map((row) => new Proxy(row, { get: (o, k) => { if (typeof k === "string" && k in o) prov(name + ".csv", k); return o[k]; } }));
  return PROXY[name];
}
function R(name, col, val) {
  const t = T(name);
  const r = t.find((x) => x[col] === val) || t.find((x) => String(x[col]).startsWith(val));
  if (!r) throw new Error(`${name} 找不到 ${col} = ${val}`);
  return r;
}
// 收斂測試的判定摘要（v4c 現行設定、v4d）：供摘要、第八章與第十章的結論句依判定結果產生文字
function CONV() {
  const c = T("v4c_criteria").filter((r) => !r["項目"].includes("v4 原儲存")), d = T("v4d_criteria");
  const SH = { "(1)": ["落點散佈統計量", "dispersion statistics"], "(2)": ["搜尋寬度", "search width"],
    "(3a)": ["資料庫縮小時的涵蓋率", "coverage with a reduced database"], "(3b)": ["資料庫加倍時的精度變化", "accuracy gain from a doubled database"],
    "(4)": ["驗證真值數", "number of validation truths"], "自我檢查": ["自我檢查", "self-check"] };
  const nm = (r, k) => { const e = Object.entries(SH).find(([p]) => r["項目"].startsWith(p)); return e ? e[1][k] : r["項目"]; };
  const df = d.filter((r) => r["判定"] !== "通過");
  const o = { c_ok: c.every((r) => r["判定"] === "通過"), d_n: d.length, d_pass: d.length - df.length,
    d_fail_zh: [...new Set(df.map((r) => nm(r, 0)))].join("、"), d_fail_en: [...new Set(df.map((r) => nm(r, 1)))].join(", ") };
  o.zh = `${o.c_ok ? "數值設定通過收斂測試" : "數值設定未全部通過收斂測試"}，樣本數${o.d_pass === o.d_n ? "也通過收斂測試" : `的 ${o.d_n} 項判定有 ${o.d_pass} 項通過，未通過的是${o.d_fail_zh}`}`;
  o.en = `${o.c_ok ? "the numerical settings pass convergence tests" : "not all numerical settings pass convergence tests"}${o.d_pass === o.d_n ? " and so do the sample sizes" : ` while ${o.d_pass} of ${o.d_n} sample-size criteria are met (not met: ${o.d_fail_en})`}`;
  return o;
}

function V(name, item, col = "數值", key = "項目") {
  const v = Number(R(name, key, item)[col]);
  if (!Number.isFinite(v)) throw new Error(`${name} ${item} ${col} 不是數字`);
  return v;
}

// =====================================================================
// 各章（chapters/*.js；依文件順序載入，引用與圖表編號依序產生）
// =====================================================================
const zh = (n) => "〇一二三四五六七八九十"[n] ?? String(n);                 // 小整數 → 中文數字
const en = (n) => ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] ?? String(n);
const X = { D: DATA, S1, zh, en, CONV, P, H1, H2, H3, bullets, numbered, EQ, eqRef, FIGURE, figRef, TABLE, tabRef, C, XR, BM, runs,
  f1, fx, sg, sci, minus, T, R, V, AlignmentType, Paragraph, TextRun, PageBreak, HeadingLevel, TableOfContents, LINE };
const load = (n) => { POS.ch = { "cover.js": "封面", "front.js": "摘要、Abstract" }[n] || n; POS.sec = POS.sub = "";
  return require(path.join(__dirname, "chapters", n))(X); };
const cover = load("cover.js");
const front = load("front.js");
const body = ["ch1.js", "ch2.js", "ch3.js", "ch4.js", "ch5.js", "ch6.js", "ch7.js", "ch8.js", "ch9.js", "ch10.js"].flatMap(load);
const appendix = ["appA.js", "appB.js"].flatMap(load);

// =====================================================================
// 參考文獻
// =====================================================================
const refs = [
  H1("參考文獻"),
  ...order.map((k, i) => new Paragraph({
    children: [...runs(BM(`_Ref_cite_${i + 1}`, `[${i + 1}]`), { size: 22 }), new TextRun({ text: `\t${REFS[k]}`, size: 22 })],
    tabStops: [{ type: TabStopType.LEFT, position: 600 }],
    indent: { left: 600, hanging: 600 }, spacing: { after: 100, line: 300 }, alignment: AlignmentType.LEFT,
  })),
];

// =====================================================================
// 文件
// =====================================================================
// 圖目錄、表目錄：條目以 REF 欄位連到圖表標號，頁碼以 PAGEREF 欄位由 Word 更新
function listPage(title, items) {
  return [H1(title), ...items.map((it) => {
    REFS_USED.add(it.bm);
    return new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: "dot" }], spacing: { line: 300, after: 60 },
      indent: { left: 960, hanging: 960 },
      children: [new RefField(it.bm, new TextRun(it.label)), new TextRun(`　${it.caption}\t`), new D.PageReference(it.bm, { hyperlink: true })] });
  })];
}
const footer = (fmt) => ({ default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) });
const pageProps = (fmt, start) => ({
  page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: M_TOP, bottom: M_BOTTOM, left: M_LEFT, right: M_RIGHT, footer: 567 },
    pageNumbers: fmt ? { start, formatType: fmt } : undefined },
});
const doc = new Document({
  creator: "馬允中",
  title: "在軌實驗返回艙再入通訊之都卜勒頻移預測與回收規劃模擬",
  features: { updateFields: !process.env.NO_UPDATE },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: D.LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 840, hanging: 360 } } } }] }] },
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { before: 240, after: 360 }, keepNext: true, outlineLevel: 0, alignment: AlignmentType.CENTER } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 2 } },
      { id: "TOC1", name: "toc 1", basedOn: "Normal", next: "Normal", run: { font: FONT, size: BODY }, paragraph: { spacing: { before: 60, after: 60 } } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", next: "Normal", run: { font: FONT, size: BODY }, paragraph: { indent: { left: 480 }, spacing: { after: 40 } } },
      { id: "TOC3", name: "toc 3", basedOn: "Normal", next: "Normal", run: { font: FONT, size: BODY }, paragraph: { indent: { left: 960 }, spacing: { after: 40 } } },
    ],
  },
  sections: [
    { properties: { ...pageProps(null), titlePage: true }, children: cover },
    { properties: { ...pageProps(NumberFormat.LOWER_ROMAN, 1), type: SectionType.NEXT_PAGE }, footers: footer(), children: [...front, ...listPage("圖目錄", LOF), ...listPage("表目錄", LOT)] },
    { properties: { ...pageProps(NumberFormat.DECIMAL, 1), type: SectionType.NEXT_PAGE }, footers: footer(),
      children: [...body, ...refs, ...appendix] },
  ],
});
const missing = [...REFS_USED].filter((b) => !BMS_MADE.has(b));
if (missing.length) throw new Error("交互參照找不到目標：" + missing.join(", "));
// 佈景主題字型改為論文字體（Word 對未指定字體的元素沿用佈景主題字型）
function thesisTheme(buf) {
  const { unzipSync, zipSync, strToU8, strFromU8 } = require("fflate");
  const files = unzipSync(new Uint8Array(buf));
  const k = "word/theme/theme1.xml";
  let x = strFromU8(files[k]);
  x = x.replace(/<a:latin typeface="[^"]*"( panose="[^"]*")?\/>/g, '<a:latin typeface="Times New Roman"/>')
       .replace(/<a:ea typeface="[^"]*"\/>/g, '<a:ea typeface="標楷體"/>')
       .replace(/<a:font script="Hant" typeface="[^"]*"\/>/g, '<a:font script="Hant" typeface="標楷體"/>');
  files[k] = strToU8(x);
  return Buffer.from(zipSync(files));
}
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, thesisTheme(buf)); console.log("wrote", OUT, "refs:", order.length); });
if (PROV) {
  const q = (x) => `"${String(x).replace(/"/g, '""')}"`;
  const lines = ["章,節,小節,依據檔案,欄位或路徑,讀取次數"].concat([...PROV].map(([k, n]) => [...k.split("\u0001"), n].map(q).join(",")));
  fs.writeFileSync(process.env.PROV, "\ufeff" + lines.join("\n") + "\n"); console.log("wrote", process.env.PROV, PROV.size, "筆依據");
}
