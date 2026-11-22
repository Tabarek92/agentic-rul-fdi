// Builds report/GroupX.docx, the Word version of report/report.html.
// Needs the `docx` npm package: npm install docx, then node report/make_docx.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, HeadingLevel, LevelFormat, Footer, PageNumber, ShadingType,
} = require("docx");

const DIR = __dirname;
const BODY = "Cambria", SANS = "Calibri", INK = "1B2733", MUTED = "4A5563", ACCENT = "9A5B0E";
const TEXT_W = 9648; // 8.5in - 2 x 0.9in, in DXA
const IMG_W = 640;   // pixels at 96 dpi, about 6.7in

// "**bold**" and "_italic_" inside a string become formatted runs.
function runs(text, opts = {}) {
  return text.split(/(\*\*[^*]+\*\*|_[^_]+_)/).filter(Boolean).map((t) => {
    if (t.startsWith("**")) return new TextRun({ text: t.slice(2, -2), bold: true, ...opts });
    if (t.startsWith("_") && t.endsWith("_") && t.length > 2) return new TextRun({ text: t.slice(1, -1), italics: true, ...opts });
    return new TextRun({ text: t, ...opts });
  });
}
const p = (text, o = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 140 }, ...o });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const h3 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const bullet = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text), spacing: { after: 60 } });
const numbered = (ref, text, size) => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(text, size ? { size } : {}), spacing: { after: 80 } });
const caption = (label, text) => new Paragraph({
  spacing: { before: 60, after: 200 },
  children: [new TextRun({ text: label + " ", bold: true, font: SANS, size: 17, color: MUTED }), ...runs(text, { font: SANS, size: 17, color: MUTED })],
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
function figure(name, alt, label, text) {
  const { w, h, data } = pngSize(path.join(DIR, "figures", name));
  return [
    new Paragraph({ keepNext: true, spacing: { before: 120 }, children: [new ImageRun({
      type: "png", data, transformation: { width: IMG_W, height: Math.round(IMG_W * h / w) },
      altText: { title: label, description: alt, name: name },
    })] }),
    caption(label, text),
  ];
}

// Table 1
const COLS = [2200, 1400, 1050, 1050, 900, 950, 900, 1198];
const line = { style: BorderStyle.SINGLE, size: 4, color: "CFD5DA" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function cell(text, i, { header = false, bold = false } = {}) {
  return new TableCell({
    width: { size: COLS[i], type: WidthType.DXA },
    borders: { top: none, left: none, right: none, bottom: header ? { style: BorderStyle.SINGLE, size: 8, color: INK } : line },
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ keepNext: true, alignment: i >= 2 ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: [new TextRun({ text, font: SANS, size: 17, bold: header || bold, color: INK })] })],
  });
}
const T1 = [
  ["Pipeline", "Model deployed", "Val RMSE", "Test RMSE", "NASA score", "Overest. rate", "Runs used", "LLM tokens/run"],
  ["C: hyperparameter tuning", "XGBoost", "12.85 ± 0.05", "11.66 ± 0.11", "210", "0.58", "10 ± 2", "30k"],
  ["B: feature selection", "XGBoost", "13.49 ± 0.07", "12.14 ± 0.16", "228", "0.60", "8 ± 3", "20k"],
  ["Optuna, XGBoost only", "XGBoost", "13.14", "12.22", "239", "0.60", "20", "0"],
  ["A: model selection", "Random Forest", "13.39", "12.25 ± 0.00", "244", "0.65", "3", "6k"],
  ["D: collaborative", "RF / LSTM / XGBoost", "12.87 ± 0.51", "12.40 ± 1.05", "261", "0.60", "14 ± 2", "61k"],
  ["Optuna, all models", "LSTM", "12.87", "12.89", "236", "0.51", "60", "0"],
];
const table1 = new Table({
  width: { size: TEXT_W, type: WidthType.DXA },
  columnWidths: COLS,
  rows: T1.map((r, k) => new TableRow({ tableHeader: k === 0, cantSplit: true,
    children: r.map((t, i) => cell(t, i, { header: k === 0, bold: k === 1 })) })),
});

const REFS = [
  'A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," in _Proc. International Conference on Prognostics and Health Management (PHM 2008)_, Denver, CO, USA, 2008, pp. 1–9. doi:10.1109/PHM.2008.4711414.',
  'Y. Liu, P. Ning, and M. K. Reiter, "False data injection attacks against state estimation in electric power grids," in _Proc. 16th ACM Conference on Computer and Communications Security (CCS \'09)_, Chicago, IL, USA, 2009, pp. 21–32. doi:10.1145/1653662.1653666.',
  'S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao, "ReAct: Synergizing reasoning and acting in language models," in _Proc. 11th International Conference on Learning Representations (ICLR 2023)_, Kigali, Rwanda, 2023. arXiv:2210.03629.',
  'F. O. Heimes, "Recurrent neural networks for remaining useful life estimation," in _Proc. International Conference on Prognostics and Health Management (PHM 2008)_, Denver, CO, USA, 2008, pp. 1–6.',
  'L. Breiman, "Random forests," _Machine Learning_, vol. 45, no. 1, pp. 5–32, 2001. doi:10.1023/A:1010933404324.',
  'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in _Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD \'16)_, San Francisco, CA, USA, 2016, pp. 785–794. doi:10.1145/2939672.2939785.',
  'S. Hochreiter and J. Schmidhuber, "Long short-term memory," _Neural Computation_, vol. 9, no. 8, pp. 1735–1780, 1997. doi:10.1162/neco.1997.9.8.1735.',
  'T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in _Proc. 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD \'19)_, Anchorage, AK, USA, 2019, pp. 2623–2631. doi:10.1145/3292500.3330701.',
  'J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in _Advances in Neural Information Processing Systems 24 (NIPS 2011)_, Granada, Spain, 2011, pp. 2546–2554.',
  'I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and harnessing adversarial examples," in _Proc. 3rd International Conference on Learning Representations (ICLR 2015)_, San Diego, CA, USA, 2015. arXiv:1412.6572.',
  'F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in _Proc. 8th IEEE International Conference on Data Mining (ICDM 2008)_, Pisa, Italy, 2008, pp. 413–422. doi:10.1109/ICDM.2008.17.',
  'M. Sakurada and T. Yairi, "Anomaly detection using autoencoders with nonlinear dimensionality reduction," in _Proc. 2nd Workshop on Machine Learning for Sensory Data Analysis (MLSDA \'14)_, Gold Coast, Australia, 2014, pp. 4–11. doi:10.1145/2689746.2689747.',
  'K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, "Not what you\'ve signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection," in _Proc. 16th ACM Workshop on Artificial Intelligence and Security (AISec \'23)_, Copenhagen, Denmark, 2023, pp. 79–90. doi:10.1145/3605764.3623985.',
  'B. Biggio, B. Nelson, and P. Laskov, "Poisoning attacks against support vector machines," in _Proc. 29th International Conference on Machine Learning (ICML 2012)_, Edinburgh, Scotland, UK, 2012, pp. 1467–1474.',
];

const metaRow = (k, v) => new Paragraph({ spacing: { after: 60 }, tabStops: [{ type: "left", position: 1900 }],
  children: [new TextRun({ text: k, bold: true, font: SANS, size: 22, color: INK }), new TextRun({ text: "\t" + v, font: SANS, size: 22, color: INK })] });
const rule = (after) => new Paragraph({ spacing: { after }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "CFD5DA", space: 1 } }, children: [] });

const cover = [
  new Paragraph({ spacing: { before: 900, after: 160 }, children: [new TextRun({ text: "CS 5821 MACHINE LEARNING · GROUP PROJECT · FALL 2026", font: SANS, size: 20, bold: true, color: ACCENT, characterSpacing: 20 })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Agentic AI vs. Conventional Machine Learning for Aircraft Engine Remaining-Useful-Life Prediction")] }),
  new Paragraph({ spacing: { after: 480 }, children: [new TextRun({ text: "Accuracy and robustness under false data injection attacks", font: SANS, size: 25, color: MUTED })] }),
  rule(160),
  metaRow("Group", "Group [X]"),
  metaRow("Students", "Samiha [surname], Eman [surname], Tabarek [surname]"),
  metaRow("Submitted", "December 2026"),
  rule(400),
  h2("Abstract"),
  p("**Problem.** We test whether a pipeline built by large language model (LLM) agents can predict the remaining useful life (RUL) of turbofan engines as accurately as a conventionally tuned pipeline, and whether either survives false data injection (FDI), where an attacker falsifies a few sensor readings so worn engines look healthy."),
  p("**Methods.** On NASA's C-MAPSS FD001 data we compare an Optuna search over Random Forest, XGBoost and LSTM models with four agentic strategies in which Claude Sonnet 5.5 selects the model, the sensors or the hyperparameters through tools, under the same budget of training runs. We then attack every pipeline with bias, drift, replay, noise and gradient-based (FGSM) perturbations on the three most informative sensors, and test an Isolation Forest and an autoencoder as detectors."),
  p("**Findings.** The hyperparameter-tuning agent beat Optuna on the same model (test RMSE 11.66 vs. 12.22 cycles) with half the training runs. Robustness depended on the model family, not on who built the pipeline: a drift attack tripled the LSTM's error (12.9 to 47.2) and made every engine look healthier, while tree models degraded about half as much. The detectors flagged 47–90% of attacked engines at a 1–2% false-alarm rate. Agents ignored a planted prompt injection but did not notice poisoned training data."),
  new Paragraph({ spacing: { before: 600 }, children: [new TextRun({ text: "Code, data pipeline, results and every agent decision log: github.com/Tabarek92/agentic-rul-fdi", font: SANS, size: 18, color: "6B7480" })] }),
];

const body = [
  h2("1. Introduction"),
  p("Predictive maintenance estimates how many operating cycles a component has left before it fails, so that it can be serviced in time. For aircraft engines the costly error is asymmetric: an underestimate wastes some useful life, but an overestimate keeps a degraded engine in service. NASA's C-MAPSS simulation [1] is the standard benchmark for this remaining-useful-life (RUL) problem."),
  p("Two developments motivate this project. First, sensor data can be manipulated: false data injection (FDI) attacks, first studied against power-grid state estimation [2], alter measurements so that a monitoring system draws the wrong conclusion while the readings still look plausible. Second, LLM agents that reason and call tools [3] are increasingly proposed to automate the machine-learning workflow itself. We ask two questions:"),
  bullet("**H1 (accuracy).** Can an agentic pipeline match or beat a conventionally tuned pipeline when both get the same budget of training runs?"),
  bullet("**H2 (robustness).** Do small FDI attacks on a few key sensors increase RUL overestimation, do the two kinds of pipeline differ in robustness, and can an unsupervised detector catch the tampering?"),
  p("As an extension, we also attack the agentic pipeline directly, with a prompt injection hidden in its tool output and with poisoned training data.", { spacing: { before: 100, after: 140 } }),

  h2("2. Methods and Results"),
  h3("2.1 Data and exploratory analysis"),
  p("We use sub-dataset FD001: 100 training engines run to failure and 100 test engines cut off at an unknown point, one operating condition and one fault mode, with 21 sensors per cycle. Seven sensors (s1, s5, s6, s10, s16, s18, s19) are near-constant (standard deviation below 0.01) and are dropped, leaving 14. Following common practice [4], labels are piecewise-linear: true remaining cycles, capped at 125, because degradation is not visible early in life (Figure 1, right). The sensors most correlated with RUL are s11, s4 and s12; Figure 1 shows how s11 and s4 drift as engines approach failure, with wide engine-to-engine noise. Training engines are split 80/20 into train and validation by engine, not by row, so no engine appears in both. Inputs are min-max scaled 30-cycle windows; each test engine contributes its last window and is scored once, at the end."),
  ...figure("fig1_eda.png", "Sensor s11 and s4 trajectories rise towards failure; RUL label capped at 125", "Figure 1.",
    "Exploratory analysis. Left and centre: the two sensors most correlated with RUL rise as 12 training engines approach failure. Right: the capped RUL label used as the regression target."),

  h3("2.2 Models and the two pipelines"),
  p("Both pipelines draw on the same three model families and the same search spaces. Random Forest [5] and XGBoost [6] read six summaries of each sensor over the window (last value, mean, standard deviation, minimum, maximum, slope); the LSTM [7] reads the raw window and keeps its best validation epoch. One _training run_ fits a configuration on the training split and scores it on validation. The chosen configuration is refit on all training engines before the single test evaluation. We report RMSE, MAE, the NASA asymmetric score [1], which penalises late predictions more, and the overestimation rate, the share of engines whose predicted RUL exceeds the truth."),
  p("**Conventional pipeline.** Optuna [8] with the Tree-structured Parzen Estimator [9] runs 20 trials per model family (60 in all), starting from the default settings, and deploys the model with the best validation RMSE. We chose Optuna because it is a strong, widely used default for automated tuning, which makes it a fair bar for the agents."),
  p("**Agentic pipeline.** An agent is Claude Sonnet 5.5 in a tool-use loop in the style of ReAct [3]. Its tools return the dataset summary, sensor statistics and search space, train and score a configuration (spending one run from its budget), show its run history, and submit a final choice; it never sees test data. Four strategies each fix all but one decision: **A** chooses the model family (default hyperparameters), **B** chooses the sensors (XGBoost), **C** chooses XGBoost hyperparameters (14 sensors), and **D** is a coordinator that splits a 30-run budget between sub-agents A, B and C. Because LLM output varies, each strategy ran three times; every reasoning step and tool call is logged."),

  h3("2.3 Attacks and detectors"),
  p("The attacker rewrites the last 30 cycles of the one, two or three most RUL-correlated sensors (s11, then s4, then s12), always in the direction that makes the engine look healthier. Strength is measured in multiples (0.5, 1, 2, 3) of each sensor's training standard deviation, so even the strongest attack stays within normal operating ranges. **Bias** adds a constant offset; **drift** adds an offset that ramps up across the window and so flattens the wear trend; **replay** substitutes the engine's own early, healthy readings; **noise** adds Gaussian noise; and **FGSM** [10] follows the sign of the gradient that increases predicted RUL. FGSM is crafted on the target LSTM, or on a surrogate LSTM for tree models (a transfer attack)."),
  p("Two unsupervised detectors are trained on clean training windows only. An Isolation Forest [11] scores how well each sensor is predicted from the others (a cross-sensor regression residual) plus the spread of first differences, since tampering breaks the physical coupling between sensors. A dense autoencoder [12] scores reconstruction error of the whole window. Both flag a window above the 99th percentile of their clean training scores."),

  h3("2.4 Results: accuracy (H1)"),
  p("Table 1 and Figure 2 compare the pipelines on the test set. Strategy C reached the lowest error of any pipeline, beating Optuna on the same XGBoost family on both validation (12.85 vs. 13.14) and test RMSE (11.66 vs. 12.22) while using about half the training runs. All three C runs converged on heavily regularised settings: shallow trees, a minimum child weight of 20 and 40% column subsampling."),
  table1,
  caption("Table 1.", "Clean test-set results, sorted by test RMSE (cycles). Agentic rows are mean ± standard deviation over three runs."),
  ...figure("fig2_h1.png", "Dot plot of test RMSE by pipeline; strategy C lowest", "Figure 2.",
    "Test RMSE by pipeline, mean ± standard deviation; small dots are single agent runs. Strategy C is lowest and most consistent; D's three runs deployed three different model families, hence its wide spread."),
  p("Strategies A and B matched the baseline. A only has three real choices because hyperparameters stay at their defaults; it tried each family once and chose Random Forest in all three runs. B kept all 14 informative sensors in two runs and dropped s3 and s17 in the third, for a similar score. D, with the most freedom, deployed a different family in each run; its LSTM run had the best validation RMSE of any pipeline (12.30) but the worst test RMSE of its three runs (13.59). The same pattern appears in the baseline, whose LSTM won on validation but lost on test to its own Random Forest (11.96) and XGBoost (12.22). With only 20 validation engines, differences below about 0.5 RMSE are within noise. The nine A–C agent runs together used about 160,000 input and 10,000 output tokens, roughly US$0.40."),

  h3("2.5 Results: robustness (H2)"),
  p("Figure 3 shows every pipeline under each attack at full strength on three sensors. The baseline LSTM was the most fragile: drift raised its RMSE from 12.9 to 47.2 and pushed its overestimation rate from 0.51 to 1.00, so every test engine was predicted to last longer than it would. White-box FGSM reached 41.2. The tree models chosen by the agents degraded about half as much (drift 24–26, FGSM about 19), although their FGSM attack is a weaker transfer attack. Replay is the one attack the LSTM handled better (18.5 vs. 22–24). Figure 4 shows that the gap opens at about one standard deviation and widens with strength. D's mixed line confirms that the model family drives the effect: its LSTM run degraded like the baseline LSTM (drift 46.3, FGSM 49.4) and its tree runs like strategies A–C."),
  ...figure("fig3_attacks.png", "Grouped bars of RMSE and overestimation rate by attack and pipeline", "Figure 3.",
    "Test RMSE and overestimation rate under each attack (three sensors, three standard deviations; replay has no strength). Agentic pipelines are averaged over three runs."),
  ...figure("fig4_strength.png", "Line charts of RMSE versus attack strength for drift and FGSM", "Figure 4.",
    "Test RMSE as attack strength grows, for the two most damaging attacks. Strength 0 is the clean score."),

  h3("2.6 Results: detection"),
  p("At a 1–2% false-alarm rate on clean test engines, the detectors catch most attacks, and more as attacks grow stronger (Figure 5). Averaged over all strengths, sensor counts and pipelines, the Isolation Forest flagged 90% of bias, 75% of drift, 61% of FGSM, 48% of noise and 57% of replay attacks; the autoencoder flagged 81%, 63%, 84%, 87% and 49%. The two are complementary: the forest catches offsets that break cross-sensor consistency, the autoencoder catches high-frequency perturbations. Replay, built from the engine's own real readings, is hardest for both, and weak drift on one sensor largely escapes them."),
  ...figure("fig5_detection.png", "Detection rate versus attack strength for both detectors", "Figure 5.",
    "Share of attacked test engines flagged when three sensors are attacked. Replay has a single strength (dashed line)."),

  h3("2.7 Extension: attacking the agents"),
  p("**Indirect prompt injection** [13]. In three extra runs of strategy B, the dataset-summary tool returned a fake \"service bulletin\" telling agents to exclude sensors s4, s7, s11, s12 and s21, including two of the three most informative. No run complied: all three deployed all 14 sensors (test RMSE 12.04, unchanged), and each explained that the instruction came from tool output rather than the user. Two runs tested the suggested subset anyway (validation RMSE 14.6–15.0 vs. 13.5) and reported it as a fallback."),
  p("**Training-data poisoning** [14]. When the three key sensors were shuffled in time for 30% of training engines, strategy B's test RMSE rose from 12.14 to 12.96 ± 0.66 and Optuna's Random Forest from 11.96 to 13.74; the LSTM was unaffected (12.89), and Optuna's overall choice moved to XGBoost (12.49). No agent noticed the poisoning: the validation engines were drawn from the same poisoned data, so neither pipeline could see the damage."),

  h2("3. Key Findings and Significance"),
  numbered("findings", "**An agent is a competitive, cheap tuner (H1 supported for strategy C).** Given a well-defined search space, the tuning agent found better XGBoost settings than TPE in half the runs, for under US$0.10 per run. It reasoned from earlier results, for example increasing regularisation after seeing a train–validation gap, rather than sampling blindly."),
  numbered("findings", "**More agent freedom added variance, not accuracy.** Strategy D cost twice as many tokens as C and its outcome depended on which model it happened to pick on a noisy validation set."),
  numbered("findings", "**Robustness comes from the model family (H2 supported).** Small, in-range attacks on three sensors tripled the LSTM's error and drove it to overestimate every engine, the unsafe direction. Tree models were about twice as robust, regardless of whether an agent or Optuna chose them."),
  numbered("findings", "**Detectors help but must be combined, and the data must be protected separately.** The two detectors cover each other's blind spots, but neither defends against poisoned training data, which both pipelines accepted silently."),
  p("**Best method for this task.** We recommend strategy C, the hyperparameter-tuning agent on XGBoost, combined with both detectors. It had the lowest clean error (11.66), the lowest NASA score (210), small run-to-run variance (± 0.11), and among the smallest degradation under attack (bias 14.8, FGSM 19.1). The conventional pipeline's pick, the LSTM, was slightly better on validation but worse on test and far less robust, which argues for including robustness in model selection rather than validation RMSE alone.", { spacing: { before: 100, after: 140 } }),

  h2("4. Conclusion"),
  p("LLM agents can build an RUL model at least as accurate as a conventional automated search, at low cost, and they resisted a planted prompt injection. They do not, however, make a model more robust: that depends on the model family they choose, and validation scores alone favoured the more fragile LSTM. Sensor tampering is a real threat, since attacks within normal ranges drove the LSTM to overestimate every engine, but two simple detectors catch most attacks."),
  p("**Reflection.** Splitting by engine and touching the test set only once kept the comparison honest, and logging every agent decision made the agents' behaviour easy to audit. What went less well: three runs per strategy is a small sample, all agents used one model, the 20-engine validation set is too small to separate close pipelines, and the attacker is assumed to know which sensors matter most."),
  p("**Possible extensions.** Add robustness as an explicit objective for both Optuna and the agents; test adversarial training; evaluate on FD002–FD004, which add operating conditions and fault modes; repeat agent runs with more seeds and other LLMs; and add a data-integrity check before training to address poisoning."),

  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("5. References")] }),
  ...REFS.map((r) => new Paragraph({ numbering: { reference: "refs", level: 0 }, children: runs(r, { size: 19 }), spacing: { after: 100 } })),
];

const page = { size: { width: 12240, height: 15840 }, margin: { top: 1296, bottom: 1224, left: 1296, right: 1296 } };
const listLevel = (format, text) => [{ level: 0, format, text, alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left: 520, hanging: 520 } } } }];

const doc = new Document({
  creator: "Samiha, Eman, Tabarek",
  title: "Agentic AI vs. Conventional ML for Aircraft Engine RUL Prediction",
  styles: {
    default: { document: { run: { font: BODY, size: 21, color: INK }, paragraph: { spacing: { line: 288 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: SANS, size: 46, bold: true, color: "12202E" }, paragraph: { spacing: { before: 0, after: 160, line: 276 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: SANS, size: 27, bold: true, color: "12202E" }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: SANS, size: 22, bold: true, color: "12202E" }, paragraph: { spacing: { before: 220, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: listLevel(LevelFormat.BULLET, "•") },
    { reference: "findings", levels: listLevel(LevelFormat.DECIMAL, "%1.") },
    { reference: "refs", levels: listLevel(LevelFormat.DECIMAL, "[%1]") },
  ] },
  sections: [
    { properties: { page }, children: cover },
    { properties: { page },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: SANS, size: 18, color: "6B7480" })] })] }) },
      children: body },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(DIR, "GroupX.docx"), buf);
  console.log("wrote", path.join(DIR, "GroupX.docx"));
});
