/* ── ECG-Conditions-CBM Interactive Explorer — main.js ────────────────────────
 * D3 v7 frontend supporting both live FastAPI backend (?api=... or root)
 * and static Vercel bundle (window.ECG_STATIC_MODE === true -> static/bundle.json).
 * ────────────────────────────────────────────────────────────────────────── */

const URL_PARAMS = new URLSearchParams(window.location.search);
const API_BASE = (URL_PARAMS.get("api") || window.EXPLORER_API_BASE || "").replace(/\/$/, "");
const STATIC_MODE = Boolean(!URL_PARAMS.get("api") && window.ECG_STATIC_MODE === true);

const PAGE_SIZE = 12;

const TASK_CLASSES = {
  superdiagnostic: ["NORM", "MI", "STTC", "CD", "HYP"],
  subdiagnostic: [
    "AMI", "CLBBB", "CRBBB", "ILBBB", "IMI", "IRBBB", "ISCA", "ISCI", "ISC_",
    "IVCD", "LAFB/LPFB", "LAO/LAE", "LMI", "LVH", "NORM", "NST_", "PMI",
    "RAO/RAE", "RVH", "SEHYP", "STTC", "WPW", "_AVB",
  ],
  rhythm: [
    "AFIB", "AFLT", "BIGU", "PACE", "PSVT", "SARRH",
    "SBRAD", "SR", "STACH", "SVARR", "SVTAC", "TRIGU",
  ],
};

const CANONICAL_91_NAMES = [
  // 0..5: Wave Presence
  "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
  // 6..11: Wave Durations
  "P_dur", "Q_dur", "R_dur", "S_dur", "T_dur", "U_dur",
  // 12..17: Intervals
  "PR_dur", "QRS_dur", "ST_dur", "QT_dur", "QTc_Bazett", "QTc_Fridericia",
  // 18..23: Lead-II + U Amplitudes
  "P_amp_II", "Q_amp_II", "R_amp_II", "S_amp_II", "T_amp_II", "U_amp_V2V3",
  // 24..29: Precordial Voltages
  "R_amp_V5", "S_amp_V1", "Sokolow_Lyon", "Cornell_voltage", "T_amp_V2", "T_amp_V5",
  // 30..34: Axes & Repolarization
  "QRS_axis_deg", "T_axis_deg", "QRS_T_angle_deg", "ST_dev_ant", "T_symmetry",
  // 35..37: Rhythm & HRV
  "HR_bpm", "RR_std_ms", "RMSSD_ms",
  // 38..43: Territorial ST & T-Wave
  "ST_dev_inf", "ST_dev_lat", "ST_dev_max_abs", "T_amp_inf", "T_amp_lat", "T_inv_count",
  // 44..49: Territorial Pathological Q-Waves
  "Q_amp_inf", "Q_amp_ant", "Q_amp_lat", "Q_R_ratio_inf", "Q_R_ratio_ant", "Q_R_ratio_lat",
  // 50..56: Conduction & Hypertrophy Voltages
  "R_amp_V1", "R_S_ratio_V1", "S_amp_V6", "R_amp_aVL", "QRS_net_V1", "QRS_net_V6", "P_term_V1",
  // 57..59: Arrhythmia & Low-Voltage Markers
  "RR_cv", "pNN50", "QRS_rms_limb",
  // 60..63: Extra Interval Presence Fractions
  "PR_present", "QRS_present", "ST_present", "QT_present",
  // 64..78: De-Leaked SCP Form Flags (15)
  "SCP_ABQRS", "SCP_HVOLT", "SCP_INVT", "SCP_LOWT", "SCP_LPR", "SCP_LVOLT", "SCP_NT_",
  "SCP_PAC", "SCP_PRC(S)", "SCP_PVC", "SCP_QWAVE", "SCP_STD_", "SCP_STE_", "SCP_TAB_", "SCP_VCLVH",
  // 79..90: SCP Rhythm Flags (12)
  "SCP_AFIB", "SCP_AFLT", "SCP_BIGU", "SCP_PACE", "SCP_PSVT", "SCP_SARRH",
  "SCP_SBRAD", "SCP_SR", "SCP_STACH", "SCP_SVARR", "SCP_SVTAC", "SCP_TRIGU",
];
const CANONICAL_INDEX = Object.fromEntries(CANONICAL_91_NAMES.map((n, i) => [n, i]));

const GROUP_LABELS = {
  "1_wave_presence": "1. Wave Presence",
  "1_interval_presence": "1b. Interval Presence",
  "2_wave_durations": "2. Wave Durations",
  "3_intervals": "3. Intervals & QTc",
  "4_lead2_u_amps": "4. Lead-II + U Amplitudes",
  "5_precordial_voltages": "5. Precordial Voltages",
  "6_axes_repol": "6. Frontal Axes & Repolarization",
  "7_rhythm_hrv": "7. Rhythm & HRV",
  "8_territorial_st_t": "8. Territorial ST & T-Wave",
  "9_q_waves": "9. Territorial Pathological Q-Waves",
  "10_conduction_hypertrophy": "10. Conduction & Hypertrophy",
  "11_rhythm_voltage": "11. Arrhythmia & Limb Voltage",
  "12_scp_form": "12. De-Leaked SCP Form Flags",
  "13_scp_rhythm": "13. SCP Rhythm Flags",
};

const GROUP_COLORS = {
  "1_wave_presence": "#1f77b4",
  "1_interval_presence": "#1f77b4",
  "2_wave_durations": "#ff7f0e",
  "3_intervals": "#2ca02c",
  "4_lead2_u_amps": "#d62728",
  "5_precordial_voltages": "#9467bd",
  "6_axes_repol": "#8c564b",
  "7_rhythm_hrv": "#e377c2",
  "8_territorial_st_t": "#bcbd22",
  "9_q_waves": "#7f7f7f",
  "10_conduction_hypertrophy": "#17becf",
  "11_rhythm_voltage": "#1b9e77",
  "12_scp_form": "#7570b3",
  "13_scp_rhythm": "#e7298a",
};

const WAVE_DEPENDENTS = {
  P_present: ["P_dur", "P_amp_II", "P_term_V1", "PR_dur", "PR_present"],
  Q_present: [
    "Q_dur", "Q_amp_II", "Q_amp_inf", "Q_amp_ant", "Q_amp_lat",
    "Q_R_ratio_inf", "Q_R_ratio_ant", "Q_R_ratio_lat",
  ],
  R_present: [
    "R_dur", "R_amp_II", "R_amp_V5", "R_amp_V1", "R_amp_aVL",
    "R_S_ratio_V1", "QRS_net_V1", "QRS_net_V6", "Sokolow_Lyon", "Cornell_voltage", "QRS_rms_limb",
    "QRS_dur", "QRS_present", "PR_dur", "PR_present", "QT_dur", "QT_present",
  ],
  S_present: ["S_dur", "S_amp_II", "S_amp_V1", "S_amp_V6"],
  T_present: [
    "T_dur", "T_amp_II", "T_amp_V2", "T_amp_V5", "T_amp_inf", "T_amp_lat",
    "T_inv_count", "T_symmetry", "ST_dur", "ST_present",
    "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
  ],
  U_present: ["U_dur", "U_amp_V2V3"],
};

const TERRITORIES = {
  inferior: { label: "Inferior (II, III, aVF)", leads: ["II", "III", "AVF"] },
  anterior: { label: "Anterior (V1–V4)", leads: ["V1", "V2", "V3", "V4"] },
  lateral: { label: "Lateral (I, aVL, V5, V6)", leads: ["I", "AVL", "V5", "V6"] },
  conduction: { label: "Conduction / LVH (V1, V5, V6, aVL)", leads: ["V1", "V5", "V6", "AVL"] },
};

const CLINICAL_4X3_LAYOUT = [
  ["I", "AVR", "V1", "V4"],
  ["II", "AVL", "V2", "V5"],
  ["III", "AVF", "V3", "V6"],
];

const DEFAULT_COLLAPSED_GROUPS = new Set([
  "1_wave_presence",
  "1_interval_presence",
  "2_wave_durations",
  "4_lead2_u_amps",
  "7_rhythm_hrv",
  "11_rhythm_voltage",
]);

const state = {
  activeTab: "overview",
  datasets: [],
  models: [],
  bestModels: [],
  dataset: "",
  task: "superdiagnostic",
  conceptSetFilter: "ALL",
  runName: "",
  filters: {
    condition: "",
    cleanOnly: false,
    q: "",
  },
  pageOffset: 0,
  totalRecords: 0,
  recordsPage: [],
  selectedIdx: null,
  currentRecord: null,

  ecgView: "single", // "single" | "territory" | "grid4x3"
  selectedLeadIdx: 1, // Default Lead II
  selectedTerritory: "inferior",
  fixedScale: true,

  baselineInfer: null,
  currentInfer: null,
  focusCondition: "",
  overrides: {},      // { conceptName: number }
  preserveCoupling: true,
  useGtAll: false,
  conceptMinSetFilter: "ALL", // "ALL" | "delta_0_010" | "delta_0_020"
  appliedRaw: null,   // { conceptName: number }
  appliedMask: null,  // { conceptName: number }
  collapsedGroups: new Set(DEFAULT_COLLAPSED_GROUPS),

  benchmarks: null,
  benchSrFilter: "ALL",
  benchTaskFilter: "ALL",
  benchConceptSetFilter: "ALL",
  benchRunName: "",
  benchCurveMetric: "macro_auroc",
  benchCfCondition: "",

  pruningRunName: "",
  pruningSplit: "test",
  pruningBarMetric: "k",
  pruningDeltaKey: "delta_0_010",
  relationsRunName: "",
  relationsSubset: "top18",
  sotaTask: "superdiagnostic",

  counterfactualPresets: {},
  activeCounterfactual: null,
  cfMinSetOnly: false,
};

let _bundlePromise = null;
let _globalLoadCount = 0;
let _interveneTimer = null;
let _filterDebTimer = null;

// ── Math & Physiological Coupling (Static Mode Parity) ─────────────────────
function clamp(x, lo, hi) {
  return Math.max(lo, Math.min(hi, x));
}

function sigmoid(x) {
  const c = clamp(x, -30, 30);
  return 1.0 / (1.0 + Math.exp(-c));
}

function dot(a, b) {
  let s = 0.0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function wrapDeg(deg) {
  return ((((deg + 180.0) % 360.0) + 360.0) % 360.0) - 180.0;
}

function isProbKind(kind) {
  return kind === "presence" || kind === "binary";
}

function transformSingleJS(val, spec, normalizer, k) {
  if (isProbKind(spec.kind)) return clamp(val, 0.0, 1.0);
  if (spec.kind === "angle_deg") return wrapDeg(val) * (Math.PI / 180.0);
  const lo = normalizer.lo[k];
  const hi = normalizer.hi[k];
  const mean = normalizer.mean[k];
  const std = normalizer.std[k] || 1.0;
  const clipZ = normalizer.clip_z ?? 4.0;
  const clipped = clamp(val, lo, hi);
  return clamp((clipped - mean) / std, -clipZ, clipZ);
}

function inverseTransformSingleJS(valNorm, spec, normalizer, k) {
  if (isProbKind(spec.kind)) return clamp(valNorm, 0.0, 1.0);
  if (spec.kind === "angle_deg") return wrapDeg(valNorm * (180.0 / Math.PI));
  const raw = valNorm * (normalizer.std[k] || 1.0) + normalizer.mean[k];
  return clamp(raw, spec.clamp_lo, spec.clamp_hi);
}

function normalizerTransformJS(valuesRaw, mask, normalizer, specs) {
  return specs.map((spec, k) => {
    if (mask && mask[k] <= 0.5) return 0.0;
    return transformSingleJS(valuesRaw[k], spec, normalizer, k);
  });
}

function applyCouplingJS(valuesRaw, mask, overridesRaw, specs, preserveCoupling = true) {
  const vals = [...valuesRaw];
  const msk = [...mask];
  const nameToIdx = Object.fromEntries(specs.map((s, i) => [s.name, i]));
  const cleanOverrides = {};
  Object.entries(overridesRaw || {}).forEach(([k, v]) => {
    if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
      cleanOverrides[k] = Number(v);
    }
  });
  const pinned = new Set(Object.keys(cleanOverrides));

  // 1. Explicit overrides clamped to schema bounds
  Object.entries(cleanOverrides).forEach(([name, rawVal]) => {
    const idx = nameToIdx[name];
    if (idx === undefined) return;
    const spec = specs[idx];
    const v = spec.kind === "angle_deg"
      ? wrapDeg(rawVal)
      : clamp(rawVal, spec.clamp_lo, spec.clamp_hi);
    vals[idx] = v;
    msk[idx] = 1.0;
  });

  // 2. Physiological coupling rules (matching src/concepts/interventions.py 100%)
  if (preserveCoupling) {
    // 2a. Wave presence ablation cascades
    Object.entries(WAVE_DEPENDENTS).forEach(([presName, deps]) => {
      if (!pinned.has(presName) || !(presName in nameToIdx)) return;
      const pIdx = nameToIdx[presName];
      if (vals[pIdx] < 0.5) {
        deps.forEach(dep => {
          if (pinned.has(dep) || !(dep in nameToIdx)) return;
          const dIdx = nameToIdx[dep];
          if (specs[dIdx].kind === "presence") {
            vals[dIdx] = 0.0;
          } else {
            vals[dIdx] = 0.0;
            msk[dIdx] = 0.0;
          }
        });
      }
    });

    // 2b. HR_bpm / QT_dur -> QTc_Fridericia & QTc_Bazett
    if ((pinned.has("HR_bpm") || pinned.has("QT_dur")) && ("HR_bpm" in nameToIdx) && ("QT_dur" in nameToIdx)) {
      const hrIdx = nameToIdx.HR_bpm;
      const qtIdx = nameToIdx.QT_dur;
      const hr = clamp(vals[hrIdx], 35.0, 180.0);
      const qt = vals[qtIdx];
      const rrS = 60.0 / hr;
      const valid = (msk[hrIdx] > 0.5) && (msk[qtIdx] > 0.5) && (qt > 0.0);
      if (valid && ("QTc_Fridericia" in nameToIdx) && !pinned.has("QTc_Fridericia")) {
        const idx = nameToIdx.QTc_Fridericia;
        const spec = specs[idx];
        vals[idx] = clamp(qt / Math.cbrt(rrS), spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
      if (valid && ("QTc_Bazett" in nameToIdx) && !pinned.has("QTc_Bazett")) {
        const idx = nameToIdx.QTc_Bazett;
        const spec = specs[idx];
        vals[idx] = clamp(qt / Math.sqrt(rrS), spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
    }

    // 2c. Territorial ST deviations -> ST_dev_max_abs
    const stTerritories = ["ST_dev_ant", "ST_dev_inf", "ST_dev_lat"];
    if (stTerritories.some(t => pinned.has(t)) && ("ST_dev_max_abs" in nameToIdx) && !pinned.has("ST_dev_max_abs")) {
      let maxAbs = 0.0;
      let anyValid = false;
      stTerritories.forEach(tname => {
        if (tname in nameToIdx) {
          const ti = nameToIdx[tname];
          if (msk[ti] > 0.5) {
            anyValid = true;
            maxAbs = Math.max(maxAbs, Math.abs(vals[ti]));
          }
        }
      });
      if (anyValid) {
        const mIdx = nameToIdx.ST_dev_max_abs;
        const spec = specs[mIdx];
        vals[mIdx] = clamp(maxAbs, spec.clamp_lo, spec.clamp_hi);
        msk[mIdx] = 1.0;
      }
    }

    // 2d. R_amp_V1 / S_amp_V1 -> R_S_ratio_V1 & QRS_net_V1
    if ((pinned.has("R_amp_V1") || pinned.has("S_amp_V1")) && ("R_amp_V1" in nameToIdx) && ("S_amp_V1" in nameToIdx)) {
      const ri = nameToIdx.R_amp_V1;
      const si = nameToIdx.S_amp_V1;
      const validV1 = (msk[ri] > 0.5) && (msk[si] > 0.5);
      if (validV1 && ("R_S_ratio_V1" in nameToIdx) && !pinned.has("R_S_ratio_V1")) {
        const idx = nameToIdx.R_S_ratio_V1;
        const spec = specs[idx];
        const ratio = vals[ri] / Math.max(Math.abs(vals[si]), 0.05);
        vals[idx] = clamp(ratio, spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
      if (validV1 && ("QRS_net_V1" in nameToIdx) && !pinned.has("QRS_net_V1")) {
        const idx = nameToIdx.QRS_net_V1;
        const spec = specs[idx];
        const netV1 = vals[ri] + vals[si];
        vals[idx] = clamp(netV1, spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
    }

    // 2e. S_amp_V1 / R_amp_V5 -> Sokolow_Lyon
    if ((pinned.has("S_amp_V1") || pinned.has("R_amp_V5")) && ("S_amp_V1" in nameToIdx) && ("R_amp_V5" in nameToIdx)) {
      if (("Sokolow_Lyon" in nameToIdx) && !pinned.has("Sokolow_Lyon")) {
        const si = nameToIdx.S_amp_V1;
        const ri = nameToIdx.R_amp_V5;
        if (msk[si] > 0.5 && msk[ri] > 0.5) {
          const idx = nameToIdx.Sokolow_Lyon;
          const spec = specs[idx];
          const sl = Math.abs(vals[si]) + Math.max(vals[ri], 0.0);
          vals[idx] = clamp(sl, spec.clamp_lo, spec.clamp_hi);
          msk[idx] = 1.0;
        }
      }
    }
  }

  return { vals, msk };
}

function buildHeadInputJS(model, cUsed, predEntry) {
  const head = model.head || {};
  const specs = model.schema_specs || [];
  if (head.kind === "linear") {
    const nAngles = specs.filter(s => s.kind === "angle_deg").length;
    const expW = head.task_w?.[0]?.length ?? specs.length;
    if (nAngles === 0 || expW === specs.length) return cUsed;
    const expanded = [];
    for (let k = 0; k < specs.length; k++) {
      const val = cUsed[k] ?? 0.0;
      if (specs[k].kind === "angle_deg") {
        expanded.push(Math.sin(val), Math.cos(val));
      } else {
        expanded.push(val);
      }
    }
    return expanded;
  }
  if (head.kind === "cem_linear") {
    const K = specs.length;
    const E = head.emb_size || 16;
    const cPos = predEntry.c_pos;
    const cNeg = predEntry.c_neg;
    const wCont = head.w_cont;
    if (!cPos || !cNeg) return null;

    const eFlat = new Array(K * E);
    for (let k = 0; k < K; k++) {
      const kindK = specs[k].kind;
      const isProb = isProbKind(kindK);
      const isAngle = kindK === "angle_deg";
      const ck = cUsed[k];
      const gate = isProb ? ck : (isAngle ? 0.5 * (1.0 + Math.cos(ck)) : sigmoid(ck));
      const linScale = isProb ? 0.0 : (isAngle ? Math.sin(ck) : ck);
      const posK = cPos[k];
      const negK = cNeg[k];
      const wcK = wCont ? wCont[k] : null;
      const base = k * E;
      for (let e = 0; e < E; e++) {
        let val = gate * posK[e] + (1.0 - gate) * negK[e];
        if (!isProb && wcK) val += linScale * wcK[e];
        eFlat[base + e] = val;
      }
    }
    return eFlat;
  }
  return null;
}

function evalHeadJS(model, cUsed, predEntry, record, isBaseline) {
  const head = model.head || {};
  const classNames = model.class_names || TASK_CLASSES[model.task] || [];
  const thresholds = model.val_thresholds || classNames.map(() => 0.5);
  const feat = buildHeadInputJS(model, cUsed, predEntry);

  const baseConds = predEntry.conditions || [];
  const trueVec = record.targets?.[model.task] || classNames.map(() => 0);
  const maskVec = record.target_masks?.[model.task] || classNames.map(() => 1);

  return classNames.map((cname, cIdx) => {
    const baseItem = baseConds[cIdx] || {};
    let prob = baseItem.prob ?? 0.5;
    let logit = baseItem.logit ?? 0.0;
    if (!isBaseline && feat && head.task_w && head.task_b) {
      logit = dot(head.task_w[cIdx], feat) + head.task_b[cIdx];
      prob = sigmoid(logit);
    }
    const epiStd = isBaseline ? (baseItem.epistemic_std ?? 0.0) : 0.0;
    const aleStd = Math.sqrt(Math.max(0.0, prob * (1.0 - prob)));
    const totStd = Math.sqrt(epiStd * epiStd + aleStd * aleStd);
    const thr = thresholds[cIdx] ?? 0.5;
    return {
      name: cname,
      prob,
      logit,
      epistemic_std: epiStd,
      aleatoric_std: aleStd,
      total_std: totStd,
      threshold: thr,
      pred_positive: prob >= thr,
      true_label: trueVec[cIdx] ?? 0,
      target_mask: maskVec[cIdx] ?? 1,
    };
  });
}

function computeConceptWeightsJS(model, cAct, predEntry) {
  const head = model.head || {};
  const specs = model.schema_specs || [];
  const classNames = model.class_names || [];
  const K = specs.length;
  const C = classNames.length;
  const weightsMat = new Array(K).fill(null);

  if (!head.task_w || head.kind === "non_bottleneck") return weightsMat;

  if (head.kind === "linear") {
    const nAngles = specs.filter(s => s.kind === "angle_deg").length;
    const expW = head.task_w[0]?.length ?? K;
    if (expW === K) {
      for (let k = 0; k < K; k++) {
        weightsMat[k] = head.task_w.map(row => row[k]);
      }
    } else if (expW === K + nAngles) {
      let colIdx = 0;
      for (let k = 0; k < K; k++) {
        if (specs[k].kind === "angle_deg") {
          const ck = cAct[k] ?? 0.0;
          const cosC = Math.cos(ck);
          const sinC = Math.sin(ck);
          const cSin = colIdx;
          const cCos = colIdx + 1;
          weightsMat[k] = head.task_w.map(row => row[cSin] * cosC - row[cCos] * sinC);
          colIdx += 2;
        } else {
          const ciCol = colIdx;
          weightsMat[k] = head.task_w.map(row => row[ciCol]);
          colIdx += 1;
        }
      }
    }
  } else if (head.kind === "cem_linear" && predEntry.c_pos && predEntry.c_neg) {
    const E = head.emb_size || 16;
    for (let k = 0; k < K; k++) {
      const kindK = specs[k].kind;
      const isProb = isProbKind(kindK);
      const isAngle = kindK === "angle_deg";
      const ck = cAct[k];
      const gate = isProb ? ck : (isAngle ? 0.5 * (1.0 + Math.cos(ck)) : sigmoid(ck));
      const dgate = isProb ? 1.0 : (isAngle ? -0.5 * Math.sin(ck) : gate * (1.0 - gate));
      const dlin = isProb ? 0.0 : (isAngle ? Math.cos(ck) : 1.0);
      const posK = predEntry.c_pos[k];
      const negK = predEntry.c_neg[k];
      const wcK = head.w_cont ? head.w_cont[k] : null;
      const base = k * E;

      const deDc = new Array(E);
      for (let e = 0; e < E; e++) {
        deDc[e] = dgate * (posK[e] - negK[e]) + (!isProb && wcK ? dlin * wcK[e] : 0.0);
      }

      const rowW = new Array(C);
      for (let c = 0; c < C; c++) {
        let acc = 0.0;
        const wRow = head.task_w[c];
        for (let e = 0; e < E; e++) {
          acc += wRow[base + e] * deDc[e];
        }
        rowW[c] = acc;
      }
      weightsMat[k] = rowW;
    }
  }

  return weightsMat;
}

// ── Static Precalculated Chunk Loader & API Layer ────────────────────────
let _legacyBundlePromise = null;
let _manifestPromise = null;
let _benchmarksStaticPromise = null;
let _isPrecalcStatic = true;
const _staticModelCache = new Map();
const _staticRecordCache = new Map();

async function _fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  return res.json();
}

async function loadManifest() {
  if (!_manifestPromise) {
    _manifestPromise = fetch("static/precalc/manifest.json").then(async res => {
      if (res.ok) {
        _isPrecalcStatic = true;
        return res.json();
      }
      _isPrecalcStatic = false;
      if (!_legacyBundlePromise) {
        _legacyBundlePromise = _fetchJson("static/bundle.json");
      }
      return _legacyBundlePromise;
    });
  }
  return _manifestPromise;
}

async function loadStaticBenchmarks() {
  const manifest = await loadManifest();
  if (!_isPrecalcStatic) {
    return manifest.benchmarks || {
      summary: null, summary_source: "bundle", zenodo_audit: null,
      concept_pruning: null, pruning_source: null, sota_baselines: [],
      concept_relations: [], figures: [],
    };
  }
  if (!_benchmarksStaticPromise) {
    _benchmarksStaticPromise = _fetchJson("static/precalc/benchmarks.json");
  }
  return _benchmarksStaticPromise;
}

async function loadStaticModel(runName) {
  const manifest = await loadManifest();
  if (!_isPrecalcStatic) {
    return (manifest.models || []).find(m => m.run_name === runName) || manifest.models?.[0];
  }
  if (_staticModelCache.has(runName)) return _staticModelCache.get(runName);
  const prom = _fetchJson(`static/precalc/models/${encodeURIComponent(runName)}.json`);
  _staticModelCache.set(runName, prom);
  return prom;
}

async function loadStaticRecord(dataset, idx) {
  const manifest = await loadManifest();
  const aliasMap = { georgia_ecg: "ood_georgia_ecg", chapman_shaoxing: "ood_chapman_shaoxing", code15: "ood_code15" };
  const dsId = aliasMap[dataset] || dataset;
  if (!_isPrecalcStatic) {
    return (manifest.records || []).find(r => (r.dataset === dsId || r.short_id === dataset) && r.idx === idx);
  }
  const key = `${dsId}__${idx}`;
  if (_staticRecordCache.has(key)) return _staticRecordCache.get(key);
  const prom = _fetchJson(`static/precalc/records/${encodeURIComponent(dsId)}__${idx}.json`);
  _staticRecordCache.set(key, prom);
  return prom;
}

function beginLoad() {
  _globalLoadCount += 1;
  document.getElementById("global-loading-bar")?.classList.add("active");
}
function endLoad() {
  _globalLoadCount = Math.max(0, _globalLoadCount - 1);
  if (_globalLoadCount === 0) {
    document.getElementById("global-loading-bar")?.classList.remove("active");
  }
}

async function apiGet(path) {
  beginLoad();
  try {
    if (!STATIC_MODE) {
      const res = await fetch(`${API_BASE}${path}`);
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    return await staticGet(path);
  } finally {
    endLoad();
  }
}

async function apiPost(path, body) {
  beginLoad();
  try {
    if (!STATIC_MODE) {
      const res = await fetch(`${API_BASE}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    return await staticPost(path, body);
  } finally {
    endLoad();
  }
}

async function staticGet(path) {
  const manifest = await loadManifest();
  const u = new URL(path, "http://local");
  const p = u.pathname;

  if (p === "/datasets") {
    return {
      datasets: manifest.datasets || [],
      tasks: ["superdiagnostic", "subdiagnostic", "rhythm"],
      concept_sets: ["minimal", "rich", "clinical_12lead", "hybrid"],
      task_classes: TASK_CLASSES,
      models: (manifest.models || []).map(m => ({
        run_name: m.run_name,
        concept_set: m.concept_set,
        model_type: m.model_type,
        task: m.task,
        input_sr: m.input_sr || 100,
        num_classes: m.num_classes,
        class_names: m.class_names,
      })),
      best_models: manifest.best_models || [],
      counterfactual_presets: manifest.counterfactual_presets || {},
    };
  }

  if (p === "/records") {
    const ds = u.searchParams.get("dataset") || "";
    const task = (u.searchParams.get("task") || "superdiagnostic").trim().toLowerCase();
    const cond = (u.searchParams.get("condition") || u.searchParams.get("superclass") || "").trim().toUpperCase();
    const cleanOnly = u.searchParams.get("clean_only") === "true";
    const q = (u.searchParams.get("q") || "").trim().toLowerCase();
    const limit = parseInt(u.searchParams.get("limit") || String(PAGE_SIZE), 10);
    const offset = parseInt(u.searchParams.get("offset") || "0", 10);

    const recListSource = manifest.records_index || manifest.records || [];
    let list = recListSource.filter(r => !ds || r.dataset === ds || r.short_id === ds);
    if (cleanOnly) list = list.filter(r => Number(r.is_clean) === 1);
    if (cond) {
      list = list.filter(r => {
        if (task === "superdiagnostic" && (TASK_CLASSES.superdiagnostic || []).includes(cond)) {
          return (r.superclasses || []).includes(cond);
        }
        if (task === "subdiagnostic" && (TASK_CLASSES.subdiagnostic || []).includes(cond)) {
          return (r.subclasses || []).includes(cond);
        }
        if (task === "rhythm" && (TASK_CLASSES.rhythm || []).includes(cond)) {
          return (r.rhythms || []).includes(cond);
        }
        const all = [...(r.superclasses || []), ...(r.subclasses || []), ...(r.rhythms || [])];
        return all.some(l => l.toUpperCase() === cond);
      });
    }
    if (q) {
      list = list.filter(r => {
        const all = [...(r.superclasses || []), ...(r.subclasses || []), ...(r.rhythms || [])];
        return (
          String(r.record_id).toLowerCase().includes(q) ||
          String(r.patient_id || "").toLowerCase().includes(q) ||
          String(r.idx).includes(q) ||
          all.join(" ").toLowerCase().includes(q)
        );
      });
    }

    const total = list.length;
    const sliced = list.slice(offset, offset + limit).map(r => ({
      idx: r.idx,
      record_id: r.record_id,
      patient_id: r.patient_id || "",
      source_dataset: r.source_dataset || r.dataset,
      is_clean: r.is_clean,
      severity: r.severity ?? 0,
      superclasses: r.superclasses || [],
      subclasses: r.subclasses || [],
      rhythms: r.rhythms || [],
    }));
    return { total, records: sliced };
  }

  if (p.startsWith("/records/")) {
    const parts = p.slice(9).split("/").filter(Boolean);
    const ds = decodeURIComponent(parts[0]);
    const idx = parseInt(parts[1], 10);
    const rec = await loadStaticRecord(ds, idx);
    if (!rec) throw new Error(`Record not found in bundle: ${ds}/${idx}`);
    const conceptsRaw = {};
    const conceptMask = {};
    CANONICAL_91_NAMES.forEach((name, i) => {
      conceptsRaw[name] = rec.concepts_raw_91 ? rec.concepts_raw_91[i] : 0.0;
      conceptMask[name] = rec.concept_mask_91 ? rec.concept_mask_91[i] : 0.0;
    });
    return {
      dataset: rec.dataset,
      short_id: rec.short_id || rec.dataset,
      idx: rec.idx,
      record_id: rec.record_id,
      patient_id: rec.patient_id || "",
      source_dataset: rec.source_dataset || rec.dataset,
      fs: rec.fs || 100,
      leads: rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
      signal: rec.signal,
      is_clean: rec.is_clean,
      severity: rec.severity ?? 0,
      superclasses: rec.superclasses || [],
      subclasses: rec.subclasses || [],
      rhythms: rec.rhythms || [],
      labels: {
        superdiagnostic: rec.superclasses || [],
        subdiagnostic: rec.subclasses || [],
        rhythm: rec.rhythms || [],
      },
      target_masks: rec.target_masks || {},
      concepts_raw: conceptsRaw,
      concept_mask: conceptMask,
    };
  }

  if (p === "/benchmarks") {
    return await loadStaticBenchmarks();
  }

  if (p === "/pruning") {
    const bmk = await loadStaticBenchmarks();
    return {
      concept_pruning: bmk?.concept_pruning || null,
      source: bmk?.pruning_source || "bundle",
    };
  }

  if (p === "/counterfactuals") {
    return { presets: manifest.counterfactual_presets || {} };
  }

  throw new Error(`Unsupported static GET: ${path}`);
}

function buildStaticInferPayload(bundle, rec, model, cUsed, isBaseline, appliedRaw = null, appliedMask = null) {
  const predEntry = rec.predictions?.[model.run_name] || {};
  const specs = model.schema_specs || [];
  const norm = model.normalizer;
  const cAct = predEntry.c_act || [];
  const cStd = predEntry.c_total_std || [];
  const classNames = model.class_names || TASK_CLASSES[model.task] || [];

  const conditions = evalHeadJS(model, cUsed, predEntry, rec, isBaseline);
  const weightsMat = cAct.length
    ? computeConceptWeightsJS(model, cUsed.length ? cUsed : cAct, predEntry)
    : [];

  const concepts = specs.map((spec, k) => {
    const canonIdx = CANONICAL_INDEX[spec.name];
    const gtRaw = (rec.concepts_raw_91 && canonIdx !== undefined) ? rec.concepts_raw_91[canonIdx] : 0.0;
    const gtMask = (rec.concept_mask_91 && canonIdx !== undefined) ? rec.concept_mask_91[canonIdx] : 0.0;
    const gtNorm = gtMask > 0.5 ? transformSingleJS(gtRaw, spec, norm, k) : 0.0;

    const actNorm = cUsed.length ? cUsed[k] : (cAct[k] ?? 0.0);
    const actRaw = appliedRaw ? appliedRaw[k] : inverseTransformSingleJS(actNorm, spec, norm, k);
    const stdNorm = isBaseline ? (cStd[k] ?? 0.0) : (appliedMask && appliedMask[k] > 0.5 ? 0.0 : (cStd[k] ?? 0.0));

    return {
      name: spec.name,
      kind: spec.kind,
      group: spec.group,
      unit: spec.unit,
      clamp_lo: spec.clamp_lo,
      clamp_hi: spec.clamp_hi,
      pred_raw: actRaw,
      pred_norm: actNorm,
      gt_raw: gtRaw,
      gt_norm: gtNorm,
      mask: gtMask,
      std_norm: stdNorm,
      weights: weightsMat[k] ?? null,
    };
  });

  const nC = Math.max(1, conditions.length);
  const meanEpi = conditions.reduce((s, c) => s + c.epistemic_std, 0) / nC;
  const meanAle = conditions.reduce((s, c) => s + c.aleatoric_std, 0) / nC;
  const meanTot = conditions.reduce((s, c) => s + c.total_std, 0) / nC;

  return {
    run_name: model.run_name,
    model_type: model.model_type,
    concept_set: model.concept_set,
    task: model.task,
    input_sr: model.input_sr || 100,
    num_classes: classNames.length,
    class_names: classNames,
    conditions,
    summary_metrics: {
      mean_epistemic_std: meanEpi,
      mean_aleatoric_std: meanAle,
      mean_total_std: meanTot,
      n_true_positive: conditions.filter(c => c.true_label > 0 && c.target_mask > 0).length,
      n_pred_positive: conditions.filter(c => c.pred_positive).length,
    },
    concepts,
  };
}

async function staticPost(path, body) {
  const manifest = await loadManifest();
  const rec = await loadStaticRecord(body.dataset, body.idx);
  if (!rec) throw new Error(`Record not found: ${body.dataset}/${body.idx}`);

  let modelMeta = null;
  if (body.run_name) {
    modelMeta = (manifest.models || []).find(m => m.run_name === body.run_name);
  } else {
    modelMeta = (manifest.models || []).find(m =>
      (!body.task || m.task === body.task) &&
      (!body.concept_set || m.concept_set === body.concept_set) &&
      (!body.model_type || m.model_type === body.model_type)
    );
  }
  modelMeta = modelMeta || manifest.models?.[0];
  if (!modelMeta) throw new Error(`Model not found: ${body.run_name}`);
  const model = await loadStaticModel(modelMeta.run_name);

  const predEntry = rec.predictions?.[model.run_name] || {};
  const cAct = predEntry.c_act || [];

  if (path === "/infer") {
    return buildStaticInferPayload(manifest, rec, model, cAct, true);
  }

  if (path === "/intervene") {
    const baseline = buildStaticInferPayload(manifest, rec, model, cAct, true);
    const specs = model.schema_specs || [];
    const norm = model.normalizer;

    if (!specs.length || model.model_type === "blackbox" || model.model_type === "multitask") {
      const zeroProbs = Object.fromEntries((model.class_names || []).map(c => [c, 0.0]));
      return {
        baseline,
        intervened: baseline,
        delta: { probs: zeroProbs, max_abs_delta: 0.0 },
        applied_raw: {},
        applied_mask: {},
      };
    }

    const baseRaw = specs.map((spec, k) => {
      if (body.use_gt_all) {
        const ci = CANONICAL_INDEX[spec.name];
        return (rec.concepts_raw_91 && ci !== undefined) ? rec.concepts_raw_91[ci] : 0.0;
      }
      return inverseTransformSingleJS(cAct[k] ?? 0.0, spec, norm, k);
    });
    const baseMask = specs.map(spec => {
      if (body.use_gt_all) {
        const ci = CANONICAL_INDEX[spec.name];
        return (rec.concept_mask_91 && ci !== undefined) ? rec.concept_mask_91[ci] : 0.0;
      }
      return 1.0;
    });

    const { vals: appRaw, msk: appMask } = applyCouplingJS(
      baseRaw, baseMask, body.overrides_raw || {}, specs, body.preserve_coupling !== false
    );
    const cNorm = normalizerTransformJS(appRaw, appMask, norm, specs);

    const pinnedSet = new Set(
      Object.entries(body.overrides_raw || {})
        .filter(([, v]) => v !== null && v !== undefined)
        .map(([k]) => k)
    );
    const cUsed = specs.map((spec, k) => {
      if (body.use_gt_all) {
        if (appMask[k] > 0.5) return cNorm[k];
        if (baseMask[k] <= 0.5) {
          appRaw[k] = inverseTransformSingleJS(cAct[k] ?? 0.0, spec, norm, k);
          return cAct[k] ?? 0.0;
        }
        return 0.0;
      }
      if (appMask[k] < 0.5 && baseMask[k] > 0.5) return 0.0;
      if (pinnedSet.has(spec.name) || appMask[k] > 0.5) return cNorm[k];
      return cAct[k] ?? 0.0;
    });

    const intervened = buildStaticInferPayload(manifest, rec, model, cUsed, false, appRaw, appMask);
    const appliedRawMap = {};
    const appliedMaskMap = {};
    specs.forEach((s, k) => {
      appliedRawMap[s.name] = appRaw[k];
      appliedMaskMap[s.name] = appMask[k];
    });

    const probDeltas = {};
    let maxAbs = 0.0;
    baseline.conditions.forEach((bc, cIdx) => {
      const d = (intervened.conditions[cIdx]?.prob ?? bc.prob) - bc.prob;
      probDeltas[bc.name] = d;
      maxAbs = Math.max(maxAbs, Math.abs(d));
    });

    return {
      baseline,
      intervened,
      delta: { probs: probDeltas, max_abs_delta: maxAbs },
      applied_raw: appliedRawMap,
      applied_mask: appliedMaskMap,
    };
  }

  if (path === "/counterfactual") {
    const dirIn = String(body.direction || "flip").trim().toLowerCase();
    if (!["flip", "increase", "decrease"].includes(dirIn)) {
      throw new Error(`Unsupported direction '${body.direction}'`);
    }
    const baseline = buildStaticInferPayload(manifest, rec, model, cAct, true);
    const specs = model.schema_specs || [];
    const norm = model.normalizer;
    const classNames = model.class_names || TASK_CLASSES[model.task] || [];
    const thresholds = model.val_thresholds || classNames.map(() => 0.5);

    if (!specs.length || !norm || model.model_type === "blackbox" || model.model_type === "multitask") {
      const zeroProbs = Object.fromEntries(classNames.map(c => [c, 0.0]));
      return {
        supported: false,
        reason: `Model type '${model.model_type}' has no intervenable concept bottleneck.`,
        preset_id: body.preset_id || null,
        preset_label: null,
        target_condition: body.target_condition || classNames[0] || "",
        direction: dirIn,
        threshold: 0.5,
        prob_before: baseline.conditions[0]?.prob ?? 0.0,
        prob_after: baseline.conditions[0]?.prob ?? 0.0,
        flipped: false,
        reached_goal: false,
        minset_only: Boolean(body.minset_only),
        overrides_raw: {},
        steered_concepts: [],
        baseline,
        intervened: baseline,
        delta: { probs: zeroProbs, max_abs_delta: 0.0 },
        applied_raw: {},
        applied_mask: {},
      };
    }

    const presetsForTask = (manifest.counterfactual_presets || {})[model.task] || [];
    const preset = body.preset_id ? presetsForTask.find(p => p.id === body.preset_id) : null;
    if (body.preset_id && !preset) {
      throw new Error(`Unknown preset_id '${body.preset_id}' for task '${model.task}'`);
    }
    const targetCond = preset ? preset.target_condition : body.target_condition;
    const ci = classNames.indexOf(targetCond);
    if (!targetCond || ci < 0) {
      throw new Error(`Invalid target_condition '${targetCond}'`);
    }

    const precalcCf = rec.precalc_counterfactuals?.[model.run_name]?.[body.preset_id || ""];
    if (
      precalcCf &&
      body.preserve_coupling !== false &&
      !body.minset_only &&
      body.auto_refine !== false &&
      targetCond === precalcCf.target_condition
    ) {
      const intRes = await staticPost("/intervene", {
        dataset: body.dataset,
        idx: body.idx,
        run_name: model.run_name,
        overrides_raw: precalcCf.overrides_raw,
        preserve_coupling: true,
        use_gt_all: false,
      });
      return {
        ...precalcCf,
        minset_only: false,
        baseline: intRes.baseline,
        intervened: intRes.intervened,
        delta: intRes.delta,
        applied_raw: intRes.applied_raw,
        applied_mask: intRes.applied_mask,
      };
    }

    const thr = Number(thresholds[ci] ?? 0.5);
    const probBefore = Number(baseline.conditions[ci]?.prob ?? 0.5);
    let effDir = dirIn;
    if (dirIn === "flip" && !preset) effDir = probBefore >= thr ? "decrease" : "increase";
    else if (dirIn === "flip" && preset) effDir = String(preset.direction || "increase");
    const sign = effDir === "increase" ? 1.0 : -1.0;
    const goal = sign > 0 ? Math.max(thr + 0.14, 0.70) : Math.min(thr - 0.14, 0.20);

    let allowedNames = null;
    if (body.minset_only) {
      const bmk = await loadStaticBenchmarks();
      const pruns = bmk?.concept_pruning?.runs || [];
      const match = pruns.find(r => r.task === model.task && r.concept_set === model.concept_set);
      const cList = match?.minimum_sets?.delta_0_010?.best?.concepts;
      if (cList?.length) allowedNames = new Set(cList);
    }

    const nameToIdx = Object.fromEntries(specs.map((s, k) => [s.name, k]));
    const baseRaw = specs.map((spec, k) => inverseTransformSingleJS(cAct[k] ?? 0.0, spec, norm, k));
    const baseMask = specs.map(() => 1.0);
    const preserveCoupling = body.preserve_coupling !== false;
    const overrides = {};
    const sourceMap = {};

    if (preset?.clinical_overrides) {
      Object.entries(preset.clinical_overrides).forEach(([cname, rawVal]) => {
        if (cname in nameToIdx && (!allowedNames || allowedNames.has(cname))) {
          const spec = specs[nameToIdx[cname]];
          overrides[cname] = spec.kind === "angle_deg"
            ? wrapDeg(Number(rawVal))
            : clamp(Number(rawVal), spec.clamp_lo, spec.clamp_hi);
          sourceMap[cname] = "clinical_seed";
        }
      });
    }

    const computeCUsed = (appRaw, appMask, ovDict) => {
      const cNorm = normalizerTransformJS(appRaw, appMask, norm, specs);
      const pinnedSet = new Set(Object.keys(ovDict));
      return specs.map((spec, k) => {
        if (appMask[k] < 0.5 && baseMask[k] > 0.5) return 0.0;
        if (pinnedSet.has(spec.name) || appMask[k] > 0.5) return cNorm[k];
        return cAct[k] ?? 0.0;
      });
    };

    const evalState = ovDict => {
      const { vals: appRaw, msk: appMask } = applyCouplingJS(baseRaw, baseMask, ovDict, specs, preserveCoupling);
      const cUsed = computeCUsed(appRaw, appMask, ovDict);
      const conds = evalHeadJS(model, cUsed, predEntry, rec, Object.keys(ovDict).length === 0);
      return { appRaw, appMask, cUsed, conds, prob: conds[ci]?.prob ?? probBefore };
    };

    let cur = Object.keys(overrides).length
      ? evalState(overrides)
      : { appRaw: [...baseRaw], appMask: [...baseMask], cUsed: [...cAct], conds: baseline.conditions, prob: probBefore };

    const autoRefine = body.auto_refine !== false;
    if (autoRefine && !((sign > 0 && cur.prob >= goal) || (sign < 0 && cur.prob <= goal))) {
      const head = model.head || {};
      const isCem = head.kind === "cem_linear" && predEntry.c_pos && predEntry.c_neg;
      const E = head.emb_size || 16;
      const zMag = isCem ? 3.2 : 3.0;
      const maxSteps = clamp(Number(body.max_concepts ?? 8), 1, 24);
      const wRow = head.task_w?.[ci] || [];
      const nAngles = specs.filter(s => s.kind === "angle_deg").length;
      const hasLinAngles = !isCem && nAngles > 0 && wRow.length === (specs.length + nAngles);
      const linColOfK = [];
      let colCursor = 0;
      specs.forEach(s => {
        linColOfK.push(colCursor);
        colCursor += (hasLinAngles && s.kind === "angle_deg") ? 2 : 1;
      });

      for (let step = 0; step < maxSteps; step++) {
        if ((sign > 0 && cur.prob >= goal) || (sign < 0 && cur.prob <= goal)) break;
        let bestGain = 1e-4;
        let bestName = null;
        let bestRaw = null;

        for (let k = 0; k < specs.length; k++) {
          const spec = specs[k];
          if (spec.name in overrides) continue;
          if (allowedNames && !allowedNames.has(spec.name)) continue;

          let cands;
          if (isProbKind(spec.kind)) {
            cands = [[0.0, 0.0], [1.0, 1.0]];
          } else if (spec.kind === "angle_deg") {
            cands = [
              [-135.0, -135.0 * (Math.PI / 180.0)],
              [0.0, 0.0],
              [135.0, 135.0 * (Math.PI / 180.0)],
            ];
          } else {
            const mu = norm.mean[k] ?? 0.0;
            const sd = Math.max(norm.std[k] ?? 1.0, 1e-6);
            const loR = clamp(mu - zMag * sd, spec.clamp_lo, spec.clamp_hi);
            const hiR = clamp(mu + zMag * sd, spec.clamp_lo, spec.clamp_hi);
            cands = [
              [loR, transformSingleJS(loR, spec, norm, k)],
              [hiR, transformSingleJS(hiR, spec, norm, k)],
            ];
          }

          const curCk = cur.cUsed[k] ?? 0.0;
          if (isCem) {
            const cPosK = predEntry.c_pos[k];
            const cNegK = predEntry.c_neg[k];
            const wContK = head.w_cont ? head.w_cont[k] : null;
            const baseOff = k * E;
            const prob = isProbKind(spec.kind);
            const isAngle = spec.kind === "angle_deg";
            const embVal = valN => {
              const gate = prob ? valN : (isAngle ? 0.5 * (1.0 + Math.cos(valN)) : sigmoid(valN));
              const linScale = prob ? 0.0 : (isAngle ? Math.sin(valN) : valN);
              const res = new Array(E);
              for (let e = 0; e < E; e++) {
                res[e] = gate * cPosK[e] + (1.0 - gate) * cNegK[e] + (!prob && wContK ? linScale * wContK[e] : 0.0);
              }
              return res;
            };
            const eCur = embVal(curCk);
            for (const [candR, candN] of cands) {
              const eCand = embVal(candN);
              let gSum = 0.0;
              for (let e = 0; e < E; e++) gSum += (wRow[baseOff + e] || 0.0) * (eCand[e] - eCur[e]);
              const gain = sign * gSum;
              if (gain > bestGain) { bestGain = gain; bestName = spec.name; bestRaw = candR; }
            }
          } else if (hasLinAngles && spec.kind === "angle_deg") {
            const colK = linColOfK[k];
            const wSin = wRow[colK] || 0.0;
            const wCos = wRow[colK + 1] || 0.0;
            const curS = Math.sin(curCk);
            const curC = Math.cos(curCk);
            for (const [candR, candN] of cands) {
              const gain = sign * (wSin * (Math.sin(candN) - curS) + wCos * (Math.cos(candN) - curC));
              if (gain > bestGain) { bestGain = gain; bestName = spec.name; bestRaw = candR; }
            }
          } else {
            const colK = linColOfK[k];
            const wk = wRow[colK] || 0.0;
            for (const [candR, candN] of cands) {
              const gain = sign * wk * (candN - curCk);
              if (gain > bestGain) { bestGain = gain; bestName = spec.name; bestRaw = candR; }
            }
          }
        }
        if (!bestName || bestRaw === null) break;
        overrides[bestName] = bestRaw;
        sourceMap[bestName] = "auto_steer";
        cur = evalState(overrides);
      }
    }

    const intervened = Object.keys(overrides).length
      ? buildStaticInferPayload(manifest, rec, model, cur.cUsed, false, cur.appRaw, cur.appMask)
      : baseline;
    const probAfter = Number(intervened.conditions[ci]?.prob ?? probBefore);
    const probDeltas = {};
    let maxAbs = 0.0;
    baseline.conditions.forEach((bc, cIdx) => {
      const d = (intervened.conditions[cIdx]?.prob ?? bc.prob) - bc.prob;
      probDeltas[bc.name] = d;
      maxAbs = Math.max(maxAbs, Math.abs(d));
    });
    const flipped = (probBefore >= thr) !== (probAfter >= thr);
    const reachedGoal = (sign > 0 && probAfter >= goal) || (sign < 0 && probAfter <= goal);

    const roundedOverrides = {};
    const steeredConcepts = [];
    Object.entries(overrides).forEach(([cname, toVal]) => {
      const k = nameToIdx[cname];
      const spec = specs[k];
      const rVal = Number(toVal.toFixed(4));
      roundedOverrides[cname] = rVal;
      const fromVal = baseRaw[k];
      steeredConcepts.push({
        name: cname,
        unit: spec.unit,
        group: spec.group,
        from_raw: Number(fromVal.toFixed(4)),
        to_raw: rVal,
        delta_raw: Number((rVal - fromVal).toFixed(4)),
        source: sourceMap[cname] || "auto_steer",
      });
    });

    const appliedRawMap = {};
    const appliedMaskMap = {};
    specs.forEach((s, k) => { appliedRawMap[s.name] = cur.appRaw[k]; appliedMaskMap[s.name] = cur.appMask[k]; });

    return {
      supported: true,
      preset_id: preset ? preset.id : null,
      preset_label: preset ? preset.label : null,
      target_condition: targetCond,
      direction: effDir,
      threshold: Number(thr.toFixed(4)),
      prob_before: probBefore,
      prob_after: probAfter,
      flipped,
      reached_goal: reachedGoal,
      minset_only: Boolean(body.minset_only),
      overrides_raw: roundedOverrides,
      steered_concepts: steeredConcepts,
      baseline,
      intervened,
      delta: { probs: probDeltas, max_abs_delta: maxAbs },
      applied_raw: appliedRawMap,
      applied_mask: appliedMaskMap,
    };
  }

  throw new Error(`Unsupported static POST: ${path}`);
}

// ── Boot & Navigation ──────────────────────────────────────────────────────
async function init() {
  setupTabs();
  setupEventListeners();
  const reqTab = URL_PARAMS.get("tab");
  if (reqTab && ["overview", "workspace", "pruning", "benchmarks", "architecture"].includes(reqTab)) {
    switchTab(reqTab);
  } else {
    switchTab("overview");
  }

  try {
    const [dsData, healthData] = await Promise.all([
      apiGet("/datasets"),
      STATIC_MODE ? Promise.resolve(null) : apiGet("/health").catch(() => null),
    ]);
    state.datasets = dsData.datasets || [];
    state.models = dsData.models || [];
    state.bestModels = dsData.best_models || [];
    state.counterfactualPresets = dsData.counterfactual_presets || {};
    if (!Object.keys(state.counterfactualPresets).length) {
      try {
        const cfData = await apiGet("/counterfactuals");
        state.counterfactualPresets = cfData.presets || {};
      } catch (_e) { /* optional */ }
    }

    const badge = document.getElementById("mode-badge");
    if (badge) {
      const modeText = STATIC_MODE
        ? (_isPrecalcStatic ? "STATIC PRECALC" : "STATIC BUNDLE")
        : (healthData?.mode === "precalc" ? "PRECALC FASTAPI" : "LIVE FASTAPI");
      badge.className = `badge ${STATIC_MODE ? "badge--static" : "badge--live"}`;
      badge.textContent = `${modeText} · ${state.models.length} models · ${state.datasets.length} datasets`;
    }

    populateDatasetSelect();
    initDefaultTaskAndModel();
    populateConditionFilter();
    populateModelSelect();
    renderBestModelsBar();
    syncArchitectureActionButtons();

    await loadRecordsPage();
    if (state.recordsPage.length > 0) {
      await selectRecord(state.recordsPage[0].idx);
    }

    await loadBenchmarks();
  } catch (err) {
    const badge = document.getElementById("mode-badge");
    if (badge) badge.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

function switchTab(target, archFamily = null, scrollTargetId = null) {
  state.activeTab = target;
  document.querySelectorAll(".nav-tab").forEach(b => {
    const active = b.dataset.tab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  const ov = document.getElementById("tab-overview");
  const ws = document.getElementById("tab-workspace");
  const pr = document.getElementById("tab-pruning");
  const bn = document.getElementById("tab-benchmarks");
  const ar = document.getElementById("tab-architecture");
  if (ov) ov.style.display = target === "overview" ? "" : "none";
  if (ws) ws.style.display = target === "workspace" ? "" : "none";
  if (pr) pr.style.display = target === "pruning" ? "" : "none";
  if (bn) bn.style.display = target === "benchmarks" ? "" : "none";
  if (ar) ar.style.display = target === "architecture" ? "" : "none";

  if (target === "overview") {
    renderOverviewSummary(state.benchmarks);
  } else if (target === "pruning" && state.benchmarks) {
    renderPruningTab();
  } else if (target === "benchmarks" && state.benchmarks) {
    renderBenchmarksTab();
  } else if (target === "architecture") {
    const curModel = state.models.find(m => m.run_name === state.runName);
    const fam = archFamily || curModel?.model_type || "";
    syncArchitectureActionButtons();
    highlightArchCard(fam, Boolean(archFamily));
  } else if (target === "workspace" && state.currentRecord) {
    renderEcgViewer();
    renderPredictionCard();
    renderConceptsPanel();
  }

  if (scrollTargetId) {
    setTimeout(() => {
      document.getElementById(scrollTargetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 60);
  }
}

function setupTabs() {
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
    });
  });
}

function populateDatasetSelect() {
  const sel = document.getElementById("dataset-select");
  if (!sel) return;
  sel.innerHTML = "";
  state.datasets.forEach(d => {
    const oodTag = d.is_ood ? " [OOD]" : "";
    const opt = new Option(`${d.label}${oodTag} (${d.n_records.toLocaleString()})`, d.id);
    sel.appendChild(opt);
  });
  const pref = state.datasets.find(d => d.id === "ptbxl_test") || state.datasets[0];
  if (pref) {
    state.dataset = pref.id;
    sel.value = pref.id;
  }
}

function initDefaultTaskAndModel() {
  const tasksPresent = [...new Set(state.models.map(m => m.task))];
  if (tasksPresent.includes("superdiagnostic")) state.task = "superdiagnostic";
  else if (tasksPresent.length) state.task = tasksPresent[0];

  const taskSel = document.getElementById("task-select");
  if (taskSel) taskSel.value = state.task;
  const csSel = document.getElementById("concept-set-select");
  if (csSel) csSel.value = state.conceptSetFilter;
}

function populateConditionFilter() {
  const sel = document.getElementById("filter-condition");
  if (!sel) return;
  const prev = state.filters.condition;
  sel.innerHTML = `<option value="">All (${state.task})</option>`;
  const classes = TASK_CLASSES[state.task] || TASK_CLASSES.superdiagnostic;
  classes.forEach(c => sel.appendChild(new Option(c, c)));
  if (classes.includes(prev)) {
    sel.value = prev;
  } else {
    state.filters.condition = "";
    sel.value = "";
  }
}

function getFilteredWorkspaceModels() {
  return state.models.filter(m =>
    m.task === state.task &&
    (state.conceptSetFilter === "ALL" || m.concept_set === state.conceptSetFilter)
  );
}

function populateModelSelect() {
  const sel = document.getElementById("model-select");
  if (!sel) return;
  sel.innerHTML = "";

  const candidates = getFilteredWorkspaceModels();
  const list = candidates.length ? candidates : state.models;

  const groupOrder = ["clinical_12lead", "hybrid", "rich", "minimal"];
  const bySet = new Map();
  list.forEach(m => {
    const cs = m.concept_set || "other";
    if (!bySet.has(cs)) bySet.set(cs, []);
    bySet.get(cs).push(m);
  });

  const orderedKeys = [
    ...groupOrder.filter(k => bySet.has(k)),
    ...[...bySet.keys()].filter(k => !groupOrder.includes(k)),
  ];

  const bestTagsByRun = new Map();
  (state.bestModels || []).forEach(b => {
    if (!bestTagsByRun.has(b.run_name)) bestTagsByRun.set(b.run_name, []);
    bestTagsByRun.get(b.run_name).push(b.badge || b.title);
  });

  orderedKeys.forEach(cs => {
    const grp = document.createElement("optgroup");
    grp.label = `${state.task} · concept_set: ${cs}`;
    bySet.get(cs).forEach(m => {
      const tags = bestTagsByRun.get(m.run_name);
      const star = tags && tags.length ? `  ★ ${tags[0]}` : "";
      const sr = m.input_sr || 100;
      const srTag = sr === 500 ? " · 500 Hz" : "";
      const label = `${m.run_name}  [${m.model_type}${srTag}]${star}`;
      grp.appendChild(new Option(label, m.run_name));
    });
    sel.appendChild(grp);
  });

  if (!list.some(m => m.run_name === state.runName)) {
    const taskBest = (state.bestModels || []).find(
      b => b.task_group === state.task && list.some(m => m.run_name === b.run_name)
    );
    const preferred =
      (taskBest && list.find(m => m.run_name === taskBest.run_name)) ||
      list.find(m => m.model_type === "cem") ||
      list.find(m => m.model_type === "cbm_sequential") ||
      list.find(m => m.model_type === "cbm_independent") ||
      list[0];
    if (preferred) state.runName = preferred.run_name;
  }

  if (state.runName) sel.value = state.runName;
  const activeModel = state.models.find(m => m.run_name === state.runName);
  updateModelMetaPills(activeModel);
  syncBestPillActive();
}

function _modelToneClass(modelType, prefix) {
  if (modelType === "cem") return `${prefix}--cem`;
  if (modelType === "cbm_sequential" || modelType === "cbm_independent" || modelType === "cbm_joint") return `${prefix}--cbm`;
  return `${prefix}--bb`;
}

function syncBestPillActive() {
  document.querySelectorAll("#best-models-bar .best-pill").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.run === state.runName);
  });
}

async function selectModelRun(runName) {
  if (!runName) return;
  const m = state.models.find(x => x.run_name === runName);
  if (m) {
    let changedTaskOrSet = false;
    if (m.task !== state.task) {
      state.task = m.task;
      const taskSel = document.getElementById("task-select");
      if (taskSel) taskSel.value = state.task;
      populateConditionFilter();
      changedTaskOrSet = true;
    }
    if (state.conceptSetFilter !== "ALL" && m.concept_set !== state.conceptSetFilter) {
      state.conceptSetFilter = "ALL";
      const csSel = document.getElementById("concept-set-select");
      if (csSel) csSel.value = "ALL";
      changedTaskOrSet = true;
    }
    if (changedTaskOrSet) populateModelSelect();
  }

  state.runName = runName;
  const sel = document.getElementById("model-select");
  if (sel && sel.value !== runName) sel.value = runName;
  state.overrides = {};
  state.useGtAll = false;
  state.activeCounterfactual = null;
  state.focusCondition = "";
  updateModelMetaPills(m);
  syncBestPillActive();
  await runBaselineInference();
}

function renderBestModelsBar() {
  const bar = document.getElementById("best-models-bar");
  if (!bar) return;
  const items = state.bestModels || [];
  if (!items.length) {
    bar.style.display = "none";
    return;
  }
  bar.style.display = "";

  const groups = [
    { key: "superdiagnostic", label: "Superdiagnostic:" },
    { key: "subdiagnostic", label: "Subdiagnostic:" },
    { key: "rhythm", label: "Rhythm:" },
  ];

  bar.innerHTML = groups
    .map(g => {
      const subset = items.filter(b => b.task_group === g.key);
      if (!subset.length) return "";
      const pills = subset
        .map(b => {
          const tone = _modelToneClass(b.model_type, "best-pill");
          const active = b.run_name === state.runName ? " active" : "";
          return `<button type="button" class="best-pill ${tone}${active}" data-run="${escapeHtml(b.run_name)}" title="${escapeHtml(`${b.run_name} (${b.concept_set} · ${b.model_type}) — ${b.detail}`)}">
            <span class="best-pill-title">${escapeHtml(b.title)}</span>
            <span class="best-pill-metric">${escapeHtml(b.metric_summary)}</span>
          </button>`;
        })
        .join("");
      return `<div class="best-task-group"><span class="best-task-label">${g.label}</span>${pills}</div>`;
    })
    .filter(Boolean)
    .join("");

  bar.querySelectorAll(".best-pill").forEach(btn => {
    btn.addEventListener("click", () => selectModelRun(btn.dataset.run));
  });
}

const ARCH_FAMILY_META = {
  cbm_independent: {
    label: "2-Stage Independent CBM (GT Stage 2)",
    tone: "cbm",
    trainGroup: "independent",
    trainBadge: "2-Stage Independent: 35 ep Concept → Freeze .eval() → 25 ep Linear on GT c",
    flow: (k, task, nc) => `100 Hz mV → SEResNet1D (512d) → ConceptHead (${k}) || Stage 2 trains TaskHead on GT c_gt → eval g(f(x)) (${task}, ${nc} cls)`,
    summary: "Classic Koh et al. (2020) Independent CBM: Stage 1 trains concepts only; Stage 2 trains linear TaskHead on ground-truth zero-imputed concepts (mask==1) and composes g(f(x)) at test time.",
  },
  cbm_sequential: {
    label: "2-Stage Sequential CBM",
    tone: "cbm",
    trainGroup: "sequential",
    trainBadge: "2-Stage: 35 ep Concept → Freeze .eval() → 25 ep Linear",
    flow: (k, task, nc) => `100 Hz mV → SEResNet1D (512d) → ConceptHead (${k}) → .detach() → Linear TaskHead (${task}, ${nc} cls)`,
    summary: "Strict bottleneck: Stage 1 trains concepts only (val_concept_loss); Stage 2 freezes the encoder in .eval() and fits linear weights on detached c_act (zero task leakage, Min-Set pruning, clean counterfactuals).",
  },
  cbm_joint: {
    label: "Joint End-to-End CBM",
    tone: "cbm",
    trainGroup: "joint",
    trainBadge: "1-Stage Joint: 50 ep · λ_c 1.0→0.5 · RandInt 0.25",
    flow: (k, task, nc) => `100 Hz mV → SEResNet1D (512d) → ConceptHead (${k}, RandInt p=0.25) → Linear TaskHead (${task}, ${nc} cls)`,
    summary: "End-to-end scalar bottleneck: jointly minimizes L_task + λ_c(t)·L_concept with RandInt (p=0.25); higher task AUROC than sequential, but task gradients can smuggle cues via concept residuals.",
  },
  cem: {
    label: "Continuous CEM (Pareto Best)",
    tone: "cem",
    trainGroup: "joint",
    trainBadge: "1-Stage Joint: 50 ep · λ_c 1.0→0.5 · RandInt 0.25",
    flow: (k, task, nc) => `100 Hz mV → SEResNet1D → c_act (${k}) + (c⁺, c⁻) ∈ ℝ^(${k}×16) + c·w_cont → Linear TaskHead (${task}, ${nc} cls)`,
    summary: "Trained end-to-end with RandInt (p=0.25) and cosine λ_c (1.0→0.5); mixes waveform embeddings (c⁺, c⁻) + continuous skip w_cont, matching black-box accuracy across all 3 tasks at Excess Δ ≈ 0.",
  },
  multitask: {
    label: "Multitask CNN + Aux Concepts",
    tone: "bb",
    trainGroup: "baseline",
    trainBadge: "1-Stage Baseline: 50 ep · L_task(MLP z) + λ_c·L_con",
    flow: (k, task, nc) => `100 Hz mV → SEResNet1D (512d) → [MLP TaskHead (${task}, ${nc} cls) | Aux ConceptHead (${k})]`,
    summary: "Co-trains an auxiliary ConceptHead under cosine λ_c (1.0→0.5) on the shared 512-d latent while an MLP TaskHead reads z directly — strong accuracy/OOD baseline, not causally intervenable.",
  },
  blackbox: {
    label: "Unconstrained Black-Box CNN",
    tone: "bb",
    trainGroup: "baseline",
    trainBadge: "1-Stage Baseline: 50 ep · L_task Only",
    flow: (_k, task, nc) => `100 Hz mV → SEResNet1D (512d) → MLP TaskHead (${task}, ${nc} cls)`,
    summary: "Supervised SEResNet1D + 128-D GELU MLP optimizing masked multi-label BCE with capped pos_weight ∈ [1, 10] and no concept supervision or bottleneck.",
  },
};

function _conceptTierSize(conceptSet, task) {
  if (conceptSet === "minimal") return 12;
  if (conceptSet === "rich") return 38;
  if (conceptSet === "clinical_12lead") return 60;
  if (conceptSet === "hybrid") return task === "rhythm" ? 75 : 87;
  return 0;
}

function highlightArchCard(family, doScroll = false) {
  ["cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask", "blackbox"].forEach(f => {
    const el = document.getElementById(`arch-card-${f}`);
    if (el) el.classList.toggle("arch-card--highlight", f === family);
  });
  const tgroup = ARCH_FAMILY_META[family]?.trainGroup || "";
  ["sequential", "independent", "joint", "baseline"].forEach(tg => {
    const tel = document.getElementById(`train-card-${tg}`);
    if (tel) tel.classList.toggle("arch-mini-card--highlight", tg === tgroup);
  });
  if (doScroll && family) {
    const target = document.getElementById(`arch-card-${family}`);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function renderActiveArchBanner(model) {
  const banner = document.getElementById("active-arch-banner");
  const mtype = model?.model_type || "";
  document.querySelectorAll(".paradigm-pills .p-pill[data-arch-family]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.archFamily === mtype);
  });
  highlightArchCard(mtype, false);
  if (!banner) return;

  const meta = ARCH_FAMILY_META[mtype];
  if (!model || !meta) {
    banner.style.display = "none";
    return;
  }

  const csCount = _conceptTierSize(model.concept_set, model.task);
  const nc = model.num_classes || (TASK_CLASSES[model.task]?.length ?? 5);
  const toneCls = meta.tone === "cbm" ? " arch-inline-banner--cbm" : (meta.tone === "cem" ? " arch-inline-banner--cem" : "");
  banner.className = `arch-inline-banner${toneCls}`;
  banner.style.display = "";
  banner.innerHTML = `
    <div class="arch-inline-main">
      <div class="arch-inline-top">
        <span class="arch-inline-badge">${escapeHtml(meta.label)}</span>
        <span class="arch-inline-train">${escapeHtml(meta.trainBadge)}</span>
        <span class="arch-inline-flow">${escapeHtml(meta.flow(csCount, model.task, nc))}</span>
      </div>
      <div class="arch-inline-desc">${escapeHtml(meta.summary)}</div>
    </div>
    <button type="button" class="secondary-btn small-btn arch-inline-link" id="arch-banner-more-btn">
      Architecture &amp; Training →
    </button>
  `;
  document.getElementById("arch-banner-more-btn")?.addEventListener("click", () => {
    switchTab("architecture", mtype);
  });
}

function _pickBestRunForFamily(family) {
  const cands = (state.models || []).filter(m => m.model_type === family);
  if (!cands.length) return null;
  const tierRank = { hybrid: 0, clinical_12lead: 1, rich: 2, minimal: 3 };
  cands.sort((a, b) => {
    const score = m =>
      (m.task === state.task ? 0 : (m.task === "superdiagnostic" ? 10 : 20)) +
      (tierRank[m.concept_set] ?? 5);
    return score(a) - score(b);
  });
  return cands[0];
}

function syncArchitectureActionButtons() {
  document.querySelectorAll("#tab-architecture .arch-try-btn[data-try-family]").forEach(btn => {
    const fam = btn.dataset.tryFamily;
    const pick = _pickBestRunForFamily(fam);
    btn.disabled = !pick;
    btn.title = pick ? `Switch to ${pick.run_name}` : `No ${fam} run available in this bundle`;
  });
}

function updateModelMetaPills(model) {
  const srPill = document.getElementById("input-sr-pill");
  const csPill = document.getElementById("concept-set-pill");
  const infoPill = document.getElementById("model-info-pill");
  const sr = model ? (model.input_sr || 100) : 100;
  if (srPill) {
    srPill.textContent = `${sr} Hz`;
    srPill.className = `sr-badge ${sr === 500 ? "sr-badge--500" : "sr-badge--100"}`;
    srPill.title = sr === 500 ? "Native 500 Hz encoder (12, 5000)" : "100 Hz encoder (12, 1000)";
  }
  if (csPill) csPill.textContent = model ? `concept_set: ${model.concept_set}` : "—";
  if (infoPill) infoPill.textContent = model ? `${model.model_type} · ${model.task} (${model.num_classes})` : "—";
  renderActiveArchBanner(model);
}

// ── Record Browser & Pagination ────────────────────────────────────────────
async function loadRecordsPage() {
  const params = new URLSearchParams({
    dataset: state.dataset,
    task: state.task,
    limit: String(PAGE_SIZE),
    offset: String(state.pageOffset),
  });
  if (state.filters.condition) params.set("condition", state.filters.condition);
  if (state.filters.cleanOnly) params.set("clean_only", "true");
  if (state.filters.q) params.set("q", state.filters.q);

  const data = await apiGet(`/records?${params.toString()}`);
  state.totalRecords = data.total || 0;
  state.recordsPage = data.records || [];
  renderRecordTable();
}

function _formatTags(arr, extraCls = "", maxShow = 4) {
  if (!arr || !arr.length) return `<span class="mono-muted">—</span>`;
  const shown = arr.slice(0, maxShow).map(s => `<span class="sc-tag ${extraCls}">${escapeHtml(s)}</span>`).join("");
  const rem = arr.length > maxShow ? `<span class="mono-muted">+${arr.length - maxShow}</span>` : "";
  return shown + rem;
}

function renderRecordTable() {
  const tbody = document.getElementById("record-list-body");
  const totalLbl = document.getElementById("records-total-label");
  const drawerTotalLbl = document.getElementById("records-drawer-count");
  const pageLbl = document.getElementById("page-info-label");
  const prevPageBtn = document.getElementById("page-prev-btn");
  const nextPageBtn = document.getElementById("page-next-btn");

  const nPages = Math.max(1, Math.ceil(state.totalRecords / PAGE_SIZE));
  const curPage = Math.floor(state.pageOffset / PAGE_SIZE) + 1;

  if (totalLbl) totalLbl.textContent = `(${state.totalRecords.toLocaleString()} matches)`;
  if (drawerTotalLbl) drawerTotalLbl.textContent = `(${state.totalRecords.toLocaleString()} records)`;
  if (pageLbl) pageLbl.textContent = `Page ${curPage} / ${nPages}`;
  if (prevPageBtn) prevPageBtn.disabled = state.pageOffset <= 0;
  if (nextPageBtn) nextPageBtn.disabled = state.pageOffset + PAGE_SIZE >= state.totalRecords;

  if (!tbody) return;
  if (!state.recordsPage.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="hint-cell">No records match the current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = "";
  state.recordsPage.forEach(rec => {
    const tr = document.createElement("tr");
    if (rec.idx === state.selectedIdx) tr.classList.add("selected");
    const qHtml = rec.is_clean === 1
      ? `<span class="sc-tag sc-tag--clean">0_clean</span>`
      : `<span class="sc-tag sc-tag--noisy">sev ${rec.severity ?? "≤2"}</span>`;

    tr.innerHTML = `
      <td class="mono-id">${escapeHtml(String(rec.record_id))}</td>
      <td>${_formatTags(rec.superclasses, "", 5)}</td>
      <td>${_formatTags(rec.subclasses, "", 4)}</td>
      <td>${_formatTags(rec.rhythms, "sc-tag--rhythm", 3)}</td>
      <td>${qHtml}</td>
    `;
    tr.addEventListener("click", () => selectRecord(rec.idx));
    tbody.appendChild(tr);
  });
  updatePrevNextRecordButtons();
}

function updatePrevNextRecordButtons() {
  const prevBtn = document.getElementById("rec-prev-btn");
  const nextBtn = document.getElementById("rec-next-btn");
  const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
  if (prevBtn) prevBtn.disabled = i <= 0 && state.pageOffset <= 0;
  if (nextBtn) nextBtn.disabled = (i === -1 || i >= state.recordsPage.length - 1) && (state.pageOffset + PAGE_SIZE >= state.totalRecords);
}

async function selectRecord(idx) {
  state.selectedIdx = idx;
  state.overrides = {};
  state.useGtAll = false;
  state.activeCounterfactual = null;
  state.focusCondition = "";
  state.appliedRaw = null;
  state.appliedMask = null;

  document.querySelectorAll("#record-list-body tr").forEach((tr, i) => {
    tr.classList.toggle("selected", state.recordsPage[i]?.idx === idx);
  });
  updatePrevNextRecordButtons();

  const rec = await apiGet(`/records/${encodeURIComponent(state.dataset)}/${idx}`);
  state.currentRecord = rec;
  updateRecordMetaHeader(rec);
  renderLeadPills(rec.leads);
  renderEcgViewer();
  await runBaselineInference();
}

function updateRecordMetaHeader(rec) {
  const el = document.getElementById("record-meta");
  if (!el) return;
  const scStr = rec.superclasses?.length ? ` · ${rec.superclasses.join(", ")}` : "";
  const rhyStr = rec.rhythms?.length ? ` · ${rec.rhythms.join(",")}` : "";
  const cleanStr = rec.is_clean === 1 ? "0_clean" : `sev ${rec.severity ?? "≤2"}`;
  el.textContent = `— ${rec.record_id}${scStr}${rhyStr} · ${rec.fs || 100} Hz · ${cleanStr}`;
}

// ── 12-Lead Calibrated Physical mV ECG Viewer (D3 v7) ──────────────────────
function renderLeadPills(leads) {
  const bar = document.getElementById("lead-pills-bar");
  const terSel = document.getElementById("territory-select");
  if (terSel) terSel.style.display = state.ecgView === "territory" ? "" : "none";
  if (!bar) return;
  bar.style.display = state.ecgView === "single" ? "" : "none";
  bar.innerHTML = "";
  const list = leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  list.forEach((name, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `lead-pill${idx === state.selectedLeadIdx ? " active" : ""}`;
    btn.textContent = name;
    btn.addEventListener("click", () => {
      state.selectedLeadIdx = idx;
      renderLeadPills(list);
      renderEcgViewer();
    });
    bar.appendChild(btn);
  });
}

function renderEcgViewer() {
  const container = document.getElementById("ecg-svg-container");
  const rec = state.currentRecord;
  if (!container || !rec || !rec.signal) return;
  container.innerHTML = "";

  if (state.ecgView === "grid4x3") {
    renderEcgGrid4x3(container, rec);
  } else if (state.ecgView === "territory") {
    renderEcgTerritory(container, rec);
  } else {
    renderEcgSingleLead(container, rec);
  }
}

function drawPaperGrid(g, xScale, yScale, durS, yLo, yHi, W, H, drawMinor = true) {
  if (drawMinor) {
    const minorX = d3.range(0, durS + 0.001, 0.04);
    const minorY = d3.range(Math.ceil(yLo / 0.1) * 0.1, yHi + 1e-6, 0.1);
    const gMinor = g.append("g").attr("class", "ecg-grid-minor");
    gMinor.selectAll("line.vx").data(minorX).enter().append("line")
      .attr("x1", d => xScale(d)).attr("x2", d => xScale(d)).attr("y1", 0).attr("y2", H);
    gMinor.selectAll("line.hy").data(minorY).enter().append("line")
      .attr("x1", 0).attr("x2", W).attr("y1", d => yScale(d)).attr("y2", d => yScale(d));
  }

  const majorX = d3.range(0, durS + 0.001, 0.2);
  const majorY = d3.range(Math.ceil(yLo / 0.5) * 0.5, yHi + 1e-6, 0.5);
  const gMajor = g.append("g").attr("class", "ecg-grid-major");
  gMajor.selectAll("line.vx").data(majorX).enter().append("line")
    .attr("x1", d => xScale(d)).attr("x2", d => xScale(d)).attr("y1", 0).attr("y2", H);
  gMajor.selectAll("line.hy").data(majorY).enter().append("line")
    .attr("x1", 0).attr("x2", W).attr("y1", d => yScale(d)).attr("y2", d => yScale(d));

  if (yLo <= 0 && yHi >= 0) {
    g.append("line").attr("class", "ecg-zero-line")
      .attr("x1", 0).attr("x2", W).attr("y1", yScale(0)).attr("y2", yScale(0));
  }
}

function renderEcgSingleLead(container, rec) {
  const leads = rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const leadIdx = clamp(state.selectedLeadIdx, 0, rec.signal.length - 1);
  const leadName = leads[leadIdx] || `L${leadIdx}`;
  const sig = rec.signal[leadIdx];
  const fs = rec.fs || 100;
  const durS = sig.length / fs;

  const totalW = Math.max(540, container.clientWidth - 14);
  const margin = { top: 18, right: 20, bottom: 32, left: 52 };
  const W = totalW - margin.left - margin.right;
  const H = 220;

  const svg = d3.select(container).append("svg")
    .attr("width", totalW)
    .attr("height", H + margin.top + margin.bottom);
  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  const xScale = d3.scaleLinear().domain([0, durS]).range([0, W]);
  let yLo, yHi;
  if (state.fixedScale) {
    yLo = -1.5; yHi = 1.5;
  } else {
    const minV = d3.min(sig), maxV = d3.max(sig);
    const pad = Math.max(0.15, (maxV - minV) * 0.14);
    yLo = Math.min(-0.3, minV - pad);
    yHi = Math.max(0.3, maxV + pad);
  }
  const yScale = d3.scaleLinear().domain([yLo, yHi]).range([H, 0]);

  drawPaperGrid(g, xScale, yScale, durS, yLo, yHi, W, H, true);

  g.append("g").attr("class", "axis").attr("transform", `translate(0,${H})`)
    .call(d3.axisBottom(xScale).ticks(10).tickFormat(d => `${d.toFixed(1)}s`));
  g.append("g").attr("class", "axis")
    .call(d3.axisLeft(yScale).ticks(6).tickFormat(d => `${d.toFixed(1)}`));

  g.append("text").attr("x", -margin.left + 8).attr("y", -5)
    .attr("fill", "#222222").attr("font-size", 11).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
    .text(`Lead ${leadName} (mV)`);
  g.append("text").attr("x", W).attr("y", H + 27).attr("text-anchor", "end")
    .attr("fill", "#767676").attr("font-size", 10).attr("font-family", "var(--font-mono)")
    .text(`25 mm/s · 10 mm/mV · ${fs} Hz calibrated physical mV`);

  const lineGen = d3.line().x((_, i) => xScale(i / fs)).y(d => yScale(d));
  g.append("path").datum(sig).attr("class", "ecg-trace").attr("d", lineGen);

  const crosshair = g.append("line")
    .attr("stroke", "#b83b2a").attr("stroke-width", 1.2).attr("stroke-dasharray", "3,2")
    .attr("y1", 0).attr("y2", H).style("display", "none").style("pointer-events", "none");
  const focusDot = g.append("circle")
    .attr("r", 3.6).attr("fill", "#b83b2a").attr("stroke", "#ffffff").attr("stroke-width", 1.2)
    .style("display", "none").style("pointer-events", "none");

  const readoutEl = document.getElementById("ecg-hover-readout");
  g.append("rect")
    .attr("width", W).attr("height", H).attr("fill", "transparent").style("cursor", "crosshair")
    .on("mousemove", event => {
      const [mx] = d3.pointer(event);
      const t = clamp(xScale.invert(mx), 0, durS);
      const idx = clamp(Math.round(t * fs), 0, sig.length - 1);
      const val = sig[idx];
      const cx = xScale(idx / fs);
      const cy = yScale(val);
      crosshair.style("display", null).attr("x1", cx).attr("x2", cx);
      focusDot.style("display", null).attr("cx", cx).attr("cy", cy);
      if (readoutEl) {
        const sign = val >= 0 ? "+" : "";
        readoutEl.textContent = `Lead ${leadName} · t = ${(idx / fs).toFixed(2)} s · ${sign}${val.toFixed(3)} mV`;
      }
    })
    .on("mouseleave", () => {
      crosshair.style("display", "none");
      focusDot.style("display", "none");
      if (readoutEl) readoutEl.textContent = "Hover waveform for (t, mV)";
    });
}

function renderEcgTerritory(container, rec) {
  const leads = rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const leadNameToIdx = Object.fromEntries(leads.map((l, i) => [String(l).toUpperCase(), i]));
  const ter = TERRITORIES[state.selectedTerritory] || TERRITORIES.inferior;
  const fs = rec.fs || 100;
  const durS = (rec.signal[0]?.length || 1000) / fs;

  const totalW = Math.max(540, container.clientWidth - 14);
  const margin = { top: 14, right: 16, bottom: 26, left: 50 };
  const W = totalW - margin.left - margin.right;
  const stripH = 88;
  const gap = 14;
  const totalH = margin.top + margin.bottom + ter.leads.length * stripH + (ter.leads.length - 1) * gap;

  const svg = d3.select(container).append("svg").attr("width", totalW).attr("height", totalH);

  let yLo = -1.5, yHi = 1.5;
  if (!state.fixedScale) {
    let minV = Infinity, maxV = -Infinity;
    ter.leads.forEach(ln => {
      const ch = rec.signal[leadNameToIdx[ln]] || [];
      ch.forEach(v => { if (v < minV) minV = v; if (v > maxV) maxV = v; });
    });
    const pad = Math.max(0.15, (maxV - minV) * 0.12);
    yLo = Math.min(-0.4, minV - pad);
    yHi = Math.max(0.4, maxV + pad);
  }

  const xScale = d3.scaleLinear().domain([0, durS]).range([0, W]);
  const crosshairs = [];
  const readoutEl = document.getElementById("ecg-hover-readout");

  ter.leads.forEach((lName, rIdx) => {
    const chIdx = leadNameToIdx[lName.toUpperCase()] ?? 0;
    const sig = rec.signal[chIdx] || [];
    const y0 = margin.top + rIdx * (stripH + gap);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${y0})`);
    const yScale = d3.scaleLinear().domain([yLo, yHi]).range([stripH, 0]);

    drawPaperGrid(g, xScale, yScale, durS, yLo, yHi, W, stripH, true);
    g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(4).tickFormat(d => `${d.toFixed(1)}`));
    if (rIdx === ter.leads.length - 1) {
      g.append("g").attr("class", "axis").attr("transform", `translate(0,${stripH})`)
        .call(d3.axisBottom(xScale).ticks(10).tickFormat(d => `${d.toFixed(1)}s`));
    }

    const lineGen = d3.line().x((_, i) => xScale(i / fs)).y(d => yScale(d));
    g.append("path").datum(sig).attr("class", "ecg-trace").attr("d", lineGen);

    g.append("rect").attr("x", 6).attr("y", 4).attr("width", 42).attr("height", 15).attr("rx", 2)
      .attr("fill", "rgba(255,255,255,0.9)").attr("stroke", "#d0d0d0").attr("stroke-width", 0.6);
    g.append("text").attr("x", 27).attr("y", 14.5).attr("text-anchor", "middle")
      .attr("fill", "#222222").attr("font-size", 10).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
      .text(leads[chIdx] || lName);

    const chLine = g.append("line")
      .attr("stroke", "#b83b2a").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,2")
      .attr("y1", 0).attr("y2", stripH).style("display", "none").style("pointer-events", "none");
    crosshairs.push(chLine);

    g.append("rect")
      .attr("width", W).attr("height", stripH).attr("fill", "transparent").style("cursor", "crosshair")
      .on("mousemove", event => {
        const [mx] = d3.pointer(event);
        const t = clamp(xScale.invert(mx), 0, durS);
        const idx = clamp(Math.round(t * fs), 0, sig.length - 1);
        const val = sig[idx];
        const px = xScale(idx / fs);
        crosshairs.forEach(l => l.style("display", null).attr("x1", px).attr("x2", px));
        if (readoutEl) {
          const sign = val >= 0 ? "+" : "";
          readoutEl.textContent = `${ter.label} · ${lName} t=${(idx / fs).toFixed(2)}s · ${sign}${val.toFixed(3)} mV`;
        }
      })
      .on("mouseleave", () => {
        crosshairs.forEach(l => l.style("display", "none"));
        if (readoutEl) readoutEl.textContent = "Hover waveform for (t, mV)";
      })
      .on("click", () => {
        state.selectedLeadIdx = chIdx;
        state.ecgView = "single";
        syncEcgViewButtons();
        renderLeadPills(leads);
        renderEcgViewer();
      });
  });
}

function renderEcgGrid4x3(container, rec) {
  const leads = rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const leadNameToIdx = Object.fromEntries(leads.map((l, i) => [String(l).toUpperCase(), i]));
  const fs = rec.fs || 100;
  const durS = (rec.signal[0]?.length || 1000) / fs;

  const totalW = Math.max(600, container.clientWidth - 14);
  const cols = 4, rows = 3;
  const pad = { top: 8, right: 8, bottom: 22, left: 26 };
  const gapX = 12, gapY = 10;
  const cellW = Math.floor((totalW - pad.left - pad.right - gapX * (cols - 1)) / cols);
  const cellH = 88;
  const totalH = pad.top + pad.bottom + rows * cellH + (rows - 1) * gapY;

  const svg = d3.select(container).append("svg")
    .attr("width", totalW)
    .attr("height", totalH);

  let yLo = -1.5, yHi = 1.5;
  if (!state.fixedScale) {
    let minV = Infinity, maxV = -Infinity;
    rec.signal.forEach(ch => ch.forEach(v => {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }));
    const padY = Math.max(0.15, (maxV - minV) * 0.08);
    yLo = Math.max(-3.5, Math.min(-0.5, minV - padY));
    yHi = Math.min(3.5, Math.max(0.5, maxV + padY));
  }

  const crosshairs = [];
  const readoutEl = document.getElementById("ecg-hover-readout");

  CLINICAL_4X3_LAYOUT.forEach((rowNames, rIdx) => {
    rowNames.forEach((lName, cIdx) => {
      const chIdx = leadNameToIdx[lName.toUpperCase()] ?? (cIdx * 3 + rIdx);
      const sig = rec.signal[chIdx] || [];
      const x0 = pad.left + cIdx * (cellW + gapX);
      const y0 = pad.top + rIdx * (cellH + gapY);

      const g = svg.append("g").attr("transform", `translate(${x0},${y0})`);
      const xScale = d3.scaleLinear().domain([0, durS]).range([0, cellW]);
      const yScale = d3.scaleLinear().domain([yLo, yHi]).range([cellH, 0]);

      g.append("rect").attr("width", cellW).attr("height", cellH)
        .attr("fill", "#ffffff").attr("stroke", "#e2e2e2").attr("stroke-width", 0.8);

      drawPaperGrid(g, xScale, yScale, durS, yLo, yHi, cellW, cellH, false);

      const lineGen = d3.line().x((_, i) => xScale(i / fs)).y(d => yScale(d));
      g.append("path").datum(sig).attr("class", "ecg-trace-grid").attr("d", lineGen);

      g.append("rect").attr("x", 4).attr("y", 4).attr("width", 28).attr("height", 14).attr("rx", 2)
        .attr("fill", "rgba(255,255,255,0.88)").attr("stroke", "#d0d0d0").attr("stroke-width", 0.6);
      g.append("text").attr("x", 18).attr("y", 14).attr("text-anchor", "middle")
        .attr("fill", "#222222").attr("font-size", 9.5).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
        .text(leads[chIdx] || lName);

      if (cIdx === 0) {
        g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(3).tickFormat(d => `${d.toFixed(1)}`));
      }
      if (rIdx === rows - 1) {
        g.append("g").attr("class", "axis").attr("transform", `translate(0,${cellH})`)
          .call(d3.axisBottom(xScale).ticks(5).tickFormat(d => `${d.toFixed(0)}s`));
      }

      const chLine = g.append("line")
        .attr("stroke", "#b83b2a").attr("stroke-width", 1).attr("y1", 0).attr("y2", cellH)
        .style("display", "none").style("pointer-events", "none");
      crosshairs.push({ chLine, xScale });

      g.append("rect")
        .attr("width", cellW).attr("height", cellH).attr("fill", "transparent").style("cursor", "pointer")
        .on("mousemove", event => {
          const [mx] = d3.pointer(event);
          const t = clamp(xScale.invert(mx), 0, durS);
          const idx = clamp(Math.round(t * fs), 0, sig.length - 1);
          const val = sig[idx];
          crosshairs.forEach(item => {
            const px = item.xScale(idx / fs);
            item.chLine.style("display", null).attr("x1", px).attr("x2", px);
          });
          if (readoutEl) {
            const sign = val >= 0 ? "+" : "";
            readoutEl.textContent = `Lead ${leads[chIdx] || lName} · t = ${(idx / fs).toFixed(2)} s · ${sign}${val.toFixed(3)} mV (click to zoom)`;
          }
        })
        .on("mouseleave", () => {
          crosshairs.forEach(item => item.chLine.style("display", "none"));
          if (readoutEl) readoutEl.textContent = "Hover waveform for (t, mV)";
        })
        .on("click", () => {
          state.selectedLeadIdx = chIdx;
          state.ecgView = "single";
          syncEcgViewButtons();
          renderLeadPills(leads);
          renderEcgViewer();
        });
    });
  });
}

function syncEcgViewButtons() {
  document.querySelectorAll("#ecg-view-toggle .tab-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.view === state.ecgView);
  });
}

// ── Inference & Live Interventions ─────────────────────────────────────────
async function runBaselineInference() {
  if (state.selectedIdx === null || !state.runName) return;
  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const res = await apiPost("/infer", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      n_mc: 10,
    });
    state.baselineInfer = res;
    state.currentInfer = res;
    state.appliedRaw = null;
    state.appliedMask = null;
    ensureFocusCondition(res);
    renderPredictionCard();
    renderConceptsPanel();
  } finally {
    if (loadEl) loadEl.style.display = "none";
  }
}

function ensureFocusCondition(inferPayload) {
  const conds = inferPayload?.conditions || [];
  if (!conds.length) {
    state.focusCondition = "";
    return;
  }
  if (state.focusCondition && conds.some(c => c.name === state.focusCondition)) return;
  const gtPos = conds.find(c => c.true_label > 0 && c.target_mask > 0);
  if (gtPos) {
    state.focusCondition = gtPos.name;
    return;
  }
  const topPred = [...conds].sort((a, b) => b.prob - a.prob)[0];
  state.focusCondition = topPred ? topPred.name : conds[0].name;
}

async function runIntervention() {
  if (state.selectedIdx === null || !state.runName) return;
  const hasOverrides = Object.keys(state.overrides).length > 0;
  if (!hasOverrides && !state.useGtAll) {
    state.currentInfer = state.baselineInfer;
    state.appliedRaw = null;
    state.appliedMask = null;
    renderPredictionCard();
    renderConceptsPanel();
    return;
  }

  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const res = await apiPost("/intervene", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      overrides_raw: state.overrides,
      preserve_coupling: state.preserveCoupling,
      use_gt_all: state.useGtAll,
    });
    state.baselineInfer = res.baseline;
    state.currentInfer = res.intervened;
    state.appliedRaw = res.applied_raw || null;
    state.appliedMask = res.applied_mask || null;
    ensureFocusCondition(res.intervened);
    renderPredictionCard(res.delta);
    renderConceptsPanel();
  } finally {
    if (loadEl) loadEl.style.display = "none";
  }
}

function scheduleIntervention(immediate = false) {
  clearTimeout(_interveneTimer);
  if (STATIC_MODE || immediate) {
    runIntervention();
  } else {
    _interveneTimer = setTimeout(runIntervention, 70);
  }
}

// ── Multi-Label Condition Prediction Card (D3 v7) ──────────────────────────
function renderPredictionCard(deltaObj = null) {
  const cur = state.currentInfer;
  const base = state.baselineInfer;
  if (!cur) return;

  const conds = cur.conditions || [];
  const baseCondsMap = Object.fromEntries((base?.conditions || []).map(c => [c.name, c]));

  const titleEl = document.getElementById("pred-task-title");
  if (titleEl) titleEl.textContent = `${cur.task} (${cur.num_classes} classes)`;

  const sm = cur.summary_metrics || {};
  const uncEl = document.getElementById("pred-unc-label");
  if (uncEl) {
    uncEl.textContent = `ale ${(sm.mean_aleatoric_std ?? 0).toFixed(3)} / epi ${(sm.mean_epistemic_std ?? 0).toFixed(3)}`;
  }

  document.getElementById("pred-pos-val").textContent = `${sm.n_pred_positive ?? 0} / ${sm.n_true_positive ?? 0}`;
  const topCond = [...conds].sort((a, b) => b.prob - a.prob)[0];
  document.getElementById("pred-top-val").textContent = topCond ? `${topCond.name} ${(topCond.prob * 100).toFixed(0)}%` : "—";
  document.getElementById("pred-sigma-val").textContent = `±${((sm.mean_total_std ?? 0) * 100).toFixed(1)}%`;

  // Baseline -> Intervened delta badges
  const hasInt = Object.keys(state.overrides).length > 0 || state.useGtAll;
  const badgesEl = document.getElementById("delta-badges");
  if (badgesEl) {
    if (!hasInt || !base) {
      badgesEl.innerHTML = `<span class="delta-badge neu">Baseline</span>`;
    } else {
      const diffs = conds.map(c => {
        const bp = baseCondsMap[c.name]?.prob ?? c.prob;
        const d = deltaObj?.probs?.[c.name] ?? (c.prob - bp);
        return { name: c.name, d };
      }).sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 3);

      badgesEl.innerHTML = diffs.map(({ name, d }) => {
        const cls = Math.abs(d) < 0.005 ? "neu" : (d > 0 ? "pos" : "neg");
        const sign = d > 0 ? "+" : "";
        return `<span class="delta-badge ${cls}">${escapeHtml(name)} ${sign}${(d * 100).toFixed(1)}%</span>`;
      }).join("");
    }
  }

  const cmpEl = document.getElementById("pred-baseline-compare");
  if (cmpEl) {
    if (hasInt && base) {
      const focCur = conds.find(c => c.name === state.focusCondition) || topCond;
      const focBase = focCur ? baseCondsMap[focCur.name] : null;
      if (focCur && focBase) {
        const dp = (focCur.prob - focBase.prob) * 100;
        cmpEl.textContent = `${focCur.name}: ${(focBase.prob * 100).toFixed(1)}% → ${(focCur.prob * 100).toFixed(1)}% (${dp >= 0 ? "+" : ""}${dp.toFixed(1)}%)`;
      } else {
        cmpEl.textContent = "";
      }
    } else {
      cmpEl.textContent = "";
    }
  }

  renderConditionsProbChart(conds, baseCondsMap, hasInt);
}

function renderConditionsProbChart(conds, baseCondsMap, hasInt) {
  const container = document.getElementById("conditions-prob-chart");
  if (!container) return;
  container.innerHTML = "";
  if (!conds.length) {
    container.innerHTML = `<div class="hint">No condition predictions.</div>`;
    return;
  }

  // Sort: GT+ or high prob first if > 8 classes, otherwise preserve canonical order
  const rows = conds.length > 8
    ? [...conds].sort((a, b) => {
        const ga = (a.true_label > 0 && a.target_mask > 0) ? 1 : 0;
        const gb = (b.true_label > 0 && b.target_mask > 0) ? 1 : 0;
        if (ga !== gb) return gb - ga;
        return b.prob - a.prob;
      })
    : conds;

  const rowH = 26;
  const W = Math.max(300, container.clientWidth || 380);
  const pad = { top: 8, right: 64, bottom: 20, left: 78 };
  const iW = W - pad.left - pad.right;
  const iH = rows.length * rowH;
  const H = iH + pad.top + pad.bottom;

  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
  const xScale = d3.scaleLinear().domain([0, 1]).range([0, iW]);

  g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).ticks(5).tickFormat(d3.format(".0%")));

  rows.forEach((c, idx) => {
    const y0 = idx * rowH;
    const isFocused = c.name === state.focusCondition;
    const isGtPos = c.true_label > 0 && c.target_mask > 0;
    const isUnmapped = c.target_mask === 0;

    const rg = g.append("g")
      .attr("class", "cond-row-hit")
      .attr("transform", `translate(0,${y0})`)
      .on("click", () => {
        state.focusCondition = c.name;
        renderPredictionCard();
        renderConceptsPanel();
      });

    rg.append("rect")
      .attr("class", "cond-row-bg")
      .attr("x", -pad.left).attr("y", 0).attr("width", W).attr("height", rowH)
      .attr("fill", isFocused ? "rgba(184, 59, 42, 0.06)" : "transparent");

    // Left condition label
    rg.append("text")
      .attr("x", -6).attr("y", rowH / 2 + 3.5)
      .attr("text-anchor", "end")
      .attr("font-family", "var(--font-mono)")
      .attr("font-size", 10.5)
      .attr("font-weight", isFocused || isGtPos ? 700 : 500)
      .attr("fill", isGtPos ? "#b83b2a" : (isUnmapped ? "#8a8a8a" : "#222222"))
      .text(c.name);

    // Track background
    const barY = 6;
    const barH = 14;
    rg.append("rect").attr("x", 0).attr("y", barY).attr("width", iW).attr("height", barH)
      .attr("rx", 2).attr("fill", "#eeeeee");

    // Total ±σ whisker band
    const sigTot = c.total_std || 0;
    const xLo = xScale(clamp(c.prob - sigTot, 0, 1));
    const xHi = xScale(clamp(c.prob + sigTot, 0, 1));

    // Probability fill
    const barCol = c.pred_positive ? "#b83b2a" : "#2b5b84";
    rg.append("rect")
      .attr("x", 0).attr("y", barY).attr("width", Math.max(1.5, xScale(clamp(c.prob, 0, 1)))).attr("height", barH)
      .attr("rx", 2).attr("fill", barCol).attr("opacity", c.pred_positive ? 0.88 : 0.65);

    // ±σ whisker line
    if (sigTot > 0.005) {
      rg.append("line")
        .attr("x1", xLo).attr("x2", xHi).attr("y1", barY + barH / 2).attr("y2", barY + barH / 2)
        .attr("stroke", "#222222").attr("stroke-width", 1.2).attr("opacity", 0.7);
      rg.append("line").attr("x1", xLo).attr("x2", xLo).attr("y1", barY + 4).attr("y2", barY + barH - 4)
        .attr("stroke", "#222222").attr("stroke-width", 1.1);
      rg.append("line").attr("x1", xHi).attr("x2", xHi).attr("y1", barY + 4).attr("y2", barY + barH - 4)
        .attr("stroke", "#222222").attr("stroke-width", 1.1);
    }

    // Baseline marker when intervening
    const baseC = baseCondsMap[c.name];
    if (hasInt && baseC && Math.abs(baseC.prob - c.prob) > 0.002) {
      rg.append("line")
        .attr("x1", xScale(baseC.prob)).attr("x2", xScale(baseC.prob))
        .attr("y1", barY - 2).attr("y2", barY + barH + 2)
        .attr("stroke", "#222222").attr("stroke-width", 1.6);
    }

    // Validation threshold tick
    const tx = xScale(clamp(c.threshold ?? 0.5, 0, 1));
    rg.append("line")
      .attr("x1", tx).attr("x2", tx).attr("y1", barY - 2).attr("y2", barY + barH + 2)
      .attr("stroke", "#767676").attr("stroke-width", 1).attr("stroke-dasharray", "2,1.5");

    // Right percentage + GT+ tag
    const gtTag = isGtPos ? " GT+" : (isUnmapped ? " ·" : "");
    rg.append("text")
      .attr("x", iW + 5).attr("y", rowH / 2 + 3.5)
      .attr("font-family", "var(--font-mono)").attr("font-size", 9.5)
      .attr("fill", isGtPos ? "#b83b2a" : "#444444")
      .attr("font-weight", isGtPos ? 700 : 500)
      .text(`${(c.prob * 100).toFixed(0)}%${gtTag}`);
  });
}

function getActiveMinSetInfo(task, conceptSet) {
  const pruns = state.benchmarks?.concept_pruning?.runs || [];
  const match = pruns.find(r => r.task === task && r.concept_set === conceptSet) || null;
  if (!match) return { run: null, min1: new Set(), min2: new Set() };
  const min1List = match.minimum_sets?.delta_0_010?.best?.concepts || [];
  const min2List = match.minimum_sets?.delta_0_020?.best?.concepts || [];
  return { run: match, min1: new Set(min1List), min2: new Set(min2List) };
}

function syncConceptMinSetButtons(minInfo) {
  const grp = document.getElementById("concept-minset-filter");
  if (!grp) return;
  const has1 = minInfo.min1.size > 0;
  const has2 = minInfo.min2.size > 0;
  if (state.conceptMinSetFilter === "delta_0_010" && !has1) state.conceptMinSetFilter = "ALL";
  if (state.conceptMinSetFilter === "delta_0_020" && !has2) state.conceptMinSetFilter = "ALL";

  grp.querySelectorAll(".tab-btn").forEach(btn => {
    const mode = btn.dataset.minset;
    if (mode === "delta_0_010") {
      btn.disabled = !has1;
      btn.textContent = has1 ? `Min Δ≤0.01 (${minInfo.min1.size})` : "Min Δ≤0.01";
    } else if (mode === "delta_0_020") {
      btn.disabled = !has2;
      btn.textContent = has2 ? `Min Δ≤0.02 (${minInfo.min2.size})` : "Min Δ≤0.02";
    }
    btn.classList.toggle("active", mode === state.conceptMinSetFilter);
  });
}

function renderPredictorContribBox(cur, focusIdx) {
  const box = document.getElementById("predictor-contrib-box");
  if (!box) return;
  if (!cur) {
    box.style.display = "none";
    return;
  }

  const focusName = (cur.class_names || [])[focusIdx] || state.focusCondition || "Condition";
  const mtype = cur.model_type;
  let titleTxt = "";
  let formulaTxt = "";
  let chipsHtml = "";

  if (mtype === "cbm_sequential" || mtype === "cbm_independent" || mtype === "cbm_joint") {
    titleTxt = `Task Predictor → ${focusName}`;
    formulaTxt = "p_c = σ(w_cᵀ c + b_c) · Pure Linear";
    const ranked = (cur.concepts || [])
      .map(c => {
        const w = Array.isArray(c.weights) ? c.weights[focusIdx] : null;
        if (w === null || w === undefined || !Number.isFinite(w)) return null;
        const val = c.pred_norm ?? 0.0;
        return { name: c.name, w, contrib: w * val };
      })
      .filter(Boolean)
      .sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib))
      .slice(0, 6);
    chipsHtml = ranked.map(item => {
      const cls = item.contrib >= 0 ? "contrib-chip--pos" : "contrib-chip--neg";
      const s = item.contrib >= 0 ? "+" : "";
      return `<span class="contrib-chip ${cls}" title="w=${item.w.toFixed(3)}, w·c=${s}${item.contrib.toFixed(3)}"><span>${escapeHtml(item.name)}</span><span class="contrib-val">${s}${item.contrib.toFixed(2)}</span></span>`;
    }).join("");
  } else if (mtype === "cem") {
    titleTxt = `Task Predictor → ${focusName}`;
    formulaTxt = "p_c = σ(W_c [e₁;…;e_K] + b_c) · Linear over Concept Embeddings";
    const ranked = (cur.concepts || [])
      .map(c => {
        const w = Array.isArray(c.weights) ? c.weights[focusIdx] : null;
        if (w === null || w === undefined || !Number.isFinite(w)) return null;
        return { name: c.name, w };
      })
      .filter(Boolean)
      .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
      .slice(0, 6);
    chipsHtml = ranked.map(item => {
      const cls = item.w >= 0 ? "contrib-chip--pos" : "contrib-chip--neg";
      const s = item.w >= 0 ? "+" : "";
      return `<span class="contrib-chip ${cls}" title="Local CEM ∂logit/∂c = ${s}${item.w.toFixed(3)}"><span>${escapeHtml(item.name)}</span><span class="contrib-val">${s}${item.w.toFixed(2)}</span></span>`;
    }).join("");
  } else {
    titleTxt = `Task Predictor → ${focusName}`;
    formulaTxt = mtype === "multitask"
      ? "p_c = σ(W_c z + b_c) · Raw Latent z (Aux Concept Head Only)"
      : "p_c = σ(W_c z + b_c) · Unconstrained SEResNet1D Latent z";
  }

  box.style.display = "";
  box.innerHTML = `
    <div class="predictor-head-row">
      <span class="predictor-title">${escapeHtml(titleTxt)}</span>
      <span class="predictor-formula">${escapeHtml(formulaTxt)}</span>
    </div>
    ${chipsHtml ? `<div class="contrib-chips">${chipsHtml}</div>` : ""}
  `;
}

// ── Interactive Concept Intervention Panel ─────────────────────────────────
function renderConceptsPanel() {
  const container = document.getElementById("concepts-groups-container");
  const noteEl = document.getElementById("intervention-note");
  const resetBtn = document.getElementById("reset-int-btn");
  const applyGtBtn = document.getElementById("apply-gt-btn");
  const focusSel = document.getElementById("focus-condition-select");

  const cur = state.currentInfer;
  if (!cur || !container) return;

  if (focusSel) {
    focusSel.innerHTML = "";
    (cur.class_names || []).forEach(cname => focusSel.appendChild(new Option(cname, cname)));
    if (state.focusCondition && (cur.class_names || []).includes(state.focusCondition)) {
      focusSel.value = state.focusCondition;
    }
  }

  const minInfo = getActiveMinSetInfo(cur.task, cur.concept_set);
  syncConceptMinSetButtons(minInfo);
  renderCounterfactualBar(cur, minInfo);

  const isIntervenable = cur.model_type === "cbm_sequential" || cur.model_type === "cbm_independent" || cur.model_type === "cbm_joint" || cur.model_type === "cem";
  const nOverrides = Object.keys(state.overrides).length;
  if (resetBtn) resetBtn.disabled = nOverrides === 0 && !state.useGtAll;
  if (applyGtBtn) applyGtBtn.disabled = !isIntervenable || !cur.concepts?.length;

  const focusIdx = Math.max(0, (cur.class_names || []).indexOf(state.focusCondition));
  renderPredictorContribBox(cur, focusIdx);

  if (noteEl) {
    if (!cur.concepts?.length) {
      noteEl.className = "intervention-note warn-note";
      noteEl.innerHTML = `<strong>${escapeHtml(cur.model_type)}</strong> does not expose a concept bottleneck. Switch to <code>cbm_sequential</code>, <code>cbm_independent</code>, <code>cbm_joint</code>, or <code>cem</code> to inspect concepts and intervene.`;
    } else if (!isIntervenable) {
      noteEl.className = "intervention-note warn-note";
      noteEl.innerHTML = `<strong>${escapeHtml(cur.model_type)}</strong> predicts concepts as an auxiliary task only (task head reads raw latent <code>z</code>), so sliders are read-only.`;
    } else {
      noteEl.className = "intervention-note";
      const gtTxt = state.useGtAll ? " · <strong>GT Concepts Active</strong>" : "";
      const pinTxt = nOverrides > 0 ? ` · <strong>${nOverrides} pinned override${nOverrides > 1 ? "s" : ""}</strong>` : "";
      const minTxt = state.conceptMinSetFilter !== "ALL"
        ? ` · <strong>Showing ${state.conceptMinSetFilter === "delta_0_010" ? minInfo.min1.size : minInfo.min2.size}/${cur.concepts.length} Min-Set concepts</strong>`
        : "";
      noteEl.innerHTML = `Active bottleneck: <code>${escapeHtml(cur.model_type)}</code> (${escapeHtml(cur.concept_set)}, ${cur.concepts.length} concepts)${gtTxt}${pinTxt}${minTxt}. Drag sliders or toggle flags to test causal condition shifts.`;
    }
  }

  if (!cur.concepts?.length) {
    container.innerHTML = `<div class="hint">No concept bottleneck channels in <code>${escapeHtml(cur.model_type)}</code>.</div>`;
    return;
  }

  let visibleConcepts = cur.concepts;
  if (state.conceptMinSetFilter === "delta_0_010" && minInfo.min1.size > 0) {
    visibleConcepts = cur.concepts.filter(c => minInfo.min1.has(c.name) || (c.name in state.overrides));
  } else if (state.conceptMinSetFilter === "delta_0_020" && minInfo.min2.size > 0) {
    visibleConcepts = cur.concepts.filter(c => minInfo.min2.has(c.name) || (c.name in state.overrides));
  }

  const groups = new Map();
  visibleConcepts.forEach(c => {
    const gKey = c.group || "other";
    if (!groups.has(gKey)) groups.set(gKey, []);
    groups.get(gKey).push(c);
  });

  const toggleGroupsBtn = document.getElementById("toggle-all-groups-btn");
  if (toggleGroupsBtn) {
    const anyCollapsed = [...groups.keys()].some(gKey => state.collapsedGroups.has(gKey));
    toggleGroupsBtn.textContent = anyCollapsed ? "Expand All" : "Collapse All";
  }

  container.innerHTML = "";
  groups.forEach((items, gKey) => {
    const grpEl = document.createElement("div");
    grpEl.className = "concept-group";

    const isCollapsed = state.conceptMinSetFilter === "ALL" && state.collapsedGroups.has(gKey);
    const hdr = document.createElement("div");
    hdr.className = "concept-group-header";
    hdr.innerHTML = `
      <span class="concept-group-title">${escapeHtml(GROUP_LABELS[gKey] || gKey)}</span>
      <span class="concept-group-count">${items.length} concepts ${isCollapsed ? "▸" : "▾"}</span>
    `;
    hdr.addEventListener("click", () => {
      if (state.collapsedGroups.has(gKey)) state.collapsedGroups.delete(gKey);
      else state.collapsedGroups.add(gKey);
      renderConceptsPanel();
    });
    grpEl.appendChild(hdr);

    if (!isCollapsed) {
      const rowsEl = document.createElement("div");
      rowsEl.className = "concept-rows";
      items.forEach(c => rowsEl.appendChild(buildConceptRow(c, isIntervenable, focusIdx, minInfo)));
      grpEl.appendChild(rowsEl);
    }
    container.appendChild(grpEl);
  });
}

function buildConceptRow(c, isIntervenable, focusIdx, minInfo = null) {
  const isPinned = c.name in state.overrides;
  const isProb = isProbKind(c.kind);
  const appMask = state.appliedMask ? state.appliedMask[c.name] : null;
  const isCoupledZero = !isPinned && appMask !== null && appMask < 0.5 && !isProb;
  const displayRaw = (state.appliedRaw && state.appliedRaw[c.name] !== undefined)
    ? state.appliedRaw[c.name]
    : (isPinned ? state.overrides[c.name] : c.pred_raw);

  const row = document.createElement("div");
  row.className = `concept-row${isPinned ? " is-pinned" : ""}${isCoupledZero ? " is-coupled" : ""}`;

  const nameCell = document.createElement("div");
  nameCell.className = "c-name-cell";
  let tagsHtml = "";
  if (isPinned) tagsHtml += `<span class="c-tag c-tag--pin">PIN</span>`;
  else if (isCoupledZero) tagsHtml += `<span class="c-tag c-tag--cpl">MASKED</span>`;
  if (minInfo?.min2?.has(c.name)) {
    tagsHtml += `<span class="c-tag c-tag--min2" title="In Minimal Concept Set (Δ ≤ 0.02)">MIN-2%</span>`;
  } else if (minInfo?.min1?.has(c.name)) {
    tagsHtml += `<span class="c-tag c-tag--min1" title="In Minimal Concept Set (Δ ≤ 0.01)">MIN-1%</span>`;
  }
  if (c.mask <= 0.5) tagsHtml += `<span class="c-tag c-tag--unobs" title="Unobserved in GT">no-GT</span>`;

  nameCell.innerHTML = `
    <span class="c-name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</span>
    <span class="c-unit">${escapeHtml(c.unit)}</span>
    ${tagsHtml}
  `;

  const valCell = document.createElement("div");
  valCell.className = "c-val-cell";
  const fmtVal = v => {
    if (c.kind === "binary") return v >= 0.5 ? "1" : "0";
    if (c.kind === "presence") return v.toFixed(2);
    if (c.unit === "mV" || c.unit === "ratio") return v.toFixed(2);
    return v.toFixed(0);
  };
  const gtText = c.mask > 0.5 ? `GT ${fmtVal(c.gt_raw)}` : "GT —";
  valCell.innerHTML = `
    <span class="c-val-pred">${isCoupledZero ? "0 (masked)" : fmtVal(displayRaw)}</span>
    <span class="c-val-gt">${gtText}</span>
  `;

  const barCell = document.createElement("div");
  barCell.className = "c-bar-cell";
  renderMiniNormBar(barCell, c);

  const wVal = (Array.isArray(c.weights) && c.weights.length > focusIdx) ? c.weights[focusIdx] : null;
  const wCell = document.createElement("div");
  wCell.className = "c-weights-cell";
  wCell.innerHTML = formatWeightBadge("w", wVal);

  const sliderCell = document.createElement("div");
  sliderCell.className = "c-slider-cell";

  const lo = isProb ? 0.0 : c.clamp_lo;
  const hi = isProb ? 1.0 : c.clamp_hi;
  const step = c.kind === "binary" ? 1.0 : (c.kind === "presence" ? 0.01 : (c.unit === "mV" || c.unit === "ratio" ? 0.02 : 1.0));

  const slider = document.createElement("input");
  slider.type = "range";
  slider.className = "c-slider";
  slider.min = String(lo);
  slider.max = String(hi);
  slider.step = String(step);
  slider.value = String(clamp(displayRaw, lo, hi));
  slider.disabled = !isIntervenable;

  slider.addEventListener("input", () => {
    const v = Number(slider.value);
    state.overrides[c.name] = v;
    state.activeCounterfactual = null;
    valCell.querySelector(".c-val-pred").textContent = fmtVal(v);
    row.classList.add("is-pinned");
    scheduleIntervention(false);
  });
  slider.addEventListener("change", () => {
    state.overrides[c.name] = Number(slider.value);
    state.activeCounterfactual = null;
    scheduleIntervention(true);
  });
  sliderCell.appendChild(slider);

  if (isProb && isIntervenable) {
    ["0", "1"].forEach(bit => {
      const b = document.createElement("button");
      b.type = "button";
      const isAct = isPinned && Math.round(state.overrides[c.name]) === Number(bit);
      b.className = `c-pin-reset${isAct ? " active-bit" : ""}`;
      b.textContent = bit;
      b.title = `Set ${c.name} = ${bit}`;
      b.addEventListener("click", () => {
        state.overrides[c.name] = Number(bit);
        state.activeCounterfactual = null;
        scheduleIntervention(true);
      });
      sliderCell.appendChild(b);
    });
  }

  if (isPinned && isIntervenable) {
    const unpinBtn = document.createElement("button");
    unpinBtn.type = "button";
    unpinBtn.className = "c-pin-reset";
    unpinBtn.textContent = "↺";
    unpinBtn.title = `Reset ${c.name}`;
    unpinBtn.addEventListener("click", () => {
      delete state.overrides[c.name];
      state.activeCounterfactual = null;
      scheduleIntervention(true);
    });
    sliderCell.appendChild(unpinBtn);
  }

  row.append(nameCell, valCell, barCell, wCell, sliderCell);
  return row;
}

function renderMiniNormBar(container, c) {
  const W = 108, H = 20;
  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);

  const isProb = isProbKind(c.kind);
  const isAng = c.kind === "angle_deg";
  const domLo = isProb ? 0.0 : (isAng ? -Math.PI : -3.0);
  const domHi = isProb ? 1.0 : (isAng ? Math.PI : 3.0);
  const xScale = d3.scaleLinear().domain([domLo, domHi]).range([6, W - 6]);

  const yMid = H / 2;
  svg.append("line").attr("x1", 6).attr("x2", W - 6).attr("y1", yMid).attr("y2", yMid)
    .attr("stroke", "#e2e2e2").attr("stroke-width", 4).attr("stroke-linecap", "round");

  if (!isProb) {
    const z0 = xScale(0);
    svg.append("line").attr("x1", z0).attr("x2", z0).attr("y1", 3).attr("y2", H - 3)
      .attr("stroke", "#d0d0d0").attr("stroke-width", 1);
  }

  const val = clamp(c.pred_norm, domLo, domHi);
  const sd = Math.max(0, c.std_norm || 0);
  const sLo = xScale(clamp(val - sd, domLo, domHi));
  const sHi = xScale(clamp(val + sd, domLo, domHi));
  svg.append("rect").attr("x", sLo).attr("y", yMid - 4).attr("width", Math.max(2, sHi - sLo)).attr("height", 8)
    .attr("rx", 2).attr("fill", "#a67c00").attr("opacity", 0.3);

  const x0 = xScale(0);
  const xv = xScale(val);
  svg.append("rect")
    .attr("x", Math.min(x0, xv))
    .attr("y", yMid - 2.5)
    .attr("width", Math.max(2, Math.abs(xv - x0)))
    .attr("height", 5)
    .attr("rx", 1.5)
    .attr("fill", isProb ? "#2d7a56" : (val >= 0 ? "#b83b2a" : "#2b5b84"))
    .attr("opacity", 0.85);

  if (c.mask > 0.5) {
    const xg = xScale(clamp(c.gt_norm, domLo, domHi));
    svg.append("circle").attr("cx", xg).attr("cy", yMid).attr("r", 3.1)
      .attr("fill", "#222222").attr("stroke", "#ffffff").attr("stroke-width", 1);
  }
}

function formatWeightBadge(prefix, w) {
  if (w === null || w === undefined || !Number.isFinite(w)) {
    return `<span class="w-badge w-badge--neu">${prefix}: —</span>`;
  }
  const cls = Math.abs(w) < 0.01 ? "w-badge--neu" : (w > 0 ? "w-badge--pos" : "w-badge--neg");
  const sign = w > 0 ? "+" : "";
  return `<span class="w-badge ${cls}">${prefix}: ${sign}${w.toFixed(2)}</span>`;
}

// ── Benchmarks & Attributions Tab ──────────────────────────────────────────
async function loadBenchmarks() {
  try {
    state.benchmarks = await apiGet("/benchmarks");
    renderOverviewSummary(state.benchmarks);
    if (state.activeTab === "workspace" && state.currentInfer) {
      renderConceptsPanel();
    } else if (state.activeTab === "pruning") {
      renderPruningTab();
    } else if (state.activeTab === "benchmarks") {
      renderBenchmarksTab();
    }
  } catch (err) {
    console.warn("Failed to load benchmarks:", err);
  }
}

function renderOverviewSummary(benchmarks) {
  const runs = benchmarks?.summary?.runs || [];
  const pruningRuns = benchmarks?.concept_pruning?.runs || [];
  const rel = benchmarks?.concept_task_relationships || null;

  const elModels = document.getElementById("ov-kpi-models");
  if (elModels && state.models.length) {
    const n500 = state.models.filter(m => (m.input_sr || 100) === 500).length;
    elModels.textContent = n500 > 0 ? `${state.models.length} runs (${n500} @ 500 Hz)` : `${state.models.length} runs`;
  }

  const elCem = document.getElementById("ov-kpi-cem");
  const find1Stat = document.getElementById("ov-find-1-stat");
  if (runs.length) {
    const cemRuns = runs.filter(r => r.model_type === "cem" && r.ptbxl_test?.overall?.macro_auroc !== undefined);
    const bestCem = cemRuns.reduce((a, b) => ((b.ptbxl_test.overall.macro_auroc > (a?.ptbxl_test?.overall?.macro_auroc ?? -1)) ? b : a), null);
    if (elCem && bestCem) {
      elCem.textContent = `${Number(bestCem.ptbxl_test.overall.macro_auroc).toFixed(4)} AUROC`;
    }
    if (find1Stat && bestCem) {
      const exc = bestCem.ptbxl_test?.excess_leakage?.excess_macro_auroc_delta;
      find1Stat.textContent = `${Number(bestCem.ptbxl_test.overall.macro_auroc).toFixed(4)}${exc !== undefined ? ` · Δ=${Number(exc).toFixed(4)}` : ""}`;
    }
  }

  const el500 = document.getElementById("ov-kpi-500hz");
  const find2Stat = document.getElementById("ov-find-2-stat");
  const paired = _computePaired500HzRows(runs);
  if (paired.length) {
    const dAuc = d3.mean(paired, p => p.r500.ptbxl_test.overall.macro_auroc - p.r100.ptbxl_test.overall.macro_auroc);
    const rcPairs = paired.filter(p => p.r500.ptbxl_test?.concepts?.continuous_r !== undefined && p.r100.ptbxl_test?.concepts?.continuous_r !== undefined);
    const dRc = rcPairs.length ? d3.mean(rcPairs, p => p.r500.ptbxl_test.concepts.continuous_r - p.r100.ptbxl_test.concepts.continuous_r) : 0;
    const msg = `${dAuc >= 0 ? "+" : ""}${dAuc.toFixed(4)} AUROC · ${dRc >= 0 ? "+" : ""}${dRc.toFixed(3)} r`;
    if (el500) el500.textContent = msg;
    if (find2Stat) find2Stat.textContent = `${paired.length} pairs · ${dRc >= 0 ? "+" : ""}${dRc.toFixed(3)} r`;
  }

  const elPrun = document.getElementById("ov-kpi-pruning");
  const find3Stat = document.getElementById("ov-find-3-stat");
  if (pruningRuns.length || rel) {
    const meanRed = pruningRuns.length
      ? d3.mean(pruningRuns, r => 100.0 * (1.0 - Number(r.minimum_sets?.delta_0_010?.best?.k ?? r.num_concepts_full) / Number(r.num_concepts_full)))
      : null;
    const nGroups = rel?.predictive_power?.groups ? Object.keys(rel.predictive_power.groups).length : 11;
    if (elPrun) {
      elPrun.textContent = meanRed !== null ? `${nGroups} groups · −${meanRed.toFixed(1)}% k*` : `${nGroups} groups`;
    }
    if (find3Stat && rel?.predictive_power?.schemas?.clinical_12lead?.ptbxl_test_macro_auroc !== undefined) {
      find3Stat.textContent = `GT AUROC ${Number(rel.predictive_power.schemas.clinical_12lead.ptbxl_test_macro_auroc).toFixed(4)}`;
    }
  }
}

function renderBenchmarksTab() {
  const b = state.benchmarks || {};
  renderBenchmarksBestModels();
  renderPtbxlBenchTable(b.summary, b.summary_source);
  renderOodBenchTable(b.summary);
  renderPaired500HzTable(b.summary);
  populateBenchRunSelect(b.summary);
  renderBenchRunCharts(b.summary);
  renderZenodoAudit(b.zenodo_audit);
  renderSotaComparison(b);
  renderFiguresGallery(b.figures || []);
}

function renderBenchmarksBestModels() {
  const el = document.getElementById("benchmarks-best-models");
  if (!el) return;
  const items = state.bestModels || [];
  if (!items.length) {
    el.innerHTML = `<div class="hint">No task winners resolved yet.</div>`;
    return;
  }

  const groups = [
    { key: "superdiagnostic", label: "Superdiagnostic (5 Classes)" },
    { key: "subdiagnostic", label: "Subdiagnostic (23 Classes)" },
    { key: "rhythm", label: "Rhythm (12 Classes)" },
  ];

  el.innerHTML = groups
    .map(g => {
      const subset = items.filter(b => b.task_group === g.key);
      const cards = subset
        .map(b => {
          const tone = _modelToneClass(b.model_type, "best-card");
          return `<div class="best-card ${tone}">
            <div class="best-card-top">
              <span class="best-card-title">${escapeHtml(b.title)}</span>
              <span class="best-card-badge">${escapeHtml(b.badge)}</span>
            </div>
            <div class="best-card-metric">${escapeHtml(b.metric_summary)}</div>
            <div class="best-card-detail">${escapeHtml(b.detail)}</div>
            <div class="best-card-foot">
              <code>${escapeHtml(b.run_name)}</code>
              <button type="button" class="secondary-btn small-btn best-inspect-btn" data-run="${escapeHtml(b.run_name)}">Inspect →</button>
            </div>
          </div>`;
        })
        .join("");
      return `<div class="best-col"><div class="best-col-title">${g.label}</div>${cards || '<div class="hint">No runs yet</div>'}</div>`;
    })
    .join("");

  el.querySelectorAll(".best-inspect-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const runName = btn.dataset.run;
      document.getElementById("tab-btn-workspace")?.click();
      await selectModelRun(runName);
    });
  });
}

function filteredBenchRuns(summary) {
  let runs = summary?.runs || [];
  if (state.benchSrFilter && state.benchSrFilter !== "ALL") {
    const srTarget = Number(state.benchSrFilter);
    runs = runs.filter(r => Number(r.input_sr ?? (String(r.run_name || "").includes("_500hz") ? 500 : 100)) === srTarget);
  }
  if (state.benchTaskFilter !== "ALL") {
    runs = runs.filter(r => r.task === state.benchTaskFilter);
  }
  if (state.benchConceptSetFilter !== "ALL") {
    runs = runs.filter(r => r.concept_set === state.benchConceptSetFilter);
  }
  return runs;
}

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

function renderPtbxlBenchTable(summary, summarySource) {
  const el = document.getElementById("benchmarks-ptbxl-table");
  const cntEl = document.getElementById("bench-runs-count");
  if (!el) return;

  const runs = filteredBenchRuns(summary);
  if (cntEl) {
    const srcTag = summarySource ? ` · ${summarySource}` : "";
    cntEl.textContent = summary ? `(${runs.length} runs from ${summary.runs_dir || "runs"}${srcTag})` : "";
  }

  if (!runs.length) {
    el.innerHTML = `<div class="hint">No PTB-XL Fold-10 evaluation runs found in summary.json yet.</div>`;
    return;
  }

  const bestMacAuc = Math.max(...runs.map(r => r.ptbxl_test?.overall?.macro_auroc ?? -Infinity));
  const bestMicAuc = Math.max(...runs.map(r => r.ptbxl_test?.overall?.micro_auroc ?? -Infinity));
  const bestF1 = Math.max(...runs.map(r => r.ptbxl_test?.overall?.macro_f1 ?? -Infinity));

  let html = `<table class="metrics-table"><thead><tr>
    <th>Run</th><th>Hz</th><th>Task</th><th>Concept Set</th><th>Model</th>
    <th>Macro AUROC ↑</th><th>Micro AUROC ↑</th><th>Macro AUPRC ↑</th><th>Macro F1 ↑</th>
    <th>ECE ↓</th><th>0_clean AUROC ↑</th><th>Concept r ↑</th>
    <th>Excess Δ</th><th>OIS Excess ↓</th><th>Embed Probe (Lin / MLP)</th>
  </tr></thead><tbody>`;

  runs.forEach(r => {
    const p = r.ptbxl_test || {};
    const ov = p.overall || {};
    const cl = p.clean_0 || {};
    const con = p.concepts || {};
    const exc = p.excess_leakage || {};
    const ois = p.concept_ois || {};
    const probe = p.embedding_residual_probe || {};
    const sr = Number(r.input_sr ?? (String(r.run_name || "").includes("_500hz") ? 500 : 100));

    const probeStr = (probe.linear_residual_gain !== undefined || probe.mlp_residual_gain !== undefined)
      ? `${fmtNum(probe.linear_residual_gain, 3)} / ${fmtNum(probe.mlp_residual_gain, 3)}`
      : "—";

    html += `<tr>
      <td><code>${escapeHtml(r.run_name)}</code></td>
      <td><span class="sr-badge ${sr === 500 ? "sr-badge--500" : "sr-badge--100"}">${sr}</span></td>
      <td>${escapeHtml(r.task || "—")}</td>
      <td><code>${escapeHtml(r.concept_set || "—")}</code></td>
      <td>${escapeHtml(r.model_type || "—")}</td>
      <td class="${ov.macro_auroc === bestMacAuc ? "best" : ""}">${fmtNum(ov.macro_auroc, 4)}</td>
      <td class="${ov.micro_auroc === bestMicAuc ? "best" : ""}">${fmtNum(ov.micro_auroc, 4)}</td>
      <td>${fmtNum(ov.macro_auprc, 4)}</td>
      <td class="${ov.macro_f1 === bestF1 ? "best" : ""}">${fmtNum(ov.macro_f1, 4)}</td>
      <td>${fmtNum(ov.mean_ece, 4)}</td>
      <td>${fmtNum(cl.macro_auroc, 4)}</td>
      <td>${fmtNum(con.continuous_r, 3)}</td>
      <td>${fmtNum(exc.excess_macro_auroc_delta, 4)}</td>
      <td>${fmtNum(ois.ois_excess, 4)}</td>
      <td>${probeStr}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function renderOodBenchTable(summary) {
  const el = document.getElementById("benchmarks-ood-table");
  if (!el) return;
  const runs = filteredBenchRuns(summary).filter(r => r.ood && r.ood.cohorts);
  if (!runs.length) {
    el.innerHTML = `<div class="hint">No zero-shot OOD evaluation summaries available yet.</div>`;
    return;
  }

  const fmtCohort = c => {
    const cond = c?.conditions;
    if (!cond) return "—";
    return `${fmtNum(cond.macro_auroc, 4)} / ${fmtNum(cond.macro_f1, 3)}`;
  };

  let html = `<table class="metrics-table"><thead><tr>
    <th>Run</th><th>Task</th><th>Concept Set</th><th>Model</th>
    <th>Georgia (AUROC / F1)</th><th>Chapman-Shaoxing (AUROC / F1)</th><th>CODE-15% (AUROC / F1)</th>
    <th>Macro Avg (AUROC / F1)</th><th>OOD Concept r</th>
  </tr></thead><tbody>`;

  runs.forEach(r => {
    const ch = r.ood.cohorts || {};
    const mac = r.ood.macro_avg || {};
    html += `<tr>
      <td><code>${escapeHtml(r.run_name)}</code></td>
      <td>${escapeHtml(r.task || "—")}</td>
      <td><code>${escapeHtml(r.concept_set || "—")}</code></td>
      <td>${escapeHtml(r.model_type || "—")}</td>
      <td>${fmtCohort(ch.georgia_ecg)}</td>
      <td>${fmtCohort(ch.chapman_shaoxing)}</td>
      <td>${fmtCohort(ch.code15)}</td>
      <td><strong>${fmtNum(mac.macro_auroc, 4)} / ${fmtNum(mac.macro_f1, 3)}</strong></td>
      <td>${fmtNum(mac.concept_continuous_r, 3)}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function _computePaired500HzRows(allRuns) {
  const srOf = r => Number(r.input_sr ?? (String(r.run_name || "").includes("_500hz") ? 500 : 100));
  const map100 = new Map();
  (allRuns || []).forEach(r => {
    if (srOf(r) === 100) map100.set(`${r.task}|${r.concept_set}|${r.model_type}`, r);
  });
  const pairs = [];
  (allRuns || []).forEach(r500 => {
    if (srOf(r500) !== 500) return;
    const r100 = map100.get(`${r500.task}|${r500.concept_set}|${r500.model_type}`);
    if (r100) pairs.push({ r100, r500 });
  });
  return pairs;
}

function renderPaired500HzTable(summary) {
  const el = document.getElementById("benchmarks-500hz-table");
  if (!el) return;
  const pairs = _computePaired500HzRows(summary?.runs || []);
  if (!pairs.length) {
    el.innerHTML = `<div class="hint">No paired 100 Hz vs. 500 Hz evaluation runs found yet.</div>`;
    return;
  }
  const fmtDelta = (v, d = 4) => {
    if (v === null || v === undefined || !Number.isFinite(v)) return "—";
    const s = (v >= 0 ? "+" : "") + v.toFixed(d);
    return `<span style="color:${v >= 0 ? "#2d7a56" : "#b83b2a"};font-weight:600">${s}</span>`;
  };
  let html = `<table class="metrics-table"><thead><tr>
    <th>Task</th><th>Model (<code>clinical_12lead</code>)</th>
    <th>100 Hz AUROC</th><th>500 Hz AUROC</th><th>Δ AUROC</th>
    <th>100 Hz r</th><th>500 Hz r</th><th>Δ r</th>
    <th>100 Hz OOD</th><th>500 Hz OOD</th><th>Δ OOD</th>
  </tr></thead><tbody>`;
  pairs.forEach(({ r100, r500 }) => {
    const a1 = r100.ptbxl_test?.overall?.macro_auroc;
    const a5 = r500.ptbxl_test?.overall?.macro_auroc;
    const c1 = r100.ptbxl_test?.concepts?.continuous_r;
    const c5 = r500.ptbxl_test?.concepts?.continuous_r;
    const o1 = r100.ood?.macro_avg?.macro_auroc;
    const o5 = r500.ood?.macro_avg?.macro_auroc;
    html += `<tr>
      <td>${escapeHtml(r500.task || "—")}</td>
      <td><code>${escapeHtml(r500.model_type || "—")}</code></td>
      <td>${fmtNum(a1, 4)}</td><td><strong>${fmtNum(a5, 4)}</strong></td><td>${fmtDelta(a5 - a1, 4)}</td>
      <td>${fmtNum(c1, 3)}</td><td><strong>${fmtNum(c5, 3)}</strong></td><td>${c1 !== undefined && c5 !== undefined ? fmtDelta(c5 - c1, 3) : "—"}</td>
      <td>${fmtNum(o1, 4)}</td><td><strong>${fmtNum(o5, 4)}</strong></td><td>${o1 !== undefined && o5 !== undefined ? fmtDelta(o5 - o1, 4) : "—"}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function populateBenchRunSelect(summary) {
  const sel = document.getElementById("bench-run-select");
  if (!sel) return;
  const runs = filteredBenchRuns(summary);
  const prev = state.benchRunName;
  sel.innerHTML = "";
  runs.forEach(r => sel.appendChild(new Option(`${r.run_name} (${r.task} · ${r.concept_set} · ${r.model_type})`, r.run_name)));
  if (runs.some(r => r.run_name === prev)) {
    sel.value = prev;
  } else if (runs.length) {
    const pref = runs.find(r => r.ptbxl_test?.interventions) || runs[0];
    state.benchRunName = pref.run_name;
    sel.value = pref.run_name;
  }
}

function renderBenchRunCharts(summary) {
  const runs = filteredBenchRuns(summary);
  const run = runs.find(r => r.run_name === state.benchRunName) || runs[0];
  renderBenchInterventionChart(run, runs);
  renderBenchPerClassChart(run);
  renderBenchCfChart(run);
}

function renderBenchInterventionChart(selectedRun, allRuns) {
  const el = document.getElementById("bench-intervention-chart");
  if (!el) return;
  el.innerHTML = "";

  const task = selectedRun?.task;
  const cs = selectedRun?.concept_set;
  const curveRuns = (allRuns || []).filter(r =>
    (!task || r.task === task) && (!cs || r.concept_set === cs) && r.ptbxl_test?.interventions?.uncertainty?.length
  );
  if (!curveRuns.length) {
    el.innerHTML = `<div class="hint">No intervention curves present in summary.json.</div>`;
    return;
  }

  const metric = state.benchCurveMetric;
  const validRuns = curveRuns.filter(r => r.ptbxl_test.interventions.uncertainty[0][metric] !== undefined);
  if (!validRuns.length) {
    el.innerHTML = `<div class="hint">Selected metric (${metric}) not present in intervention curves.</div>`;
    return;
  }

  const W = Math.max(360, el.clientWidth || 440);
  const H = 225;
  const pad = { top: 20, right: 16, bottom: 34, left: 48 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const vals = [];
  validRuns.forEach(r => {
    r.ptbxl_test.interventions.uncertainty.forEach(p => { if (p[metric] != null) vals.push(p[metric]); });
    (r.ptbxl_test.interventions.random || []).forEach(p => { if (p[metric] != null) vals.push(p[metric]); });
    (r.ptbxl_test.interventions.clinical_group || []).forEach(p => { if (p[metric] != null) vals.push(p[metric]); });
  });
  const yMin = Math.min(...vals);
  const yMax = Math.max(...vals);
  const yPad = Math.max(0.02, (yMax - yMin) * 0.16);

  const xScale = d3.scaleLinear().domain([0, 1]).range([0, iW]);
  const yScale = d3.scaleLinear().domain([Math.max(0, yMin - yPad), Math.min(1, yMax + yPad)]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).ticks(6).tickFormat(d3.format(".0%")));
  g.append("g").attr("class", "axis")
    .call(d3.axisLeft(yScale).ticks(5).tickFormat(v => v.toFixed(3)));

  g.append("text").attr("x", iW / 2).attr("y", iH + 29).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 10).text("Fraction of Concepts Intervened (GT)");

  const colors = { cbm_independent: "#008080", cbm_sequential: "#2b5b84", cbm_joint: "#2d7a56", cem: "#b83b2a" };
  let ly = 8;
  validRuns.forEach((r, idx) => {
    const col = colors[r.model_type] || ["#b83b2a", "#2b5b84", "#2d7a56"][idx % 3];
    const uncPts = r.ptbxl_test.interventions.uncertainty;
    const rndPts = r.ptbxl_test.interventions.random || [];
    const cgPts = r.ptbxl_test.interventions.clinical_group || [];

    const lineGen = d3.line().defined(d => d[metric] != null).x(d => xScale(d.fraction)).y(d => yScale(d[metric]));
    g.append("path").datum(uncPts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2).attr("d", lineGen);
    if (rndPts.length) {
      g.append("path").datum(rndPts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 1.3)
        .attr("stroke-dasharray", "4,3").attr("opacity", 0.6).attr("d", lineGen);
    }
    if (cgPts.length) {
      g.append("path").datum(cgPts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 1.3)
        .attr("stroke-dasharray", "1.5,2.5").attr("opacity", 0.75).attr("d", lineGen);
    }
    uncPts.forEach(p => {
      if (p[metric] != null) {
        g.append("circle").attr("cx", xScale(p.fraction)).attr("cy", yScale(p[metric])).attr("r", 2.8).attr("fill", col);
      }
    });

    g.append("circle").attr("cx", iW - 125).attr("cy", ly).attr("r", 3.2).attr("fill", col);
    g.append("text").attr("x", iW - 117).attr("y", ly + 3).attr("fill", "#222222").attr("font-size", 9.5)
      .attr("font-family", "var(--font-mono)").text(r.model_type);
    ly += 14;
  });
}

function renderBenchPerClassChart(run) {
  const el = document.getElementById("bench-perclass-chart");
  if (!el) return;
  el.innerHTML = "";

  const ovPc = run?.ptbxl_test?.overall?.per_class;
  const clPc = run?.ptbxl_test?.clean_0?.per_class || {};
  if (!ovPc || !Object.keys(ovPc).length) {
    el.innerHTML = `<div class="hint">No per-class metrics for this run.</div>`;
    return;
  }

  let rows = Object.entries(ovPc)
    .map(([name, m]) => ({ name, ov: m.auroc ?? 0, cl: clPc[name]?.auroc ?? null }))
    .filter(d => d.ov > 0 || d.cl !== null);
  if (rows.length > 14) {
    rows = rows.sort((a, b) => b.ov - a.ov).slice(0, 14);
  }

  const W = Math.max(320, el.clientWidth || 420);
  const H = 225;
  const pad = { top: 20, right: 14, bottom: 38, left: 42 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xScale = d3.scaleBand().domain(rows.map(d => d.name)).range([0, iW]).padding(0.24);
  const yScale = d3.scaleLinear().domain([0, 1]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).tickSize(0))
    .selectAll("text").attr("transform", rows.length > 8 ? "rotate(-28)" : null)
    .style("text-anchor", rows.length > 8 ? "end" : "middle");
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(5));

  rows.forEach(d => {
    const x = xScale(d.name);
    const bw = xScale.bandwidth();
    const subW = d.cl !== null ? bw * 0.46 : bw;
    g.append("rect").attr("x", x).attr("y", yScale(d.ov)).attr("width", subW).attr("height", Math.max(1, iH - yScale(d.ov)))
      .attr("fill", "#2b5b84").attr("rx", 1.5).attr("opacity", 0.85);
    if (d.cl !== null) {
      g.append("rect").attr("x", x + bw * 0.52).attr("y", yScale(d.cl)).attr("width", subW).attr("height", Math.max(1, iH - yScale(d.cl)))
        .attr("fill", "#b83b2a").attr("rx", 1.5).attr("opacity", 0.85);
    }
  });

  // Legend
  g.append("rect").attr("x", iW - 135).attr("y", -14).attr("width", 8).attr("height", 8).attr("fill", "#2b5b84");
  g.append("text").attr("x", iW - 123).attr("y", -7).attr("font-size", 9).attr("fill", "#444").text("Overall");
  g.append("rect").attr("x", iW - 75).attr("y", -14).attr("width", 8).attr("height", 8).attr("fill", "#b83b2a");
  g.append("text").attr("x", iW - 63).attr("y", -7).attr("font-size", 9).attr("fill", "#444").text("0_clean");
}

function renderBenchCfChart(run) {
  const el = document.getElementById("bench-cf-chart");
  const clsSel = document.getElementById("bench-cf-class-select");
  if (!el) return;
  el.innerHTML = "";

  const driversMap = run?.ptbxl_test?.counterfactual_attributions?.top_drivers_per_condition;
  if (!driversMap || !Object.keys(driversMap).length) {
    if (clsSel) clsSel.innerHTML = "";
    el.innerHTML = `<div class="hint">No counterfactual attributions for this run (blackbox/multitask or skipped).</div>`;
    return;
  }

  const classes = Object.keys(driversMap);
  if (clsSel) {
    clsSel.innerHTML = "";
    classes.forEach(c => clsSel.appendChild(new Option(c, c)));
    if (!classes.includes(state.benchCfCondition)) state.benchCfCondition = classes[0];
    clsSel.value = state.benchCfCondition;
  }
  const cname = state.benchCfCondition || classes[0];
  const items = (driversMap[cname] || []).slice(0, 10);
  if (!items.length) {
    el.innerHTML = `<div class="hint">No counterfactual drivers for ${escapeHtml(cname)}.</div>`;
    return;
  }

  const W = Math.max(480, el.clientWidth || 720);
  const H = 220;
  const pad = { top: 14, right: 64, bottom: 26, left: 132 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xMax = Math.max(1e-3, d3.max(items, d => d.abs_delta_prob) * 1.15);
  const xScale = d3.scaleLinear().domain([0, xMax]).range([0, iW]);
  const yScale = d3.scaleBand().domain(items.map(d => d.concept)).range([0, iH]).padding(0.24);

  g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).ticks(5).tickFormat(v => `${(v * 100).toFixed(1)}%`));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).tickSize(0));

  items.forEach(d => {
    const y = yScale(d.concept);
    const bh = yScale.bandwidth();
    const w = xScale(d.abs_delta_prob);
    g.append("rect").attr("x", 0).attr("y", y).attr("width", w).attr("height", bh)
      .attr("fill", d.delta_prob >= 0 ? "#b83b2a" : "#2b5b84").attr("rx", 2).attr("opacity", 0.85);
    const lbl = `${d.delta_prob >= 0 ? "+" : ""}${(d.delta_prob * 100).toFixed(2)}%`;
    g.append("text").attr("x", w + 5).attr("y", y + bh / 2 + 3)
      .attr("fill", "#222222").attr("font-size", 9).attr("font-family", "var(--font-mono)").text(lbl);
  });
}

function renderZenodoAudit(audit) {
  const kpiEl = document.getElementById("zenodo-kpi-strip");
  const ovEl = document.getElementById("zenodo-overlap-table");
  const clinEl = document.getElementById("zenodo-clinical-table");
  const sanEl = document.getElementById("zenodo-sanity-table");
  const metaEl = document.getElementById("zenodo-meta-label");
  if (!audit) {
    if (ovEl) ovEl.innerHTML = `<div class="hint">Zenodo 7610236 audit summary not found.</div>`;
    return;
  }

  if (metaEl) metaEl.textContent = `Audited on n = ${audit.n_records} PTB-XL records @ 500 Hz`;

  const ov = audit.zenodo_overlap || {};
  const clin = audit.clinical_separation || {};
  const san = audit.all_concepts_sanity || {};
  if (kpiEl) {
    const pF1 = ov.P_present?.presence_f1;
    const qrsF1 = ov.QRS_present?.presence_f1;
    const hrR = ov.HR_bpm?.pearson_r;
    const qtR = ov.QT_dur?.pearson_r;
    kpiEl.innerHTML = `
      <div class="kpi-card"><div class="kpi-val">${fmtNum(pF1, 3)}</div><div class="kpi-lbl">P-Wave Presence F1</div><div class="kpi-sub">vs Zenodo 7610236</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(qrsF1, 3)}</div><div class="kpi-lbl">QRS Presence F1</div><div class="kpi-sub">vs Zenodo 7610236</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(hrR, 3)}</div><div class="kpi-lbl">HR Pearson r</div><div class="kpi-sub">MAE ${fmtNum(ov.HR_bpm?.mae, 2)} bpm</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(qtR, 3)}</div><div class="kpi-lbl">QT Duration r</div><div class="kpi-sub">MAE ${fmtNum(ov.QT_dur?.mae, 1)} ms</div></div>
    `;
  }

  if (ovEl) {
    let html = `<table class="metrics-table"><thead><tr>
      <th>Concept</th><th>n</th><th>Presence F1</th><th>MAE</th><th>Bias</th><th>Pearson r</th>
    </tr></thead><tbody>`;
    Object.entries(ov).forEach(([name, m]) => {
      html += `<tr>
        <td><code>${escapeHtml(name)}</code></td>
        <td>${m.n ?? "—"}</td>
        <td>${fmtNum(m.presence_f1, 4)}</td>
        <td>${fmtNum(m.mae, 3)}</td>
        <td>${fmtNum(m.bias, 3)}</td>
        <td>${fmtNum(m.pearson_r, 4)}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    ovEl.innerHTML = html;
  }

  if (clinEl) {
    let html = `<table class="metrics-table"><thead><tr>
      <th>Contrast</th><th>Concept</th><th>n+ / n−</th><th>Mean+ vs Mean−</th><th>Dir AUROC ↑</th>
    </tr></thead><tbody>`;
    Object.entries(clin).forEach(([contrast, items]) => {
      (items || []).forEach(m => {
        html += `<tr>
          <td><code>${escapeHtml(contrast)}</code></td>
          <td><code>${escapeHtml(m.concept)}</code></td>
          <td>${m.n_pos} / ${m.n_neg}</td>
          <td>${fmtNum(m.pos_mean, 2)} vs ${fmtNum(m.neg_mean, 2)}</td>
          <td class="${m.dir_auroc >= 0.85 ? "best" : ""}">${fmtNum(m.dir_auroc, 4)}</td>
        </tr>`;
      });
    });
    html += `</tbody></table>`;
    clinEl.innerHTML = html;
  }

  if (sanEl) {
    let html = `<table class="metrics-table"><thead><tr>
      <th>Concept</th><th>Coverage</th><th>Mean ± SD</th><th>q05 – q95</th>
    </tr></thead><tbody>`;
    Object.entries(san).forEach(([name, m]) => {
      html += `<tr>
        <td><code>${escapeHtml(name)}</code></td>
        <td>${m.coverage !== undefined ? (m.coverage * 100).toFixed(1) + "%" : "—"}</td>
        <td>${fmtNum(m.mean, 2)} ± ${fmtNum(m.std, 2)}</td>
        <td>${fmtNum(m.q05, 2)} – ${fmtNum(m.q95, 2)}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    sanEl.innerHTML = html;
  }
}

// ── Event Listeners ────────────────────────────────────────────────────────
function setupEventListeners() {
  document.getElementById("dataset-select")?.addEventListener("change", async e => {
    state.dataset = e.target.value;
    state.pageOffset = 0;
    await loadRecordsPage();
    if (state.recordsPage.length > 0) await selectRecord(state.recordsPage[0].idx);
  });

  document.getElementById("task-select")?.addEventListener("change", async e => {
    state.task = e.target.value;
    state.pageOffset = 0;
    state.focusCondition = "";
    populateConditionFilter();
    populateModelSelect();
    await loadRecordsPage();
    if (state.recordsPage.length > 0 && !state.recordsPage.some(r => r.idx === state.selectedIdx)) {
      await selectRecord(state.recordsPage[0].idx);
    } else {
      await selectModelRun(state.runName);
    }
  });

  document.getElementById("concept-set-select")?.addEventListener("change", async e => {
    state.conceptSetFilter = e.target.value;
    populateModelSelect();
    await selectModelRun(state.runName);
  });

  document.getElementById("model-select")?.addEventListener("change", async e => {
    await selectModelRun(e.target.value);
  });

  const applyFilterChange = () => {
    state.pageOffset = 0;
    loadRecordsPage().then(() => {
      if (state.recordsPage.length > 0 && !state.recordsPage.some(r => r.idx === state.selectedIdx)) {
        selectRecord(state.recordsPage[0].idx);
      }
    });
  };

  document.getElementById("filter-condition")?.addEventListener("change", e => {
    state.filters.condition = e.target.value;
    applyFilterChange();
  });
  document.getElementById("filter-clean")?.addEventListener("change", e => {
    state.filters.cleanOnly = e.target.checked;
    applyFilterChange();
  });
  document.getElementById("filter-q")?.addEventListener("input", e => {
    state.filters.q = e.target.value;
    clearTimeout(_filterDebTimer);
    _filterDebTimer = setTimeout(applyFilterChange, 220);
  });

  document.getElementById("clear-filters-btn")?.addEventListener("click", () => {
    state.filters = { condition: "", cleanOnly: false, q: "" };
    document.getElementById("filter-condition").value = "";
    document.getElementById("filter-clean").checked = false;
    document.getElementById("filter-q").value = "";
    applyFilterChange();
  });

  document.getElementById("page-prev-btn")?.addEventListener("click", () => {
    state.pageOffset = Math.max(0, state.pageOffset - PAGE_SIZE);
    loadRecordsPage();
  });
  document.getElementById("page-next-btn")?.addEventListener("click", () => {
    if (state.pageOffset + PAGE_SIZE < state.totalRecords) {
      state.pageOffset += PAGE_SIZE;
      loadRecordsPage();
    }
  });
  document.getElementById("rec-prev-btn")?.addEventListener("click", async () => {
    const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
    if (i > 0) await selectRecord(state.recordsPage[i - 1].idx);
    else if (state.pageOffset > 0) {
      state.pageOffset = Math.max(0, state.pageOffset - PAGE_SIZE);
      await loadRecordsPage();
      if (state.recordsPage.length) await selectRecord(state.recordsPage[state.recordsPage.length - 1].idx);
    }
  });
  document.getElementById("rec-next-btn")?.addEventListener("click", async () => {
    const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
    if (i >= 0 && i < state.recordsPage.length - 1) await selectRecord(state.recordsPage[i + 1].idx);
    else if (state.pageOffset + PAGE_SIZE < state.totalRecords) {
      state.pageOffset += PAGE_SIZE;
      await loadRecordsPage();
      if (state.recordsPage.length) await selectRecord(state.recordsPage[0].idx);
    }
  });

  document.querySelectorAll("#ecg-view-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.ecgView = btn.dataset.view;
      syncEcgViewButtons();
      renderLeadPills(state.currentRecord?.leads);
      renderEcgViewer();
    });
  });

  document.getElementById("territory-select")?.addEventListener("change", e => {
    state.selectedTerritory = e.target.value;
    renderEcgViewer();
  });

  document.getElementById("ecg-fixed-scale-chk")?.addEventListener("change", e => {
    state.fixedScale = e.target.checked;
    renderEcgViewer();
  });

  document.getElementById("focus-condition-select")?.addEventListener("change", e => {
    state.focusCondition = e.target.value;
    renderPredictionCard();
    renderConceptsPanel();
  });

  document.getElementById("preserve-coupling-chk")?.addEventListener("change", e => {
    state.preserveCoupling = e.target.checked;
    if (Object.keys(state.overrides).length > 0 || state.useGtAll) {
      scheduleIntervention(true);
    }
  });

  document.getElementById("apply-gt-btn")?.addEventListener("click", () => {
    state.useGtAll = true;
    state.overrides = {};
    state.activeCounterfactual = null;
    scheduleIntervention(true);
  });

  document.getElementById("reset-int-btn")?.addEventListener("click", () => {
    state.useGtAll = false;
    state.overrides = {};
    state.activeCounterfactual = null;
    scheduleIntervention(true);
  });

  document.getElementById("cf-auto-flip-btn")?.addEventListener("click", () => {
    runCounterfactual({ targetCondition: state.focusCondition, direction: "flip" });
  });
  document.getElementById("cf-steer-up-btn")?.addEventListener("click", () => {
    runCounterfactual({ targetCondition: state.focusCondition, direction: "increase" });
  });
  document.getElementById("cf-steer-down-btn")?.addEventListener("click", () => {
    runCounterfactual({ targetCondition: state.focusCondition, direction: "decrease" });
  });
  document.getElementById("cf-minset-only-chk")?.addEventListener("change", e => {
    state.cfMinSetOnly = e.target.checked;
    if (state.activeCounterfactual) {
      runCounterfactual({
        presetId: state.activeCounterfactual.preset_id || null,
        targetCondition: state.activeCounterfactual.preset_id ? null : state.activeCounterfactual.target_condition,
        direction: state.activeCounterfactual.preset_id ? "flip" : state.activeCounterfactual.direction,
      });
    }
  });

  document.getElementById("toggle-all-groups-btn")?.addEventListener("click", () => {
    const groups = [...new Set((state.currentInfer?.concepts || []).map(c => c.group || "other"))];
    const anyCollapsed = groups.some(g => state.collapsedGroups.has(g));
    if (anyCollapsed) state.collapsedGroups.clear();
    else groups.forEach(g => state.collapsedGroups.add(g));
    renderConceptsPanel();
  });

  document.querySelectorAll("[data-overview-action]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.overviewAction;
      if (action === "overview") switchTab("overview");
      else if (action === "workspace") switchTab("workspace");
      else if (action === "benchmarks") switchTab("benchmarks");
      else if (action === "benchmarks-500hz") switchTab("benchmarks", null, "benchmarks-500hz-section");
      else if (action === "ood-bench") switchTab("benchmarks", null, "benchmarks-ood-table");
      else if (action === "pruning-rels") switchTab("pruning", null, "relationships-analysis-section");
      else if (action === "arch-table") switchTab("architecture", null, "arch-comparison-table");
      else if (action === "arch-cbm") switchTab("architecture", "cbm_independent", "arch-card-cbm_independent");
      else if (action === "try-cf") {
        const pick = _pickBestRunForFamily("cbm_sequential") || state.models[0];
        switchTab("workspace", null, "concepts-card");
        if (pick && state.runName !== pick.run_name) {
          await selectModelRun(pick.run_name);
        }
        const presets = (state.counterfactualPresets || {})[state.task] || [];
        const p = presets.find(x => x.id === "mi") || presets[0];
        if (p) await runCounterfactual({ presetId: p.id, direction: "flip" });
      }
    });
  });

  // Architecture & Training guide tab buttons & masthead family pills
  document.querySelectorAll(".paradigm-pills .p-pill[data-arch-family]").forEach(btn => {
    btn.addEventListener("click", () => {
      switchTab("architecture", btn.dataset.archFamily);
    });
  });

  document.getElementById("arch-back-workspace-btn")?.addEventListener("click", () => {
    switchTab("workspace");
  });

  document.querySelectorAll("#tab-architecture .arch-try-btn[data-try-family]").forEach(btn => {
    btn.addEventListener("click", () => {
      const pick = _pickBestRunForFamily(btn.dataset.tryFamily);
      if (!pick) return;
      switchTab("workspace");
      selectModelRun(pick.run_name);
    });
  });

  document.querySelectorAll("#concept-minset-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.conceptMinSetFilter = btn.dataset.minset || "ALL";
      renderConceptsPanel();
    });
  });

  // Pruning & Relations tab controls
  document.getElementById("pruning-run-select")?.addEventListener("change", e => {
    state.pruningRunName = e.target.value;
    renderPruningCurvesChart(state.benchmarks?.concept_pruning);
    renderPruningTableAndChips(state.benchmarks?.concept_pruning);
  });

  document.querySelectorAll("#pruning-split-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pruning-split-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.pruningSplit = btn.dataset.split || "test";
      renderPruningCurvesChart(state.benchmarks?.concept_pruning);
    });
  });

  document.querySelectorAll("#pruning-bar-metric-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pruning-bar-metric-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.pruningBarMetric = btn.dataset.metric || "k";
      renderPruningSummaryChart(state.benchmarks?.concept_pruning);
    });
  });

  document.querySelectorAll("#pruning-delta-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pruning-delta-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.pruningDeltaKey = btn.dataset.delta || "delta_0_010";
      renderPruningCurvesChart(state.benchmarks?.concept_pruning);
      renderPruningTableAndChips(state.benchmarks?.concept_pruning);
    });
  });

  document.getElementById("pruning-inspect-btn")?.addEventListener("click", async () => {
    const pruns = state.benchmarks?.concept_pruning?.runs || [];
    const target = pruns.find(r => r.run_name === state.pruningRunName) || pruns[0];
    if (!target) return;
    if (!state.models.some(m => m.run_name === target.run_name)) return;
    state.conceptMinSetFilter = state.pruningDeltaKey || "delta_0_010";
    document.getElementById("tab-btn-workspace")?.click();
    await selectModelRun(target.run_name);
  });

  document.getElementById("relations-run-select")?.addEventListener("change", e => {
    state.relationsRunName = e.target.value;
    renderRelationsSection(state.benchmarks?.concept_relations || []);
  });

  document.getElementById("relations-subset-select")?.addEventListener("change", e => {
    state.relationsSubset = e.target.value;
    renderRelationsSection(state.benchmarks?.concept_relations || []);
  });

  // Benchmarks tab controls
  document.querySelectorAll("#bench-sr-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-sr-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchSrFilter = btn.dataset.sr || "ALL";
      renderBenchmarksTab();
    });
  });

  document.querySelectorAll("#bench-task-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-task-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchTaskFilter = btn.dataset.task || "ALL";
      renderBenchmarksTab();
    });
  });

  document.querySelectorAll("#bench-cs-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-cs-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchConceptSetFilter = btn.dataset.cs || "ALL";
      renderBenchmarksTab();
    });
  });

  document.getElementById("bench-run-select")?.addEventListener("change", e => {
    state.benchRunName = e.target.value;
    state.benchCfCondition = "";
    renderBenchRunCharts(state.benchmarks?.summary);
  });

  document.getElementById("bench-cf-class-select")?.addEventListener("change", e => {
    state.benchCfCondition = e.target.value;
    const runs = filteredBenchRuns(state.benchmarks?.summary);
    const run = runs.find(r => r.run_name === state.benchRunName) || runs[0];
    renderBenchCfChart(run);
  });

  document.querySelectorAll("#bench-curve-metric-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-curve-metric-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchCurveMetric = btn.dataset.metric || "macro_auroc";
      renderBenchRunCharts(state.benchmarks?.summary);
    });
  });

  document.querySelectorAll("#sota-task-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#sota-task-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.sotaTask = btn.dataset.task || "superdiagnostic";
      renderSotaComparison(state.benchmarks || {});
    });
  });

  document.getElementById("figure-lightbox-close")?.addEventListener("click", closeFigureLightbox);
  document.getElementById("figure-lightbox-backdrop")?.addEventListener("click", closeFigureLightbox);
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") closeFigureLightbox();
  });

  let _resizeDeb = null;
  window.addEventListener("resize", () => {
    clearTimeout(_resizeDeb);
    _resizeDeb = setTimeout(() => {
      if (state.activeTab === "workspace" && state.currentRecord) {
        renderEcgViewer();
        renderPredictionCard();
      } else if (state.activeTab === "pruning" && state.benchmarks) {
        renderPruningTab();
      } else if (state.activeTab === "benchmarks" && state.benchmarks) {
        renderBenchRunCharts(state.benchmarks.summary);
        renderSotaComparison(state.benchmarks);
      }
    }, 150);
  });
}

// ── T18: Counterfactual Presets & Auto-Steering UI ──────────────────────────
function renderCounterfactualBar(cur, minInfo) {
  const presetsRow = document.getElementById("cf-presets-row");
  const flipBtn = document.getElementById("cf-auto-flip-btn");
  const upBtn = document.getElementById("cf-steer-up-btn");
  const downBtn = document.getElementById("cf-steer-down-btn");
  const minChk = document.getElementById("cf-minset-only-chk");
  const bannerEl = document.getElementById("cf-result-banner");

  const isIntervenable = Boolean(cur && (cur.model_type === "cbm_sequential" || cur.model_type === "cbm_independent" || cur.model_type === "cbm_joint" || cur.model_type === "cem"));
  const task = cur?.task || state.task;
  const presets = state.counterfactualPresets?.[task] || [];
  const activePresetId = state.activeCounterfactual?.preset_id || null;

  if (presetsRow) {
    if (!presets.length) {
      presetsRow.innerHTML = `<span class="mono-muted">No presets for ${escapeHtml(task)}</span>`;
    } else {
      presetsRow.innerHTML = presets.map(p => {
        const isAct = activePresetId === p.id;
        return `<button type="button" class="cf-pill${isAct ? " active" : ""}" data-preset-id="${escapeHtml(p.id)}" ${isIntervenable ? "" : "disabled"} title="${escapeHtml(p.description || p.label)}">${escapeHtml(p.label)}</button>`;
      }).join("");
      presetsRow.querySelectorAll(".cf-pill").forEach(btn => {
        btn.addEventListener("click", () => {
          runCounterfactual({ presetId: btn.dataset.presetId, direction: "flip" });
        });
      });
    }
  }

  const focusCond = state.focusCondition || cur?.class_names?.[0] || "Condition";
  if (flipBtn) {
    flipBtn.textContent = `⇄ Auto-Flip ${focusCond}`;
    flipBtn.disabled = !isIntervenable;
  }
  if (upBtn) {
    upBtn.textContent = `↑ Raise ${focusCond}`;
    upBtn.disabled = !isIntervenable;
  }
  if (downBtn) {
    downBtn.textContent = `↓ Suppress ${focusCond}`;
    downBtn.disabled = !isIntervenable;
  }
  if (minChk) {
    const hasMin = Boolean(minInfo?.min1?.size);
    if (!hasMin && state.cfMinSetOnly) state.cfMinSetOnly = false;
    minChk.disabled = !isIntervenable || !hasMin;
    minChk.checked = Boolean(hasMin && state.cfMinSetOnly);
  }

  if (bannerEl) {
    const cf = state.activeCounterfactual;
    if (!cf || !cf.supported || !cf.steered_concepts?.length) {
      bannerEl.style.display = "none";
      bannerEl.innerHTML = "";
      return;
    }
    const alreadyTarget =
      !cf.flipped &&
      ((cf.direction === "increase" && cf.prob_before >= cf.threshold && cf.prob_after >= cf.threshold) ||
        (cf.direction === "decrease" && cf.prob_before < cf.threshold && cf.prob_after < cf.threshold));
    const statusCls = cf.flipped ? "cf-status-pill--flipped" : "cf-status-pill--shifted";
    const statusTxt = cf.flipped
      ? "FLIPPED PREDICTION"
      : (alreadyTarget ? "TARGET ALREADY ACTIVE" : "SHIFTED PROBABILITY");
    const minTag = cf.minset_only ? " · Min-Set constrained" : "";
    const dp = (cf.prob_after - cf.prob_before) * 100.0;
    const sign = dp >= 0 ? "+" : "";
    const chipsHtml = cf.steered_concepts.map(s => {
      const seedCls = s.source === "clinical_seed" ? " cf-steered-chip--seed" : "";
      const fStr = Math.abs(s.from_raw) < 5 ? Number(s.from_raw).toFixed(2) : Math.round(s.from_raw);
      const tStr = Math.abs(s.to_raw) < 5 ? Number(s.to_raw).toFixed(2) : Math.round(s.to_raw);
      return `<span class="cf-steered-chip${seedCls}" title="${escapeHtml(s.source)} (${escapeHtml(s.unit)})">${escapeHtml(s.name)}: ${fStr} → ${tStr}</span>`;
    }).join("");

    bannerEl.style.display = "flex";
    bannerEl.innerHTML = `
      <div class="cf-result-head">
        <span class="cf-status-pill ${statusCls}">${statusTxt}</span>
        <span><strong>${escapeHtml(cf.target_condition)}</strong>: ${(cf.prob_before * 100).toFixed(1)}% → <strong>${(cf.prob_after * 100).toFixed(1)}%</strong> (${sign}${dp.toFixed(1)}%, thr ${(cf.threshold * 100).toFixed(0)}%) · ${cf.steered_concepts.length} concept${cf.steered_concepts.length > 1 ? "s" : ""}${escapeHtml(minTag)}</span>
      </div>
      <div class="cf-steered-chips">${chipsHtml}</div>
    `;
  }
}

async function runCounterfactual({ presetId = null, targetCondition = null, direction = "flip" } = {}) {
  if (state.selectedIdx === null || !state.runName) return;
  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const activeModel = state.models.find(m => m.run_name === state.runName);
    const maxConcepts = activeModel?.model_type === "cem" ? 24 : 8;
    const res = await apiPost("/counterfactual", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      preset_id: presetId,
      target_condition: presetId ? null : (targetCondition || state.focusCondition || null),
      direction,
      max_concepts: maxConcepts,
      minset_only: state.cfMinSetOnly,
      preserve_coupling: state.preserveCoupling,
      auto_refine: true,
    });
    if (!res.supported) {
      state.activeCounterfactual = null;
      renderConceptsPanel();
      return;
    }
    state.useGtAll = false;
    state.overrides = { ...(res.overrides_raw || {}) };
    state.activeCounterfactual = res;
    state.baselineInfer = res.baseline;
    state.currentInfer = res.intervened;
    state.appliedRaw = res.applied_raw || null;
    state.appliedMask = res.applied_mask || null;
    if (res.target_condition) state.focusCondition = res.target_condition;
    (res.steered_concepts || []).forEach(sc => {
      if (sc.group) state.collapsedGroups.delete(sc.group);
    });
    renderPredictionCard(res.delta);
    renderConceptsPanel();
  } finally {
    if (loadEl) loadEl.style.display = "none";
  }
}

// ── T17: Pruning & Concept -> Condition Relations Tab ──────────────────────
function renderPruningTab() {
  const b = state.benchmarks || {};
  const pruning = b.concept_pruning;
  const srcLbl = document.getElementById("pruning-source-label");
  if (srcLbl) srcLbl.textContent = b.pruning_source ? `(${b.pruning_source})` : "";

  renderPruningKpis(pruning);
  populatePruningRunSelect(pruning);
  renderPruningCurvesChart(pruning);
  renderPruningSummaryChart(pruning);
  renderPruningTableAndChips(pruning);

  const relations = b.concept_relations || [];
  populateRelationsRunSelect(relations);
  renderRelationsSection(relations);
  renderRelationshipsAnalysisSection(b);
}

function renderRelationshipsAnalysisSection(b) {
  const rel = b?.concept_task_relationships || null;
  const srcEl = document.getElementById("rel-analysis-source-label");
  const kpiEl = document.getElementById("rel-kpi-strip");
  const chartEl = document.getElementById("rel-logo-chart");
  const tblEl = document.getElementById("rel-alignment-table");
  if (srcEl) srcEl.textContent = b?.relationships_source ? `(${b.relationships_source})` : "";
  if (!kpiEl || !chartEl || !tblEl) return;

  if (!rel) {
    kpiEl.innerHTML = `<div class="hint">No concept_task_relationships.json loaded yet.</div>`;
    chartEl.innerHTML = `<div class="hint">Run <code>python -m src.concept_relationships</code> to render 11-group LOGO ablation &amp; alignment.</div>`;
    tblEl.innerHTML = `<div class="hint">No alignment data yet.</div>`;
    return;
  }

  const sch = rel.predictive_power?.schemas || {};
  const clin = sch.clinical_12lead || {};
  const groupsObj = rel.predictive_power?.groups || {};
  const groupRows = Object.values(groupsObj);
  const topLogo = [...groupRows].sort((a, b) => (b.logo_macro_auroc_drop ?? -9) - (a.logo_macro_auroc_drop ?? -9))[0];
  const oodStab = rel.cross_cohort_stability || {};
  const oodRs = Object.values(oodStab).map(v => v.macro_profile_r).filter(v => v !== null && v !== undefined);
  const meanOodR = oodRs.length ? d3.mean(oodRs) : null;

  kpiEl.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-val">${fmtNum(clin.ptbxl_test_macro_auroc, 4)}</div>
      <div class="kpi-lbl">GT 60-Concept Logistic AUROC (Fold 10)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${fmtNum(clin.ood_macro_avg_auroc, 4)}</div>
      <div class="kpi-lbl">GT 60-Concept Zero-Shot OOD AUROC</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${topLogo ? escapeHtml(topLogo.label) : "—"}</div>
      <div class="kpi-lbl">Top Unique LOGO Group (${topLogo ? `+${Number(topLogo.logo_macro_auroc_drop).toFixed(4)}` : "—"})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${meanOodR !== null ? meanOodR.toFixed(3) : "—"}</div>
      <div class="kpi-lbl">Mean OOD Concept-Profile Stability (r)</div>
    </div>
  `;

  // Render D3 horizontal bars for 11-group Standalone AUROC & LOGO Drop
  chartEl.innerHTML = "";
  const sortedG = [...groupRows].sort((a, b) => (b.standalone?.ptbxl_test_macro_auroc ?? 0) - (a.standalone?.ptbxl_test_macro_auroc ?? 0));
  if (sortedG.length) {
    const W = Math.max(420, chartEl.clientWidth || 500);
    const pad = { top: 20, right: 64, bottom: 28, left: 165 };
    const rowH = 26;
    const iW = W - pad.left - pad.right;
    const iH = sortedG.length * rowH;
    const H = iH + pad.top + pad.bottom;

    const xLo = 0.5;
    const xHi = Math.max(0.85, d3.max(sortedG, d => d.standalone?.ptbxl_test_macro_auroc ?? 0.8) + 0.04);
    const xScale = d3.scaleLinear().domain([xLo, xHi]).range([0, iW]);
    const yScale = d3.scaleBand().domain(sortedG.map(d => d.label)).range([0, iH]).padding(0.24);

    const svg = d3.select(chartEl).append("svg").attr("width", W).attr("height", H);
    const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
    g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(5).tickFormat(d => d.toFixed(2)));

    sortedG.forEach(d => {
      const y = yScale(d.label);
      const bh = yScale.bandwidth();
      const st = d.standalone?.ptbxl_test_macro_auroc ?? 0.5;
      const logoDrop = d.logo_macro_auroc_drop ?? 0.0;
      g.append("rect")
        .attr("x", 0).attr("y", y)
        .attr("width", Math.max(2, xScale(st))).attr("height", bh)
        .attr("rx", 2).attr("fill", "#2b5b84").attr("opacity", 0.88);
      g.append("text")
        .attr("x", -6).attr("y", y + bh / 2 + 3.2).attr("text-anchor", "end")
        .attr("font-size", 8.8).attr("fill", "#222222").text(d.label);
      g.append("text")
        .attr("x", xScale(st) + 5).attr("y", y + bh / 2 + 3.2)
        .attr("font-family", "var(--font-mono)").attr("font-size", 8.0)
        .attr("fill", "#222222").text(`${st.toFixed(3)} (LOGO ${logoDrop >= 0 ? "+" : ""}${logoDrop.toFixed(3)})`);
    });
  }

  // Render Model Weight Alignment Table
  const alignRuns = rel.model_alignment?.runs || [];
  if (!alignRuns.length) {
    tblEl.innerHTML = `<div class="hint">No linear superdiagnostic CBM runs aligned yet.</div>`;
  } else {
    let thtml = `<table class="metrics-table"><thead><tr>
      <th>Run</th><th>Hz</th><th>Model</th><th>Cosine vs GT Probe</th><th>Mean |r| Alignment</th>
    </tr></thead><tbody>`;
    alignRuns.forEach(r => {
      const sr = Number(r.input_sr || 100);
      thtml += `<tr>
        <td><code>${escapeHtml(r.run_name)}</code></td>
        <td><span class="sr-badge ${sr === 500 ? "sr-badge--500" : "sr-badge--100"}">${sr}</span></td>
        <td>${escapeHtml(r.model_type)}</td>
        <td><strong>${fmtNum(r.cosine_vs_gt_logreg, 3)}</strong></td>
        <td>${fmtNum(r.spearman_abs_vs_gt, 3)}</td>
      </tr>`;
    });
    thtml += `</tbody></table>`;
    tblEl.innerHTML = thtml;
  }
}

function renderPruningKpis(pruning) {
  const kpiEl = document.getElementById("pruning-kpi-strip");
  if (!kpiEl) return;
  const runs = pruning?.runs || [];
  if (!runs.length) {
    kpiEl.innerHTML = `<div class="hint">No concept_pruning.json loaded yet.</div>`;
    return;
  }

  const n = runs.length;
  const meanFk = d3.mean(runs, r => Number(r.num_concepts_full));
  const meanK1 = d3.mean(runs, r => Number(r.minimum_sets?.delta_0_010?.best?.k ?? r.num_concepts_full));
  const meanRed1 = d3.mean(runs, r => 100.0 * (1.0 - Number(r.minimum_sets?.delta_0_010?.best?.k ?? r.num_concepts_full) / Number(r.num_concepts_full)));
  const meanAf = d3.mean(runs, r => Number(r.full_refit?.test_macro_auroc));
  const meanA1 = d3.mean(runs, r => Number(r.minimum_sets?.delta_0_010?.best?.test_macro_auroc));
  const hasOod = runs.every(r => r.full_refit?.ood?.macro_avg_auroc !== undefined && r.minimum_sets?.delta_0_010?.best?.ood?.macro_avg_auroc !== undefined);
  const meanOf = hasOod ? d3.mean(runs, r => Number(r.full_refit.ood.macro_avg_auroc)) : null;
  const meanO1 = hasOod ? d3.mean(runs, r => Number(r.minimum_sets.delta_0_010.best.ood.macro_avg_auroc)) : null;

  const rhyRun = runs.find(r => r.task === "rhythm" && r.concept_set === "clinical_12lead") || runs.find(r => r.task === "rhythm");
  const rhyM1 = rhyRun?.minimum_sets?.delta_0_010?.best;

  kpiEl.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-val">−${meanRed1.toFixed(1)}%</div>
      <div class="kpi-lbl">Mean Concept Reduction</div>
      <div class="kpi-sub">${meanFk.toFixed(1)} → ${meanK1.toFixed(1)} concepts across ${n} runs (Δ≤0.01)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${meanA1.toFixed(4)}</div>
      <div class="kpi-lbl">Mean Min-Set Fold-10 AUROC</div>
      <div class="kpi-sub">vs Full ${meanAf.toFixed(4)} (Δ ${(meanA1 - meanAf).toFixed(4)})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${hasOod ? meanO1.toFixed(4) : "—"}</div>
      <div class="kpi-lbl">Mean Zero-Shot OOD AUROC</div>
      <div class="kpi-sub">${hasOod ? `vs Full ${meanOf.toFixed(4)} (Δ ${(meanO1 - meanOf).toFixed(4)}) · 117.9k ECGs` : "OOD metrics unavailable"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">${rhyM1 ? `${rhyM1.k} / ${rhyRun.num_concepts_full}` : "—"}</div>
      <div class="kpi-lbl">Rhythm Minimum Bottleneck</div>
      <div class="kpi-sub">${rhyM1 ? escapeHtml((rhyM1.concepts || []).join(", ")) : "No rhythm run"}</div>
    </div>
  `;
}

function populatePruningRunSelect(pruning) {
  const sel = document.getElementById("pruning-run-select");
  if (!sel) return;
  const runs = pruning?.runs || [];
  sel.innerHTML = "";
  runs.forEach(r => sel.appendChild(new Option(`${r.task} · ${r.concept_set} (${r.num_concepts_full}c)`, r.run_name)));
  if (!runs.length) return;
  if (!runs.some(r => r.run_name === state.pruningRunName)) {
    const pref = runs.find(r => r.task === "superdiagnostic" && r.concept_set === "clinical_12lead") || runs[0];
    state.pruningRunName = pref.run_name;
  }
  sel.value = state.pruningRunName;
}

function renderPruningCurvesChart(pruning) {
  const el = document.getElementById("pruning-curves-chart");
  const readoutEl = document.getElementById("pruning-hover-readout");
  if (!el) return;
  el.innerHTML = "";

  const runs = pruning?.runs || [];
  const run = runs.find(r => r.run_name === state.pruningRunName) || runs[0];
  if (!run || !run.curves) {
    el.innerHTML = `<div class="hint">No pruning curves available.</div>`;
    return;
  }

  const metricKey = state.pruningSplit === "val" ? "val_macro_auroc" : "test_macro_auroc";
  const splitLabel = state.pruningSplit === "val" ? "PTB-XL Fold-9 Val AUROC" : "PTB-XL Fold-10 Test AUROC";
  const fullK = Number(run.num_concepts_full);
  const fullAuc = Number(run.full_refit?.[metricKey] ?? 0);
  const mBest = run.minimum_sets?.[state.pruningDeltaKey]?.best || run.minimum_sets?.delta_0_010?.best;

  const methods = [
    { key: "greedy_forward", label: "Greedy Forward (Refit)", col: "#b83b2a", dash: null, lw: 2.2 },
    { key: "group_lasso", label: "Group-Lasso (Refit)", col: "#2d7a56", dash: null, lw: 1.8 },
    { key: "weight_refit", label: "Weight-Norm (Refit)", col: "#2b5b84", dash: "5,3", lw: 1.7 },
    { key: "no_refit_weight", label: "Zero-Mask (No Refit)", col: "#767676", dash: "2,2.5", lw: 1.5 },
  ];

  const series = methods
    .map(m => ({
      ...m,
      pts: [...(run.curves[m.key] || [])]
        .filter(p => p[metricKey] !== undefined && p[metricKey] !== null)
        .sort((a, b) => a.k - b.k),
    }))
    .filter(m => m.pts.length > 0);

  if (!series.length) {
    el.innerHTML = `<div class="hint">No curve points for ${escapeHtml(run.run_name)}.</div>`;
    return;
  }

  const allVals = [fullAuc, fullAuc - 0.01];
  series.forEach(s => s.pts.forEach(p => allVals.push(Number(p[metricKey]))));
  const yLo = Math.max(0.4, Math.floor((Math.min(...allVals) - 0.025) * 20) / 20);
  const yHi = Math.min(1.0, Math.max(...allVals) + 0.02);

  const W = Math.max(400, el.clientWidth || 520);
  const H = 265;
  const pad = { top: 20, right: 18, bottom: 36, left: 50 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xScale = d3.scaleLinear().domain([0, fullK + 2]).range([0, iW]);
  const yScale = d3.scaleLinear().domain([yLo, yHi]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(8));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(5).tickFormat(d => d.toFixed(2)));

  g.append("text").attr("x", iW / 2).attr("y", iH + 30).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 10).text("Retained Concepts (k)");
  g.append("text").attr("x", -pad.left + 8).attr("y", -6)
    .attr("fill", "#222222").attr("font-size", 10).attr("font-weight", 700).text(splitLabel);

  // Reference lines
  g.append("line").attr("x1", 0).attr("x2", iW).attr("y1", yScale(fullAuc)).attr("y2", yScale(fullAuc))
    .attr("stroke", "#333333").attr("stroke-dasharray", "5,3").attr("stroke-width", 1.1);
  g.append("line").attr("x1", 0).attr("x2", iW).attr("y1", yScale(fullAuc - 0.01)).attr("y2", yScale(fullAuc - 0.01))
    .attr("stroke", "#999999").attr("stroke-dasharray", "2,2").attr("stroke-width", 1.0);

  // Highlight selected k*
  if (mBest && mBest[metricKey] !== undefined) {
    const ks = Number(mBest.k);
    const as = Number(mBest[metricKey]);
    g.append("line").attr("x1", xScale(ks)).attr("x2", xScale(ks)).attr("y1", 0).attr("y2", iH)
      .attr("stroke", "#b83b2a").attr("stroke-dasharray", "2,2").attr("stroke-width", 1.2);
    g.append("circle").attr("cx", xScale(ks)).attr("cy", yScale(as)).attr("r", 6.2)
      .attr("fill", "none").attr("stroke", "#111111").attr("stroke-width", 1.8);
    g.append("text").attr("x", Math.min(iW - 75, xScale(ks) + 7)).attr("y", Math.min(iH - 12, yScale(as) + 14))
      .attr("font-family", "var(--font-mono)").attr("font-size", 9.5).attr("font-weight", 700).attr("fill", "#b83b2a")
      .text(`k*=${ks}/${fullK} (${as.toFixed(3)})`);
  }

  series.forEach(s => {
    const lineGen = d3.line().x(p => xScale(p.k)).y(p => yScale(p[metricKey]));
    const path = g.append("path").datum(s.pts).attr("fill", "none").attr("stroke", s.col).attr("stroke-width", s.lw).attr("d", lineGen);
    if (s.dash) path.attr("stroke-dasharray", s.dash);

    s.pts.forEach(p => {
      g.append("circle")
        .attr("cx", xScale(p.k))
        .attr("cy", yScale(p[metricKey]))
        .attr("r", 3.1)
        .attr("fill", s.col)
        .attr("stroke", "#ffffff")
        .attr("stroke-width", 0.6)
        .style("cursor", "pointer")
        .on("mouseenter", () => {
          if (readoutEl) {
            const added = p.concepts?.length ? ` · top: ${p.concepts.slice(0, 3).join(", ")}` : "";
            readoutEl.textContent = `${s.label} · k=${p.k}/${fullK} · ${state.pruningSplit === "val" ? "Val" : "Fold-10"}=${Number(p[metricKey]).toFixed(4)}${added}`;
          }
        });
    });
  });

  // Compact bottom-right legend inside plot
  const legW = 148, legH = series.length * 14 + 8;
  const lg = g.append("g").attr("transform", `translate(${iW - legW - 4},${iH - legH - 6})`);
  lg.append("rect").attr("width", legW).attr("height", legH).attr("rx", 3)
    .attr("fill", "rgba(255,255,255,0.92)").attr("stroke", "#d0d0d0").attr("stroke-width", 0.7);
  series.forEach((s, idx) => {
    const yL = 11 + idx * 14;
    lg.append("line").attr("x1", 8).attr("x2", 24).attr("y1", yL).attr("y2", yL)
      .attr("stroke", s.col).attr("stroke-width", s.lw).attr("stroke-dasharray", s.dash || null);
    lg.append("text").attr("x", 29).attr("y", yL + 3).attr("font-size", 9).attr("fill", "#222222").text(s.label);
  });
}

function renderPruningSummaryChart(pruning) {
  const el = document.getElementById("pruning-summary-chart");
  if (!el) return;
  el.innerHTML = "";

  const runs = pruning?.runs || [];
  if (!runs.length) {
    el.innerHTML = `<div class="hint">No pruning runs loaded.</div>`;
    return;
  }

  const shortTask = { superdiagnostic: "Super", subdiagnostic: "Sub", rhythm: "Rhythm" };
  const shortCs = { clinical_12lead: "60c", hybrid: "Hyb", rich: "38c", minimal: "12c" };
  const metric = state.pruningBarMetric;

  const hasOod = runs.every(r =>
    r.full_refit?.ood?.macro_avg_auroc !== undefined &&
    r.minimum_sets?.delta_0_010?.best?.ood?.macro_avg_auroc !== undefined &&
    r.minimum_sets?.delta_0_020?.best?.ood?.macro_avg_auroc !== undefined
  );
  if (metric === "ood" && !hasOod) {
    el.innerHTML = `<div class="hint">Zero-shot OOD metrics are not present in concept_pruning.json.</div>`;
    return;
  }

  const rows = runs.map(r => {
    const fk = Number(r.num_concepts_full);
    const k1 = Number(r.minimum_sets.delta_0_010.best.k);
    const k2 = Number(r.minimum_sets.delta_0_020.best.k);
    if (metric === "fold10") {
      return {
        label: `${shortTask[r.task] || r.task}\n${shortCs[r.concept_set] || r.concept_set}`,
        vFull: Number(r.full_refit.test_macro_auroc),
        vK1: Number(r.minimum_sets.delta_0_010.best.test_macro_auroc),
        vK2: Number(r.minimum_sets.delta_0_020.best.test_macro_auroc),
        isMean: false,
      };
    }
    if (metric === "ood") {
      return {
        label: `${shortTask[r.task] || r.task}\n${shortCs[r.concept_set] || r.concept_set}`,
        vFull: Number(r.full_refit.ood.macro_avg_auroc),
        vK1: Number(r.minimum_sets.delta_0_010.best.ood.macro_avg_auroc),
        vK2: Number(r.minimum_sets.delta_0_020.best.ood.macro_avg_auroc),
        isMean: false,
      };
    }
    return {
      label: `${shortTask[r.task] || r.task}\n${shortCs[r.concept_set] || r.concept_set}`,
      vFull: fk,
      vK1: k1,
      vK2: k2,
      isMean: false,
    };
  });

  const includeMean = rows.length > 1;
  if (includeMean) {
    rows.push({
      label: `Mean\n(All ${runs.length})`,
      vFull: d3.mean(rows, d => d.vFull),
      vK1: d3.mean(rows, d => d.vK1),
      vK2: d3.mean(rows, d => d.vK2),
      isMean: true,
    });
  }

  const allVals = rows.flatMap(d => [d.vFull, d.vK1, d.vK2]);
  const yLo = metric === "k" ? 0 : Math.max(0, Math.floor((Math.min(...allVals) - 0.025) * 20) / 20);
  const yHi = metric === "k" ? Math.max(...allVals) * 1.24 : Math.min(1.01, Math.max(...allVals) + 0.04);

  const W = Math.max(360, el.clientWidth || 460);
  const H = 265;
  const pad = { top: 24, right: 12, bottom: 36, left: 46 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xBand = d3.scaleBand().domain(rows.map(d => d.label)).range([0, iW]).padding(0.18);
  const xSub = d3.scaleBand().domain(["full", "k1", "k2"]).range([0, xBand.bandwidth()]).padding(0.08);
  const yScale = d3.scaleLinear().domain([yLo, yHi]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  const xAxisG = g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xBand).tickSize(0));
  xAxisG.selectAll("text").each(function (lbl) {
    const parts = String(lbl).split("\n");
    const sel = d3.select(this).text("");
    sel.append("tspan").attr("x", 0).attr("dy", "0.9em").attr("font-weight", parts[0] === "Mean" ? 700 : 500).text(parts[0]);
    if (parts[1]) sel.append("tspan").attr("x", 0).attr("dy", "1.1em").text(parts[1]);
  });
  g.append("g").attr("class", "axis").call(
    d3.axisLeft(yScale).ticks(5).tickFormat(v => (metric === "k" ? String(Math.round(v)) : v.toFixed(2)))
  );

  const colors = { full: "#4d4d4d", k1: "#b83b2a", k2: "#2b5b84" };
  rows.forEach(d => {
    const gx = xBand(d.label);
    [["full", d.vFull], ["k1", d.vK1], ["k2", d.vK2]].forEach(([key, val]) => {
      const bx = gx + xSub(key);
      const by = yScale(val);
      g.append("rect")
        .attr("x", bx)
        .attr("y", by)
        .attr("width", xSub.bandwidth())
        .attr("height", Math.max(1, iH - by))
        .attr("rx", 1.5)
        .attr("fill", colors[key])
        .attr("opacity", 0.9);
      const txt = metric === "k" ? (d.isMean ? val.toFixed(1) : String(Math.round(val))) : val.toFixed(3);
      g.append("text")
        .attr("x", bx + xSub.bandwidth() / 2)
        .attr("y", by - 4)
        .attr("text-anchor", "middle")
        .attr("font-family", "var(--font-mono)")
        .attr("font-size", 7.8)
        .attr("font-weight", d.isMean ? 700 : 500)
        .attr("fill", "#222222")
        .text(txt);
    });
  });

  if (includeMean) {
    const meanX = xBand(rows[rows.length - 1].label) - xBand.step() * 0.08;
    g.append("line").attr("x1", meanX).attr("x2", meanX).attr("y1", 0).attr("y2", iH)
      .attr("stroke", "#888888").attr("stroke-dasharray", "3,2").attr("stroke-width", 1.0);
  }

  // Top legend
  const legItems = [
    ["Full (K)", colors.full, 0],
    ["Min Δ≤0.01", colors.k1, 68],
    ["Min Δ≤0.02", colors.k2, 148],
  ];
  legItems.forEach(([lbl, col, lx]) => {
    g.append("rect").attr("x", lx).attr("y", -18).attr("width", 8).attr("height", 8).attr("fill", col);
    g.append("text").attr("x", lx + 11).attr("y", -11).attr("font-size", 8.5).attr("fill", "#444444").text(lbl);
  });
}

function renderPruningTableAndChips(pruning) {
  const tblEl = document.getElementById("pruning-summary-table");
  const chipsEl = document.getElementById("pruning-concepts-panel");
  const inspectBtn = document.getElementById("pruning-inspect-btn");
  if (!tblEl) return;

  const runs = pruning?.runs || [];
  if (!runs.length) {
    tblEl.innerHTML = `<div class="hint">No concept pruning table available.</div>`;
    if (chipsEl) chipsEl.innerHTML = "";
    return;
  }

  const deltaKey = state.pruningDeltaKey || "delta_0_010";
  const selected = runs.find(r => r.run_name === state.pruningRunName) || runs[0];

  let html = `<table class="metrics-table"><thead><tr>
    <th>Run</th><th>Task</th><th>Full K</th><th>Full Fold-10 ↑</th>
    <th>Min k* (Δ≤0.01)</th><th>Reduction</th><th>k* Fold-10 (0_clean) ↑</th>
    <th>k* OOD (vs Full) ↑</th><th>Min k* (Δ≤0.02)</th><th>k* (Δ≤0.02) Fold-10 ↑</th>
  </tr></thead><tbody>`;

  runs.forEach(r => {
    const fk = Number(r.num_concepts_full);
    const m1 = r.minimum_sets.delta_0_010.best;
    const m2 = r.minimum_sets.delta_0_020.best;
    const red = (100.0 * (1.0 - Number(m1.k) / fk)).toFixed(1);
    const oodStr = (m1.ood && r.full_refit?.ood)
      ? `${fmtNum(m1.ood.macro_avg_auroc, 4)} (${fmtNum(r.full_refit.ood.macro_avg_auroc, 4)})`
      : "—";
    const isSel = r.run_name === selected.run_name;
    html += `<tr class="clickable-row${isSel ? " selected-row" : ""}" data-run="${escapeHtml(r.run_name)}">
      <td><code>${escapeHtml(r.run_name)}</code></td>
      <td>${escapeHtml(r.task)}</td>
      <td>${fk}</td>
      <td>${fmtNum(r.full_refit?.test_macro_auroc, 4)}</td>
      <td><strong>${m1.k}</strong></td>
      <td>−${red}%</td>
      <td>${fmtNum(m1.test_macro_auroc, 4)} (${fmtNum(m1.test_clean0_macro_auroc, 4)})</td>
      <td>${oodStr}</td>
      <td><strong>${m2.k}</strong></td>
      <td>${fmtNum(m2.test_macro_auroc, 4)}</td>
    </tr>`;
  });

  const meanFk = d3.mean(runs, r => Number(r.num_concepts_full));
  const meanK1 = d3.mean(runs, r => Number(r.minimum_sets.delta_0_010.best.k));
  const meanK2 = d3.mean(runs, r => Number(r.minimum_sets.delta_0_020.best.k));
  const meanRed = d3.mean(runs, r => 100.0 * (1.0 - Number(r.minimum_sets.delta_0_010.best.k) / Number(r.num_concepts_full)));
  const meanFullA = d3.mean(runs, r => Number(r.full_refit?.test_macro_auroc));
  const meanM1A = d3.mean(runs, r => Number(r.minimum_sets.delta_0_010.best.test_macro_auroc));
  const meanM2A = d3.mean(runs, r => Number(r.minimum_sets.delta_0_020.best.test_macro_auroc));
  const hasOod = runs.every(r => r.full_refit?.ood?.macro_avg_auroc !== undefined && r.minimum_sets?.delta_0_010?.best?.ood?.macro_avg_auroc !== undefined);
  const meanOodStr = hasOod
    ? `${d3.mean(runs, r => Number(r.minimum_sets.delta_0_010.best.ood.macro_avg_auroc)).toFixed(4)} (${d3.mean(runs, r => Number(r.full_refit.ood.macro_avg_auroc)).toFixed(4)})`
    : "—";

  html += `</tbody><tfoot><tr>
    <td>Mean (All ${runs.length})</td><td>—</td><td>${meanFk.toFixed(1)}</td><td>${meanFullA.toFixed(4)}</td>
    <td>${meanK1.toFixed(1)}</td><td>−${meanRed.toFixed(1)}%</td><td>${meanM1A.toFixed(4)}</td>
    <td>${meanOodStr}</td><td>${meanK2.toFixed(1)}</td><td>${meanM2A.toFixed(4)}</td>
  </tr></tfoot></table>`;
  tblEl.innerHTML = html;

  tblEl.querySelectorAll("tbody tr").forEach(tr => {
    tr.addEventListener("click", () => {
      state.pruningRunName = tr.dataset.run;
      const sel = document.getElementById("pruning-run-select");
      if (sel) sel.value = state.pruningRunName;
      renderPruningCurvesChart(pruning);
      renderPruningTableAndChips(pruning);
    });
  });

  if (inspectBtn) {
    const isLoaded = state.models.some(m => m.run_name === selected.run_name);
    inspectBtn.disabled = !isLoaded;
    inspectBtn.title = isLoaded
      ? `Open ${selected.run_name} in Workspace with Min-Set filter`
      : `Run '${selected.run_name}' is not loaded in the active RUNS_DIR`;
  }

  if (chipsEl) {
    const activeSet = selected.minimum_sets?.[deltaKey]?.best || selected.minimum_sets?.delta_0_010?.best;
    const cList = activeSet?.concepts || [];
    const gList = activeSet?.groups || [];
    const chipsHtml = cList.map((cname, idx) => {
      const grp = gList[idx] || "1_wave_presence";
      const gcol = GROUP_COLORS[grp] || "#555555";
      const gShort = (GROUP_LABELS[grp] || grp).replace(/^\d+b?\.\s*/, "");
      return `<span class="pruning-chip" title="${escapeHtml(`${cname} (${gShort})`)}"}>
        <span class="pruning-chip-dot" style="background:${gcol}"></span>
        <span class="pruning-chip-rank">#${idx + 1}</span>
        <span>${escapeHtml(cname)}</span>
        <span class="pruning-chip-grp">${escapeHtml(gShort)}</span>
      </span>`;
    }).join("");

    chipsEl.innerHTML = `
      <div class="pruning-panel-head">
        <div>
          <strong>${escapeHtml(selected.run_name)}</strong> ·
          <span class="mono-muted">${cList.length}/${selected.num_concepts_full} concepts (${activeSet?.method || "greedy_forward"}) · Fold-10 AUROC ${fmtNum(activeSet?.test_macro_auroc, 4)}${activeSet?.ood ? ` · OOD ${fmtNum(activeSet.ood.macro_avg_auroc, 4)}` : ""}</span>
        </div>
      </div>
      <div class="pruning-chip-grid">${chipsHtml}</div>
    `;
  }
}

function populateRelationsRunSelect(relations) {
  const sel = document.getElementById("relations-run-select");
  if (!sel) return;
  sel.innerHTML = "";
  relations.forEach(r => sel.appendChild(new Option(`${r.run_name} (${r.concept_names.length}c → ${r.class_names.length})`, r.run_name)));
  if (!relations.length) return;
  if (!relations.some(r => r.run_name === state.relationsRunName)) {
    const pref = relations.find(r => r.task === "superdiagnostic" && r.concept_set === "clinical_12lead" && r.model_type === "cbm_sequential")
      || relations.find(r => r.model_type === "cbm_sequential")
      || relations.find(r => r.model_type === "cbm_independent")
      || relations[0];
    state.relationsRunName = pref.run_name;
  }
  sel.value = state.relationsRunName;
}

function renderRelationsSection(relations) {
  const biEl = document.getElementById("relations-bipartite-chart");
  const hmEl = document.getElementById("relations-group-heatmap");
  if (!biEl || !hmEl) return;
  biEl.innerHTML = "";
  hmEl.innerHTML = "";

  const rel = relations.find(r => r.run_name === state.relationsRunName) || relations[0];
  if (!rel || !rel.weights?.length) {
    biEl.innerHTML = `<div class="hint">No linear CBM TaskHead weights loaded in RUNS_DIR.</div>`;
    hmEl.innerHTML = `<div class="hint">No group weights available.</div>`;
    return;
  }

  renderRelationsBipartite(biEl, rel);
  renderRelationsHeatmap(hmEl, rel);
}

function renderRelationsBipartite(container, rel) {
  const readoutEl = document.getElementById("relations-hover-readout");
  const Wmat = rel.weights; // [C][K]
  const cNames = rel.class_names;
  const kNames = rel.concept_names;
  const kGroups = rel.concept_groups;
  const C = cNames.length;
  const K = kNames.length;

  const maxAbsPerK = kNames.map((_, k) => d3.max(cNames, (_, c) => Math.abs(Wmat[c][k])) || 0);
  let chosenIndices = [];
  if (state.relationsSubset === "min10") {
    const minSet = getActiveMinSetInfo(rel.task, rel.concept_set).min1;
    chosenIndices = kNames.map((n, k) => (minSet.has(n) ? k : -1)).filter(k => k >= 0);
  }
  if (!chosenIndices.length) {
    const topN = state.relationsSubset === "top12" ? 12 : (state.relationsSubset === "top24" ? 24 : 18);
    chosenIndices = d3.range(K).sort((a, b) => maxAbsPerK[b] - maxAbsPerK[a]).slice(0, Math.min(topN, K));
  }

  const groupKeys = Object.keys(GROUP_LABELS);
  chosenIndices.sort((a, b) => {
    const ga = groupKeys.indexOf(kGroups[a]);
    const gb = groupKeys.indexOf(kGroups[b]);
    if (ga !== gb) return (ga === -1 ? 999 : ga) - (gb === -1 ? 999 : gb);
    return maxAbsPerK[b] - maxAbsPerK[a];
  });

  const N = chosenIndices.length;
  const W = Math.max(460, container.clientWidth || 560);
  const H = Math.max(360, Math.min(540, N * 20 + 60));
  const pad = { top: 20, right: 88, bottom: 28, left: 142 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const yCon = d3.scalePoint().domain(d3.range(N)).range([10, iH - 10]);
  const yCls = C > 1
    ? d3.scalePoint().domain(d3.range(C)).range([24, iH - 24])
    : () => iH / 2;

  let vmax = 1e-6;
  chosenIndices.forEach(k => {
    for (let c = 0; c < C; c++) vmax = Math.max(vmax, Math.abs(Wmat[c][k]));
  });
  const thresh = 0.35 * vmax;

  const edges = [];
  chosenIndices.forEach((k, rowI) => {
    let bestC = 0;
    let bestAbs = -1;
    for (let c = 0; c < C; c++) {
      const av = Math.abs(Wmat[c][k]);
      if (av > bestAbs) { bestAbs = av; bestC = c; }
    }
    for (let c = 0; c < C; c++) {
      const val = Wmat[c][k];
      if (c === bestC || Math.abs(val) >= thresh) {
        edges.push({ rowI, k, c, val });
      }
    }
  });
  edges.sort((a, b) => Math.abs(a.val) - Math.abs(b.val));

  const xDot = 8;
  const xCls = iW - 14;
  const ctrlDx = 0.38 * (xCls - xDot);

  const edgePaths = g.append("g").selectAll("path")
    .data(edges)
    .enter()
    .append("path")
    .attr("d", e => {
      const y0 = yCon(e.rowI);
      const y1 = yCls(e.c);
      return `M ${xDot + 5} ${y0} C ${xDot + ctrlDx} ${y0}, ${xCls - ctrlDx} ${y1}, ${xCls - 10} ${y1}`;
    })
    .attr("fill", "none")
    .attr("stroke", e => (e.val >= 0 ? "#b83b2a" : "#2b5b84"))
    .attr("stroke-width", e => 0.9 + 3.0 * Math.min(1, Math.abs(e.val) / vmax))
    .attr("opacity", e => 0.32 + 0.58 * Math.min(1, Math.abs(e.val) / vmax))
    .style("cursor", "pointer")
    .on("mouseenter", (_, e) => {
      edgePaths.attr("opacity", d => (d === e ? 0.96 : 0.12));
      if (readoutEl) {
        const s = e.val >= 0 ? "+" : "";
        readoutEl.textContent = `${kNames[e.k]} → ${cNames[e.c]} : W = ${s}${e.val.toFixed(4)}`;
      }
    })
    .on("mouseleave", () => {
      edgePaths.attr("opacity", e => 0.32 + 0.58 * Math.min(1, Math.abs(e.val) / vmax));
      if (readoutEl) readoutEl.textContent = "Hover node, edge, or group cell";
    });

  // Concept nodes
  chosenIndices.forEach((k, rowI) => {
    const y0 = yCon(rowI);
    const col = GROUP_COLORS[kGroups[k]] || "#555555";
    g.append("circle")
      .attr("cx", xDot).attr("cy", y0).attr("r", 4.5)
      .attr("fill", col).attr("stroke", "#111111").attr("stroke-width", 0.7)
      .style("cursor", "pointer")
      .on("mouseenter", () => {
        edgePaths.attr("opacity", e => (e.k === k ? 0.95 : 0.1));
        if (readoutEl) {
          const topStr = cNames.map((cn, c) => `${cn}:${Wmat[c][k] >= 0 ? "+" : ""}${Wmat[c][k].toFixed(2)}`).slice(0, 5).join(" · ");
          readoutEl.textContent = `${kNames[k]} [${GROUP_LABELS[kGroups[k]] || kGroups[k]}] → ${topStr}`;
        }
      })
      .on("mouseleave", () => {
        edgePaths.attr("opacity", e => 0.32 + 0.58 * Math.min(1, Math.abs(e.val) / vmax));
        if (readoutEl) readoutEl.textContent = "Hover node, edge, or group cell";
      });

    g.append("text")
      .attr("x", xDot - 8).attr("y", y0 + 3)
      .attr("text-anchor", "end")
      .attr("font-family", "var(--font-mono)")
      .attr("font-size", 9.3)
      .attr("fill", "#222222")
      .text(kNames[k]);
  });

  // Class boxes
  cNames.forEach((cn, cIdx) => {
    const y1 = yCls(cIdx);
    const boxH = C > 12 ? 15 : 22;
    const grp = g.append("g").style("cursor", "pointer")
      .on("mouseenter", () => {
        edgePaths.attr("opacity", e => (e.c === cIdx ? 0.95 : 0.1));
        if (readoutEl) readoutEl.textContent = `Condition ${cn}: highlighting all connected concept weights`;
      })
      .on("mouseleave", () => {
        edgePaths.attr("opacity", e => 0.32 + 0.58 * Math.min(1, Math.abs(e.val) / vmax));
        if (readoutEl) readoutEl.textContent = "Hover node, edge, or group cell";
      });
    grp.append("rect")
      .attr("x", xCls - 8).attr("y", y1 - boxH / 2).attr("width", 78).attr("height", boxH).attr("rx", 3)
      .attr("fill", "#f5f5f5").attr("stroke", "#222222").attr("stroke-width", 1.0);
    grp.append("text")
      .attr("x", xCls + 31).attr("y", y1 + 3.5).attr("text-anchor", "middle")
      .attr("font-family", "var(--font-mono)").attr("font-size", C > 12 ? 8.5 : 9.8).attr("font-weight", 700).attr("fill", "#111111")
      .text(cn);
  });

  // Bottom legend
  g.append("line").attr("x1", 0).attr("x2", 18).attr("y1", iH + 14).attr("y2", iH + 14).attr("stroke", "#b83b2a").attr("stroke-width", 2.4);
  g.append("text").attr("x", 24).attr("y", iH + 17).attr("font-size", 9).attr("fill", "#444").text("+W (Promotes)");
  g.append("line").attr("x1", 120).attr("x2", 138).attr("y1", iH + 14).attr("y2", iH + 14).attr("stroke", "#2b5b84").attr("stroke-width", 2.4);
  g.append("text").attr("x", 144).attr("y", iH + 17).attr("font-size", 9).attr("fill", "#444").text("−W (Suppresses)");
}

function renderRelationsHeatmap(container, rel) {
  const readoutEl = document.getElementById("relations-hover-readout");
  const Wmat = rel.weights;
  const cNames = rel.class_names;
  const kGroups = rel.concept_groups;
  const groupKeys = Object.keys(GROUP_LABELS);
  const presentGroups = [...new Set(kGroups)].sort((a, b) => {
    const ia = groupKeys.indexOf(a), ib = groupKeys.indexOf(b);
    return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
  });

  const grpRows = presentGroups.map(gk => {
    const idxs = kGroups.map((g, k) => (g === gk ? k : -1)).filter(k => k >= 0);
    const vals = cNames.map((_, c) => d3.mean(idxs, k => Math.abs(Wmat[c][k])) || 0);
    return {
      key: gk,
      label: `${(GROUP_LABELS[gk] || gk).replace(/^\d+b?\.\s*/, "")} (${idxs.length})`,
      vals,
    };
  });

  let maxVal = 1e-4;
  grpRows.forEach(r => r.vals.forEach(v => { maxVal = Math.max(maxVal, v); }));
  const colMaxRow = cNames.map((_, c) => {
    let bi = 0;
    grpRows.forEach((r, ri) => { if (r.vals[c] > grpRows[bi].vals[c]) bi = ri; });
    return bi;
  });

  const W = Math.max(360, container.clientWidth || 430);
  const cellH = 26;
  const pad = { top: 28, right: 16, bottom: 26, left: 168 };
  const iW = W - pad.left - pad.right;
  const iH = grpRows.length * cellH;
  const H = iH + pad.top + pad.bottom;

  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xScale = d3.scaleBand().domain(cNames).range([0, iW]).padding(0.05);
  const yScale = d3.scaleBand().domain(grpRows.map(r => r.key)).range([0, iH]).padding(0.06);
  const colScale = d3.scaleSequential(d3.interpolateOrRd).domain([0, maxVal]);

  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).tickSize(0))
    .selectAll("text").attr("transform", cNames.length > 7 ? "rotate(-28)" : null)
    .style("text-anchor", cNames.length > 7 ? "end" : "middle").attr("font-weight", 700);

  grpRows.forEach((row, ri) => {
    g.append("text")
      .attr("x", -8)
      .attr("y", yScale(row.key) + yScale.bandwidth() / 2 + 3.5)
      .attr("text-anchor", "end")
      .attr("font-size", 9.0)
      .attr("fill", "#222222")
      .text(row.label);

    cNames.forEach((cn, ci) => {
      const val = row.vals[ci];
      const isBest = colMaxRow[ci] === ri;
      const dark = val >= 0.58 * maxVal;
      g.append("rect")
        .attr("x", xScale(cn))
        .attr("y", yScale(row.key))
        .attr("width", xScale.bandwidth())
        .attr("height", yScale.bandwidth())
        .attr("rx", 2)
        .attr("fill", colScale(val))
        .attr("stroke", isBest ? "#111111" : "#ffffff")
        .attr("stroke-width", isBest ? 1.1 : 0.4)
        .style("cursor", "pointer")
        .on("mouseenter", () => {
          if (readoutEl) readoutEl.textContent = `${row.label} × ${cn} : Mean |W| = ${val.toFixed(4)}`;
        });
      if (xScale.bandwidth() >= 28) {
        g.append("text")
          .attr("x", xScale(cn) + xScale.bandwidth() / 2)
          .attr("y", yScale(row.key) + yScale.bandwidth() / 2 + 3.2)
          .attr("text-anchor", "middle")
          .attr("font-family", "var(--font-mono)")
          .attr("font-size", 8.2)
          .attr("font-weight", isBest ? 700 : 400)
          .attr("fill", dark ? "#ffffff" : "#1a1a1a")
          .style("pointer-events", "none")
          .text(val.toFixed(2));
      }
    });
  });
}

// ── T17: SOTA Comparison & 10-Figure Publication Gallery ───────────────────
function renderSotaComparison(benchmarks) {
  const chartEl = document.getElementById("sota-bar-chart");
  const tblEl = document.getElementById("sota-table");
  if (!chartEl || !tblEl) return;

  const task = state.sotaTask || "superdiagnostic";
  const baselines = benchmarks.sota_baselines || [];
  const runs = benchmarks.summary?.runs || [];
  const byRunKey = new Map();
  runs.filter(r => r.task === task).forEach(r => {
    const a = r.ptbxl_test?.overall?.macro_auroc;
    if (a !== undefined && a !== null) {
      byRunKey.set(`${r.concept_set}|${r.model_type}`, r);
    }
  });

  const entries = [];
  baselines.forEach(b => {
    if (b[task] !== undefined && b[task] !== null) {
      entries.push({
        label: b.label,
        reference: b.reference || "",
        pretraining: b.pretraining || "None",
        interpretability: b.interpretability || "Black-box",
        tier: b.tier || "lit_blackbox",
        auroc: Number(b[task]),
        clean0: null,
        isOurs: false,
      });
    }
  });

  const oursSpecs = [
    ["clinical_12lead", "cbm_sequential", "Ours: CBM Sequential (60c)", "Strict CBM (linear)", "ours_cbm"],
    ["clinical_12lead", "cbm_independent", "Ours: CBM Independent (60c)", "Independent CBM (linear)", "ours_cbm"],
    ["hybrid", "cbm_sequential", "Ours: CBM Sequential (Hybrid)", "Strict CBM (linear)", "ours_cbm"],
    ["clinical_12lead", "cem", "Ours: CEM (60c)", "Continuous CEM", "ours_cem"],
    ["clinical_12lead", "multitask", "Ours: Multi-Task (60c)", "Aux concept head", "ours_multi"],
    ["clinical_12lead", "blackbox", "Ours: Black-Box (SEResNet1D)", "Black-box", "ours_bb"],
  ];
  oursSpecs.forEach(([cs, mt, lbl, interp, tier]) => {
    let r = byRunKey.get(`${cs}|${mt}`);
    if (!r && mt === "blackbox") {
      r = runs.find(x => x.task === task && x.model_type === "blackbox");
    }
    if (r && r.ptbxl_test?.overall?.macro_auroc !== undefined) {
      entries.push({
        label: lbl,
        reference: "This repo (100 Hz)",
        pretraining: "None",
        interpretability: interp,
        tier,
        auroc: Number(r.ptbxl_test.overall.macro_auroc),
        clean0: r.ptbxl_test?.clean_0?.macro_auroc ?? null,
        isOurs: true,
      });
    }
  });

  entries.sort((a, b) => (a.auroc - b.auroc) || (a.isOurs ? 1 : -1));

  // D3 horizontal bar chart
  chartEl.innerHTML = "";
  if (!entries.length) {
    chartEl.innerHTML = `<div class="hint">No SOTA entries for ${escapeHtml(task)}.</div>`;
  } else {
    const tierCol = {
      ours_cbm: "#2b5b84",
      ours_cem: "#b83b2a",
      ours_multi: "#6b4c9a",
      ours_bb: "#333333",
      sibling_cbm: "#8c564b",
      ssl_foundation: "#d97706",
      lit_blackbox: "#767676",
    };
    const rowH = 22;
    const W = Math.max(380, chartEl.clientWidth || 460);
    const pad = { top: 12, right: 48, bottom: 28, left: 175 };
    const iW = W - pad.left - pad.right;
    const iH = entries.length * rowH;
    const H = iH + pad.top + pad.bottom;

    const minV = d3.min(entries, d => d.auroc);
    const xLo = Math.max(0.7, Math.floor((minV - 0.02) * 20) / 20);
    const xScale = d3.scaleLinear().domain([xLo, 1.0]).range([0, iW]);
    const yScale = d3.scaleBand().domain(entries.map((_, i) => i)).range([iH, 0]).padding(0.24);

    const svg = d3.select(chartEl).append("svg").attr("width", W).attr("height", H);
    const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
    g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(5).tickFormat(d => d.toFixed(2)));

    entries.forEach((e, idx) => {
      const y = yScale(idx);
      const bh = yScale.bandwidth();
      g.append("rect")
        .attr("x", 0).attr("y", y).attr("width", Math.max(2, xScale(e.auroc))).attr("height", bh)
        .attr("rx", 2).attr("fill", tierCol[e.tier] || "#767676")
        .attr("stroke", e.isOurs ? "#111111" : "none").attr("stroke-width", e.isOurs ? 0.9 : 0);
      g.append("text")
        .attr("x", -6).attr("y", y + bh / 2 + 3.2).attr("text-anchor", "end")
        .attr("font-size", 8.8).attr("font-weight", e.isOurs ? 700 : 400).attr("fill", "#222222")
        .text(e.label);
      g.append("text")
        .attr("x", xScale(e.auroc) + 5).attr("y", y + bh / 2 + 3.2)
        .attr("font-family", "var(--font-mono)").attr("font-size", 8.3).attr("font-weight", e.isOurs ? 700 : 400)
        .attr("fill", "#222222").text(e.auroc.toFixed(3));
    });
  }

  // Table (descending AUROC)
  const desc = [...entries].reverse();
  const bestVal = desc.length ? desc[0].auroc : -1;
  let thtml = `<table class="metrics-table"><thead><tr>
    <th>Model / Reference</th><th>Pretraining</th><th>Interpretability</th><th>Fold-10 AUROC ↑</th><th>0_clean AUROC</th>
  </tr></thead><tbody>`;
  desc.forEach(e => {
    thtml += `<tr class="${e.isOurs ? "selected-row" : ""}">
      <td>${e.isOurs ? `<strong>${escapeHtml(e.label)}</strong>` : escapeHtml(e.label)} <span class="mono-muted">${escapeHtml(e.reference)}</span></td>
      <td>${escapeHtml(e.pretraining)}</td>
      <td>${escapeHtml(e.interpretability)}</td>
      <td class="${e.auroc === bestVal ? "best" : ""}">${e.auroc.toFixed(4)}</td>
      <td>${e.clean0 !== null ? fmtNum(e.clean0, 4) : "—"}</td>
    </tr>`;
  });
  thtml += `</tbody></table>`;
  tblEl.innerHTML = thtml;
}

function resolveAssetUrl(relUrl) {
  if (!relUrl) return "";
  return API_BASE ? `${API_BASE}/${relUrl.replace(/^\//, "")}` : relUrl;
}

function renderFiguresGallery(figures) {
  const el = document.getElementById("figures-gallery");
  const cntEl = document.getElementById("figures-count-label");
  if (!el) return;
  if (cntEl) cntEl.textContent = `(${figures.length} 300-DPI figures)`;
  if (!figures.length) {
    el.innerHTML = `<div class="hint">No publication figures found in assets/.</div>`;
    return;
  }

  el.innerHTML = figures.map((fig, idx) => {
    const src = resolveAssetUrl(fig.url);
    return `<article class="figure-card" data-fig-idx="${idx}">
      <div class="figure-thumb-wrap">
        <img src="${escapeHtml(src)}" alt="${escapeHtml(fig.title)}" loading="lazy" />
      </div>
      <div class="figure-card-body">
        <div class="figure-card-top">
          <span class="figure-card-title">${escapeHtml(fig.title)}</span>
          <span class="figure-card-cat">${escapeHtml(fig.category)}</span>
        </div>
        <p class="figure-card-caption">${escapeHtml(fig.caption)}</p>
      </div>
    </article>`;
  }).join("");

  el.querySelectorAll(".figure-card").forEach(card => {
    card.addEventListener("click", () => {
      const fig = figures[Number(card.dataset.figIdx)];
      if (fig) openFigureLightbox(fig);
    });
  });
}

function openFigureLightbox(fig) {
  const modal = document.getElementById("figure-lightbox");
  if (!modal) return;
  const src = resolveAssetUrl(fig.url);
  document.getElementById("figure-lightbox-cat").textContent = fig.category || "Figure";
  document.getElementById("figure-lightbox-title").textContent = fig.title || fig.filename;
  const img = document.getElementById("figure-lightbox-img");
  img.src = src;
  img.alt = fig.title || fig.filename;
  document.getElementById("figure-lightbox-caption").textContent = fig.caption || "";
  document.getElementById("figure-lightbox-download").href = src;
  modal.style.display = "flex";
}

function closeFigureLightbox() {
  const modal = document.getElementById("figure-lightbox");
  if (modal) modal.style.display = "none";
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
