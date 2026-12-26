export type UrlExperimentState = {
  algorithm?: string;
  exampleId?: string;
  k?: number;
  weight?: "uniform" | "distance";
  depth?: number;
  degree?: number;
  alpha?: number;
  eps?: number;
  minPts?: number;
  plr?: number;
  pepochs?: number;
  threshold?: number;
};

const VALID_K = new Set([1, 3, 5, 7, 9]);
const VALID_DEPTH = new Set([1, 2, 3, 4]);
const VALID_DEGREE = new Set([1, 2, 3, 4]);
const VALID_ALPHA = new Set([0, 0.01, 0.1, 1, 5, 10]);
const VALID_MIN_PTS = new Set([2, 3, 4, 5, 6, 7, 8]);
const VALID_PLR = new Set([0.05, 0.1, 0.2, 0.5]);
const VALID_PEPOCHS = new Set([15, 40, 80]);

function parseStepNumber(raw: string | null, min: number, max: number, step: number): number | undefined {
  if (raw === null) return undefined;
  const value = Number(raw);
  if (!Number.isFinite(value) || value < min - 1e-9 || value > max + 1e-9) return undefined;
  const snapped = Math.round(value / step) * step;
  if (Math.abs(snapped - value) > 1e-6) return undefined;
  return Number(snapped.toFixed(2));
}

/** Safely parse shareable experiment query params against allow-listed values. */
export function readUrlState(
  search: string,
  validAlgorithms: readonly string[],
): UrlExperimentState {
  const params = new URLSearchParams(search);
  const out: UrlExperimentState = {};
  const algo = params.get("algo");
  if (algo && validAlgorithms.includes(algo)) out.algorithm = algo;

  const example = params.get("example");
  if (example && /^[a-z0-9_-]{1,64}$/i.test(example)) out.exampleId = example;

  const k = Number(params.get("k"));
  if (VALID_K.has(k)) out.k = k;

  const weight = params.get("weight");
  if (weight === "uniform" || weight === "distance") out.weight = weight;

  const depth = Number(params.get("depth"));
  if (VALID_DEPTH.has(depth)) out.depth = depth;

  const degree = Number(params.get("degree"));
  if (VALID_DEGREE.has(degree)) out.degree = degree;

  const alphaParam = params.get("alpha");
  if (alphaParam !== null) {
    const alpha = Number(alphaParam);
    if (VALID_ALPHA.has(alpha)) out.alpha = alpha;
  }

  const eps = parseStepNumber(params.get("eps"), 0.1, 1, 0.05);
  if (eps !== undefined) out.eps = eps;

  const minPts = Number(params.get("minPts"));
  if (VALID_MIN_PTS.has(minPts)) out.minPts = minPts;

  const plr = Number(params.get("plr"));
  if (VALID_PLR.has(plr)) out.plr = plr;

  const pepochs = Number(params.get("pepochs"));
  if (VALID_PEPOCHS.has(pepochs)) out.pepochs = pepochs;

  const threshold = parseStepNumber(params.get("threshold"), 0.1, 0.9, 0.05);
  if (threshold !== undefined) out.threshold = threshold;

  return out;
}

/** Serialize active experiment selection into a clean URL search string. */
export function buildUrlSearch(state: {
  algorithm: string;
  exampleId: string;
  k?: number;
  weight?: "uniform" | "distance";
  depth?: number;
  degree?: number;
  alpha?: number;
  eps?: number;
  minPts?: number;
  plr?: number;
  pepochs?: number;
  threshold?: number;
}): string {
  const params = new URLSearchParams();
  params.set("algo", state.algorithm);
  if (state.exampleId) params.set("example", state.exampleId);
  if (state.algorithm === "knn" || state.algorithm === "knn-class") {
    if (state.k && VALID_K.has(state.k)) params.set("k", String(state.k));
    if (state.weight === "distance") params.set("weight", "distance");
  } else if (state.algorithm === "decision-tree") {
    if (state.depth && VALID_DEPTH.has(state.depth)) params.set("depth", String(state.depth));
  } else if (state.algorithm === "polynomial") {
    if (state.degree && VALID_DEGREE.has(state.degree)) params.set("degree", String(state.degree));
    if (state.alpha && VALID_ALPHA.has(state.alpha)) params.set("alpha", String(state.alpha));
  } else if (state.algorithm === "dbscan") {
    if (state.eps !== undefined && Math.abs(state.eps - 0.35) > 1e-6) params.set("eps", state.eps.toFixed(2));
    if (state.minPts !== undefined && VALID_MIN_PTS.has(state.minPts) && state.minPts !== 3) {
      params.set("minPts", String(state.minPts));
    }
  } else if (state.algorithm === "perceptron") {
    if (state.plr !== undefined && VALID_PLR.has(state.plr) && state.plr !== 0.2) params.set("plr", String(state.plr));
    if (state.pepochs !== undefined && VALID_PEPOCHS.has(state.pepochs) && state.pepochs !== 40) {
      params.set("pepochs", String(state.pepochs));
    }
  } else if (state.algorithm === "logistic") {
    if (state.threshold !== undefined && Math.abs(state.threshold - 0.5) > 1e-6) {
      params.set("threshold", state.threshold.toFixed(2));
    }
  }
  return `?${params.toString()}`;
}
