export type UrlExperimentState = {
  algorithm?: string;
  exampleId?: string;
  k?: number;
  weight?: "uniform" | "distance";
  depth?: number;
  degree?: number;
  alpha?: number;
};

const VALID_K = new Set([1, 3, 5, 7, 9]);
const VALID_DEPTH = new Set([1, 2, 3, 4]);
const VALID_DEGREE = new Set([1, 2, 3, 4]);
const VALID_ALPHA = new Set([0, 0.01, 0.1, 1, 5, 10]);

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
  }
  return `?${params.toString()}`;
}
