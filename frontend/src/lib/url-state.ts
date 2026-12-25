export type UrlExperimentState = {
  algorithm?: string;
  exampleId?: string;
  k?: number;
  depth?: number;
  degree?: number;
};

const VALID_K = new Set([1, 3, 5, 7, 9]);
const VALID_DEPTH = new Set([1, 2, 3, 4]);
const VALID_DEGREE = new Set([1, 2, 3, 4]);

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

  const depth = Number(params.get("depth"));
  if (VALID_DEPTH.has(depth)) out.depth = depth;

  const degree = Number(params.get("degree"));
  if (VALID_DEGREE.has(degree)) out.degree = degree;

  return out;
}

/** Serialize active experiment selection into a clean URL search string. */
export function buildUrlSearch(state: {
  algorithm: string;
  exampleId: string;
  k?: number;
  depth?: number;
  degree?: number;
}): string {
  const params = new URLSearchParams();
  params.set("algo", state.algorithm);
  if (state.exampleId) params.set("example", state.exampleId);
  if (state.algorithm === "knn" || state.algorithm === "knn-class") {
    if (state.k && VALID_K.has(state.k)) params.set("k", String(state.k));
  } else if (state.algorithm === "decision-tree") {
    if (state.depth && VALID_DEPTH.has(state.depth)) params.set("depth", String(state.depth));
  } else if (state.algorithm === "polynomial") {
    if (state.degree && VALID_DEGREE.has(state.degree)) params.set("degree", String(state.degree));
  }
  return `?${params.toString()}`;
}
