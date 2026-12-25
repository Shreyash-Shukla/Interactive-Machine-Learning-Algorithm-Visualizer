export type AlgorithmGuide = {
  id: string;
  summary: string;
  formula: string;
  intuition: string;
  strengths: string[];
  limitations: string[];
};

export const algorithmGuides: Record<string, AlgorithmGuide> = {
  linear: {
    id: "linear",
    summary: "Fits a straight line through numeric (X, Y) data by minimizing mean squared error with batch gradient descent.",
    formula: "ŷ = m·x + b   |   MSE = (1/n) Σ(ŷ − y)²",
    intuition: "Each epoch measures the slope of the error surface (gradients) and nudges m and b downhill by the learning rate.",
    strengths: ["Fast, interpretable, and easy to extrapolate cautiously", "Exact optimum exists for convex squared-error loss"],
    limitations: ["Assumes a linear relationship between X and Y", "Sensitive to extreme outliers due to squared residuals"],
  },
  logistic: {
    id: "logistic",
    summary: "Models binary class probability by passing a linear combination of features through the logistic sigmoid function.",
    formula: "P(y=1 | x, y) = 1 / (1 + e^(−(w₁x + w₂y + b)))",
    intuition: "Minimizes binary cross-entropy (log loss) by rotating and shifting the 50% decision line to separate the two classes.",
    strengths: ["Outputs well-calibrated class probabilities", "Produces a smooth, interpretable linear boundary"],
    limitations: ["Cannot separate non-linear or circular class layouts", "Requires strictly two classes in this visualizer"],
  },
  kmeans: {
    id: "kmeans",
    summary: "Partitions unlabeled points into K groups by alternating assignment to the nearest center and recomputing each center's mean.",
    formula: "Inertia = Σ min_k ‖xᵢ − μₖ‖²",
    intuition: "Axes are scaled so large-magnitude features do not dominate distance; deterministic farthest-first seeding initializes centers.",
    strengths: ["Simple, scalable, and reveals spherical clusters cleanly", "Easy to track convergence via inertia and silhouette"],
    limitations: ["Requires choosing K upfront", "Struggles with elongated, non-convex, or very uneven clusters"],
  },
  knn: {
    id: "knn",
    summary: "Predicts a numeric Y value for a query X by averaging the Y values of its K closest training neighbors.",
    formula: "ŷ(x) = (1/K) Σ_{i ∈ N_K(x)} yᵢ",
    intuition: "No parameters are trained upfront — small K follows local noise closely, while larger K smooths predictions toward the mean.",
    strengths: ["Captures non-linear patterns without assuming a formula", "Intuitive neighbor-level explanation for every prediction"],
    limitations: ["Cannot extrapolate beyond observed Y values", "Prediction cost grows with dataset size"],
  },
  "knn-class": {
    id: "knn-class",
    summary: "Classifies a point by taking a majority vote among its K nearest labeled examples in range-scaled feature space.",
    formula: "ŷ = argmax_c Σ_{i ∈ N_K(q)} 1[yᵢ = c]",
    intuition: "Low K carves flexible, jagged boundaries around individual points; higher K creates smoother, more conservative regions.",
    strengths: ["Naturally handles multi-class and curved boundaries", "Zero training phase required"],
    limitations: ["Sensitive to noisy points when K is small", "Distance metrics degrade in high dimensions"],
  },
  centroid: {
    id: "centroid",
    summary: "Summarizes each class by its average (X, Y) center and assigns queries to the closest center.",
    formula: "ŷ = argmin_c ‖(q − μ_c) / range‖₂",
    intuition: "Creates straight Voronoi borders halfway between class means — equivalent to a lightweight prototype classifier.",
    strengths: ["Extremely fast and resistant to single-point noise", "Works directly with 2 to 8 classes"],
    limitations: ["Assumes compact, roughly equal-spread class blobs", "Ignores within-class variance and elongation"],
  },
  "naive-bayes": {
    id: "naive-bayes",
    summary: "Fits a Gaussian bell curve to each feature per class and combines them with class priors via Bayes' theorem.",
    formula: "log P(c | x, y) ∝ log P(c) + log N(x; μ_cx, σ²_cx) + log N(y; μ_cy, σ²_cy)",
    intuition: "Assumes X and Y are conditionally independent within each class, allowing fast probabilistic scoring and curved quadratic boundaries.",
    strengths: ["Produces normalized posterior probabilities", "Performs well even on small labeled datasets"],
    limitations: ["Conditional independence assumption can fail on strongly correlated features", "Sensitive to class skewness from Gaussian assumption"],
  },
  "decision-tree": {
    id: "decision-tree",
    summary: "Recursively splits the 2D feature plane with axis-aligned thresholds that minimize weighted Gini impurity.",
    formula: "Gini = 1 − Σ p_c²   |   Gain = Gini_parent − Σ (n_k/n)·Gini_k",
    intuition: "Each split carves a rectangular box trying to make every resulting leaf as pure as possible up to the chosen max depth.",
    strengths: ["Highly interpretable if–then decision rules", "Handles non-linear boundaries without feature scaling"],
    limitations: ["Deep trees can overfit small samples", "Small data changes can alter the top split"],
  },
  polynomial: {
    id: "polynomial",
    summary: "Fits a curved polynomial of degree 1–4 by solving centered normal equations with Gaussian elimination.",
    formula: "ŷ = w₀ + w₁z + w₂z² + … + w_dz^d   |   z = (x − μ) / σ",
    intuition: "Standardizing X keeps higher powers well-conditioned. Comparing training vs CV RMSE across degrees exposes overfitting.",
    strengths: ["Captures smooth curvature with an exact closed-form fit", "Degree selector demonstrates bias–variance tradeoff clearly"],
    limitations: ["High degrees can oscillate wildly between or beyond data points", "Extrapolation grows unstable quickly"],
  },
  dbscan: {
    id: "dbscan",
    summary: "Groups points into dense neighborhoods using radius ε and minimum point count MinPts, labeling isolated points as noise.",
    formula: "Core point ⇔ |{ j : dist(i, j) ≤ ε }| ≥ MinPts",
    intuition: "Starts at each unvisited core point and expands across reachable dense neighbors — no need to choose K upfront.",
    strengths: ["Discovers arbitrarily shaped clusters automatically", "Explicitly flags outliers as noise instead of forcing them into clusters"],
    limitations: ["Sensitive to ε and MinPts choices", "Struggles when clusters have very different densities"],
  },
  perceptron: {
    id: "perceptron",
    summary: "Updates a linear decision boundary whenever it misclassifies a training point, stopping once zero mistakes remain.",
    formula: "w ← w + η·y·x,  b ← b + η·y   (when y·(w·x + b) ≤ 0)",
    intuition: "The classic 1958 linear classifier: guaranteed to converge on linearly separable data, but oscillates on overlapping classes.",
    strengths: ["Extremely simple mistake-driven update rule", "Illustrates linear separability clearly during playback"],
    limitations: ["Does not output probabilities", "Never converges if classes overlap"],
  },
};
