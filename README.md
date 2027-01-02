# ML Lab

ML Lab is an interactive visualizer for Linear Regression, Polynomial Regression, Logistic Regression, Perceptron, K-Means Clustering, DBSCAN Clustering, KNN Regression, KNN Classification, Nearest Centroid Classification, Gaussian Naive Bayes Classification, and Decision Tree Classification. It shows real gradient descent or centroid states as a model learns, discovers density-based clusters and outliers, highlights the neighboring points behind KNN predictions, displays class centers behind nearest centroid predictions, reveals Gaussian probability distributions and Bayes' theorem posteriors, and partitions 2D feature planes using CART Gini splits. Public visitors can explore bundled synthetic examples without starting the backend; the administrator can upload CSV or JSON data and run new training on the Python API.

The original requirements and implementation plan are in [build.md](build.md).

## What is implemented

- One-variable linear regression written from scratch in Python, with X/Y standardization, batch gradients, standardized-to-original coefficient conversion bridge, gradient norm (`‖∇L‖`), step size (`η·‖∇L‖`), one-click `Best epoch` jump, clickable `Epoch milestones` table, `Copy CSV` exports for training loss and residuals, `Copy OLS equation` and `Copy prediction` buttons, MSE (with RMSE and RSE subline), MAE, R² (with `describeR2` rating), Linear / Log₁₀ loss scale toggle, toggleable vertical residual lines with RMSE, residual bias (`mean`), SD, MAE, skewness, `|z| > 2` outlier count, empirical-rule `Within ±1 / ±2 SD` coverage, hat-matrix high-leverage chip (`h > 4/n`), toggleable `±1 RMSE` error band, toggleable Tukey `1.5×IQR` outlier highlight rings, optional closed-form OLS benchmark line with `Δ MSE` / `Δ R²` gap, OLS parameter standard errors (`SE`) and `t`-statistics, and a live `Epoch vs OLS optimum` parameter table, clickable MSE loss-surface `(m̃, b̃)` trajectory with `Start (epoch 0)` marker and hover MSE readouts, convergence summary metrics, top largest residuals breakdown, and up to 126 genuine training snapshots.
- Polynomial regression (degrees 1–4) written from scratch in TypeScript using centered normal equations with optional Ridge L2 regularization (`λ` with one-click `Reset λ=0`), Gaussian elimination with partial pivoting, Adjusted R² penalty metric, CV fit diagnosis chip (`Best CV fit` / `Possible overfitting` / `Possible underfitting`), `vs Linear (d=1)` CV RMSE improvement chip, and one-click `Best CV: Degree X` picker, readable centered equation display with one-click `Copy equation` and `Copy prediction`, live standardized coefficient magnitude bars with `Copy coefficients` CSV export, extrapolation warning notice outside `[min X, max X]`, interactive degree switching, toggleable Tukey outlier highlight rings, toggleable residual error lines, residual plot with RSE and `Copy CSV`, top largest residuals table, and a paired Train vs held-out CV RMSE bar chart and table (plus hover tooltips) including `Adj R²`, `AIC`, and `BIC` complexity penalties.
- Binary logistic regression written from scratch in Python, with standardized feature gradients, binary cross-entropy (log loss) with Linear / Log₁₀ scale toggle, `Copy CSV` curve export, training accuracy curve toggle, `Log loss drop`, `Acc gain`, and `Brier` calibration chips, live epoch-synced threshold-aware Sigmoid curve, interactive decision threshold slider (`0.10–0.90`) synced across the boundary line, `y = mx + c` line form chip, query odds ratio and perpendicular distance to boundary, shaded decision regions, query prediction, confusion matrix (precision/recall/F1) with `Copy matrix` CSV, ROC curve / clickable Precision–Recall–F1 threshold sensitivity curve toggle with AUC quality rating, `Copy ROC / sweep CSV`, TPR/FPR/Youden's J chips, and one-click `Best F1` and `Best J` threshold pickers, `Copy boundary` equation button, clickable epoch milestones table, and two bundled replay datasets.
- Rosenblatt Perceptron binary classifier written from scratch in TypeScript with configurable learning rate (`η`) and max epochs, mistake-driven online updates, live click-to-query prediction, perpendicular distance to boundary, formatted boundary equation strip, `y = mx + c` line form chip, standardized-to-original boundary replay with `Copy boundary` equation button, binary confusion matrix (precision/recall/F1) with `Copy matrix` CSV and signed geometric separating margin (`min yᵢ(w·xᵢ+b)/‖w‖`), clickable epoch milestones table, `Best epoch` quick-jump button, Mistakes / Accuracy per epoch curve toggle with `Copy CSV`, training summary chips (separation status, best accuracy, `‖w‖`, cumulative mistakes), JSON/CSV/summary export, and convergence detection.
- A final-model X input (plus quick mean/random presets across prediction panels) that predicts Y locally from the trained slope and intercept, independently of playback.
- K-Means written from scratch in Python, with scaled Euclidean distance, deterministic initialization, bounded iterations, genuine centroid/assignment snapshots, inertia curve with Linear / Log₁₀ scale toggle, inertia drop, `WCSS / BSS` explained variance (`%`), `Reassigned` points chip, `Jump to final` button, early convergence summary, local elbow curve preview (`K = 2–5`) with an `Inertia / Silhouette` toggle, geometric elbow-knee suggestion (`Elbow hint`), `% inertia drop` tooltips, admin click-to-select K, candidate scores, and best-silhouette `K` hint, proportional cluster membership balance bar, per-cluster centroid drift, mean and per-cluster silhouette scores, and a per-point silhouette bar plot with zero baseline, min/max range, and negative-score count. Two synthetic cluster examples are bundled for public replay.
- DBSCAN density-based clustering written from scratch in TypeScript with interactive scaled radius (`ε`) and `MinPts` sliders, quick-compare `ε` and `MinPts` strips, quick parameter reset, clickable sorted `k`-distance plot with `Copy k-distances CSV` and a geometric knee `Try ε hint` suggestion (and dotted reference line), non-noise Silhouette score, noise share and cluster size summary chips, proportional cluster/noise and core/border/noise stacked role bars, discovered cluster breakdown table (core/border counts, share %, mean centers) with `Copy clusters` CSV export, distinguishing core, border, and noise points on the plot with zero backend requests.
- K-Means charts trace each center's recorded path up to the selected playback iteration.
- Per-cluster summaries show membership counts, center coordinates, root mean square spread, scaled centroid drift alongside cumulative path length (`Drift (path)`), pairwise scaled center distance matrix (highlighting the closest pair), silhouette scores in the trainer's scaled space, and one-click `Copy clusters` CSV export.
- KNN regression written from scratch in TypeScript. It predicts from the K nearest X values using uniform or inverse-distance (`1/d`) weighting threaded through predictions, CV metrics (with clickable `uniform / 1/d` weighting delta button), K sweep charts (with one-click `Best CV K` quick-pick), and regressor benchmarks, highlights those neighbors with dashed connector lines, overlays a toggleable continuous prediction curve, warns on extrapolation or ties, and runs locally with no backend request.
- KNN prediction details rank neighbors by distance and show each exact Y contribution or class vote (including normalized `1/d` weights when inverse-distance weighting is enabled).
- KNN classification written from scratch in TypeScript. It finds nearest neighbors using two numeric features with uniform or inverse-distance (`1/d`) weighting threaded through predictions, decision regions, held-out CV evaluation, hyperparameter sweeps (with `Best CV: K = X` quick-pick and clickable `uniform / 1/d` weighting delta button), and classifier benchmarks; tallies their category labels with vote-share bars, draws neighbor connector lines, and shows the vote on the chart. Two distinct labeled synthetic examples are bundled.
- Decision tree classification (CART) written from scratch in TypeScript. It selects orthogonal feature thresholds minimizing Gini impurity up to configurable depth (1–4), draws bounded split lines on the chart, highlights the active query path and highest-gain (`Top gain`) split inside readable decision rules with path-length, depth profile (`splits/leaves` per level), total `Gini drop`, and active-leaf confidence chips, surfaces a possible overfitting badge when train accuracy exceeds CV accuracy by ≥15 pts, includes a `Best CV: depth = X` quick-pick button, exports IF–THEN pseudocode via `Copy rules` and the active query rule via `Copy path`, shows a proportional pure vs mixed leaf purity bar and Gini feature importance bars, and evaluates held-out cross-validation accuracy.
- Classification charts can overlay sampled decision regions for KNN, nearest centroid, Naive Bayes, and Decision Tree; the background uses each algorithm's actual prediction function.
- Prediction charts for KNN regression, Polynomial regression, KNN classification, nearest centroid, Naive Bayes, Decision Tree, and Logistic regression support direct click-to-query on the plot canvas as well as manual feature entry.
- Nearest centroid classification written from scratch in TypeScript. It computes the mean feature point for each class, then predicts the class of the nearest center. Dashed connector lines, class centers, query, decision margin / borderline notice, relative inverse-distance affinity bars, per-axis squared-distance contribution shares (`X% / Y% of d²`), a pairwise scaled class-center distance matrix (highlighting the closest pair) with `Copy centers` CSV export, and ranked per-class distance breakdown appear on and below the chart; it uses the same labeled examples and upload format as KNN classification.
- Gaussian Naive Bayes classification written from scratch in TypeScript. It computes class priors, feature means, and variances under a normal distribution model, then calculates normalized posterior probabilities via Bayes' theorem. Side-by-side Gaussian density bell curves (with toggleable class-mean `μ` lines), a learned parameters table (`μ ± σ`, prior, count, `Predicted` badge) with `Copy parameters` CSV export, 1D Fisher discriminant ratios, closest overlapping class-pair separability chips (`|Δμ| / pooled σ`), posterior Shannon entropy (bits), top-2 confidence margin, top-two posterior odds ratio (`Bayes factor`), equal-prior counterfactual (`LLR` / `Prior flipped` chip), a `Winner` badge, `Copy posterior` CSV export, and a `Log scores / Posterior %` contribution bar chart (with total log-score tooltip) explain each decision.
- A Naive Bayes evidence panel shows each class prior, the two feature log densities, and the resulting posterior probability.
- Paired Train vs held-out CV accuracy charts expose overfitting across `K` values (KNN Classification) and tree depths (Decision Tree); clicking any bar or chip switches the active setting.
- Side-by-side held-out CV benchmark tables compare all four local classifiers (`KNN`, `Nearest centroid`, `Naive Bayes`, `Decision tree`) and all regressors (`Linear OLS`, `Polynomial deg 2–3`, `KNN K=3, 5`) with `Best` badges, `Δ vs best` gaps, click-to-switch, and one-click `Copy CSV`.
- Export & sharing: JSON results download, RFC 4180 CSV export for point-level predictions/residuals/clusters/neighbors/pairwise matrices/depth profiles (including Logistic Regression's active decision threshold), one-click clipboard plain-text and Markdown experiment report exports, and print-friendly report styles that hide interactive controls.
- Shareable URL query state persists the active algorithm, example dataset, and key hyperparameters (`?algo=...&example=...&k|weight|depth|degree|alpha|eps|minPts|plr|pepochs|threshold=...`) with a one-click `Copy link` button and no storage of tokens or uploaded data.
- Categorized algorithm selectors (`Regression`, `Classification`, `Clustering`) with sidebar Prev/Next stepper buttons and `[` / `]` keyboard shortcuts, quick example dataset switcher pills, classifier error highlighting, KNN vote share bars, and a keyboard skip link improve discoverability and accessibility.
- A dataset profile panel summarizes feature means, medians, quartiles (`Q1 / Q3`), ranges, IQR, standard deviations, coefficient of variation (`CV`), skewness labels, excess kurtosis, duplicate `(X, Y)` coordinate counts, Tukey `1.5×IQR` outlier counts, flagged outlier coordinates, outlier-free Pearson correlation (`r w/o outliers` + `Δr`), Pearson correlation (`r` and `r²`), Spearman rank correlation (`ρ`), proportional class balance bar and chips, one-click `Copy stats` (including quartiles & clean `r`), collapsible X/Y histograms with `Count / Cumulative %` CDF mode and an `Auto / 6 / 10 / 14` bin selector, and a collapsible paginated (`10/25/50` rows/page, `First / Prev / Next / Last`), sortable (`aria-sort`), searchable point inspector table with filtered CSV export.
- A `Reset defaults` sidebar action restores hyperparameters, overlays, playback speed, and query inputs cleanly.
- A collapsible algorithm guide explains each algorithm's intuition, formula (with one-click `Copy formula` and `Copy Markdown`), strengths, and limitations.
- Dark/light theme toggle adapting the workspace and every ECharts canvas, persisted in `localStorage` with OS `prefers-color-scheme` fallback.
- Classification algorithms evaluate held-out performance using leave-one-out (or 10-fold for larger uploads) cross-validation and display Macro F1, a per-class Support / Precision / Recall / F1 table, and a confusion matrix with `Counts / Row %` toggle and `Copy matrix` CSV export.
- Playback supports keyboard shortcuts (`Space`, `←`/`→`, `Shift+←`/`→` for ±5 frames, `Home`/`End`, `R`), a `?` shortcuts help dialog, click-to-scrub on loss/log-loss/inertia curves, a dashed `95% gain` convergence marker on Linear Regression loss curves, milestone jump buttons (`Start`, `25%`, `50%`, `75%`, `End`, `95% gain`), keyboard-friendly step buttons, announced timeline values, and accessible chart descriptions.
- Three synthetic public examples: study hours and exam score, advertising spend and sales, and years of experience and salary. Their replay histories are generated by the backend trainer and bundled into the frontend.
- React/TypeScript workspace with Apache ECharts scatterplot, fitted line, synchronized loss chart and metrics, playback, speed control, scrubbing, and scroll/pinch zoom (`dataZoom`), `Reset view`, `Copy PNG` clipboard button, and dataset-scoped 2× `Save PNG` export buttons across all main scatter, regression, polynomial, cluster, and classification plots.
- A residual plot (with a **Scatter / Distribution** histogram toggle) shows actual minus predicted for every point at the selected regression epoch, color-coded for positive vs negative residuals, with `Within ±1 / ±2 SD` empirical-rule coverage chips and RMSE-relative hover ratios.
- An epoch-synchronized gradient descent explainer using the trainer's actual standardized parameters, loss, gradients, and learning rate.
- Admin regression runs can be compared with the preceding run on the same points (or the bundled example on the first run), with an overlaid loss curve and final metrics.
- Admin-only CSV/JSON upload, data preview, numeric feature and class label selection, training settings, login (with live backend reachability indicator), and logout.
- FastAPI endpoints for health, login, token verification, and protected training. Argon2 password hashes, 30-minute signed tokens, bounded requests, validation, limited concurrency, rate limits, and exact-origin CORS.

## Architecture

```text
Browser → Vercel React frontend → Render FastAPI backend → CPU training
       ↳ bundled regression and cluster snapshots, local KNN, nearest centroid, and Naive Bayes queries (no API needed for public exploration)
```

The backend is stateless. Uploaded files are parsed in the browser and only selected numeric `(x, y)` pairs are sent to the API for Linear Regression or K-Means. Neither server nor browser stores a dataset or token persistently. KNN and nearest centroid queries run in the browser and do not send uploaded points to the API. No pretrained model is needed.

## Requirements

- Node.js 20.19+ or 22.12+
- Python 3.11+
- npm

## Local setup

### Backend

From `backend/`:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python scripts\create_password_hash.py
.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Create `backend/.env` from `backend/.env.example`. Paste the generated **hash** into `ADMIN_PASSWORD_HASH` and the generated random value into `JWT_SECRET`. These are different values. Keep `.env` private; it is ignored by Git. Set `ALLOWED_ORIGINS` to the exact frontend origins that will call the API.

```powershell
.venv\Scripts\python -m uvicorn app.main:app --reload --env-file .env --port 8000
```

Check `http://localhost:8000/api/health` for `{"status":"ok"}`. The interactive API docs are disabled because this API is intentionally small.

### Frontend

From `frontend/`:

```powershell
npm ci
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173`. The sample replay works even when the backend is off. For admin login and training, start the backend too. A sleeping backend can take time to respond; the UI shows a wake-up message after eight seconds and allows a 90-second request.

## Data format

CSV:

```csv
hours,score
1,25
2,35
3,48
4,62
5,75
```

JSON:

```json
[{"hours":1,"score":25},{"hours":2,"score":35},{"hours":3,"score":48}]
```

Files must be at most 5 MB and contain at most 5,000 rows. The selected numeric values must be finite and within ±1e12. Linear Regression requires varying X values; K-Means requires at least K distinct points; KNN Regression requires at least K usable pairs. Invalid or missing rows are excluded and counted in the UI. The API repeats validation for backend training.

For **KNN Classification**, **Nearest Centroid Classification**, or **Naive Bayes Classification**, provide two numeric feature columns and a third categorical label column. For example:

```csv
petal_length,petal_width,species
1.4,0.2,Setosa
1.6,0.3,Setosa
4.0,1.2,Versicolor
4.4,1.4,Versicolor
```

KNN classification needs at least K usable labeled rows; nearest centroid and Naive Bayes need at least two. Both need two distinct feature pairs and two to eight distinct classes. Labels may be text or numeric codes and must be at most 60 characters. The X feature, Y feature, and class label must be three different columns. Extra columns are ignored after selection.

## How the learning animation works

For standardized coordinates, the model predicts `ŷ = mx + b`. Each epoch computes `MSE = Σ(ŷ−y)²/n`, `dm = 2Σ((ŷ−y)x)/n`, and `db = 2Σ(ŷ−y)/n`, then subtracts the learning-rate-scaled gradients from `m` and `b`. The trainer records actual states at epoch 0, the final epoch, and evenly spaced epochs between them. For display it converts the coefficients to original units:

```text
display slope     = normalized slope × y scale / x scale
display intercept = y mean + normalized intercept × y scale − display slope × x mean
```

The displayed line, equation, MSE, MAE, R², current epoch, and highlighted loss point all use the **same selected snapshot**. The chart may visually transition between states, but the underlying values are actual trained states. R² is shown as undefined for a constant target.

To regenerate bundled public histories after changing the algorithm or examples:

```powershell
cd backend
.venv\Scripts\python -m scripts.generate_examples
```

Commit the updated `frontend/src/data/examples.json` with the code change.
The same command also regenerates `frontend/src/data/cluster_examples.json` and `frontend/src/data/logistic_examples.json`.

## Other algorithms

- **Logistic regression:** Trains a binary linear boundary via batch gradient descent minimizing binary cross-entropy log loss using standardized X and Y features. The timeline animates the 50% probability boundary (`w₁x + w₂y + b = 0`), log loss curve, training accuracy, and interactive query probabilities. Training uses the protected `/api/logistic/train` route.

- **K-Means:** Select 2–5 clusters and at most 10, 20, or 30 iterations. Each iteration assigns every point to the nearest center in scaled X/Y coordinates and then moves each center to its assigned points' mean. The timeline shows actual centers, assignments, and inertia. Training uses the protected `/api/kmeans/train` route and shares the existing request, rate, and concurrency limits.
- **KNN regression:** Choose K from 1, 3, 5, 7, or 9, then enter X. The prediction is the arithmetic mean of the selected neighbors' Y values. Equal-distance ties use dataset order. It has no fitted coefficients or training timeline; queries run in the browser.
- **KNN classification:** Choose K from 1, 3, 5, 7, or 9, then enter values for both numeric features. Distances are Euclidean after dividing each feature by its range in the selected data. The majority class wins; a tied vote goes to the class of the closest tied neighbor. The chart shows the class colors, selected neighbors, and predicted point. It has no training timeline or backend request.
- **Nearest centroid classification:** Each class center is the mean X/Y point of its labeled examples. Enter both numeric features; the closest class center wins. Distances divide each feature by its range in the selected data, and an exact tie goes to the class first seen in the dataset. Diamonds mark centers and a triangle marks the query. It has no K setting, training timeline, or backend request.
- **Naive Bayes classification:** Fits Gaussian normal distributions (mean and variance with variance smoothing) and prior probabilities for each class across both features. When a query point is provided, it applies Bayes' theorem to calculate exact normalized posterior probabilities and predicts the class with maximum posterior probability. Diamonds mark class means and a triangle marks the query. It has no training timeline or backend request.
- **Decision tree classification:** Fits a CART classifier from scratch using weighted Gini impurity with configurable max depth (1–4). Orthogonal dashed split lines visualize nested partitions, and the rules panel shows every threshold, Gini gain, leaf purity, and query path. It runs locally in the browser with no backend request.

## Tests and checks

```powershell
cd backend
.venv\Scripts\python -m pytest -q
cd ..\frontend
npm ci
npm run build
npm run lint
npm test
# With both local servers running and a disposable local test password:
$env:ML_LAB_TEST_PASSWORD = "your-local-test-password"
npm run test:e2e
```

The browser smoke tests use an installed Google Chrome and require both local servers. The test password is a disposable local credential.

The backend tests cover regression math, K-Means grouping and snapshots, authentication, authorization, invalid input, request size, and rate limiting. Frontend tests cover parsing, both KNN prediction types, and nearest centroid classification. The frontend build runs TypeScript checks. Browser-level checks cover public replay, predictions, admin login, upload, training, and mobile layout.

## Deployment preparation

Deployment is intentionally left to the project owner.

### Vercel

- Import this repository and set **Root Directory** to `frontend`.
- Build command: `npm run build`; output directory: `dist`.
- Set `VITE_API_BASE_URL` to the HTTPS URL of the Render service, with no trailing slash.
- The public frontend contains no password, hash, or signing secret.

### Render

- Create a Python Web Service from this repository with **Root Directory** `backend`.
- Build command: `pip install -r requirements.txt`.
- Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
- Health check path: `/api/health`.
- Set `ADMIN_PASSWORD_HASH` to the output of `python scripts/create_password_hash.py`.
- Set `JWT_SECRET` to a separate random secret of at least 32 characters, for example from `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
- Set `ALLOWED_ORIGINS` to the exact Vercel production origin and any explicit local development origins, separated by commas. Do not use `*` or a trailing path.

The owner plans to handle Render availability monitoring with Uptime Robot. No keep-alive ping is built into the app. The public replay is independent of backend availability.

## Security and limitations

The admin token remains in React memory and is lost on refresh. It expires after about 30 minutes. Logout discards it immediately in the browser; tokens already issued are not centrally revoked because there is no database. In-memory rate limits reset when Render restarts and are not a substitute for edge-level abuse protection. This app is designed for a single admin and small demonstration workloads. It does not provide a public training API, multi-user accounts, nested JSON mapping, or persistent file storage. All seven example datasets are synthetic and should not be interpreted as real study, sales, salary, flower, fruit, or customer evidence.

The code separates the trainers, API, dataset parser, and charts so each algorithm has its own validated result and visualization. The original Version 1 specification limited the app to Linear Regression; this was expanded at the owner's request.
