import { useEffect, useMemo, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  Activity,
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  CircleHelp,
  Clock3,
  CloudUpload,
  Copy,
  Download,
  FileSpreadsheet,
  FileText,
  Link2,
  LockKeyhole,
  LogOut,
  Eye,
  EyeOff,
  Moon,
  Pause,
  Play,
  Printer,
  RotateCcw,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { ApiError, checkHealth, login, train, trainKMeans, trainLogistic } from "./lib/api";
import { numeric, parseDataset, selectedLabeledPoints, selectedPoints, validateClassificationSelection, validateSelection } from "./lib/dataset";
import { evaluateKnnRegression, predictKnn, sweepKnnRegression } from "./lib/knn";
import { classifyKnn, type KnnWeighting } from "./lib/knn-classification";
import { centroidDistanceMatrix, classifyCentroid, fitCentroids } from "./lib/nearest-centroid";
import { classifyNaiveBayes, fitNaiveBayes, predictNaiveBayes } from "./lib/naive-bayes";
import { computeBrierScore, computeRocCurve, describeAuc, findBestF1Threshold, findBestYoudenThreshold, logisticConfusionMetrics, logisticDecisionRegions, predictLogistic, sigmoid, sweepLogisticThresholds } from "./lib/logistic";
import { collectTreeLeaves, featureImportance, fitDecisionTree, formatTreeRules, predictDecisionTree, summarizeDepthProfile, summarizeLeafPurity, summarizeTree, traceTreePath } from "./lib/decision-tree";
import { LossChart, RegressionChart, ResidualChart } from "./components/Charts";
import { ClassificationChart, ClusterChart, KnnChart, LogisticChart } from "./components/AlgorithmCharts";
import { TreeRules } from "./components/TreeRules";
import { BayesDensityCharts } from "./components/BayesDensityCharts";
import { BayesContributionChart } from "./components/BayesContributionChart";
import { HistogramCharts } from "./components/HistogramCharts";
import { DataTablePanel } from "./components/DataTablePanel";
import { SigmoidChart } from "./components/SigmoidChart";
import { RocChart, ThresholdCurveChart } from "./components/RocChart";
import { HyperparameterChart, KnnSweepChart, PolynomialSweepChart } from "./components/HyperparameterChart";
import { LossLandscapeChart } from "./components/LossLandscapeChart";
import { ElbowChart } from "./components/ElbowChart";
import { SilhouettePlot } from "./components/SilhouettePlot";
import { PolynomialChart } from "./components/PolynomialChart";
import { adjustedR2, diagnosePolynomialFit, fitPolynomial, formatPolynomialEquation, predictPolynomial, sweepPolynomialDegrees } from "./lib/polynomial";
import { DbscanChart, KDistanceChart } from "./components/DbscanChart";
import { computeKDistances, runDbscan, suggestDbscanEps, summarizeDbscanClusters } from "./lib/dbscan";
import { perceptronConfusionMetrics, perceptronGeometricMargin, trainPerceptron } from "./lib/perceptron";
import { ThemeContext } from "./components/ThemeContext";
import { loadInitialTheme, nextTheme, saveTheme, type Theme } from "./lib/theme";
import { buildUrlSearch, readUrlState } from "./lib/url-state";
import { describeR2, summarizeConvergence } from "./lib/convergence";
import { algorithmGuides } from "./lib/algorithm-guides";
import { computeKMeansElbow, suggestElbowK } from "./lib/kmeans-elbow";
import { classificationColors, clusterColors } from "./lib/chartColors";
import { computeCentroidDrifts, computeSilhouette, kmeansCentroidMatrix, kmeansVarianceBreakdown, summarizeClusters } from "./lib/cluster-stats";
import { centroidPathLengths } from "./lib/centroid-paths";
import { decisionRegions } from "./lib/decision-regions";
import { bayesBreakdown, closestOverlappingPairs, fisherSeparation, posteriorUncertainty, priorImpactSummary, topTwoBayesFactor } from "./lib/bayes-breakdown";
import { correlationWithoutOutliers, describeCorrelation, describeSkewness, findTukeyOutliers, summarizeDataset } from "./lib/dataset-stats";
import { evaluateClassifier, findMisclassifiedPoints, sweepHyperparameter } from "./lib/classifier-eval";
import { compareClassifiers, compareRegressors } from "./lib/compare-models";
import { formatQueryCoordinate, nearestSnapshotIndex } from "./lib/chart-query";
import { formatExperimentMarkdown, formatExperimentSummary, serializeCsv } from "./lib/export-utils";
import { diagnosticsFromErrors, residualDiagnostics, topResiduals } from "./lib/residuals";
import { algorithmShortcutDelta, playbackShortcutAction, shouldIgnorePlaybackKey } from "./lib/playback-shortcuts";
import { computeLeverageSummary, computeOlsInference, computeScalingStats } from "./lib/ols";
import { Button } from "./components/ui/button";
import examplesJson from "./data/examples.json";
import clusterExamplesJson from "./data/cluster_examples.json";
import classificationExamplesJson from "./data/classification_examples.json";
import logisticExamplesJson from "./data/logistic_examples.json";
import type { ClassificationExample, ClusterExample, ClusterTraining, Dataset, Example, LabeledPoint, LogisticExample, LogisticTraining, Point, Training } from "./types";
import "./App.css";

const examples = examplesJson as Example[];
const clusterExamples = clusterExamplesJson as ClusterExample[];
const classificationExamples = classificationExamplesJson as ClassificationExample[];
const logisticExamples = logisticExamplesJson as LogisticExample[];
type Algorithm = "linear" | "polynomial" | "logistic" | "perceptron" | "kmeans" | "dbscan" | "knn" | "knn-class" | "centroid" | "naive-bayes" | "decision-tree";
const algorithmNames: Record<Algorithm, string> = {
  linear: "Linear regression", polynomial: "Polynomial regression", logistic: "Logistic regression", perceptron: "Perceptron", kmeans: "K-Means clustering", dbscan: "DBSCAN clustering", knn: "KNN regression", "knn-class": "KNN classification", centroid: "Nearest centroid", "naive-bayes": "Naive Bayes", "decision-tree": "Decision tree",
};
const format = (value: number | null, digits = 2) =>
  value === null
    ? "Not defined"
    : new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(
        value,
      );
const equation = (slope: number, intercept: number) =>
  `y = ${format(slope, 3)}x ${intercept < 0 ? "−" : "+"} ${format(Math.abs(intercept), 3)}`;
const formatOptimizer = (value: number) =>
  Math.abs(value) < 1e-10 ? "≈ 0" : Math.abs(value) < 1e-4 ? value.toExponential(2) : format(value, 4);

function App() {
  const initialUrl = useMemo(
    () => (typeof window === "undefined"
      ? {}
      : readUrlState(window.location.search, Object.keys(algorithmNames))),
    [],
  );
  const [algorithm, setAlgorithm] = useState<Algorithm>((initialUrl.algorithm as Algorithm) ?? "linear");
  const [exampleId, setExampleId] = useState(initialUrl.exampleId ?? examples[0].id);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [loginOpen, setLoginOpen] = useState(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline" | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loginBusy, setLoginBusy] = useState(false);
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [error, setError] = useState("");
  const [loginError, setLoginError] = useState("");
  const [slow, setSlow] = useState(false);
  const [learningRate, setLearningRate] = useState(0.05);
  const [epochs, setEpochs] = useState(500);
  const [logisticLearningRate, setLogisticLearningRate] = useState(0.25);
  const [logisticEpochs, setLogisticEpochs] = useState(300);
  const [clusters, setClusters] = useState(3);
  const [maxIterations, setMaxIterations] = useState(20);
  const [neighbors, setNeighbors] = useState(initialUrl.k ?? 3);
  const [knnWeighting, setKnnWeighting] = useState<KnnWeighting>(initialUrl.weight ?? "uniform");
  const [treeDepth, setTreeDepth] = useState(initialUrl.depth ?? 3);
  const [polyDegree, setPolyDegree] = useState(initialUrl.degree ?? 2);
  const [polyAlpha, setPolyAlpha] = useState(initialUrl.alpha ?? 0);
  const [dbscanEps, setDbscanEps] = useState(initialUrl.eps ?? 0.35);
  const [dbscanMinPts, setDbscanMinPts] = useState(initialUrl.minPts ?? 3);
  const [perceptronLr, setPerceptronLr] = useState(initialUrl.plr ?? 0.2);
  const [perceptronMaxEpochs, setPerceptronMaxEpochs] = useState(initialUrl.pepochs ?? 40);
  const [linearInput, setLinearInput] = useState("");
  const [knnInput, setKnnInput] = useState("");
  const [classInputX, setClassInputX] = useState("");
  const [classInputY, setClassInputY] = useState("");
  const [customTraining, setCustomTraining] = useState<Training | null>(null);
  const [comparisonTraining, setComparisonTraining] = useState<{ training: Training; label: string } | null>(null);
  const [customClusterTraining, setCustomClusterTraining] = useState<ClusterTraining | null>(null);
  const [customLogisticTraining, setCustomLogisticTraining] = useState<LogisticTraining | null>(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [dragging, setDragging] = useState(false);
  const [showDecisionRegions, setShowDecisionRegions] = useState(true);
  const [showResiduals, setShowResiduals] = useState(true);
  const [showErrorBand, setShowErrorBand] = useState(false);
  const [showMisclassified, setShowMisclassified] = useState(false);
  const [showOutliers, setShowOutliers] = useState(false);
  const [showOlsReference, setShowOlsReference] = useState(false);
  const [showKnnCurve, setShowKnnCurve] = useState(true);
  const [logisticCurveMode, setLogisticCurveMode] = useState<"loss" | "accuracy">("loss");
  const [logisticDiagnosticView, setLogisticDiagnosticView] = useState<"roc" | "threshold">("roc");
  const [perceptronCurveMode, setPerceptronCurveMode] = useState<"mistakes" | "accuracy">("mistakes");
  const [lossLogScale, setLossLogScale] = useState(false);
  const [logisticLossLogScale, setLogisticLossLogScale] = useState(false);
  const [inertiaLogScale, setInertiaLogScale] = useState(false);
  const [elbowMetric, setElbowMetric] = useState<"inertia" | "silhouette">("inertia");
  const [logisticThreshold, setLogisticThreshold] = useState(initialUrl.threshold ?? 0.5);
  const [copiedSummary, setCopiedSummary] = useState(false);
  const [copiedMarkdown, setCopiedMarkdown] = useState(false);
  const [copiedLink, setCopiedLink] = useState(false);
  const [copiedRules, setCopiedRules] = useState(false);
  const [copiedTreePath, setCopiedTreePath] = useState(false);
  const [copiedLeaves, setCopiedLeaves] = useState(false);
  const [copiedDepthCsv, setCopiedDepthCsv] = useState(false);
  const [copiedShortcuts, setCopiedShortcuts] = useState(false);
  const [copiedEquation, setCopiedEquation] = useState(false);
  const [copiedOlsEq, setCopiedOlsEq] = useState(false);
  const [copiedPrediction, setCopiedPrediction] = useState<"linear" | "polynomial" | null>(null);
  const [copiedNeighbors, setCopiedNeighbors] = useState<"reg" | "clf" | null>(null);
  const [copiedPolyCoeffs, setCopiedPolyCoeffs] = useState(false);
  const [copiedBoundary, setCopiedBoundary] = useState(false);
  const [copiedClusters, setCopiedClusters] = useState(false);
  const [copiedElbow, setCopiedElbow] = useState(false);
  const [copiedKDist, setCopiedKDist] = useState(false);
  const [copiedFormula, setCopiedFormula] = useState(false);
  const [copiedGuideMd, setCopiedGuideMd] = useState(false);
  const [copiedBenchmark, setCopiedBenchmark] = useState<"clf" | "reg" | null>(null);
  const [copiedStats, setCopiedStats] = useState(false);
  const [copiedBayesParams, setCopiedBayesParams] = useState(false);
  const [copiedBayesPosterior, setCopiedBayesPosterior] = useState(false);
  const [copiedCentroids, setCopiedCentroids] = useState(false);
  const [copiedPairwise, setCopiedPairwise] = useState<"centroid" | "kmeans" | null>(null);
  const [copiedCentroidDists, setCopiedCentroidDists] = useState(false);
  const [copiedMatrix, setCopiedMatrix] = useState(false);
  const [copiedBinaryMatrix, setCopiedBinaryMatrix] = useState<"logistic" | "perceptron" | null>(null);
  const [copiedRoc, setCopiedRoc] = useState(false);
  const [copiedCurve, setCopiedCurve] = useState<"linear" | "logistic" | "perceptron" | "kmeans" | null>(null);
  const [copiedResiduals, setCopiedResiduals] = useState<"linear" | "polynomial" | null>(null);
  const [matrixMode, setMatrixMode] = useState<"counts" | "percent">("counts");
  const [theme, setTheme] = useState<Theme>(() => loadInitialTheme());
  const fileRef = useRef<HTMLInputElement>(null);
  const runGeneration = useRef(0);
  const linearExample = examples.find((item) => item.id === exampleId) ?? examples[0];
  const clusterExample = clusterExamples.find((item) => item.id === exampleId) ?? clusterExamples[0];
  const classificationExample = classificationExamples.find((item) => item.id === exampleId) ?? classificationExamples[0];
  const logisticExample = logisticExamples.find((item) => item.id === exampleId) ?? logisticExamples[0];
  const isClassification = algorithm === "knn-class" || algorithm === "centroid" || algorithm === "naive-bayes" || algorithm === "decision-tree";
  const usesLabeledData = isClassification || algorithm === "logistic" || algorithm === "perceptron";
  const example = algorithm === "kmeans" || algorithm === "dbscan" ? clusterExample : algorithm === "logistic" || algorithm === "perceptron" ? logisticExample : isClassification ? classificationExample : linearExample;
  const activeExamples = algorithm === "kmeans" || algorithm === "dbscan" ? clusterExamples : algorithm === "logistic" || algorithm === "perceptron" ? logisticExamples : isClassification ? classificationExamples : examples;
  const classPoints: LabeledPoint[] = useMemo(
    () => dataset ? selectedLabeledPoints(dataset).points :
      (algorithm === "logistic" || algorithm === "perceptron" ? logisticExample : classificationExample).points.map(([x, y, label]) => ({ x, y, label })),
    [dataset, algorithm, logisticExample, classificationExample],
  );
  const points: Point[] = useMemo(
    () =>
      usesLabeledData ? classPoints.map(({ x, y }) => ({ x, y })) : dataset
        ? selectedPoints(dataset).points
        : example.points.map(([x, y]) => ({ x, y })),
    [usesLabeledData, classPoints, dataset, example],
  );
  const selectionError = dataset ? usesLabeledData
    ? (() => {
        const baseError = validateClassificationSelection(dataset, algorithm === "knn-class" ? neighbors : 2);
        if (baseError) return baseError;
        if ((algorithm === "logistic" || algorithm === "perceptron") && new Set(classPoints.map((point) => point.label)).size !== 2)
          return `${algorithmNames[algorithm]} requires exactly two distinct classes.`;
        return null;
      })()
    : validateSelection(dataset, algorithm === "polynomial" ? "linear" : algorithm === "dbscan" ? "kmeans" : algorithm, algorithm === "kmeans" ? clusters : algorithm === "dbscan" ? 2 : neighbors) : null;
  const training: Training | null = algorithm === "linear" ? (dataset
    ? customTraining
    : (customTraining ?? linearExample.training)) : null;
  const clusterTraining: ClusterTraining | null = algorithm === "kmeans" ? (dataset
    ? customClusterTraining
    : (customClusterTraining ?? clusterExample.training)) : null;
  const logisticTraining: LogisticTraining | null = algorithm === "logistic" ? (dataset
    ? customLogisticTraining
    : (customLogisticTraining ?? logisticExample.training)) : null;
  const perceptronTraining = useMemo(
    () => (algorithm === "perceptron" && !selectionError ? trainPerceptron(classPoints, perceptronLr, perceptronMaxEpochs) : null),
    [algorithm, selectionError, classPoints, perceptronLr, perceptronMaxEpochs],
  );
  const playback = algorithm === "kmeans" ? clusterTraining : algorithm === "logistic" ? logisticTraining : algorithm === "perceptron" ? perceptronTraining : training;
  const snapshot = training?.snapshots[index] ?? null;
  const clusterSnapshot = clusterTraining?.snapshots[index] ?? null;
  const logisticSnapshot = logisticTraining?.snapshots[index] ?? null;
  const perceptronSnapshot = perceptronTraining?.snapshots[Math.min(index, Math.max(0, (perceptronTraining?.snapshots.length ?? 1) - 1))] ?? null;
  const clusterStats = useMemo(() => clusterSnapshot ? summarizeClusters(points, clusterSnapshot) : [], [points, clusterSnapshot]);
  const centroidDrifts = useMemo(
    () => (clusterTraining?.snapshots.length && clusterSnapshot
      ? computeCentroidDrifts(points, clusterTraining.snapshots[0], clusterSnapshot)
      : []),
    [points, clusterTraining, clusterSnapshot],
  );
  const centroidTotalPaths = useMemo(
    () => (clusterTraining?.snapshots.length && clusterSnapshot
      ? centroidPathLengths(points, clusterTraining.snapshots, clusterSnapshot.iteration)
      : []),
    [points, clusterTraining, clusterSnapshot],
  );
  const silhouette = useMemo(() => clusterSnapshot ? computeSilhouette(points, clusterSnapshot) : null, [points, clusterSnapshot]);
  const kmeansElbow = useMemo(
    () => (algorithm === "kmeans" && !selectionError ? computeKMeansElbow(points, [2, 3, 4, 5]) : []),
    [algorithm, selectionError, points],
  );
  const dbscanResult = useMemo(
    () => (algorithm === "dbscan" && !selectionError ? runDbscan(points, dbscanEps, dbscanMinPts) : null),
    [algorithm, selectionError, points, dbscanEps, dbscanMinPts],
  );
  const dbscanKDistances = useMemo(
    () => (algorithm === "dbscan" && !selectionError ? computeKDistances(points, dbscanMinPts) : []),
    [algorithm, selectionError, points, dbscanMinPts],
  );
  const dbscanSuggestedEps = useMemo(() => suggestDbscanEps(dbscanKDistances), [dbscanKDistances]);
  const dbscanSilhouette = useMemo(() => {
    if (algorithm !== "dbscan" || !dbscanResult || dbscanResult.clusterCount < 2) return null;
    const clusteredPts: Point[] = [];
    const clusteredAssignments: number[] = [];
    for (let i = 0; i < points.length; i += 1) {
      if (dbscanResult.labels[i] >= 0) {
        clusteredPts.push(points[i]);
        clusteredAssignments.push(dbscanResult.labels[i]);
      }
    }
    if (clusteredPts.length < 3) return null;
    return computeSilhouette(clusteredPts, {
      iteration: 0,
      centroids: Array.from({ length: dbscanResult.clusterCount }, () => [0, 0]),
      assignments: clusteredAssignments,
      inertia: 0,
    });
  }, [algorithm, dbscanResult, points]);
  const xLabel = dataset?.xColumn ?? example.xLabel;
  const yLabel = dataset?.yColumn ?? example.yLabel;
  const excluded = dataset ? usesLabeledData ? selectedLabeledPoints(dataset).excluded : selectedPoints(dataset).excluded : 0;
  const linearX = numeric(linearInput);
  const linearPrediction = training && linearX !== null
    ? training.final_slope * linearX + training.final_intercept : null;
  const knnX = numeric(knnInput);
  const knnResult = algorithm === "knn" && !selectionError && knnX !== null && points.length >= neighbors
    ? predictKnn(points, knnX, neighbors, knnWeighting) : null;
  const polyModel = useMemo(
    () => (algorithm === "polynomial" && !selectionError ? fitPolynomial(points, polyDegree, polyAlpha) : null),
    [algorithm, selectionError, points, polyDegree, polyAlpha],
  );
  const polySweep = useMemo(
    () => (algorithm === "polynomial" && !selectionError ? sweepPolynomialDegrees(points, [1, 2, 3, 4], polyAlpha) : []),
    [algorithm, selectionError, points, polyAlpha],
  );
  const polyPrediction = polyModel && linearX !== null ? predictPolynomial(polyModel, linearX) : null;
  const polyResiduals = useMemo(
    () => (polyModel
      ? points.map((p) => {
          const predicted = predictPolynomial(polyModel, p.x);
          return { x: p.x, actual: p.y, predicted, error: p.y - predicted };
        })
      : []),
    [polyModel, points],
  );
  const polyTopErrors = useMemo(() => {
    if (!polyResiduals.length) return [];
    const totalSq = polyResiduals.reduce((acc, r) => acc + r.error * r.error, 0);
    return polyResiduals
      .map((r, idx) => ({ ...r, idx, share: totalSq > 0 ? (r.error * r.error) / totalSq : 0 }))
      .sort((a, b) => Math.abs(b.error) - Math.abs(a.error))
      .slice(0, 5);
  }, [polyResiduals]);
  const knnEval = useMemo(
    () => (algorithm === "knn" && !selectionError ? evaluateKnnRegression(points, neighbors, knnWeighting) : null),
    [algorithm, selectionError, points, neighbors, knnWeighting],
  );
  const knnAltEval = useMemo(
    () => (algorithm === "knn" && !selectionError
      ? evaluateKnnRegression(points, neighbors, knnWeighting === "uniform" ? "distance" : "uniform")
      : null),
    [algorithm, selectionError, points, neighbors, knnWeighting],
  );
  const knnSweep = useMemo(
    () => (algorithm === "knn" && !selectionError ? sweepKnnRegression(points, [1, 3, 5, 7, 9], knnWeighting) : null),
    [algorithm, selectionError, points, knnWeighting],
  );
  const classX = numeric(classInputX);
  const classY = numeric(classInputY);
  const classQuery = classX !== null && classY !== null ? { x: classX, y: classY } : null;
  const classResult = algorithm === "knn-class" && !selectionError && classQuery && classPoints.length >= neighbors
    ? classifyKnn(classPoints, classQuery, neighbors, knnWeighting) : null;
  const classes = useMemo(() => [...new Set(classPoints.map((point) => point.label))], [classPoints]);
  const displayClasses = algorithm === "logistic" && logisticTraining ? logisticTraining.classes
    : algorithm === "perceptron" && perceptronTraining ? perceptronTraining.classes
      : classes.slice(0, 8);
  const treeParam = algorithm === "decision-tree" ? treeDepth : neighbors;
  const regions = useMemo(() => isClassification && showDecisionRegions && !selectionError
    ? decisionRegions(classPoints, classes, algorithm as "knn-class" | "centroid" | "naive-bayes" | "decision-tree", treeParam, knnWeighting)
    : algorithm === "logistic" && showDecisionRegions && !selectionError && logisticSnapshot
      ? logisticDecisionRegions(classPoints, logisticSnapshot, logisticThreshold)
      : algorithm === "perceptron" && showDecisionRegions && !selectionError && perceptronSnapshot
        ? logisticDecisionRegions(classPoints, perceptronSnapshot)
        : null, [isClassification, showDecisionRegions, selectionError, classPoints, classes, algorithm, treeParam, knnWeighting, logisticSnapshot, logisticThreshold, perceptronSnapshot]);
  const naiveBayesModel = useMemo(
    () => (algorithm === "naive-bayes" && !selectionError && classPoints.length >= 2 ? fitNaiveBayes(classPoints) : null),
    [algorithm, selectionError, classPoints],
  );
  const centroids = algorithm === "centroid" && !selectionError ? fitCentroids(classPoints)
    : naiveBayesModel ? naiveBayesModel.centroids : [];
  const decisionTree = useMemo(
    () => (algorithm === "decision-tree" && !selectionError ? fitDecisionTree(classPoints, treeDepth) : null),
    [algorithm, selectionError, classPoints, treeDepth],
  );
  const treeSummary = useMemo(() => (decisionTree ? summarizeTree(decisionTree) : null), [decisionTree]);
  const treeImportance = useMemo(() => (decisionTree ? featureImportance(decisionTree) : null), [decisionTree]);
  const activeTreeDirections = decisionTree && algorithm === "decision-tree" && !selectionError && classQuery
    ? traceTreePath(decisionTree, classQuery)
    : undefined;
  const centroidResult = algorithm === "centroid" && !selectionError && classQuery
    ? classifyCentroid(classPoints, classQuery) : null;
  const naiveBayesResult = algorithm === "naive-bayes" && !selectionError && classQuery
    ? classifyNaiveBayes(classPoints, classQuery) : null;
  const treeResult = algorithm === "decision-tree" && !selectionError && decisionTree && classQuery
    ? predictDecisionTree(decisionTree, classQuery) : null;
  const logisticPrediction = algorithm === "logistic" && !selectionError && logisticSnapshot && classQuery && displayClasses.length === 2
    ? predictLogistic(logisticSnapshot, classQuery, [displayClasses[0], displayClasses[1]], logisticThreshold) : null;
  const perceptronPrediction = algorithm === "perceptron" && !selectionError && perceptronSnapshot && classQuery && displayClasses.length === 2
    ? (() => {
        const score = perceptronSnapshot.w1 * classQuery.x + perceptronSnapshot.w2 * classQuery.y + perceptronSnapshot.bias;
        return { score, prediction: score >= 0 ? displayClasses[1] : displayClasses[0] };
      })()
    : null;
  const misclassifiedPoints = useMemo(() => {
    if (selectionError || !usesLabeledData || classPoints.length === 0) return [];
    if (algorithm === "perceptron" && perceptronSnapshot && displayClasses.length === 2) {
      return findMisclassifiedPoints(classPoints, (pt) =>
        perceptronSnapshot.w1 * pt.x + perceptronSnapshot.w2 * pt.y + perceptronSnapshot.bias >= 0
          ? displayClasses[1]
          : displayClasses[0],
      );
    }
    if (algorithm === "logistic" && logisticSnapshot && displayClasses.length === 2) {
      return findMisclassifiedPoints(classPoints, (pt) =>
        sigmoid(logisticSnapshot.w1 * pt.x + logisticSnapshot.w2 * pt.y + logisticSnapshot.bias) >= logisticThreshold
          ? displayClasses[1]
          : displayClasses[0],
      );
    }
    if (algorithm === "decision-tree" && decisionTree) {
      return findMisclassifiedPoints(classPoints, (pt) => predictDecisionTree(decisionTree, pt).prediction);
    }
    if (algorithm === "naive-bayes" && naiveBayesModel) {
      return findMisclassifiedPoints(classPoints, (pt) => predictNaiveBayes(naiveBayesModel, pt).prediction);
    }
    if (algorithm === "centroid" && classPoints.length >= 2) {
      return findMisclassifiedPoints(classPoints, (pt) => classifyCentroid(classPoints, pt).prediction);
    }
    if (algorithm === "knn-class" && classPoints.length >= neighbors) {
      return findMisclassifiedPoints(classPoints, (pt) => classifyKnn(classPoints, pt, neighbors, knnWeighting).prediction);
    }
    return [];
  }, [selectionError, usesLabeledData, classPoints, algorithm, perceptronSnapshot, logisticSnapshot, displayClasses, logisticThreshold, decisionTree, naiveBayesModel, neighbors, knnWeighting]);
  const logisticEval = useMemo(
    () => (algorithm === "logistic" && !selectionError && logisticSnapshot && displayClasses.length === 2
      ? logisticConfusionMetrics(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]], logisticThreshold)
      : null),
    [algorithm, selectionError, logisticSnapshot, classPoints, displayClasses, logisticThreshold],
  );
  const perceptronEval = useMemo(
    () => (algorithm === "perceptron" && !selectionError && perceptronSnapshot && displayClasses.length === 2
      ? perceptronConfusionMetrics(perceptronSnapshot, classPoints, [displayClasses[0], displayClasses[1]])
      : null),
    [algorithm, selectionError, perceptronSnapshot, classPoints, displayClasses],
  );
  const logisticRoc = useMemo(
    () => (algorithm === "logistic" && !selectionError && logisticSnapshot && displayClasses.length === 2
      ? computeRocCurve(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]], logisticThreshold)
      : null),
    [algorithm, selectionError, logisticSnapshot, classPoints, displayClasses, logisticThreshold],
  );
  const linearMilestones = useMemo(() => {
    if (algorithm !== "linear" || !training) return [];
    const snaps = training.snapshots;
    if (snaps.length < 2) return [];
    const idxs = [...new Set([0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (snaps.length - 1))))];
    return idxs.map((snapIdx) => ({ snapIdx, snap: snaps[snapIdx] }));
  }, [algorithm, training]);
  const perceptronMilestones = useMemo(() => {
    if (algorithm !== "perceptron" || !perceptronTraining || displayClasses.length !== 2) return [];
    const snaps = perceptronTraining.snapshots;
    if (snaps.length < 2) return [];
    const idxs = [...new Set([0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (snaps.length - 1))))];
    return idxs.map((snapIdx) => {
      const snap = snaps[snapIdx];
      const conf = perceptronConfusionMetrics(snap, classPoints, [displayClasses[0], displayClasses[1]]);
      return {
        snapIdx,
        epoch: snap.epoch,
        mistakes: snap.mistakes,
        accuracy: snap.accuracy,
        f1: conf.f1,
        norm: Math.hypot(snap.normalized_w1, snap.normalized_w2),
      };
    });
  }, [algorithm, perceptronTraining, displayClasses, classPoints]);
  const logisticMilestones = useMemo(() => {
    if (algorithm !== "logistic" || !logisticTraining || displayClasses.length !== 2) return [];
    const snaps = logisticTraining.snapshots;
    if (snaps.length < 2) return [];
    const idxs = [...new Set([0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * (snaps.length - 1))))];
    return idxs.map((snapIdx) => {
      const snap = snaps[snapIdx];
      const conf = logisticConfusionMetrics(snap, classPoints, [displayClasses[0], displayClasses[1]], logisticThreshold);
      const roc = computeRocCurve(snap, classPoints, [displayClasses[0], displayClasses[1]], logisticThreshold);
      return { snapIdx, epoch: snap.epoch, loss: snap.loss, accuracy: snap.accuracy, f1: conf.f1, auc: roc?.auc ?? null };
    });
  }, [algorithm, logisticTraining, displayClasses, classPoints, logisticThreshold]);
  const bayesEvidence = naiveBayesResult && classQuery ? bayesBreakdown(naiveBayesResult, classQuery) : [];
  const datasetSummary = useMemo(
    () => (selectionError ? null : summarizeDataset(usesLabeledData ? classPoints : points)),
    [selectionError, usesLabeledData, classPoints, points],
  );
  const tukeyOutliers = useMemo(
    () => (datasetSummary ? findTukeyOutliers(usesLabeledData ? classPoints : points, datasetSummary) : []),
    [datasetSummary, usesLabeledData, classPoints, points],
  );
  const olsReference = useMemo(
    () => (algorithm === "linear" && !selectionError ? computeOlsInference(points) : null),
    [algorithm, selectionError, points],
  );
  const leverageSummary = useMemo(
    () => (algorithm === "linear" && !selectionError ? computeLeverageSummary(points) : null),
    [algorithm, selectionError, points],
  );
  const scalingStats = useMemo(
    () => (algorithm === "linear" && !selectionError ? computeScalingStats(points) : null),
    [algorithm, selectionError, points],
  );
  const convergence = useMemo(
    () => (algorithm === "linear" && training ? summarizeConvergence(training.snapshots) : null),
    [algorithm, training],
  );
  const largestResiduals = useMemo(
    () => (algorithm === "linear" && snapshot ? topResiduals(points, snapshot, 5) : []),
    [algorithm, points, snapshot],
  );
  const linearResidualStats = useMemo(
    () => (algorithm === "linear" && snapshot ? residualDiagnostics(points, snapshot) : null),
    [algorithm, points, snapshot],
  );
  const classifierEval = useMemo(
    () => (isClassification && !selectionError
      ? evaluateClassifier(classPoints, classes.slice(0, 8), algorithm as "knn-class" | "centroid" | "naive-bayes" | "decision-tree", treeParam, knnWeighting)
      : null),
    [isClassification, selectionError, classPoints, classes, algorithm, treeParam, knnWeighting],
  );
  const knnAlternateEval = useMemo(
    () => (algorithm === "knn-class" && !selectionError
      ? evaluateClassifier(
          classPoints,
          classes.slice(0, 8),
          "knn-class",
          neighbors,
          knnWeighting === "uniform" ? "distance" : "uniform",
        )
      : null),
    [algorithm, selectionError, classPoints, classes, neighbors, knnWeighting],
  );
  const hyperparameterSweep = useMemo(
    () => ((algorithm === "knn-class" || algorithm === "decision-tree") && !selectionError
      ? sweepHyperparameter(
          classPoints,
          classes.slice(0, 8),
          algorithm,
          algorithm === "knn-class" ? [1, 3, 5, 7, 9] : [1, 2, 3, 4],
          knnWeighting,
        )
      : null),
    [algorithm, selectionError, classPoints, classes, knnWeighting],
  );
  const isRegression = algorithm === "linear" || algorithm === "polynomial" || algorithm === "knn";
  const regressorBenchmarks = useMemo(
    () => (isRegression && !selectionError ? compareRegressors(points, knnWeighting) : []),
    [isRegression, selectionError, points, knnWeighting],
  );
  const classifierBenchmarks = useMemo(
    () => (isClassification && !selectionError
      ? compareClassifiers(classPoints, classes.slice(0, 8), neighbors, treeDepth, knnWeighting)
      : []),
    [isClassification, selectionError, classPoints, classes, neighbors, treeDepth, knnWeighting],
  );
  const exportReady = Boolean(algorithm === "linear" ? training : algorithm === "polynomial" ? polyModel : algorithm === "dbscan" ? dbscanResult : algorithm === "perceptron" ? perceptronTraining : algorithm === "logistic" ? logisticTraining
    : algorithm === "kmeans" ? clusterTraining : algorithm === "knn" ? knnResult
      : algorithm === "knn-class" ? classResult : algorithm === "centroid" ? centroidResult
        : algorithm === "decision-tree" ? treeResult : naiveBayesResult);

  useEffect(() => {
    saveTheme(theme);
    if (typeof document !== "undefined") {
      document.documentElement.dataset.theme = theme;
      document.documentElement.style.colorScheme = theme;
    }
  }, [theme]);

  useEffect(() => {
    if (typeof window === "undefined" || dataset) return;
    const nextSearch = buildUrlSearch({
      algorithm,
      exampleId,
      k: neighbors,
      weight: knnWeighting,
      depth: treeDepth,
      degree: polyDegree,
      alpha: polyAlpha,
      eps: dbscanEps,
      minPts: dbscanMinPts,
      plr: perceptronLr,
      pepochs: perceptronMaxEpochs,
      threshold: logisticThreshold,
    });
    if (window.location.search !== nextSearch) {
      window.history.replaceState(null, "", `${window.location.pathname}${nextSearch}${window.location.hash}`);
    }
  }, [algorithm, exampleId, neighbors, knnWeighting, treeDepth, polyDegree, polyAlpha, dbscanEps, dbscanMinPts, perceptronLr, perceptronMaxEpochs, logisticThreshold, dataset]);

  useEffect(() => {
    if (!playing || !playback) return;
    const motionReduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    const timer = window.setInterval(
      () =>
        setIndex((previous) => {
          if (previous >= playback.snapshots.length - 1) {
            setPlaying(false);
            return previous;
          }
          return previous + 1;
        }),
      motionReduced ? 180 / speed : 65 / speed,
    );
    return () => window.clearInterval(timer);
  }, [playing, speed, playback]);

  useEffect(() => {
    if (!loginOpen) return;
    let cancelled = false;
    void checkHealth(4000).then((ok) => {
      if (!cancelled) setBackendStatus(ok ? "online" : "offline");
    });
    return () => {
      cancelled = true;
    };
  }, [loginOpen]);

  useEffect(() => {
    const onGlobalKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (shouldIgnorePlaybackKey(event.target, event.key)) return;
      if (event.key === "?") {
        event.preventDefault();
        setShortcutsOpen((open) => !open);
        return;
      }
      if (!loginOpen && !shortcutsOpen) {
        const delta = algorithmShortcutDelta(event.key);
        if (delta !== null) {
          event.preventDefault();
          const list = Object.keys(algorithmNames) as Algorithm[];
          const idx = list.indexOf(algorithm);
          const nextAlgo = list[(idx + delta + list.length) % list.length];
          selectAlgorithm(nextAlgo);
        }
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, [algorithm, loginOpen, shortcutsOpen]);

  useEffect(() => {
    if (!playback || loginOpen || shortcutsOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (shouldIgnorePlaybackKey(event.target, event.key)) return;
      const action = playbackShortcutAction(event.key, index, playback.snapshots.length, event.shiftKey);
      if (!action) return;
      event.preventDefault();
      if (action.type === "toggle-play") {
        if (!playing && index >= playback.snapshots.length - 1) setIndex(0);
        setPlaying((prev) => !prev);
      } else if (action.type === "step") {
        setPlaying(false);
        setIndex(action.index);
      } else {
        setIndex(0);
        setPlaying(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [playback, loginOpen, shortcutsOpen, index, playing]);

  function clearRun() {
    runGeneration.current += 1;
    setPlaying(false);
    setIndex(0);
    setCustomTraining(null);
    setComparisonTraining(null);
    setCustomClusterTraining(null);
    setCustomLogisticTraining(null);
    setLinearInput("");
    setKnnInput("");
    setClassInputX("");
    setClassInputY("");
    setError("");
  }

  function resetDefaults() {
    setLearningRate(0.05);
    setEpochs(500);
    setLogisticLearningRate(0.25);
    setLogisticEpochs(300);
    setLogisticThreshold(0.5);
    setClusters(3);
    setMaxIterations(20);
    setNeighbors(3);
    setTreeDepth(3);
    setPolyDegree(2);
    setPolyAlpha(0);
    setDbscanEps(0.35);
    setDbscanMinPts(3);
    setPerceptronLr(0.2);
    setPerceptronMaxEpochs(40);
    setKnnWeighting("uniform");
    setLossLogScale(false);
    setLogisticLossLogScale(false);
    setInertiaLogScale(false);
    setElbowMetric("inertia");
    setShowDecisionRegions(true);
    setShowResiduals(true);
    setShowErrorBand(false);
    setShowOlsReference(false);
    setShowKnnCurve(true);
    setShowMisclassified(false);
    setShowOutliers(false);
    setLogisticCurveMode("loss");
    setPerceptronCurveMode("mistakes");
    setSpeed(1);
    setIndex(0);
    setPlaying(false);
    setLinearInput("");
    setKnnInput("");
    setClassInputX("");
    setClassInputY("");
  }
  function selectAlgorithm(next: Algorithm) {
    setAlgorithm(next);
    setDataset(null);
    setExampleId(
      next === "kmeans" || next === "dbscan"
        ? clusterExamples[0].id
        : next === "logistic" || next === "perceptron"
          ? logisticExamples[0].id
          : next === "knn-class" || next === "centroid" || next === "naive-bayes" || next === "decision-tree"
            ? classificationExamples[0].id
            : examples[0].id,
    );
    clearRun();
  }
  function selectExample(id: string) {
    setDataset(null);
    setExampleId(id);
    clearRun();
  }
  function selectColumns(xColumn: string, yColumn: string) {
    setDataset((previous) =>
      previous ? {
        ...previous, xColumn, yColumn,
        labelColumn: previous.labelColumn === xColumn || previous.labelColumn === yColumn
          ? (previous.columns.find((column) => column !== xColumn && column !== yColumn) ?? "")
          : previous.labelColumn,
      } : previous,
    );
    clearRun();
  }
  function selectLabelColumn(labelColumn: string) {
    setDataset((previous) => previous ? { ...previous, labelColumn } : previous);
    clearRun();
  }
  async function handleFile(file?: File) {
    if (!file) return;
    try {
      const parsed = await parseDataset(file);
      setDataset(parsed);
      clearRun();
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Could not read this file.",
      );
    }
  }
  async function submitLogin(event: React.FormEvent) {
    event.preventDefault();
    if (loginBusy) return;
    setLoginBusy(true);
    setLoginError("");
    setSlow(false);
    const slowTimer = window.setTimeout(() => setSlow(true), 8000);
    try {
      const result = await login(password);
      setToken(result.access_token);
      setPassword("");
      setLoginOpen(false);
      setError("");
    } catch (cause) {
      setLoginError(cause instanceof Error ? cause.message : "Sign-in failed.");
    } finally {
      window.clearTimeout(slowTimer);
      setLoginBusy(false);
      setSlow(false);
    }
  }
  async function runTraining() {
    if (!token || trainingBusy || selectionError) return;
    const generation = runGeneration.current;
    setTrainingBusy(true);
    setError("");
    setSlow(false);
    setPlaying(false);
    const slowTimer = window.setTimeout(() => setSlow(true), 8000);
    try {
      if (algorithm === "kmeans") {
        const result = await trainKMeans(points, clusters, maxIterations, token);
        if (generation !== runGeneration.current) return;
        setCustomClusterTraining(result);
      } else if (algorithm === "logistic") {
        const result = await trainLogistic(classPoints, logisticLearningRate, logisticEpochs, token);
        if (generation !== runGeneration.current) return;
        setCustomLogisticTraining(result);
      } else {
        const result = await train(points, learningRate, epochs, token);
        if (generation !== runGeneration.current) return;
        setComparisonTraining(customTraining
          ? { training: customTraining, label: "Previous run" }
          : dataset ? null : { training: linearExample.training, label: "Bundled example" });
        setCustomTraining(result);
      }
      setIndex(0);
      setPlaying(!window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) {
        setToken(null);
        setBackendStatus("checking");
        setLoginOpen(true);
        setLoginError("Your session expired. Please sign in again.");
      } else
        setError(cause instanceof Error ? cause.message : "Training failed.");
    } finally {
      window.clearTimeout(slowTimer);
      setTrainingBusy(false);
      setSlow(false);
    }
  }
  function signOut() {
    runGeneration.current += 1;
    setToken(null);
    setDataset(null);
    setCustomTraining(null);
    setComparisonTraining(null);
    setCustomClusterTraining(null);
    setCustomLogisticTraining(null);
    setClassInputX("");
    setClassInputY("");
    setIndex(0);
    setPlaying(false);
    setError("");
  }

  function fillQueryMean() {
    if (!points.length) return;
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const meanX = xs.reduce((s, v) => s + v, 0) / xs.length;
    const meanY = ys.reduce((s, v) => s + v, 0) / ys.length;
    const fx = formatQueryCoordinate(meanX, xs);
    const fy = formatQueryCoordinate(meanY, ys);
    if (algorithm === "linear" || algorithm === "polynomial") setLinearInput(fx);
    else if (algorithm === "knn") setKnnInput(fx);
    else { setClassInputX(fx); setClassInputY(fy); }
  }

  function fillQueryRandom() {
    if (!points.length) return;
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const rx = minX + Math.random() * (maxX - minX);
    const ry = minY + Math.random() * (maxY - minY);
    const fx = formatQueryCoordinate(rx, xs);
    const fy = formatQueryCoordinate(ry, ys);
    if (algorithm === "linear" || algorithm === "polynomial") setLinearInput(fx);
    else if (algorithm === "knn") setKnnInput(fx);
    else { setClassInputX(fx); setClassInputY(fy); }
  }

  async function copyShareLink() {
    const shareUrl = `${window.location.origin}${window.location.pathname}${buildUrlSearch({
      algorithm,
      exampleId,
      k: neighbors,
      weight: knnWeighting,
      depth: treeDepth,
      degree: polyDegree,
      alpha: polyAlpha,
      eps: dbscanEps,
      minPts: dbscanMinPts,
      plr: perceptronLr,
      pepochs: perceptronMaxEpochs,
      threshold: logisticThreshold,
    })}`;
    try {
      await navigator.clipboard.writeText(shareUrl);
      setCopiedLink(true);
      window.setTimeout(() => setCopiedLink(false), 1800);
    } catch {
      setError("Could not copy share link in this browser.");
    }
  }

  function buildSummaryInput() {
    let headline = "";
    const metrics: { label: string; value: string }[] = [];
    if (algorithm === "linear" && snapshot && training) {
      headline = `Epoch ${snapshot.epoch}/${training.total_epochs}: ${equation(snapshot.slope, snapshot.intercept)}`;
      metrics.push(
        { label: "MSE", value: format(snapshot.mse) },
        { label: "RMSE", value: format(Math.sqrt(snapshot.mse)) },
        { label: "MAE", value: format(snapshot.mae) },
        { label: "R²", value: format(snapshot.r2, 3) },
      );
    } else if (algorithm === "polynomial" && polyModel) {
      headline = `Degree ${polyModel.degree} polynomial fit`;
      metrics.push(
        { label: "RMSE", value: format(polyModel.rmse) },
        { label: "MAE", value: format(polyModel.mae) },
        { label: "R²", value: format(polyModel.r2, 3) },
      );
    } else if (algorithm === "perceptron" && perceptronSnapshot && perceptronTraining) {
      headline = `Epoch ${perceptronSnapshot.epoch}/${perceptronTraining.total_epochs}: ${perceptronSnapshot.mistakes} mistakes`;
      metrics.push(
        { label: "Accuracy", value: `${format(perceptronSnapshot.accuracy * 100, 1)}%` },
        { label: "Converged", value: perceptronTraining.converged ? "Yes" : "No" },
      );
    } else if (algorithm === "logistic" && logisticSnapshot && logisticTraining) {
      headline = `Epoch ${logisticSnapshot.epoch}/${logisticTraining.total_epochs}: ${format(logisticSnapshot.w1, 3)}x + ${format(logisticSnapshot.w2, 3)}y + ${format(logisticSnapshot.bias, 3)} = 0 (P ≥ ${logisticThreshold.toFixed(2)})`;
      metrics.push(
        { label: "Log loss", value: format(logisticSnapshot.loss, 4) },
        { label: "Accuracy", value: `${format(logisticSnapshot.accuracy * 100, 1)}%` },
        { label: "Threshold", value: logisticThreshold.toFixed(2) },
      );
      if (logisticEval?.f1 !== null && logisticEval?.f1 !== undefined) {
        metrics.push({ label: "F1", value: `${format(logisticEval.f1 * 100, 1)}%` });
      }
      if (logisticRoc) {
        metrics.push({ label: "ROC AUC", value: format(logisticRoc.auc, 3) });
      }
    } else if (algorithm === "dbscan" && dbscanResult) {
      headline = `ε = ${dbscanResult.eps}, MinPts = ${dbscanResult.minPts} → ${dbscanResult.clusterCount} clusters`;
      metrics.push(
        { label: "Core", value: String(dbscanResult.coreCount) },
        { label: "Border", value: String(dbscanResult.borderCount) },
        { label: "Noise", value: String(dbscanResult.noiseCount) },
      );
    } else if (algorithm === "kmeans" && clusterSnapshot && clusterTraining) {
      headline = `Iteration ${clusterSnapshot.iteration}/${clusterTraining.total_iterations} (${clusterTraining.settings.clusters} clusters)`;
      metrics.push({ label: "Inertia", value: format(clusterSnapshot.inertia) });
      if (silhouette) metrics.push({ label: "Silhouette", value: format(silhouette.mean, 3) });
    } else if (algorithm === "knn" && knnResult) {
      headline = `Query X=${knnX} (K=${neighbors}) → ${yLabel} ≈ ${format(knnResult.prediction)}`;
      if (knnEval) metrics.push({ label: "CV RMSE", value: format(knnEval.rmse) });
    } else if (classQuery) {
      const pred = classResult?.prediction ?? centroidResult?.prediction ?? naiveBayesResult?.prediction ?? treeResult?.prediction ?? "";
      headline = `Query (${classQuery.x}, ${classQuery.y}) → ${pred}`;
      if (classifierEval) metrics.push({ label: "CV accuracy", value: `${format(classifierEval.accuracy * 100, 1)}%` });
    }
    return {
      algorithmName: algorithmNames[algorithm],
      datasetName: dataset?.name ?? example.title,
      pointCount: points.length,
      xLabel,
      yLabel,
      headline,
      metrics,
    };
  }

  async function copySummary() {
    if (!exportReady) return;
    const text = formatExperimentSummary(buildSummaryInput());
    try {
      await navigator.clipboard.writeText(text);
      setCopiedSummary(true);
      window.setTimeout(() => setCopiedSummary(false), 1800);
    } catch {
      setError("Could not copy summary to clipboard in this browser.");
    }
  }

  async function copyMarkdown() {
    if (!exportReady) return;
    const markdown = formatExperimentMarkdown(buildSummaryInput());
    try {
      await navigator.clipboard.writeText(markdown);
      setCopiedMarkdown(true);
      window.setTimeout(() => setCopiedMarkdown(false), 1800);
    } catch {
      setError("Could not copy Markdown report in this browser.");
    }
  }

  function downloadResults() {
    if (!exportReady) return;
    const result = algorithm === "linear" ? { training, selectedSnapshot: snapshot, comparisonRun: comparisonTraining }
      : algorithm === "polynomial" ? { model: polyModel, degreeComparison: polySweep, query: linearX, prediction: polyPrediction }
      : algorithm === "dbscan" ? dbscanResult
      : algorithm === "perceptron" ? { training: perceptronTraining, selectedSnapshot: perceptronSnapshot, query: classQuery, prediction: perceptronPrediction }
      : algorithm === "logistic" ? { training: logisticTraining, selectedSnapshot: logisticSnapshot, query: classQuery, prediction: logisticPrediction }
        : algorithm === "kmeans" ? { training: clusterTraining, selectedSnapshot: clusterSnapshot }
          : algorithm === "knn" ? { query: knnX, k: neighbors, ...knnResult }
            : algorithm === "knn-class" ? { query: classQuery, k: neighbors, ...classResult, crossValidation: classifierEval }
              : algorithm === "centroid" ? { query: classQuery, ...centroidResult, crossValidation: classifierEval }
                : algorithm === "decision-tree" ? { query: classQuery, maxDepth: treeDepth, ...treeResult, tree: decisionTree, crossValidation: classifierEval }
                  : { query: classQuery, ...naiveBayesResult, evidence: bayesEvidence, crossValidation: classifierEval };
    const data = {
      format: "ml-lab-results", version: 1, algorithm,
      dataset: { name: dataset?.name ?? example.title, source: dataset ? "uploaded" : "example",
        xLabel, yLabel, points: usesLabeledData ? classPoints : points },
      result,
    };
    const name = (dataset?.name ?? example.title).replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").slice(0, 80) || "dataset";
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `ml-lab-${name}-${algorithm}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadCsv() {
    let headers: string[] = [];
    let rows: (string | number)[][] = [];
    if (algorithm === "linear" && snapshot) {
      headers = [xLabel, yLabel, "predicted", "residual"];
      rows = points.map((p) => {
        const pred = snapshot.slope * p.x + snapshot.intercept;
        return [p.x, p.y, pred, p.y - pred];
      });
    } else if (algorithm === "polynomial" && polyModel) {
      headers = [xLabel, yLabel, "predicted", "residual"];
      rows = points.map((p) => {
        const pred = predictPolynomial(polyModel, p.x);
        return [p.x, p.y, pred, p.y - pred];
      });
    } else if (algorithm === "perceptron" && perceptronSnapshot && displayClasses.length === 2) {
      headers = [xLabel, yLabel, "actual_label", "predicted_label", "score"];
      rows = classPoints.map((p) => {
        const score = perceptronSnapshot.w1 * p.x + perceptronSnapshot.w2 * p.y + perceptronSnapshot.bias;
        const pred = score >= 0 ? displayClasses[1] : displayClasses[0];
        return [p.x, p.y, p.label, pred, score];
      });
    } else if (algorithm === "logistic" && logisticSnapshot && displayClasses.length === 2) {
      headers = [xLabel, yLabel, "actual_label", "predicted_label", "p_positive", "threshold"];
      rows = classPoints.map((p) => {
        const prob = sigmoid(logisticSnapshot.w1 * p.x + logisticSnapshot.w2 * p.y + logisticSnapshot.bias);
        const pred = prob >= logisticThreshold ? displayClasses[1] : displayClasses[0];
        return [p.x, p.y, p.label, pred, prob, logisticThreshold];
      });
    } else if (algorithm === "dbscan" && dbscanResult) {
      headers = [xLabel, yLabel, "cluster", "role"];
      rows = points.map((p, i) => [p.x, p.y, dbscanResult.labels[i] === -1 ? "noise" : dbscanResult.labels[i] + 1, dbscanResult.roles[i]]);
    } else if (algorithm === "kmeans" && clusterSnapshot) {
      headers = [xLabel, yLabel, "cluster"];
      rows = points.map((p, i) => [p.x, p.y, clusterSnapshot.assignments[i] + 1]);
    } else if (usesLabeledData) {
      headers = [xLabel, yLabel, "label"];
      rows = classPoints.map((p) => [p.x, p.y, p.label]);
    } else {
      headers = [xLabel, yLabel];
      rows = points.map((p) => [p.x, p.y]);
    }
    const csv = serializeCsv(headers, rows);
    const name = (dataset?.name ?? example.title).replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").slice(0, 80) || "dataset";
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `ml-lab-${name}-${algorithm}.csv`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <ThemeContext.Provider value={theme}>
    <div className="app-shell" data-theme={theme}>
      <a href="#main-workspace" className="skip-link">Skip to visualization</a>
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark">
            <Activity size={22} strokeWidth={1.8} />
          </span>
          <div>
            <div className="brand-name">
              ML Lab<span className="brand-dot">.</span>
            </div>
            <div className="brand-tagline">Watch machine learning happen.</div>
          </div>
        </div>
        <div className="header-middle">
          <span className="status-dot" /> {algorithmNames[algorithm]}{" "}
          <span className="header-divider" />{" "}
          <span className="header-sub">Algorithm visualizer</span>
        </div>
        <div className="header-actions">
          <button
            className="ghost small icon-only-theme"
            type="button"
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
            onClick={() => setShortcutsOpen(true)}
          >
            <CircleHelp size={15} />
          </button>
          <button
            className="ghost small icon-only-theme"
            type="button"
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            onClick={() => setTheme((prev) => nextTheme(prev))}
          >
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          {token ? (
            <>
              <span className="admin-pill">
                <LockKeyhole size={12} /> Admin workspace
              </span>
              <button className="ghost small" type="button" onClick={signOut}>
                <LogOut size={15} /> Sign out
              </button>
            </>
          ) : (
            <button
              className="ghost small"
              type="button"
              onClick={() => {
                setBackendStatus("checking");
                setLoginOpen(true);
              }}
            >
              <LockKeyhole size={15} /> Admin login
            </button>
          )}
        </div>
      </header>

      <div className="workspace">
        <aside className={`sidebar ${token ? "" : "public-sidebar"}`}>
          <div className="sidebar-intro">
            <h2>Experiment setup</h2>
            <p>Choose an algorithm and dataset, then explore how it reaches a result.</p>
          </div>

          <section className="side-section algorithm-section">
            <div className="panel-head-row" style={{ alignItems: "center", marginBottom: 4 }}>
              <div className="section-label" style={{ margin: 0 }}>Algorithm</div>
              <div className="quick-presets" role="group" aria-label="Cycle algorithm">
                <button
                  type="button"
                  title="Previous algorithm ([)"
                  aria-label="Previous algorithm"
                  onClick={() => {
                    const list = Object.keys(algorithmNames) as Algorithm[];
                    const idx = list.indexOf(algorithm);
                    selectAlgorithm(list[(idx - 1 + list.length) % list.length]);
                  }}
                >
                  <ChevronLeft size={13} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  title="Next algorithm (])"
                  aria-label="Next algorithm"
                  onClick={() => {
                    const list = Object.keys(algorithmNames) as Algorithm[];
                    const idx = list.indexOf(algorithm);
                    selectAlgorithm(list[(idx + 1) % list.length]);
                  }}
                >
                  <ChevronRight size={13} aria-hidden="true" />
                </button>
              </div>
            </div>
            <label className="field-label" htmlFor="algorithm-select">Choose an algorithm</label>
            <div className="select-wrap">
              <select id="algorithm-select" value={algorithm} onChange={(event) => selectAlgorithm(event.target.value as Algorithm)}>
                <optgroup label="Regression">
                  <option value="linear">Linear regression</option>
                  <option value="polynomial">Polynomial regression</option>
                  <option value="knn">KNN regression</option>
                </optgroup>
                <optgroup label="Classification">
                  <option value="logistic">Logistic regression</option>
                  <option value="perceptron">Perceptron</option>
                  <option value="knn-class">KNN classification</option>
                  <option value="centroid">Nearest centroid</option>
                  <option value="naive-bayes">Naive Bayes</option>
                  <option value="decision-tree">Decision tree</option>
                </optgroup>
                <optgroup label="Clustering">
                  <option value="kmeans">K-Means clustering</option>
                  <option value="dbscan">DBSCAN clustering</option>
                </optgroup>
              </select>
              <ChevronDown size={16} />
            </div>
          </section>

          <section className="side-section dataset-section">
            <div className="section-label">
              Dataset
            </div>
            <label className="field-label" htmlFor="example-select">
              Example datasets
            </label>
            <div className="select-wrap">
              <select
                id="example-select"
                value={dataset ? "" : exampleId}
                onChange={(event) => selectExample(event.target.value)}
              >
                {dataset && <option value="">Uploaded dataset</option>}
                {activeExamples.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.title}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </div>
            {dataset ? (
              <div className="dataset-card">
                <div className="dataset-text">
                  <strong>{dataset.name}</strong>
                  <span>
                    {format(dataset.bytes / 1024, 1)} KB · {dataset.rows.length}{" "}
                    rows
                  </span>
                </div>
              </div>
            ) : (
              <div className="dataset-card">
                <div className="dataset-text">
                  <strong>Synthetic example</strong>
                  <span>{points.length} data points · {isClassification ? "labeled example" : algorithm === "knn" ? "example points" : "precomputed replay"}</span>
                </div>
              </div>
            )}
            <p className="side-hint">
              {dataset
                ? `${points.length} usable rows · ${excluded} excluded for the selected columns.`
                : example.description}
            </p>
          </section>

          {token && (
            <>
              <section className="side-section">
                <div className="section-label">
                  Your data
                </div>
                <input
                  ref={fileRef}
                  type="file"
                  accept=".csv,.json,text/csv,application/json"
                  className="sr-only"
                  onChange={(event) => {
                    void handleFile(event.target.files?.[0]);
                    event.target.value = "";
                  }}
                />
                <div
                  className={`dropzone ${dragging ? "dragging" : ""}`}
                  role="button"
                  tabIndex={0}
                  aria-label="Upload CSV or JSON dataset"
                  onClick={() => fileRef.current?.click()}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      fileRef.current?.click();
                    }
                  }}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => {
                    event.preventDefault();
                    setDragging(false);
                    void handleFile(event.dataTransfer.files[0]);
                  }}
                >
                  <CloudUpload size={22} />
                  <strong>Drop a file or browse</strong>
                  <span>CSV or JSON · max 5 MB</span>
                </div>
                {dataset && (
                  <>
                    <div className="column-grid">
                      <div>
                        <label className="field-label" htmlFor="x-column">
                          X axis
                        </label>
                        <div className="select-wrap">
                          <select
                            id="x-column"
                            value={dataset.xColumn}
                            onChange={(event) =>
                              selectColumns(event.target.value, dataset.yColumn)
                            }
                          >
                            {dataset.numericColumns.map((column) => (
                              <option key={column}>{column}</option>
                            ))}
                          </select>
                          <ChevronDown size={14} />
                        </div>
                      </div>
                      <div>
                        <label className="field-label" htmlFor="y-column">
                          Y axis
                        </label>
                        <div className="select-wrap">
                          <select
                            id="y-column"
                            value={dataset.yColumn}
                            onChange={(event) =>
                              selectColumns(dataset.xColumn, event.target.value)
                            }
                          >
                            {dataset.numericColumns.map((column) => (
                              <option key={column}>{column}</option>
                            ))}
                          </select>
                          <ChevronDown size={14} />
                        </div>
                      </div>
                    </div>
                    {usesLabeledData && <div className="label-column">
                      <label className="field-label" htmlFor="class-column">Class label</label>
                      <div className="select-wrap">
                        <select id="class-column" value={dataset.labelColumn} onChange={(event) => selectLabelColumn(event.target.value)}>
                          {!dataset.labelColumn && <option value="">Choose a label column</option>}
                          {dataset.columns.filter((column) => column !== dataset.xColumn && column !== dataset.yColumn).map((column) =>
                            <option key={column} value={column}>{column}</option>)}
                        </select>
                        <ChevronDown size={14} />
                      </div>
                    </div>}
                    <details className="preview">
                      <summary>
                        Preview first 10 rows <ChevronDown size={14} />
                      </summary>
                      <div className="table-scroll">
                        <table>
                          <thead>
                            <tr>
                              {dataset.columns.map((column) => (
                                <th key={column}>{column}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {dataset.rows.slice(0, 10).map((row, rowIndex) => (
                              <tr key={rowIndex}>
                                {dataset.columns.map((column) => (
                                  <td key={column}>
                                    {String(row[column] ?? "—")}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </details>
                  </>
                )}
              </section>
              {(algorithm === "linear" || algorithm === "kmeans" || algorithm === "logistic") && <section className="side-section settings-section">
                <div className="section-label">
                  Training setup
                </div>
                {algorithm === "linear" ? <>
                <label className="field-label" htmlFor="learning-rate">
                  Learning rate{" "}
                  <span title="How large each gradient descent update is.">
                    <CircleHelp size={13} />
                  </span>
                </label>
                <div className="select-wrap">
                  <select
                    id="learning-rate"
                    value={learningRate}
                    onChange={(event) =>
                      setLearningRate(Number(event.target.value))
                    }
                  >
                    <option value={0.01}>0.01 · Gentle</option>
                    <option value={0.05}>0.05 · Balanced</option>
                    <option value={0.1}>0.1 · Fast</option>
                  </select>
                  <ChevronDown size={16} />
                </div>
                <label className="field-label spaced" htmlFor="epochs">
                  Epochs{" "}
                  <span title="The number of full passes over the selected data.">
                    <CircleHelp size={13} />
                  </span>
                </label>
                <div className="select-wrap">
                  <select
                    id="epochs"
                    value={epochs}
                    onChange={(event) => setEpochs(Number(event.target.value))}
                  >
                    {[100, 300, 500, 1000].map((value) => (
                      <option key={value} value={value}>
                        {value} epochs
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={16} />
                </div>
                </> : algorithm === "logistic" ? <>
                <label className="field-label" htmlFor="logistic-learning-rate">
                  Learning rate{" "}
                  <span title="Step size for logistic gradient descent updates.">
                    <CircleHelp size={13} />
                  </span>
                </label>
                <div className="select-wrap">
                  <select
                    id="logistic-learning-rate"
                    value={logisticLearningRate}
                    onChange={(event) => setLogisticLearningRate(Number(event.target.value))}
                  >
                    <option value={0.05}>0.05 · Gentle</option>
                    <option value={0.1}>0.1 · Steady</option>
                    <option value={0.25}>0.25 · Balanced</option>
                    <option value={0.5}>0.5 · Fast</option>
                  </select>
                  <ChevronDown size={16} />
                </div>
                <label className="field-label spaced" htmlFor="logistic-epochs">
                  Epochs{" "}
                  <span title="The number of full passes over the labeled points.">
                    <CircleHelp size={13} />
                  </span>
                </label>
                <div className="select-wrap">
                  <select
                    id="logistic-epochs"
                    value={logisticEpochs}
                    onChange={(event) => setLogisticEpochs(Number(event.target.value))}
                  >
                    {[100, 300, 500, 1000].map((value) => (
                      <option key={value} value={value}>
                        {value} epochs
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={16} />
                </div>
                </> : <>
                  <label className="field-label" htmlFor="cluster-count">Clusters (K)</label>
                  <div className="select-wrap">
                    <select id="cluster-count" value={clusters} onChange={(event) => { setClusters(Number(event.target.value)); clearRun(); }}>
                      {[2, 3, 4, 5].map((value) => <option key={value} value={value}>{value} clusters</option>)}
                    </select>
                    <ChevronDown size={16} />
                  </div>
                  <label className="field-label spaced" htmlFor="max-iterations">Maximum iterations</label>
                  <div className="select-wrap">
                    <select id="max-iterations" value={maxIterations} onChange={(event) => setMaxIterations(Number(event.target.value))}>
                      {[10, 20, 30].map((value) => <option key={value} value={value}>{value} iterations</option>)}
                    </select>
                    <ChevronDown size={16} />
                  </div>
                </>}
                {selectionError && (
                  <p className="field-error" role="alert">
                    {selectionError}
                  </p>
                )}
                <Button
                  className="primary train-button"
                  type="button"
                  disabled={trainingBusy || !!selectionError}
                  onClick={() => void runTraining()}
                >
                  {trainingBusy ? (
                    <>
                      <span className="spinner" /> Training on server…
                    </>
                  ) : (
                    <>
                      <SlidersHorizontal size={16} /> Train model{" "}
                      <ArrowRight size={17} />
                    </>
                  )}
                </Button>
                <p className="side-hint center">
                  Training runs on the backend. Your data is kept in memory.
                </p>
              </section>
              }
            </>
          )}

          {!token && (
            <div className="public-note">
              <div>
                <strong>{algorithm === "knn" || isClassification ? "Example prediction" : "Example replay"}</strong>
                <p>
                  {algorithm === "knn" || isClassification ? "Try a prediction with the sample points. Sign in to use your own data." :
                    "Real training snapshots are bundled with the site. Sign in to train your own data."}
                </p>
              </div>
            </div>
          )}
          <button className="ghost small train-button" type="button" onClick={resetDefaults}>
            <RotateCcw size={14} /> Reset defaults
          </button>
        </aside>

        <main id="main-workspace" className={`main-content ${token ? "admin-main" : ""}`}>
          <div className="content-heading">
            <div>
            <div className="eyebrow violet">{algorithmNames[algorithm]} / {algorithm === "knn" || isClassification ? "Prediction" : "Training replay"}</div>
              <h1>{dataset ? dataset.name : example.title}</h1>
              <p>
                {dataset
                  ? `A custom dataset with ${points.length} usable points.`
                  : algorithm === "knn-class" ? "See how nearby labeled examples vote for a class." :
                    algorithm === "centroid" ? "See how each class center guides a prediction." :
                    algorithm === "naive-bayes" ? "See how Gaussian distributions and Bayes' theorem determine class probabilities." :
                    algorithm === "decision-tree" ? "See how axis-aligned Gini splits partition the feature space into rules." :
                    algorithm === "logistic" ? "Watch the 50% decision boundary rotate as binary cross-entropy loss drops." :
                    algorithm === "knn" ? "See which nearby examples shape a prediction." :
                    algorithm === "kmeans" ? "Watch the cluster centers move toward groups of points." :
                    "Watch a model improve its fit with every recorded step."}
              </p>
            </div>
            <div className="heading-actions">
              <span className="mode-badge"><span /> {dataset ? "Custom data" : "Example data"}</span>
              <button className="ghost export-button" type="button" disabled={!!dataset}
                title={dataset ? "Shareable links work for built-in example datasets" : "Copy link to this experiment"}
                onClick={() => void copyShareLink()} aria-label="Copy shareable link">
                {copiedLink ? <Check size={15} /> : <Link2 size={15} />} {copiedLink ? "Link copied" : "Copy link"}
              </button>
              <button className="ghost export-button" type="button" disabled={!exportReady}
                onClick={() => void copySummary()} aria-label="Copy experiment summary">
                {copiedSummary ? <Check size={15} /> : <Copy size={15} />} {copiedSummary ? "Copied" : "Copy summary"}
              </button>
              <button className="ghost export-button" type="button" disabled={!exportReady}
                onClick={() => void copyMarkdown()} aria-label="Copy Markdown experiment report">
                {copiedMarkdown ? <Check size={15} /> : <FileText size={15} />} {copiedMarkdown ? "MD copied" : "Copy Markdown"}
              </button>
              <button className="ghost export-button" type="button" disabled={points.length === 0}
                onClick={downloadCsv} aria-label="Export point results as CSV">
                <FileSpreadsheet size={15} /> Export CSV
              </button>
              <button className="ghost export-button" type="button" disabled={!exportReady}
                onClick={downloadResults} aria-label="Download results as JSON">
                <Download size={15} /> Download results
              </button>
              <button className="ghost export-button" type="button"
                onClick={() => window.print()} aria-label="Print experiment report">
                <Printer size={15} /> Print
              </button>
            </div>
          </div>

          <div className="mobile-algorithm">
            <label htmlFor="mobile-algorithm-select">Choose an algorithm</label>
            <div className="select-wrap">
              <select id="mobile-algorithm-select" value={algorithm} onChange={(event) => selectAlgorithm(event.target.value as Algorithm)}>
                <optgroup label="Regression">
                  <option value="linear">Linear regression</option>
                  <option value="polynomial">Polynomial regression</option>
                  <option value="knn">KNN regression</option>
                </optgroup>
                <optgroup label="Classification">
                  <option value="logistic">Logistic regression</option>
                  <option value="perceptron">Perceptron</option>
                  <option value="knn-class">KNN classification</option>
                  <option value="centroid">Nearest centroid</option>
                  <option value="naive-bayes">Naive Bayes</option>
                  <option value="decision-tree">Decision tree</option>
                </optgroup>
                <optgroup label="Clustering">
                  <option value="kmeans">K-Means clustering</option>
                  <option value="dbscan">DBSCAN clustering</option>
                </optgroup>
              </select>
              <ChevronDown size={16} />
            </div>
          </div>

          <div className="mobile-dataset">
            <label htmlFor="mobile-example-select">Explore a dataset</label>
            <div className="select-wrap">
              <select
                id="mobile-example-select"
                value={dataset ? "" : exampleId}
                onChange={(event) => selectExample(event.target.value)}
              >
                {dataset && <option value="">Uploaded dataset</option>}
                {activeExamples.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.title}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </div>
          </div>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button
                type="button"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                <X size={16} />
              </button>
            </div>
          )}
          {slow && (
            <div className="slow-banner" role="status">
              <Clock3 size={16} /> The free backend may be waking up. Please
              keep this page open.
            </div>
          )}

          {activeExamples.length > 1 && (
            <div className="example-pills" role="group" aria-label="Quick switch example dataset">
              {activeExamples.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={!dataset && item.id === exampleId}
                  className={!dataset && item.id === exampleId ? "is-active" : ""}
                  onClick={() => selectExample(item.id)}
                >
                  {item.short}
                </button>
              ))}
            </div>
          )}

          <section className="panel graph-panel">
            <div className="panel-top">
              <div className="panel-title">
                <div>
                  <h3>{algorithm === "linear" ? "Model fit" : algorithm === "polynomial" ? "Curve fit" : algorithm === "kmeans" || algorithm === "dbscan" ? "Cluster map" : algorithm === "knn" ? "Neighbor map" : algorithm === "logistic" || algorithm === "perceptron" ? "Decision boundary" : "Class map"}</h3>
                  <span>{points.length} observations · {xLabel} {usesLabeledData ? "×" : "→"} {yLabel}</span>
                </div>
              </div>
              <span className="live-indicator">
                <span />{" "}
                {trainingBusy ? "Training" : playing ? "Playing" : "Ready"}
              </span>
            </div>
            {algorithm === "linear" ? <RegressionChart
              points={points}
              snapshot={snapshot}
              xLabel={xLabel}
              yLabel={yLabel}
              showResiduals={showResiduals}
              showErrorBand={showErrorBand}
              olsReference={showOlsReference ? olsReference : null}
              outliers={showOutliers ? tukeyOutliers : []}
              exportName={dataset?.name ?? example.title}
            /> : algorithm === "polynomial" ? <PolynomialChart
              points={points}
              model={polyModel}
              query={linearX}
              xLabel={xLabel}
              yLabel={yLabel}
              showResiduals={showResiduals}
              outliers={showOutliers ? tukeyOutliers : []}
              exportName={dataset?.name ?? example.title}
              onSelectX={!selectionError ? (x) => setLinearInput(x) : undefined}
            /> : algorithm === "kmeans" ? <ClusterChart
              points={points} snapshot={clusterSnapshot} history={clusterTraining?.snapshots ?? []} clusters={clusterTraining?.settings.clusters ?? clusters}
              xLabel={xLabel} yLabel={yLabel} exportName={dataset?.name ?? example.title}
            /> : algorithm === "dbscan" && dbscanResult ? <DbscanChart
              points={points} result={dbscanResult} xLabel={xLabel} yLabel={yLabel} exportName={dataset?.name ?? example.title}
            /> : algorithm === "knn" ? <KnnChart points={points} query={knnX} prediction={knnResult?.prediction ?? null}
              neighbors={knnResult?.neighbors ?? []} k={neighbors} weighting={knnWeighting} showCurve={showKnnCurve} xLabel={xLabel} yLabel={yLabel} exportName={dataset?.name ?? example.title}
              onSelectX={!selectionError ? (x) => setKnnInput(x) : undefined} /> : algorithm === "logistic" || algorithm === "perceptron" ?
              <LogisticChart points={classPoints} classes={displayClasses} snapshot={algorithm === "perceptron" ? perceptronSnapshot : logisticSnapshot}
                regions={regions} misclassified={showMisclassified ? misclassifiedPoints : []}
                threshold={algorithm === "logistic" ? logisticThreshold : 0.5}
                query={(algorithm === "perceptron" ? perceptronPrediction : logisticPrediction) ? classQuery : null}
                prediction={perceptronPrediction?.prediction ?? logisticPrediction?.prediction ?? null} xLabel={xLabel} yLabel={yLabel} exportName={dataset?.name ?? example.title}
                onSelectPoint={!selectionError && (algorithm === "perceptron" ? perceptronSnapshot : logisticSnapshot) ? (x, y) => { setClassInputX(x); setClassInputY(y); } : undefined} /> :
              <ClassificationChart points={classPoints} classes={classes.slice(0, 8)} query={classResult || centroidResult || naiveBayesResult || treeResult ? classQuery : null}
                prediction={classResult?.prediction ?? centroidResult?.prediction ?? naiveBayesResult?.prediction ?? treeResult?.prediction ?? null} neighbors={classResult?.neighbors ?? []}
                centroids={centroids}
                showCentroidLinks={algorithm === "centroid"}
                splitTree={decisionTree}
                misclassified={showMisclassified ? misclassifiedPoints : []}
                regions={regions}
                xLabel={xLabel} yLabel={yLabel} exportName={dataset?.name ?? example.title}
                onSelectPoint={!selectionError ? (x, y) => { setClassInputX(x); setClassInputY(y); } : undefined} />}
            {usesLabeledData && <div className="classification-legend">
              {displayClasses.map((label, index) => <span key={label}>
                <i style={{ backgroundColor: classificationColors[index] }} />{label}
              </span>)}
              {algorithm === "centroid" && <span>◆ Class center · ▲ Query</span>}
              {algorithm === "naive-bayes" && <span>◆ Class mean · ▲ Query</span>}
              {algorithm === "decision-tree" && <span>┈ Split rule · ▲ Query</span>}
              {algorithm === "logistic" && <span>┈ {Math.round(logisticThreshold * 100)}% boundary · ▲ Query</span>}
              {algorithm === "perceptron" && <span>┈ Decision boundary · ▲ Query</span>}
            </div>}
            {(isClassification || (algorithm === "logistic" && logisticSnapshot) || (algorithm === "perceptron" && perceptronSnapshot)) && !selectionError && <div className="region-controls">
              <span>Click anywhere on the chart to query a point. Tinted cells sample predicted classes.</span>
              <div className="region-actions">
                {(classInputX || classInputY) && <button type="button" onClick={() => { setClassInputX(""); setClassInputY(""); }}>
                  Clear query
                </button>}
                <button type="button" onClick={() => setShowMisclassified((shown) => !shown)}>
                  {showMisclassified ? "Hide errors" : `Highlight errors (${misclassifiedPoints.length})`}
                </button>
                <button type="button" onClick={() => setShowDecisionRegions((shown) => !shown)}>
                  {showDecisionRegions ? "Hide regions" : "Show regions"}
                </button>
              </div>
            </div>}
            {algorithm === "knn" && !selectionError && <div className="region-controls">
              <span>Click anywhere on the chart to query an X coordinate. The curve previews K = {neighbors} across X.</span>
              <div className="region-actions">
                {knnInput && <button type="button" onClick={() => setKnnInput("")}>Clear query</button>}
                <button type="button" onClick={() => setShowKnnCurve((shown) => !shown)}>
                  {showKnnCurve ? "Hide curve" : "Show curve"}
                </button>
              </div>
            </div>}
            {algorithm === "polynomial" && polyModel && <div className="region-controls">
              <span>Vertical lines show prediction errors (RMSE {format(polyModel.rmse)}) for degree {polyModel.degree}.</span>
              <div className="region-actions">
                {tukeyOutliers.length > 0 && <button type="button" onClick={() => setShowOutliers((shown) => !shown)}>
                  {showOutliers ? "Hide outliers" : `Highlight outliers (${tukeyOutliers.length})`}
                </button>}
                <button type="button" onClick={() => setShowResiduals((shown) => !shown)}>
                  {showResiduals ? "Hide residuals" : "Show residuals"}
                </button>
              </div>
            </div>}
            {algorithm === "linear" && snapshot && <div className="region-controls">
              <span>
                Vertical lines show prediction errors (RMSE {format(Math.sqrt(snapshot.mse))}) at epoch {snapshot.epoch}.
                {showOlsReference && olsReference ? ` Δ MSE vs OLS: +${format(Math.max(0, snapshot.mse - olsReference.mse), 4)}${olsReference.r2 !== null && snapshot.r2 !== null ? ` · Δ R²: −${format(Math.max(0, olsReference.r2 - snapshot.r2), 4)}` : ""}.` : ""}
              </span>
              <div className="region-actions">
                {tukeyOutliers.length > 0 && <button type="button" onClick={() => setShowOutliers((shown) => !shown)}>
                  {showOutliers ? "Hide outliers" : `Highlight outliers (${tukeyOutliers.length})`}
                </button>}
                <button type="button" onClick={() => setShowResiduals((shown) => !shown)}>
                  {showResiduals ? "Hide residuals" : "Show residuals"}
                </button>
                <button type="button" onClick={() => setShowErrorBand((shown) => !shown)}>
                  {showErrorBand ? "Hide ±1 RMSE band" : "Show ±1 RMSE band"}
                </button>
                {olsReference && <button type="button" onClick={() => setShowOlsReference((shown) => !shown)}>
                  {showOlsReference ? "Hide OLS optimum" : "Show OLS optimum"}
                </button>}
              </div>
            </div>}
            {algorithm === "kmeans" && clusterSnapshot && <div className="cluster-path-note">Dashed paths show where centers moved through iteration {clusterSnapshot.iteration}.</div>}
            {algorithm === "polynomial" ? <div className="equation-strip">
              <span>Polynomial fit</span>
              <strong>{polyModel ? `R² = ${format(polyModel.r2, 3)}${adjustedR2(polyModel.r2, points.length, polyModel.degree) !== null ? ` · Adj R² = ${format(adjustedR2(polyModel.r2, points.length, polyModel.degree)!, 3)}` : ""} · RMSE = ${format(polyModel.rmse)}` : "Need more points for this degree"}</strong>
              <span className="epoch-chip">Degree {polyDegree}{polyAlpha > 0 ? ` · Ridge λ=${polyAlpha}` : ""}</span>
            </div> : algorithm === "linear" ? <div className="equation-strip">
              <span>Current model</span>
              <strong>
                {snapshot
                  ? equation(snapshot.slope, snapshot.intercept)
                  : "Train to see a fitted line"}
              </strong>
              <span className="epoch-chip">
                {snapshot ? `Epoch ${snapshot.epoch}` : "No run"}
              </span>
            </div> : algorithm === "perceptron" ? <div className="equation-strip">
              <span>Boundary</span>
              <strong>
                {perceptronSnapshot
                  ? perceptronSnapshot.w1 === 0 && perceptronSnapshot.w2 === 0
                    ? "Untrained (w = 0, b = 0)"
                    : `${format(perceptronSnapshot.w1, 3)}x ${perceptronSnapshot.w2 < 0 ? "−" : "+"} ${format(Math.abs(perceptronSnapshot.w2), 3)}y ${perceptronSnapshot.bias < 0 ? "−" : "+"} ${format(Math.abs(perceptronSnapshot.bias), 3)} = 0`
                  : "Need 2 classes"}
              </strong>
              <span className="epoch-chip">{perceptronSnapshot ? `Epoch ${perceptronSnapshot.epoch}` : "No run"}</span>
            </div> : algorithm === "logistic" ? <div className="equation-strip">
              <span>{Math.round(logisticThreshold * 100)}% boundary</span>
              <strong>
                {logisticSnapshot
                  ? logisticSnapshot.w1 === 0 && logisticSnapshot.w2 === 0
                    ? "P = 0.50 everywhere (untrained)"
                    : (() => {
                        const tLogit = Math.log(logisticThreshold / (1 - logisticThreshold));
                        const shiftedBias = logisticSnapshot.bias - tLogit;
                        return `${format(logisticSnapshot.w1, 3)}x ${logisticSnapshot.w2 < 0 ? "−" : "+"} ${format(Math.abs(logisticSnapshot.w2), 3)}y ${shiftedBias < 0 ? "−" : "+"} ${format(Math.abs(shiftedBias), 3)} = 0`;
                      })()
                  : "Train to see a boundary"}
              </strong>
              <span className="epoch-chip">
                {logisticSnapshot ? `Epoch ${logisticSnapshot.epoch}` : "No run"}
              </span>
            </div> : algorithm === "dbscan" && dbscanResult ? <div className="equation-strip">
              <span>Discovered</span>
              <strong>{dbscanResult.clusterCount} {dbscanResult.clusterCount === 1 ? "cluster" : "clusters"} · {dbscanResult.noiseCount} noise</strong>
              <span className="epoch-chip">ε = {dbscanEps.toFixed(2)} · MinPts = {dbscanMinPts}</span>
            </div> : algorithm === "kmeans" ? <div className="equation-strip">
              <span>Current iteration</span>
              <strong>{clusterSnapshot ? `${clusterSnapshot.iteration} / ${clusterTraining?.total_iterations}` : "Train to see clusters"}</strong>
              <span className="epoch-chip">{clusterSnapshot ? `${clusterTraining?.settings.clusters} clusters` : "No run"}</span>
            </div> : algorithm === "knn" ? <div className="equation-strip">
              <span>Prediction</span>
              <strong>{knnResult ? `${yLabel} ≈ ${format(knnResult.prediction)}` : "Enter X to predict Y"}</strong>
              <span className="epoch-chip">K = {neighbors}</span>
            </div> : algorithm === "naive-bayes" ? <div className="equation-strip">
              <span>Predicted class</span>
              <strong>{naiveBayesResult ? `${naiveBayesResult.prediction} (${format(naiveBayesResult.posteriors[0].probability * 100, 1)}%)` : "Enter both features to classify"}</strong>
              <span className="epoch-chip">{classes.length} classes · Bayes' theorem</span>
            </div> : algorithm === "decision-tree" ? <div className="equation-strip">
              <span>Predicted class</span>
              <strong>{treeResult ? `${treeResult.prediction} (${format(treeResult.confidence * 100, 0)}% leaf purity)` : "Enter both features to classify"}</strong>
              <span className="epoch-chip">{treeSummary ? `Depth ${treeSummary.maxDepth} · ${treeSummary.leaves} leaves` : `Max depth ${treeDepth}`}</span>
            </div> : <div className="equation-strip">
              <span>Predicted class</span>
              <strong>{classResult?.prediction ?? centroidResult?.prediction ?? "Enter both features to classify"}</strong>
              <span className="epoch-chip">{algorithm === "centroid" ? `${centroids.length} class centers` : `K = ${neighbors}`}</span>
            </div>}
          </section>

          {algorithm === "dbscan" && dbscanResult && <section className="panel prediction-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Density parameters</h3><span>Adjust neighborhood radius (scaled ε) and minimum points (MinPts) to explore core, border, and noise points.</span></div></div>
              <div className="panel-head-actions">
                {dbscanSuggestedEps !== null && Math.abs(dbscanSuggestedEps - dbscanEps) > 1e-6 && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    title="Geometric knee from the sorted k-distance curve"
                    onClick={() => setDbscanEps(dbscanSuggestedEps)}
                  >
                    Try ε hint ({dbscanSuggestedEps.toFixed(2)})
                  </button>
                )}
                {(dbscanEps !== 0.35 || dbscanMinPts !== 3) && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => { setDbscanEps(0.35); setDbscanMinPts(3); }}
                  >
                    Reset ε=0.35, MinPts=3
                  </button>
                )}
              </div>
            </div>
            <div className="dbscan-controls">
              <div>
                <label className="field-label" htmlFor="dbscan-eps">Radius ε: {dbscanEps.toFixed(2)}</label>
                <input id="dbscan-eps" type="range" min={0.1} max={1} step={0.05} value={dbscanEps}
                  onChange={(event) => setDbscanEps(Number(event.target.value))} />
              </div>
              <div>
                <label className="field-label" htmlFor="dbscan-minpts">MinPts: {dbscanMinPts}</label>
                <input id="dbscan-minpts" type="range" min={2} max={8} step={1} value={dbscanMinPts}
                  onChange={(event) => setDbscanMinPts(Number(event.target.value))} />
              </div>
            </div>
            <div className="quick-presets" role="group" aria-label="Quick compare epsilon at active MinPts" style={{ marginTop: 8, flexWrap: "wrap" }}>
              {[0.2, 0.3, 0.4, 0.5, 0.65].map((epsVal) => {
                const preview = runDbscan(points, epsVal, dbscanMinPts);
                const isActive = Math.abs(dbscanEps - epsVal) < 0.005;
                return (
                  <button
                    key={epsVal}
                    type="button"
                    aria-pressed={isActive}
                    className={isActive ? "is-active" : ""}
                    onClick={() => setDbscanEps(epsVal)}
                  >
                    ε={epsVal.toFixed(2)}: {preview.clusterCount}c / {preview.noiseCount}n
                  </button>
                );
              })}
            </div>
            <div className="quick-presets" role="group" aria-label="Quick compare MinPts at active epsilon" style={{ marginTop: 8, flexWrap: "wrap" }}>
              {[2, 3, 4, 5, 6].map((mp) => {
                const preview = runDbscan(points, dbscanEps, mp);
                return (
                  <button
                    key={mp}
                    type="button"
                    aria-pressed={dbscanMinPts === mp}
                    className={dbscanMinPts === mp ? "is-active" : ""}
                    onClick={() => setDbscanMinPts(mp)}
                  >
                    MinPts={mp}: {preview.clusterCount}c / {preview.noiseCount}n
                  </button>
                );
              })}
            </div>
            <div className="dataset-summary-grid">
              <div className="summary-stat"><span>Core points</span><strong>{dbscanResult.coreCount}</strong><small>≥ {dbscanMinPts} neighbors within ε</small></div>
              <div className="summary-stat"><span>Border points</span><strong>{dbscanResult.borderCount}</strong><small>Reachable from a core point</small></div>
              <div className="summary-stat"><span>Noise / outliers</span><strong>{dbscanResult.noiseCount}</strong><small>Marked with × on the map</small></div>
            </div>
            {dbscanResult.labels.length > 0 && (() => {
              const totalPts = dbscanResult.labels.length;
              const noisePct = (dbscanResult.noiseCount / totalPts) * 100;
              const largest = dbscanResult.clusterSizes.length ? Math.max(...dbscanResult.clusterSizes) : 0;
              const avgSize = dbscanResult.clusterCount > 0
                ? dbscanResult.clusterSizes.reduce((s, c) => s + c, 0) / dbscanResult.clusterCount
                : 0;
              return (
                <div className="convergence-strip" aria-label="DBSCAN cluster statistics">
                  <span className="class-balance-chip"><strong>Noise share</strong><span>{format(noisePct, 1)}%</span></span>
                  <span className="class-balance-chip"><strong>Largest cluster</strong><span>{largest > 0 ? `${largest} pts` : "—"}</span></span>
                  <span className="class-balance-chip"><strong>Avg cluster size</strong><span>{avgSize > 0 ? `${format(avgSize, 1)} pts` : "—"}</span></span>
                  {dbscanSilhouette && (
                    <span className="class-balance-chip" title={`Silhouette computed across non-noise points: ${dbscanSilhouette.label}`}>
                      <strong>Silhouette (no noise)</strong>
                      <span>{format(dbscanSilhouette.mean, 3)}</span>
                    </span>
                  )}
                </div>
              );
            })()}
            {dbscanResult.labels.length > 0 && (
              <div className="cluster-share-wrap" aria-label="DBSCAN cluster and noise balance">
                <div className="cluster-share-bar">
                  {dbscanResult.clusterSizes.map((count, group) => {
                    if (count === 0) return null;
                    const pct = (count / dbscanResult.labels.length) * 100;
                    return (
                      <span
                        key={group}
                        title={`Cluster ${group + 1}: ${count} points (${format(pct, 1)}%)`}
                        style={{ width: `${pct}%`, backgroundColor: classificationColors[group % classificationColors.length] }}
                      />
                    );
                  })}
                  {dbscanResult.noiseCount > 0 && (
                    <span
                      title={`Noise: ${dbscanResult.noiseCount} points (${format((dbscanResult.noiseCount / dbscanResult.labels.length) * 100, 1)}%)`}
                      style={{ width: `${(dbscanResult.noiseCount / dbscanResult.labels.length) * 100}%`, backgroundColor: "var(--muted)" }}
                    />
                  )}
                </div>
                <div className="cluster-share-legend">
                  {dbscanResult.clusterSizes.map((count, group) => (
                    <span key={group}>
                      <i style={{ backgroundColor: classificationColors[group % classificationColors.length] }} />
                      C{group + 1}: {count} ({format((count / dbscanResult.labels.length) * 100, 0)}%)
                    </span>
                  ))}
                  {dbscanResult.noiseCount > 0 && (
                    <span>
                      <i style={{ backgroundColor: "var(--muted)" }} />
                      Noise: {dbscanResult.noiseCount} ({format((dbscanResult.noiseCount / dbscanResult.labels.length) * 100, 0)}%)
                    </span>
                  )}
                </div>
                <div className="cluster-share-bar" style={{ marginTop: 10 }} aria-label="Point role breakdown">
                  {dbscanResult.coreCount > 0 && (
                    <span
                      title={`Core: ${dbscanResult.coreCount} (${format((dbscanResult.coreCount / dbscanResult.labels.length) * 100, 1)}%)`}
                      style={{ width: `${(dbscanResult.coreCount / dbscanResult.labels.length) * 100}%`, backgroundColor: "#4e9a81" }}
                    />
                  )}
                  {dbscanResult.borderCount > 0 && (
                    <span
                      title={`Border: ${dbscanResult.borderCount} (${format((dbscanResult.borderCount / dbscanResult.labels.length) * 100, 1)}%)`}
                      style={{ width: `${(dbscanResult.borderCount / dbscanResult.labels.length) * 100}%`, backgroundColor: "#d69e2e" }}
                    />
                  )}
                  {dbscanResult.noiseCount > 0 && (
                    <span
                      title={`Noise: ${dbscanResult.noiseCount} (${format((dbscanResult.noiseCount / dbscanResult.labels.length) * 100, 1)}%)`}
                      style={{ width: `${(dbscanResult.noiseCount / dbscanResult.labels.length) * 100}%`, backgroundColor: "var(--muted)" }}
                    />
                  )}
                </div>
                <div className="cluster-share-legend">
                  <span><i style={{ backgroundColor: "#4e9a81" }} /> Core: {format((dbscanResult.coreCount / dbscanResult.labels.length) * 100, 0)}%</span>
                  <span><i style={{ backgroundColor: "#d69e2e" }} /> Border: {format((dbscanResult.borderCount / dbscanResult.labels.length) * 100, 0)}%</span>
                  <span><i style={{ backgroundColor: "var(--muted)" }} /> Noise: {format((dbscanResult.noiseCount / dbscanResult.labels.length) * 100, 0)}%</span>
                </div>
              </div>
            )}
            {dbscanKDistances.length > 0 && (
              <>
                <div className="panel-head-row" style={{ marginTop: 10, justifyContent: "flex-end" }}>
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => {
                      const csv = serializeCsv(
                        ["rank", `k${dbscanMinPts}_distance`],
                        dbscanKDistances.map((d, i) => [i + 1, d.toFixed(6)]),
                      );
                      void navigator.clipboard.writeText(csv)
                        .then(() => {
                          setCopiedKDist(true);
                          window.setTimeout(() => setCopiedKDist(false), 1800);
                        })
                        .catch(() => setError("Could not copy k-distances in this browser."));
                    }}
                  >
                    {copiedKDist ? "Copied!" : "Copy k-distances CSV"}
                  </button>
                </div>
                <KDistanceChart distances={dbscanKDistances} eps={dbscanEps} minPts={dbscanMinPts} suggestedEps={dbscanSuggestedEps} onSelectEps={setDbscanEps} />
              </>
            )}
            {(() => {
              const rows = summarizeDbscanClusters(points, dbscanResult);
              if (!rows.length && dbscanResult.noiseCount === 0) return null;
              return (
                <div className="top-residuals">
                  <div className="panel-head-row" style={{ alignItems: "center" }}>
                    <div className="top-residuals-title" style={{ margin: 0 }}>Discovered cluster summary</div>
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["cluster", "points", "core", "border", "share", `mean_${xLabel}`, `mean_${yLabel}`],
                          rows.map((r) => [
                            `Cluster ${r.clusterId + 1}`,
                            r.count,
                            r.coreCount,
                            r.borderCount,
                            r.share.toFixed(4),
                            r.meanX.toFixed(4),
                            r.meanY.toFixed(4),
                          ]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedClusters(true);
                            window.setTimeout(() => setCopiedClusters(false), 1800);
                          })
                          .catch(() => setError("Could not copy DBSCAN cluster summary in this browser."));
                      }}
                    >
                      {copiedClusters ? "Copied!" : "Copy clusters"}
                    </button>
                  </div>
                  <div className="comparison-scroll">
                    <table className="comparison-table" aria-label="DBSCAN cluster summary">
                      <thead><tr><th scope="col">Group</th><th scope="col">Points</th><th scope="col">Core / border</th><th scope="col">Share</th><th scope="col">Mean ({xLabel}, {yLabel})</th></tr></thead>
                      <tbody>
                        {rows.map((r) => (
                          <tr key={r.clusterId}>
                            <th scope="row">
                              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                                <i style={{ width: 8, height: 8, borderRadius: "50%", backgroundColor: classificationColors[r.clusterId % classificationColors.length], display: "inline-block" }} />
                                Cluster {r.clusterId + 1}
                              </span>
                            </th>
                            <td>{r.count}</td>
                            <td>{r.coreCount} / {r.borderCount}</td>
                            <td>{format(r.share * 100, 1)}%</td>
                            <td>({format(r.meanX)}, {format(r.meanY)})</td>
                          </tr>
                        ))}
                        {dbscanResult.noiseCount > 0 && (
                          <tr>
                            <th scope="row">Noise / outliers</th>
                            <td>{dbscanResult.noiseCount}</td>
                            <td>—</td>
                            <td>{format((dbscanResult.noiseCount / (points.length || 1)) * 100, 1)}%</td>
                            <td>—</td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              );
            })()}
          </section>}

          {algorithm === "polynomial" && <section className="panel prediction-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Polynomial degree &amp; prediction</h3><span>{polyModel ? `${formatPolynomialEquation(polyModel, 2)} · where z = (x − ${format(polyModel.meanX)}) / ${format(polyModel.scaleX)}` : "Fits centered normal equations in the browser · click the chart or enter X to predict Y."}</span></div></div>
              <div className="quick-presets">
                {polyModel && (
                  <button
                    type="button"
                    onClick={() => {
                      const text = `${formatPolynomialEquation(polyModel, 4)} where z = (x - ${format(polyModel.meanX, 4)}) / ${format(polyModel.scaleX, 4)}`;
                      void navigator.clipboard.writeText(text)
                        .then(() => {
                          setCopiedEquation(true);
                          window.setTimeout(() => setCopiedEquation(false), 1800);
                        })
                        .catch(() => setError("Could not copy equation in this browser."));
                    }}
                  >
                    {copiedEquation ? "Copied!" : "Copy equation"}
                  </button>
                )}
                {polyModel && linearX !== null && polyPrediction !== null && Number.isFinite(polyPrediction) && (
                  <button
                    type="button"
                    onClick={() => {
                      const text = `${xLabel} = ${format(linearX, 4)} → predicted ${yLabel} = ${format(polyPrediction, 4)} (Poly degree ${polyModel.degree}${polyAlpha > 0 ? `, Ridge λ=${polyAlpha}` : ""})`;
                      void navigator.clipboard.writeText(text)
                        .then(() => {
                          setCopiedPrediction("polynomial");
                          window.setTimeout(() => setCopiedPrediction((p) => (p === "polynomial" ? null : p)), 1800);
                        })
                        .catch(() => setError("Could not copy prediction in this browser."));
                    }}
                  >
                    {copiedPrediction === "polynomial" ? "Copied!" : "Copy prediction"}
                  </button>
                )}
                <button type="button" onClick={fillQueryMean}>Try mean</button>
                <button type="button" onClick={fillQueryRandom}>Try random</button>
                {polyAlpha > 0 && (
                  <button type="button" onClick={() => setPolyAlpha(0)}>Reset λ=0</button>
                )}
              </div>
            </div>
            <div className="column-grid">
              <div>
                <label className="field-label" htmlFor="poly-degree">Polynomial degree</label>
                <div className="select-wrap">
                  <select id="poly-degree" value={polyDegree} onChange={(event) => setPolyDegree(Number(event.target.value))}>
                    {[1, 2, 3, 4].map((value) => <option key={value} value={value}>Degree {value}{value === 1 ? " (linear)" : value === 2 ? " (quadratic)" : value === 3 ? " (cubic)" : " (quartic)"}</option>)}
                  </select><ChevronDown size={16} />
                </div>
              </div>
              <div>
                <label className="field-label" htmlFor="poly-alpha">Ridge L2 (λ)</label>
                <div className="select-wrap">
                  <select id="poly-alpha" value={polyAlpha} onChange={(event) => setPolyAlpha(Number(event.target.value))}>
                    {[0, 0.01, 0.1, 1, 5, 10].map((value) => <option key={value} value={value}>{value === 0 ? "0 (none)" : `λ = ${value}`}</option>)}
                  </select><ChevronDown size={16} />
                </div>
              </div>
            </div>
            <div className="prediction-row">
              <label htmlFor="poly-predict-x">{xLabel} (X)</label>
              <input id="poly-predict-x" type="number" inputMode="decimal" value={linearInput}
                onChange={(event) => setLinearInput(event.target.value)} placeholder="Enter an X value" />
              <div className="prediction-result" aria-live="polite">
                <span>Predicted {yLabel}</span>
                <strong>{polyPrediction !== null && Number.isFinite(polyPrediction) ? format(polyPrediction) : "—"}</strong>
              </div>
            </div>
            {polyModel && linearX !== null && Number.isFinite(linearX) && points.length > 0 && (() => {
              const minX = Math.min(...points.map((p) => p.x));
              const maxX = Math.max(...points.map((p) => p.x));
              if (linearX >= minX && linearX <= maxX) return null;
              return (
                <div className="convergence-strip" role="status" aria-live="polite">
                  <span className="overfit-chip">
                    Extrapolating outside [{format(minX)}, {format(maxX)}] — degree {polyModel.degree} polynomials can diverge sharply beyond training data.
                  </span>
                </div>
              );
            })()}
            {polySweep.length > 0 && (() => {
              const diagnosis = diagnosePolynomialFit(polySweep, polyDegree);
              const linearRow = polySweep.find((r) => r.degree === 1);
              const activeRow = polySweep.find((r) => r.degree === polyDegree);
              const vsLinearPct = polyDegree > 1 && linearRow?.cvRmse && activeRow?.cvRmse !== null && activeRow?.cvRmse !== undefined && linearRow.cvRmse > 0
                ? ((linearRow.cvRmse - activeRow.cvRmse) / linearRow.cvRmse) * 100
                : null;
              return (
              <>
                {(diagnosis || vsLinearPct !== null) && (
                  <div className="convergence-strip" role="status" aria-live="polite" style={{ alignItems: "center" }}>
                    {diagnosis && (
                      <span className={diagnosis.status === "overfitting" ? "overfit-chip" : "class-balance-chip"}>
                        <strong>Fit check</strong>
                        <span>{diagnosis.label}</span>
                      </span>
                    )}
                    {vsLinearPct !== null && (
                      <span className="class-balance-chip" title="Held-out CV RMSE change relative to Degree 1 (linear)">
                        <strong>vs Linear (d=1)</strong>
                        <span>{vsLinearPct >= 0 ? `−${format(vsLinearPct, 1)}% RMSE` : `+${format(Math.abs(vsLinearPct), 1)}% RMSE`}</span>
                      </span>
                    )}
                    {diagnosis && diagnosis.bestDegree !== polyDegree && (
                      <button
                        type="button"
                        className="inline-degree-btn"
                        onClick={() => setPolyDegree(diagnosis.bestDegree)}
                      >
                        Best CV: Degree {diagnosis.bestDegree} (RMSE {format(diagnosis.bestCvRmse)})
                      </button>
                    )}
                  </div>
                )}
                <PolynomialSweepChart rows={polySweep} activeDegree={polyDegree} onSelect={setPolyDegree} />
                <div className="comparison-scroll"><table className="comparison-table" aria-label="Polynomial degree comparison">
              <thead><tr><th scope="col">Degree</th><th scope="col">Train RMSE</th><th scope="col">CV RMSE</th><th scope="col">Adj R²</th><th scope="col">AIC</th><th scope="col">BIC</th></tr></thead>
              <tbody>{polySweep.map((row) => (
                <tr key={row.degree}>
                  <th scope="row">
                    <button type="button" className={`inline-degree-btn${row.degree === polyDegree ? " is-active" : ""}`} onClick={() => setPolyDegree(row.degree)}>
                      Degree {row.degree}
                    </button>
                  </th>
                  <td>{format(row.trainRmse)}</td>
                  <td>{row.cvRmse === null ? "—" : format(row.cvRmse)}</td>
                  <td>{row.adjR2 === null ? "—" : format(row.adjR2, 3)}</td>
                  <td>{row.aic === null ? "—" : format(row.aic, 1)}</td>
                  <td>{row.bic === null ? "—" : format(row.bic, 1)}</td>
                </tr>
              ))}</tbody>
            </table></div>
              </>
              );
            })()}
            {polyModel && polyModel.scaledCoeffs.length > 1 && (() => {
              const terms = polyModel.scaledCoeffs.slice(1);
              const maxMag = Math.max(1e-9, ...terms.map((c) => Math.abs(c)));
              const labels = ["z (w₁)", "z² (w₂)", "z³ (w₃)", "z⁴ (w₄)"];
              return (
                <div className="top-residuals">
                  <div className="panel-head-row" style={{ alignItems: "center" }}>
                    <div className="top-residuals-title" style={{ margin: 0 }}>Standardized term weights {polyAlpha > 0 ? `(shrunk by Ridge λ = ${polyAlpha})` : "(unregularized)"}</div>
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["power", "term", "scaled_coeff", "degree", "ridge_lambda", "mean_x", "scale_x"],
                          polyModel.scaledCoeffs.map((coef, power) => [
                            power,
                            power === 0 ? "intercept" : power === 1 ? "z" : `z^${power}`,
                            coef.toFixed(6),
                            polyModel.degree,
                            polyModel.alpha,
                            polyModel.meanX.toFixed(6),
                            polyModel.scaleX.toFixed(6),
                          ]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedPolyCoeffs(true);
                            window.setTimeout(() => setCopiedPolyCoeffs(false), 1800);
                          })
                          .catch(() => setError("Could not copy polynomial coefficients in this browser."));
                      }}
                    >
                      {copiedPolyCoeffs ? "Copied!" : "Copy coefficients"}
                    </button>
                  </div>
                  <div className="importance-bars" aria-label="Polynomial coefficient magnitudes">
                    {terms.map((coef, i) => (
                      <div className="importance-row" key={labels[i]}>
                        <span className="importance-label">{labels[i]}</span>
                        <div className="importance-track">
                          <div className="importance-fill" style={{ width: `${(Math.abs(coef) / maxMag) * 100}%`, backgroundColor: coef < 0 ? "#e58d82" : "var(--accent)" }} />
                        </div>
                        <span className="importance-val">{coef > 0 ? "+" : ""}{format(coef, 3)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}
          </section>}
          {algorithm === "polynomial" && polyModel && polyResiduals.length > 0 && (() => {
            const polyDiag = diagnosticsFromErrors(polyResiduals.map((r) => r.error));
            const df = polyResiduals.length - polyModel.degree - 1;
            const polyRse = df > 0 ? Math.sqrt((polyModel.mse * polyResiduals.length) / df) : null;
            return (
          <section className="panel residual-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Residuals (degree {polyModel.degree})</h3>
                <span>Actual minus predicted · RMSE {format(polyModel.rmse)}{polyRse !== null ? ` · RSE ${format(polyRse)}` : ""} · MAE {format(polyModel.mae)}. Look for curved patterns disappearing as degree fits the trend.</span>
              </div></div>
              <button
                type="button"
                className="inline-degree-btn"
                onClick={() => {
                  const totalSq = polyResiduals.reduce((acc, r) => acc + r.error * r.error, 0);
                  const csv = serializeCsv(
                    [xLabel, "actual", "predicted", "residual", "sq_error_share"],
                    polyResiduals.map((r) => [
                      r.x,
                      r.actual,
                      r.predicted.toFixed(6),
                      r.error.toFixed(6),
                      totalSq > 0 ? ((r.error * r.error) / totalSq).toFixed(6) : "0",
                    ]),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedResiduals("polynomial");
                      window.setTimeout(() => setCopiedResiduals((p) => (p === "polynomial" ? null : p)), 1800);
                    })
                    .catch(() => setError("Could not copy residuals in this browser."));
                }}
              >
                {copiedResiduals === "polynomial" ? "Copied!" : "Copy CSV"}
              </button>
            </div>
            <ResidualChart points={points} snapshot={null} xLabel={xLabel} customResiduals={polyResiduals} />
            <div className="convergence-strip" aria-label="Polynomial residual diagnostics">
              <span className="class-balance-chip"><strong>Bias (mean)</strong><span>{polyDiag.mean > 0 ? "+" : ""}{format(polyDiag.mean, 3)}</span></span>
              <span className="class-balance-chip"><strong>Skewness</strong><span>{format(polyDiag.skewness, 2)} ({describeSkewness(polyDiag.skewness)})</span></span>
              <span className="class-balance-chip"><strong>|z| &gt; 2 outliers</strong><span>{polyDiag.standardizedOutliers}</span></span>
              <span className="class-balance-chip" title="Normal residuals typically have ~68% within ±1 SD and ~95% within ±2 SD">
                <strong>Within ±1 / ±2 SD</strong>
                <span>{format(polyDiag.within1SdShare * 100, 0)}% / {format(polyDiag.within2SdShare * 100, 0)}%</span>
              </span>
            </div>
            {polyTopErrors.length > 0 && <div className="top-residuals">
              <div className="top-residuals-title">Largest errors (degree {polyModel.degree})</div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Largest polynomial residuals">
                  <thead><tr><th scope="col">{xLabel}</th><th scope="col">Actual</th><th scope="col">Predicted</th><th scope="col">Residual</th><th scope="col">Share of MSE</th></tr></thead>
                  <tbody>{polyTopErrors.map((item) => (
                    <tr key={item.idx}>
                      <th scope="row">{format(item.x)}</th>
                      <td>{format(item.actual)}</td>
                      <td>{format(item.predicted)}</td>
                      <td>{item.error > 0 ? "+" : ""}{format(item.error)}</td>
                      <td>{format(item.share * 100, 1)}%</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </div>}
          </section>
            );
          })()}

          {algorithm === "linear" && training && <section className="panel prediction-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Predict with the final model</h3><span>Final equation: {equation(training.final_slope, training.final_intercept)} · after {training.total_epochs} epochs</span></div></div>
              <div className="quick-presets">
                <button type="button" onClick={fillQueryMean}>Try mean</button>
                <button type="button" onClick={fillQueryRandom}>Try random</button>
                {linearX !== null && linearPrediction !== null && Number.isFinite(linearPrediction) && (
                  <button
                    type="button"
                    onClick={() => {
                      const text = `${xLabel} = ${format(linearX, 4)} → predicted ${yLabel} = ${format(linearPrediction, 4)} (Linear GD epoch ${training.total_epochs})`;
                      void navigator.clipboard.writeText(text)
                        .then(() => {
                          setCopiedPrediction("linear");
                          window.setTimeout(() => setCopiedPrediction((p) => (p === "linear" ? null : p)), 1800);
                        })
                        .catch(() => setError("Could not copy prediction in this browser."));
                    }}
                  >
                    {copiedPrediction === "linear" ? "Copied!" : "Copy prediction"}
                  </button>
                )}
              </div>
            </div>
            <div className="prediction-row">
              <label htmlFor="linear-predict-x">{xLabel} (X)</label>
              <input id="linear-predict-x" type="number" inputMode="decimal" value={linearInput}
                onChange={(event) => setLinearInput(event.target.value)} placeholder="Enter an X value" />
              <div className="prediction-result" aria-live="polite">
                <span>Predicted {yLabel}</span>
                <strong>{linearPrediction !== null && Number.isFinite(linearPrediction) ? format(linearPrediction) : "—"}</strong>
              </div>
            </div>
            {linearInput && linearX === null && <p className="field-error">Enter a finite X value within ±1e12.</p>}
            {linearPrediction !== null && !Number.isFinite(linearPrediction) && <p className="field-error">This X value produces a result outside the supported numeric range.</p>}
            {linearX !== null && (linearX < Math.min(...points.map((point) => point.x)) || linearX > Math.max(...points.map((point) => point.x))) &&
              <p className="side-hint">This is outside the training data range, so the prediction is an extrapolation.</p>}
          </section>}

          {algorithm === "knn" && <section className="panel prediction-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Find a prediction</h3><span>The closest {neighbors} X values determine the average Y.</span></div></div>
              <div className="quick-presets">
                <button type="button" onClick={fillQueryMean}>Try mean</button>
                <button type="button" onClick={fillQueryRandom}>Try random</button>
              </div>
            </div>
            <div className="column-grid">
              <div>
                <label className="field-label" htmlFor="neighbor-count">Nearest neighbors (K)</label>
                <div className="select-wrap">
                  <select id="neighbor-count" value={neighbors} onChange={(event) => setNeighbors(Number(event.target.value))}>
                    {[1, 3, 5, 7, 9].map((value) => <option key={value} value={value}>{value} neighbors</option>)}
                  </select><ChevronDown size={16} />
                </div>
              </div>
              <div>
                <label className="field-label" htmlFor="reg-knn-weight">Weighting</label>
                <div className="select-wrap">
                  <select id="reg-knn-weight" value={knnWeighting} onChange={(event) => setKnnWeighting(event.target.value as KnnWeighting)}>
                    <option value="uniform">Uniform</option>
                    <option value="distance">Inverse distance (1/d)</option>
                  </select><ChevronDown size={16} />
                </div>
              </div>
            </div>
            <div className="prediction-row">
              <label htmlFor="knn-predict-x">{xLabel} (X)</label>
              <input id="knn-predict-x" type="number" inputMode="decimal" value={knnInput}
                onChange={(event) => setKnnInput(event.target.value)} placeholder="Enter an X value" />
              <div className="prediction-result" aria-live="polite">
                <span>Predicted {yLabel}</span><strong>{knnResult ? format(knnResult.prediction) : "—"}</strong>
              </div>
            </div>
            {knnInput && knnX === null && <p className="field-error">Enter a finite X value within ±1e12.</p>}
            {selectionError && <p className="field-error">{selectionError}</p>}
            {knnX !== null && points.length > 0 && (knnX < Math.min(...points.map((p) => p.x)) || knnX > Math.max(...points.map((p) => p.x))) && (
              <p className="side-hint">Outside the training X range: KNN repeats the average of the nearest edge points and cannot extrapolate linear trends.</p>
            )}
            {knnResult && knnX !== null && points.length > knnResult.neighbors.length && (() => {
              const lastDist = knnResult.neighbors[knnResult.neighbors.length - 1].distance;
              const chosenSet = new Set(knnResult.neighbors.map((n) => n.index));
              const hasTie = points.some((p, i) => !chosenSet.has(i) && Math.abs(Math.abs(p.x - knnX) - lastDist) < 1e-12);
              return hasTie ? <p className="side-hint">Exact distance tie detected at the K-th neighbor boundary; dataset order breaks ties.</p> : null;
            })()}
            <p className="side-hint">KNN averages nearby Y values. It does not train over epochs.</p>
          </section>}

          {(isClassification || (algorithm === "logistic" && logisticSnapshot) || (algorithm === "perceptron" && perceptronSnapshot)) && <section className="panel prediction-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Classify a new point</h3><span>{algorithm === "centroid" ? "Each class is represented by the mean of its labeled points." : algorithm === "naive-bayes" ? "Gaussian distributions and Bayes' Theorem calculate class probabilities." : algorithm === "decision-tree" ? "Axis-aligned splits chosen by Gini impurity route each point to a leaf." : algorithm === "perceptron" ? `Evaluated using the Perceptron boundary at epoch ${perceptronSnapshot?.epoch ?? 0}.` : algorithm === "logistic" ? `Evaluated using the sigmoid boundary at epoch ${logisticSnapshot?.epoch ?? 0}.` : "Nearby labeled examples vote for the predicted category."}</span></div></div>
              <div className="quick-presets">
                <button type="button" onClick={fillQueryMean}>Try mean</button>
                <button type="button" onClick={fillQueryRandom}>Try random</button>
              </div>
            </div>
            {algorithm === "knn-class" && <div className="column-grid">
              <div>
                <label className="field-label" htmlFor="class-neighbor-count">Nearest neighbors (K)</label>
                <div className="select-wrap">
                  <select id="class-neighbor-count" value={neighbors} onChange={(event) => setNeighbors(Number(event.target.value))}>
                    {[1, 3, 5, 7, 9].map((value) => <option key={value} value={value}>{value} neighbors</option>)}
                  </select><ChevronDown size={16} />
                </div>
              </div>
              <div>
                <label className="field-label" htmlFor="class-knn-weight">Weighting</label>
                <div className="select-wrap">
                  <select id="class-knn-weight" value={knnWeighting} onChange={(event) => setKnnWeighting(event.target.value as KnnWeighting)}>
                    <option value="uniform">Uniform</option>
                    <option value="distance">Inverse distance (1/d)</option>
                  </select><ChevronDown size={16} />
                </div>
              </div>
            </div>}
            {algorithm === "decision-tree" && <div className="prediction-settings">
              <label className="field-label" htmlFor="tree-max-depth">Max tree depth</label>
              <div className="select-wrap">
                <select id="tree-max-depth" value={treeDepth} onChange={(event) => setTreeDepth(Number(event.target.value))}>
                  {[1, 2, 3, 4].map((value) => <option key={value} value={value}>{value} {value === 1 ? "level" : "levels"}</option>)}
                </select><ChevronDown size={16} />
              </div>
            </div>}
            <div className="classification-query-grid">
              <div><label className="field-label" htmlFor="class-query-x">{xLabel}</label>
                <input id="class-query-x" type="number" inputMode="decimal" value={classInputX}
                  onChange={(event) => setClassInputX(event.target.value)} placeholder="Enter first feature" /></div>
              <div><label className="field-label" htmlFor="class-query-y">{yLabel}</label>
                <input id="class-query-y" type="number" inputMode="decimal" value={classInputY}
                  onChange={(event) => setClassInputY(event.target.value)} placeholder="Enter second feature" /></div>
              <div className="prediction-result" aria-live="polite"><span>Predicted class</span>
                <strong>{classResult?.prediction ?? centroidResult?.prediction ?? naiveBayesResult?.prediction ?? treeResult?.prediction ?? perceptronPrediction?.prediction ?? logisticPrediction?.prediction ?? "—"}</strong></div>
            </div>
            {((classInputX && classX === null) || (classInputY && classY === null)) &&
              <p className="field-error">Enter finite feature values within ±1e12.</p>}
            {selectionError && <p className="field-error" role="alert">{selectionError}</p>}
            {classResult && <p className="side-hint">Neighbor votes: {classResult.votes.map((vote) => `${vote.label} ${vote.count}`).join(" · ")}. Ties go to the class of the closest neighbor.</p>}
            {naiveBayesResult && <p className="side-hint">Posterior probabilities: {naiveBayesResult.posteriors.map((p) => `${p.label} ${format(p.probability * 100, 1)}%`).join(" · ")}.</p>}
            {treeResult && <p className="side-hint">Decision path: {treeResult.path.map((step) => `${step.feature === "x" ? xLabel : yLabel} ${step.operator} ${format(step.threshold, 3)}`).join(" → ")} → {treeResult.prediction} ({treeResult.leafCounts.map((c) => `${c.label} ${c.count}`).join(", ")}).</p>}
            {perceptronPrediction && perceptronSnapshot && displayClasses.length === 2 && (() => {
              const norm = Math.hypot(perceptronSnapshot.w1, perceptronSnapshot.w2);
              const dist = norm > 0 ? Math.abs(perceptronPrediction.score) / norm : null;
              return (
                <p className="side-hint">
                  Raw score w·x + b = {format(perceptronPrediction.score, 3)} → {perceptronPrediction.score >= 0 ? `≥ 0 (${displayClasses[1]})` : `< 0 (${displayClasses[0]})`}{dist !== null ? ` · distance to boundary ≈ ${format(dist, 3)}` : ""}.
                </p>
              );
            })()}
            {logisticPrediction && logisticSnapshot && displayClasses.length === 2 && (() => {
              const norm = Math.hypot(logisticSnapshot.w1, logisticSnapshot.w2);
              const tLogit = Math.log(logisticThreshold / (1 - logisticThreshold));
              const dist = norm > 0 ? Math.abs(logisticPrediction.logit - tLogit) / norm : null;
              const odds = Math.exp(Math.min(20, Math.max(-20, logisticPrediction.logit)));
              const oddsLabel = logisticPrediction.logit > 7 ? ">1,000:1" : logisticPrediction.logit < -7 ? "<0.001:1" : `${format(odds, 2)}:1`;
              return (
                <p className="side-hint">
                  P({displayClasses[1]}) = {format(logisticPrediction.probabilityPositive * 100, 1)}% · P({displayClasses[0]}) = {format(logisticPrediction.probabilityNegative * 100, 1)}% · odds = {oddsLabel} · logit z = {format(logisticPrediction.logit, 3)}{dist !== null ? ` · distance to boundary ≈ ${format(dist, 3)}` : ""}.
                </p>
              );
            })()}
            {algorithm === "centroid" && <p className="side-hint">The diamonds show class centers. The closest center determines the prediction; exact ties use the first class in the data. No training epochs are needed.</p>}
            {algorithm === "naive-bayes" && <p className="side-hint">Diamonds mark class feature means. The normal distribution evaluates likelihood for each class, multiplied by prior probability. No backend request is needed.</p>}
            {algorithm === "decision-tree" && <p className="side-hint">Dashed lines show learned split thresholds inside their parent regions. Higher depth fits finer boxes but can overfit small samples.</p>}
            {algorithm === "logistic" && <p className="side-hint">The dashed line marks P = {logisticThreshold.toFixed(2)} (logit z = {format(Math.log(logisticThreshold / (1 - logisticThreshold)), 2)}). Move the training timeline to see how probabilities evolve over epochs.</p>}
            {algorithm === "knn-class" && <p className="side-hint">Distance uses both features, scaled to their training ranges. No backend request is needed.</p>}
          </section>}

          {algorithm === "knn" && knnEval && knnSweep && <section className="panel eval-panel">
            <div className="eval-head">
              <div className="panel-title"><div>
                <h3>Held-out cross-validation (K = {neighbors})</h3>
                <span>{knnEval.method === "leave-one-out" ? "Leave-one-out" : "10-fold"} error across {knnEval.evaluated} points · lower RMSE is better</span>
              </div></div>
              <div className="panel-head-actions">
                {knnAltEval && (() => {
                  const altLabel = knnWeighting === "uniform" ? "1/d" : "uniform";
                  const delta = knnAltEval.rmse - knnEval.rmse;
                  return (
                    <button
                      type="button"
                      className="inline-degree-btn"
                      title={`Switch to ${altLabel} weighting at K=${neighbors} (CV RMSE ${format(knnAltEval.rmse)})`}
                      onClick={() => setKnnWeighting((prev) => (prev === "uniform" ? "distance" : "uniform"))}
                    >
                      {altLabel}: {delta > 0 ? "+" : ""}{format(delta)} RMSE
                    </button>
                  );
                })()}
                {(() => {
                  const bestRow = knnSweep.reduce((best, r) => (r.rmse < best.rmse ? r : best), knnSweep[0]);
                  if (!bestRow || bestRow.k === neighbors) return null;
                  return (
                    <button type="button" className="inline-degree-btn" onClick={() => setNeighbors(bestRow.k)}>
                      Best CV: K = {bestRow.k} (RMSE {format(bestRow.rmse)})
                    </button>
                  );
                })()}
                <div className="eval-score" aria-live="polite">
                  <span>RMSE</span>
                  <strong>{format(knnEval.rmse)}</strong>
                </div>
              </div>
            </div>
            <div className="dataset-summary-grid">
              <div className="summary-stat"><span>RMSE</span><strong>{format(knnEval.rmse)}</strong><small>Root mean squared error</small></div>
              <div className="summary-stat"><span>MAE</span><strong>{format(knnEval.mae)}</strong><small>Mean absolute error</small></div>
              <div className="summary-stat"><span>R² score</span><strong>{format(knnEval.r2, 3)}</strong><small>Held-out explained variation</small></div>
            </div>
            <div className="convergence-strip" aria-label="KNN cross-validation residual bounds">
              <span className="class-balance-chip" title="Mean (predicted − actual) across held-out folds; near 0 means unbiased">
                <strong>Bias (mean err)</strong>
                <span>{knnEval.meanError > 0 ? "+" : ""}{format(knnEval.meanError, 3)}</span>
              </span>
              <span className="class-balance-chip" title="Largest absolute prediction error across held-out folds">
                <strong>Max |err|</strong>
                <span>{format(knnEval.maxError, 3)}</span>
              </span>
            </div>
            {knnSweep.length > 1 && <KnnSweepChart rows={knnSweep} activeK={neighbors} onSelect={setNeighbors} />}
          </section>}

          {(knnResult || classResult) && <section className="panel neighbor-details">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Neighbors behind this result</h3>
                <span>{knnResult ? "Distance is the absolute difference in X; each Y contributes equally to the average." :
                  "Distance uses both features after scaling by their data ranges; each neighbor casts one vote."}</span>
              </div></div>
              <div className="panel-head-actions">
                {knnResult && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => {
                      const exact = knnResult.neighbors.filter((n) => n.distance === 0).length;
                      const rawW = knnWeighting === "distance"
                        ? knnResult.neighbors.map((n) => (exact > 0 ? (n.distance === 0 ? 1 : 0) : 1 / n.distance))
                        : knnResult.neighbors.map(() => 1);
                      const sumW = rawW.reduce((s, w) => s + w, 0) || 1;
                      const csv = serializeCsv(
                        ["rank", "index", xLabel, yLabel, "distance", "weight_share"],
                        knnResult.neighbors.map((n, i) => [i + 1, n.index, n.point.x, n.point.y, n.distance.toFixed(6), (rawW[i] / sumW).toFixed(6)]),
                      );
                      void navigator.clipboard.writeText(csv)
                        .then(() => {
                          setCopiedNeighbors("reg");
                          window.setTimeout(() => setCopiedNeighbors((p) => (p === "reg" ? null : p)), 1800);
                        })
                        .catch(() => setError("Could not copy neighbors in this browser."));
                    }}
                  >
                    {copiedNeighbors === "reg" ? "Copied!" : "Copy CSV"}
                  </button>
                )}
                {classResult && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => {
                      const exact = classResult.neighbors.filter((n) => n.distance === 0).length;
                      const rawW = knnWeighting === "distance"
                        ? classResult.neighbors.map((n) => (exact > 0 ? (n.distance === 0 ? 1 : 0) : 1 / n.distance))
                        : classResult.neighbors.map(() => 1);
                      const sumW = rawW.reduce((s, w) => s + w, 0) || 1;
                      const csv = serializeCsv(
                        ["rank", "index", xLabel, yLabel, "label", "distance", "vote_weight_share"],
                        classResult.neighbors.map((n, i) => [
                          i + 1,
                          n.index,
                          n.point.x,
                          n.point.y,
                          n.point.label,
                          n.distance.toFixed(6),
                          (rawW[i] / sumW).toFixed(6),
                        ]),
                      );
                      void navigator.clipboard.writeText(csv)
                        .then(() => {
                          setCopiedNeighbors("clf");
                          window.setTimeout(() => setCopiedNeighbors((p) => (p === "clf" ? null : p)), 1800);
                        })
                        .catch(() => setError("Could not copy neighbors in this browser."));
                    }}
                  >
                    {copiedNeighbors === "clf" ? "Copied!" : "Copy CSV"}
                  </button>
                )}
                {classResult && classResult.votes.length > 0 && (() => {
                  const isUnanimous = classResult.votes.length === 1;
                  const isTie = classResult.votes.length >= 2 && Math.abs(classResult.votes[0].weight - classResult.votes[1].weight) < 1e-9;
                  return (
                    <span className={isTie ? "overfit-chip" : "class-balance-chip"}>
                      <strong>Vote</strong>
                      <span>{isUnanimous ? "Unanimous" : isTie ? "Tie-break" : "Majority"}</span>
                    </span>
                  );
                })()}
              </div>
            </div>
            {classResult && <div className="importance-bars" aria-label="Neighbor vote share">
              {(() => {
                const totalWeight = classResult.votes.reduce((s, v) => s + v.weight, 0) || 1;
                return classResult.votes.map((vote) => {
                  const total = classResult.neighbors.length || 1;
                  const pct = (vote.weight / totalWeight) * 100;
                  const color = classificationColors[classes.indexOf(vote.label) % classificationColors.length];
                  return (
                    <div className="importance-row" key={vote.label}>
                      <span className="importance-label vote-label-dot">
                        <i style={{ backgroundColor: color }} /> {vote.label}
                      </span>
                      <div className="importance-track">
                        <div className="importance-fill" style={{ width: `${pct}%`, backgroundColor: color }} />
                      </div>
                      <span className="importance-val">
                        {knnWeighting === "distance" ? `${format(pct, 1)}% wt` : `${vote.count}/${total} (${format(pct, 0)}%)`}
                      </span>
                    </div>
                  );
                });
              })()}
            </div>}
            {(() => {
              const activeNeighbors = knnResult?.neighbors ?? classResult?.neighbors ?? [];
              const dists = activeNeighbors.map((n) => n.distance);
              const minD = dists.length ? Math.min(...dists) : 0;
              const maxD = dists.length ? Math.max(...dists) : 0;
              const meanD = dists.length ? dists.reduce((s, d) => s + d, 0) / dists.length : 0;
              const exactMatches = activeNeighbors.filter((n) => n.distance === 0).length;
              const rawWeights = knnWeighting === "distance"
                ? activeNeighbors.map((n) => (exactMatches > 0 ? (n.distance === 0 ? 1 : 0) : 1 / n.distance))
                : activeNeighbors.map(() => 1);
              const totalWeight = rawWeights.reduce((sum, w) => sum + w, 0) || 1;
              return (
                <>
                  {dists.length > 0 && (
                    <div className="convergence-strip" aria-label="Selected neighbor distance summary">
                      <span className="class-balance-chip"><strong>Min dist</strong><span>{format(minD, 4)}</span></span>
                      <span className="class-balance-chip"><strong>Mean dist</strong><span>{format(meanD, 4)}</span></span>
                      <span className="class-balance-chip"><strong>Max dist</strong><span>{format(maxD, 4)}</span></span>
                      {knnResult && (() => {
                        const ys = knnResult.neighbors.map((n) => n.point.y);
                        return (
                          <span className="class-balance-chip">
                            <strong>Neighbor {yLabel} range</strong>
                            <span>{format(Math.min(...ys))} – {format(Math.max(...ys))}</span>
                          </span>
                        );
                      })()}
                    </div>
                  )}
                  <div className="neighbor-head"><span>Selected example</span><span>Distance</span><span>Contribution</span></div>
                  <ol className="neighbor-rows">{activeNeighbors.map(({ point, distance, index: pointIndex }, rank) => {
                    const share = rawWeights[rank] / totalWeight;
                    const contribText = "label" in point
                      ? (knnWeighting === "distance"
                          ? `${format(share * 100, 1)}% wt → ${point.label}`
                          : `+1 vote for ${point.label}`)
                      : (knnWeighting === "distance"
                          ? `${format(share * point.y, 4)} (${format(share * 100, 1)}%)`
                          : format(point.y / (activeNeighbors.length || 1), 4));
                    return (
                      <li key={pointIndex}>
                        <div className="neighbor-primary"><span className="neighbor-rank">{rank + 1}.</span>
                          <div><strong>({format(point.x)}, {format(point.y)})</strong>
                            {"label" in point && typeof point.label === "string" && <small>{point.label}</small>}</div>
                        </div>
                        <div className="neighbor-value"><small>Distance</small><strong>{format(distance, 4)}</strong></div>
                        <div className="neighbor-value"><small>Contribution</small><strong>{contribText}</strong></div>
                      </li>
                    );
                  })}</ol>
                  <p className="neighbor-foot">
                    {knnResult
                      ? (knnWeighting === "distance"
                          ? `Inverse-distance weighted average = ${format(knnResult.prediction, 4)} ${yLabel}`
                          : `Sum of Y / K = ${format(knnResult.prediction, 4)} ${yLabel}`)
                      : `Votes: ${classResult?.votes.map(({ label, count }) => (knnWeighting === "distance" ? `${label} ${format(count, 2)} wt` : `${label} ${count}`)).join(" · ")}`}
                  </p>
                </>
              );
            })()}
          </section>}

          {centroidResult && classQuery && <section className="panel centroid-details">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Distances to class centers</h3>
                <span>Scaled Euclidean distance from ({format(classQuery.x)}, {format(classQuery.y)}) to each class mean</span>
              </div></div>
              <button
                type="button"
                className="inline-degree-btn"
                onClick={() => {
                  const csv = serializeCsv(
                    ["rank", "class", `mean_${xLabel}`, `mean_${yLabel}`, "scaled_distance", `${xLabel}_d2_share_pct`, `${yLabel}_d2_share_pct`],
                    centroidResult.distances.map((row, rank) => {
                      const dxSq = row.scaledDeltaX * row.scaledDeltaX;
                      const dySq = row.scaledDeltaY * row.scaledDeltaY;
                      const totalSq = dxSq + dySq;
                      const xShare = totalSq > 0 ? Math.round((dxSq / totalSq) * 100) : 0;
                      const yShare = totalSq > 0 ? 100 - xShare : 0;
                      return [rank + 1, row.label, row.x.toFixed(4), row.y.toFixed(4), row.distance.toFixed(4), xShare, yShare];
                    }),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedCentroidDists(true);
                      window.setTimeout(() => setCopiedCentroidDists(false), 1800);
                    })
                    .catch(() => setError("Could not copy centroid distances in this browser."));
                }}
              >
                {copiedCentroidDists ? "Copied!" : "Copy distances"}
              </button>
            </div>
            <div className="neighbor-head"><span>Class center</span><span>Mean (X, Y)</span><span>Scaled distance</span></div>
            <ol className="neighbor-rows">{centroidResult.distances.map((row, rank) => {
              const dxSq = row.scaledDeltaX * row.scaledDeltaX;
              const dySq = row.scaledDeltaY * row.scaledDeltaY;
              const totalSq = dxSq + dySq;
              const xShare = totalSq > 0 ? Math.round((dxSq / totalSq) * 100) : 0;
              const yShare = totalSq > 0 ? 100 - xShare : 0;
              return (
              <li key={row.label}>
                <div className="neighbor-primary"><span className="neighbor-rank">{rank + 1}.</span>
                  <div className="centroid-label-cell">
                    <div className="centroid-identity">
                      <i style={{ backgroundColor: classificationColors[classes.indexOf(row.label)] }} />
                      <strong>{row.label}</strong>
                      {rank === 0 && <span className="closest-badge">Closest</span>}
                    </div>
                    <small>{row.count} examples{totalSq > 0 ? ` · ${xLabel} ${xShare}% / ${yLabel} ${yShare}% of d²` : ""}</small>
                  </div>
                </div>
                <div className="neighbor-value"><small>Mean (X, Y)</small><strong>({format(row.x)}, {format(row.y)})</strong></div>
                <div className="neighbor-value" title={`Scaled offset: Δ${xLabel} = ${format(row.scaledDeltaX, 3)}, Δ${yLabel} = ${format(row.scaledDeltaY, 3)}`}><small>Scaled distance</small><strong>{format(row.distance, 4)}</strong></div>
              </li>
              );
            })}</ol>
            <p className="neighbor-foot">Predicted {centroidResult.prediction} ({format(centroidResult.distances[0].distance, 4)} scaled units away). Each axis is divided by its training range before computing Euclidean distance.</p>
            {centroidResult.distances.length >= 2 && (() => {
              const d1 = centroidResult.distances[0].distance;
              const d2 = centroidResult.distances[1].distance;
              const margin = d2 - d1;
              const relMargin = d2 > 0 ? (margin / d2) * 100 : 0;
              const exact = centroidResult.distances.find((r) => r.distance === 0);
              const rawAffinities = centroidResult.distances.map((r) => (exact ? (r.distance === 0 ? 1 : 0) : 1 / r.distance));
              const totalAffinity = rawAffinities.reduce((sum, v) => sum + v, 0) || 1;
              return (
                <>
                  <div className="convergence-strip" aria-label="Decision margin">
                    <span className="class-balance-chip"><strong>Margin vs {centroidResult.distances[1].label}</strong><span>+{format(margin, 4)} ({format(relMargin, 1)}%)</span></span>
                    <span className={relMargin < 15 ? "overfit-chip" : "class-balance-chip"}><strong>Confidence</strong><span>{relMargin < 15 ? "Borderline query" : relMargin < 40 ? "Moderate margin" : "Clear separation"}</span></span>
                  </div>
                  <div className="importance-bars" aria-label="Relative inverse-distance affinity">
                    {centroidResult.distances.map((row, idx) => {
                      const share = (rawAffinities[idx] / totalAffinity) * 100;
                      return (
                        <div className="importance-row" key={row.label}>
                          <span className="importance-label">{row.label}</span>
                          <div className="importance-track">
                            <div className="importance-fill" style={{ width: `${share}%`, backgroundColor: classificationColors[classes.indexOf(row.label) % classificationColors.length] }} />
                          </div>
                          <span className="importance-val">{format(share, 1)}%</span>
                        </div>
                      );
                    })}
                  </div>
                </>
              );
            })()}
          </section>}

          {algorithm === "centroid" && !selectionError && centroids.length >= 2 && (() => {
            const pairInfo = centroidDistanceMatrix(classPoints);
            return (
              <section className="panel centroid-details">
                <div className="panel-head-row">
                  <div className="panel-title"><div>
                    <h3>Pairwise class center distances</h3>
                    <span>Scaled Euclidean distance between class means in range-normalized feature space.</span>
                  </div></div>
                  <div className="panel-head-actions">
                    {pairInfo.closestPair && (
                      <span className="class-balance-chip" aria-live="polite">
                        <strong>Closest pair</strong>
                        <span>{pairInfo.closestPair.a} ↔ {pairInfo.closestPair.b} ({format(pairInfo.closestPair.distance, 3)})</span>
                      </span>
                    )}
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["class", ...pairInfo.labels],
                          pairInfo.labels.map((rowLabel, i) => [
                            rowLabel,
                            ...pairInfo.matrix[i].map((d) => d.toFixed(6)),
                          ]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedPairwise("centroid");
                            window.setTimeout(() => setCopiedPairwise((p) => (p === "centroid" ? null : p)), 1800);
                          })
                          .catch(() => setError("Could not copy pairwise center distances in this browser."));
                      }}
                    >
                      {copiedPairwise === "centroid" ? "Copied!" : "Copy matrix"}
                    </button>
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["class", "count", `mean_${xLabel}`, `mean_${yLabel}`],
                          centroids.map((c) => [c.label, c.count, c.x.toFixed(4), c.y.toFixed(4)]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedCentroids(true);
                            window.setTimeout(() => setCopiedCentroids(false), 1800);
                          })
                          .catch(() => setError("Could not copy class centers in this browser."));
                      }}
                    >
                      {copiedCentroids ? "Copied!" : "Copy centers"}
                    </button>
                  </div>
                </div>
                <div className="comparison-scroll">
                  <table className="confusion-table" aria-label="Pairwise class centroid distances">
                    <thead>
                      <tr>
                        <th scope="col">Class</th>
                        {pairInfo.labels.map((label) => <th scope="col" key={label}>{label}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {pairInfo.labels.map((rowLabel, i) => (
                        <tr key={rowLabel}>
                          <th scope="row">{rowLabel}</th>
                          {pairInfo.matrix[i].map((dist, j) => (
                            <td key={pairInfo.labels[j]} className={i === j ? "is-zero" : ""}>
                              {i === j ? "0" : format(dist, 3)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            );
          })()}

          {algorithm === "naive-bayes" && naiveBayesModel && <section className="panel bayes-curves-panel">
            <div className="panel-title"><div><h3>Learned Gaussian distributions</h3>
              <span>Each bell curve shows how likely {xLabel} and {yLabel} values are within each class{classQuery ? " · dashed line marks your query" : ""}.</span>
            </div></div>
            {(() => {
              const fisher = fisherSeparation(naiveBayesModel.classes);
              const overlap = closestOverlappingPairs(naiveBayesModel.classes);
              if (!fisher) return null;
              const stronger = fisher.x >= fisher.y ? xLabel : yLabel;
              return (
                <div className="convergence-strip" aria-label="Fisher feature separation">
                  <span className="class-balance-chip"><strong>{xLabel} Fisher ratio</strong><span>{format(fisher.x, 2)}</span></span>
                  <span className="class-balance-chip"><strong>{yLabel} Fisher ratio</strong><span>{format(fisher.y, 2)}</span></span>
                  <span className="class-balance-chip"><strong>Stronger separator</strong><span>{stronger}</span></span>
                  {overlap && (
                    <>
                      <span className="class-balance-chip" title={`Standardized mean separation |Δμ| / pooled σ along ${xLabel}`}>
                        <strong>Closest on {xLabel}</strong>
                        <span>{overlap.x.a} ↔ {overlap.x.b} ({Number.isFinite(overlap.x.separation) ? `${format(overlap.x.separation, 2)}σ` : "∞"})</span>
                      </span>
                      <span className="class-balance-chip" title={`Standardized mean separation |Δμ| / pooled σ along ${yLabel}`}>
                        <strong>Closest on {yLabel}</strong>
                        <span>{overlap.y.a} ↔ {overlap.y.b} ({Number.isFinite(overlap.y.separation) ? `${format(overlap.y.separation, 2)}σ` : "∞"})</span>
                      </span>
                    </>
                  )}
                </div>
              );
            })()}
            <BayesDensityCharts
              classes={naiveBayesModel.classes}
              classOrder={classes.slice(0, 8)}
              xValues={classPoints.map((p) => p.x)}
              yValues={classPoints.map((p) => p.y)}
              xLabel={xLabel}
              yLabel={yLabel}
              query={classQuery}
            />
            <div className="top-residuals">
              <div className="panel-head-row" style={{ alignItems: "center" }}>
                <div className="top-residuals-title" style={{ margin: 0 }}>Learned Gaussian parameters</div>
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["class", "count", "prior", `${xLabel}_mean`, `${xLabel}_std`, `${yLabel}_mean`, `${yLabel}_std`],
                      naiveBayesModel.classes.map((cls) => [
                        cls.label,
                        cls.count,
                        cls.prior.toFixed(4),
                        cls.meanX.toFixed(4),
                        Math.sqrt(cls.varianceX).toFixed(4),
                        cls.meanY.toFixed(4),
                        Math.sqrt(cls.varianceY).toFixed(4),
                      ]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedBayesParams(true);
                        window.setTimeout(() => setCopiedBayesParams(false), 1800);
                      })
                      .catch(() => setError("Could not copy Naive Bayes parameters in this browser."));
                  }}
                >
                  {copiedBayesParams ? "Copied!" : "Copy parameters"}
                </button>
              </div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Naive Bayes learned class parameters">
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Count</th>
                      <th scope="col">Prior</th>
                      <th scope="col">{xLabel} (μ ± σ)</th>
                      <th scope="col">{yLabel} (μ ± σ)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {naiveBayesModel.classes.map((cls) => {
                      const isWinner = naiveBayesResult?.prediction === cls.label;
                      const color = classificationColors[classes.indexOf(cls.label) % classificationColors.length];
                      return (
                        <tr key={cls.label} className={isWinner ? "is-winner-row" : undefined}>
                          <th scope="row">
                            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                              <i style={{ width: 8, height: 8, borderRadius: "50%", backgroundColor: color, display: "inline-block" }} />
                              {cls.label}
                              {isWinner && <span className="closest-badge">Predicted</span>}
                            </span>
                          </th>
                          <td>{cls.count}</td>
                          <td>{format(cls.prior * 100, 1)}%</td>
                          <td>{format(cls.meanX, 3)} ± {format(Math.sqrt(cls.varianceX), 3)}</td>
                          <td>{format(cls.meanY, 3)} ± {format(Math.sqrt(cls.varianceY), 3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>}

          {naiveBayesResult && <section className="panel bayes-details">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>How Bayes weighs the classes</h3>
                <span>Prior × evidence from {xLabel} × evidence from {yLabel} → posterior</span>
              </div></div>
              <button
                type="button"
                className="inline-degree-btn"
                onClick={() => {
                  const csv = serializeCsv(
                    ["class", "prior", `log_density_${xLabel}`, `log_density_${yLabel}`, "total_log_score", "posterior"],
                    bayesEvidence.map((row) => [
                      row.label,
                      row.prior.toFixed(6),
                      row.logDensityX.toFixed(6),
                      row.logDensityY.toFixed(6),
                      (Math.log(row.prior) + row.logDensityX + row.logDensityY).toFixed(6),
                      row.posterior.toFixed(6),
                    ]),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedBayesPosterior(true);
                      window.setTimeout(() => setCopiedBayesPosterior(false), 1800);
                    })
                    .catch(() => setError("Could not copy Bayes posterior breakdown in this browser."));
                }}
              >
                {copiedBayesPosterior ? "Copied!" : "Copy posterior"}
              </button>
            </div>
            {(() => {
              const uncertainty = posteriorUncertainty(bayesEvidence);
              const bf = topTwoBayesFactor(bayesEvidence);
              const impact = priorImpactSummary(bayesEvidence);
              if (!uncertainty) return null;
              return (
                <div className="convergence-strip" aria-label="Naive Bayes posterior uncertainty">
                  <span className="class-balance-chip"><strong>Entropy</strong><span>{format(uncertainty.entropyBits, 3)} / {format(uncertainty.maxEntropyBits, 2)} bits</span></span>
                  <span className="class-balance-chip"><strong>Top-2 margin</strong><span>{format(uncertainty.margin * 100, 1)} pts</span></span>
                  {bf && (
                    <span className="class-balance-chip" title={`Posterior odds ratio comparing ${bf.winner} against ${bf.runnerUp}`}>
                      <strong>Odds vs {bf.runnerUp}</strong>
                      <span>{Number.isFinite(bf.oddsRatio) ? `${bf.oddsRatio >= 1000 ? ">1,000" : format(bf.oddsRatio, 1)}×` : "∞"}</span>
                    </span>
                  )}
                  {impact && (
                    <span
                      className={impact.priorFlipped ? "overfit-chip" : "class-balance-chip"}
                      title={impact.priorFlipped
                        ? `Under equal priors, ${impact.likelihoodWinner} would win by log-likelihood ratio ${format(impact.logLikelihoodRatio, 2)}.`
                        : `Pure likelihood agrees with posterior (log-likelihood ratio ${format(impact.logLikelihoodRatio, 2)}).`}
                    >
                      <strong>{impact.priorFlipped ? "Prior flipped" : "Equal-prior"}</strong>
                      <span>{impact.priorFlipped ? `${impact.likelihoodWinner} → ${impact.posteriorWinner}` : `LLR ${format(impact.logLikelihoodRatio, 2)}`}</span>
                    </span>
                  )}
                  <span className="class-balance-chip"><strong>Confidence</strong><span>{uncertainty.label}</span></span>
                </div>
              );
            })()}
            <div className="bayes-rows">{bayesEvidence.map((row, rank) => {
              const clsStats = naiveBayesResult.stats.find((s) => s.label === row.label);
              const zX = clsStats && classX !== null ? (classX - clsStats.meanX) / Math.sqrt(clsStats.varianceX) : null;
              const zY = clsStats && classY !== null ? (classY - clsStats.meanY) / Math.sqrt(clsStats.varianceY) : null;
              const color = classificationColors[classes.indexOf(row.label) % classificationColors.length];
              return (
              <div className="bayes-row" key={row.label}>
                <div className="bayes-row-head"><div className="bayes-identity"><i style={{ backgroundColor: color }} />
                  <strong>{row.label}</strong>{rank === 0 && <span className="closest-badge">Winner</span>}</div><div><span>Posterior</span><strong>{format(row.posterior * 100, 1)}%</strong></div></div>
                <div className="importance-track" style={{ marginTop: 8 }} aria-hidden="true">
                  <div className="importance-fill" style={{ width: `${Math.max(1, row.posterior * 100)}%`, backgroundColor: color }} />
                </div>
                <div className="bayes-factors">
                  <div><span>Prior</span><strong>{format(row.prior * 100, 1)}%</strong></div>
                  <div><span>{xLabel} log density{zX !== null ? ` (z=${zX >= 0 ? "+" : ""}${format(zX, 2)})` : ""}</span><strong>{format(row.logDensityX, 3)}</strong></div>
                  <div><span>{yLabel} log density{zY !== null ? ` (z=${zY >= 0 ? "+" : ""}${format(zY, 2)})` : ""}</span><strong>{format(row.logDensityY, 3)}</strong></div>
                </div>
              </div>
              );
            })}</div>
            <BayesContributionChart evidence={bayesEvidence} xLabel={xLabel} yLabel={yLabel} />
            <p className="bayes-note">The feature values are log densities, not percentages. The model adds those to log(prior), then normalizes scores into posterior probabilities.</p>
          </section>}

          {decisionTree && treeSummary && (() => {
            const activeTreeScore = hyperparameterSweep?.find((item) => item.value === treeDepth) ?? null;
            const treeGap = activeTreeScore ? activeTreeScore.trainAccuracy - activeTreeScore.accuracy : 0;
            const showOverfitWarning = activeTreeScore !== null && treeGap >= 0.15;
            return (
          <section className="panel tree-details">
            <div className="panel-head-row">
              <div className="panel-title"><div>
                <div className="panel-title-inline">
                  <h3>Learned decision rules</h3>
                  {showOverfitWarning && (
                    <span
                      className="overfit-chip"
                      title={`Train accuracy (${format(activeTreeScore.trainAccuracy * 100, 1)}%) exceeds CV accuracy (${format(activeTreeScore.accuracy * 100, 1)}%) by ${format(treeGap * 100, 1)} pts. Try a smaller max depth.`}
                    >
                      Possible overfitting (+{format(treeGap * 100, 1)}% gap)
                    </span>
                  )}
                </div>
                <span>{treeSummary.splits} {treeSummary.splits === 1 ? "split" : "splits"} · {treeSummary.leaves} leaves · depth {treeSummary.maxDepth} of {treeDepth} max{activeTreeDirections ? " · active query path highlighted" : ""}{showOverfitWarning ? " · try lowering max depth" : ""}</span>
              </div></div>
              <div className="panel-head-actions">
                {treeResult && (
                  <button
                    type="button"
                    className="ghost export-button"
                    onClick={() => {
                      const conds = treeResult.path.map(
                        (step) => `${step.feature === "x" ? xLabel : yLabel} ${step.operator} ${format(step.threshold, 3)}`,
                      );
                      const rule = conds.length
                        ? `IF ${conds.join(" AND ")} THEN ${treeResult.prediction} (${format(treeResult.confidence * 100, 1)}%, n=${treeResult.total})`
                        : `ALWAYS ${treeResult.prediction} (${format(treeResult.confidence * 100, 1)}%, n=${treeResult.total})`;
                      void navigator.clipboard.writeText(rule)
                        .then(() => {
                          setCopiedTreePath(true);
                          window.setTimeout(() => setCopiedTreePath(false), 1800);
                        })
                        .catch(() => setError("Could not copy query rule in this browser."));
                    }}
                  >
                    {copiedTreePath ? <Check size={14} /> : <Copy size={14} />} {copiedTreePath ? "Path copied" : "Copy path"}
                  </button>
                )}
                <button
                  type="button"
                  className="ghost export-button"
                  onClick={() => {
                    const rows = summarizeDepthProfile(decisionTree);
                    const csv = serializeCsv(
                      ["depth", "splits", "leaves"],
                      rows.map((r) => [r.depth, r.splits, r.leaves]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedDepthCsv(true);
                        window.setTimeout(() => setCopiedDepthCsv(false), 1800);
                      })
                      .catch(() => setError("Could not copy tree depth profile in this browser."));
                  }}
                >
                  {copiedDepthCsv ? <Check size={14} /> : <Copy size={14} />} {copiedDepthCsv ? "Copied" : "Depth CSV"}
                </button>
                <button
                  type="button"
                  className="ghost export-button"
                  onClick={() => {
                    void navigator.clipboard.writeText(formatTreeRules(decisionTree, xLabel, yLabel))
                      .then(() => {
                        setCopiedRules(true);
                        window.setTimeout(() => setCopiedRules(false), 1800);
                      })
                      .catch(() => setError("Could not copy decision rules in this browser."));
                  }}
                >
                  {copiedRules ? <Check size={14} /> : <Copy size={14} />} {copiedRules ? "Copied" : "Copy rules"}
                </button>
              </div>
            </div>
            {(() => {
              const purity = summarizeLeafPurity(decisionTree);
              const depthProfile = summarizeDepthProfile(decisionTree);
              const leafSizes = collectTreeLeaves(decisionTree, xLabel, yLabel).map((l) => l.total);
              const minLeafSize = leafSizes.length ? Math.min(...leafSizes) : null;
              const maxLeafSize = leafSizes.length ? Math.max(...leafSizes) : null;
              const giniReduction = Math.max(0, decisionTree.impurity - purity.weightedGini);
              const totalLeaves = purity.pureLeaves + purity.mixedLeaves;
              const purePct = totalLeaves > 0 ? (purity.pureLeaves / totalLeaves) * 100 : 0;
              return (
                <>
                  <div className="convergence-strip" aria-label="Leaf purity summary">
                    <span className="class-balance-chip"><strong>Pure leaves</strong><span>{purity.pureLeaves}</span></span>
                    <span className="class-balance-chip"><strong>Mixed leaves</strong><span>{purity.mixedLeaves}</span></span>
                    {minLeafSize !== null && maxLeafSize !== null && (
                      <span className="class-balance-chip" title="Smallest and largest training sample count across all leaves">
                        <strong>Leaf n</strong>
                        <span>{minLeafSize === maxLeafSize ? `${minLeafSize}` : `${minLeafSize}–${maxLeafSize}`}</span>
                      </span>
                    )}
                    <span className="class-balance-chip"><strong>Weighted leaf Gini</strong><span>{format(purity.weightedGini, 3)}</span></span>
                    <span className="class-balance-chip" title={`Root Gini (${format(decisionTree.impurity, 3)}) minus weighted leaf Gini (${format(purity.weightedGini, 3)})`}>
                      <strong>Gini drop</strong>
                      <span>{format(giniReduction, 3)}</span>
                    </span>
                    {depthProfile.map((lvl) => (
                      <span className="class-balance-chip" key={lvl.depth}>
                        <strong>D{lvl.depth}</strong>
                        <span>{lvl.splits}s / {lvl.leaves}l</span>
                      </span>
                    ))}
                    {treeResult && (
                      <>
                        <span className="class-balance-chip"><strong>Active path</strong><span>{treeResult.path.length} {treeResult.path.length === 1 ? "split" : "splits"}</span></span>
                        <span className="class-balance-chip"><strong>Active leaf</strong><span>{treeResult.prediction} ({format(treeResult.confidence * 100, 1)}% · n={treeResult.total})</span></span>
                      </>
                    )}
                  </div>
                  {totalLeaves > 0 && (
                    <div className="cluster-share-wrap" aria-label="Leaf purity balance">
                      <div className="cluster-share-bar">
                        {purity.pureLeaves > 0 && (
                          <span
                            title={`Pure leaves: ${purity.pureLeaves} (${format(purePct, 0)}%)`}
                            style={{ width: `${purePct}%`, backgroundColor: "#4e9a81" }}
                          />
                        )}
                        {purity.mixedLeaves > 0 && (
                          <span
                            title={`Mixed leaves: ${purity.mixedLeaves} (${format(100 - purePct, 0)}%)`}
                            style={{ width: `${100 - purePct}%`, backgroundColor: "#d69e2e" }}
                          />
                        )}
                      </div>
                      <div className="cluster-share-legend">
                        <span><i style={{ backgroundColor: "#4e9a81" }} /> Pure: {purity.pureLeaves} ({format(purePct, 0)}%)</span>
                        <span><i style={{ backgroundColor: "#d69e2e" }} /> Mixed: {purity.mixedLeaves} ({format(100 - purePct, 0)}%)</span>
                      </div>
                    </div>
                  )}
                </>
              );
            })()}
            {treeImportance && (treeImportance.xSplits + treeImportance.ySplits > 0) && <div className="importance-bars" aria-label="Gini feature importance">
              <div className="importance-row">
                <span className="importance-label">{xLabel}</span>
                <div className="importance-track"><div className="importance-fill" style={{ width: `${treeImportance.x * 100}%` }} /></div>
                <span className="importance-val">{format(treeImportance.x * 100, 1)}% ({treeImportance.xSplits} {treeImportance.xSplits === 1 ? "split" : "splits"})</span>
              </div>
              <div className="importance-row">
                <span className="importance-label">{yLabel}</span>
                <div className="importance-track"><div className="importance-fill" style={{ width: `${treeImportance.y * 100}%` }} /></div>
                <span className="importance-val">{format(treeImportance.y * 100, 1)}% ({treeImportance.ySplits} {treeImportance.ySplits === 1 ? "split" : "splits"})</span>
              </div>
            </div>}
            <TreeRules tree={decisionTree} classes={classes.slice(0, 8)} xLabel={xLabel} yLabel={yLabel} activeDirections={activeTreeDirections} />
            <details className="histogram-details">
              <summary className="histogram-summary">
                <span>Leaf summary table ({treeSummary.leaves} {treeSummary.leaves === 1 ? "leaf" : "leaves"})</span>
                <ChevronDown size={14} />
              </summary>
              <div className="panel-head-row" style={{ marginTop: 6, justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const leaves = collectTreeLeaves(decisionTree, xLabel, yLabel);
                    const csv = serializeCsv(
                      ["rule", "depth", "prediction", "winning_count", "total", "purity", "gini"],
                      leaves.map((l) => [
                        l.rule,
                        l.depth,
                        l.prediction,
                        l.winningCount,
                        l.total,
                        l.purity.toFixed(4),
                        l.impurity.toFixed(4),
                      ]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedLeaves(true);
                        window.setTimeout(() => setCopiedLeaves(false), 1800);
                      })
                      .catch(() => setError("Could not copy leaf summary in this browser."));
                  }}
                >
                  {copiedLeaves ? "Copied!" : "Copy CSV"}
                </button>
              </div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Decision tree leaf summary">
                  <thead>
                    <tr>
                      <th scope="col">Condition rule</th>
                      <th scope="col">Prediction</th>
                      <th scope="col">Samples</th>
                      <th scope="col">Purity</th>
                      <th scope="col">Gini</th>
                    </tr>
                  </thead>
                  <tbody>
                    {collectTreeLeaves(decisionTree, xLabel, yLabel).map((leaf, idx) => (
                      <tr key={idx}>
                        <th scope="row" style={{ fontWeight: 500 }}>{leaf.rule}</th>
                        <td>{leaf.prediction}</td>
                        <td>{leaf.winningCount}/{leaf.total}</td>
                        <td>{format(leaf.purity * 100, 1)}%</td>
                        <td>{format(leaf.impurity, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </section>
            );
          })()}

          {classifierEval && <section className="panel eval-panel">
            <div className="eval-head">
              <div className="panel-title">
                <div>
                  <h3>Held-out cross-validation</h3>
                  <span>
                    {classifierEval.method === "leave-one-out" ? "Leave-one-out" : "10-fold"} evaluation across {classifierEval.evaluated} points
                    {classifierEval.skipped > 0 ? ` (${classifierEval.skipped} skipped in tiny folds)` : ""}
                  </span>
                </div>
              </div>
              <div className="panel-head-actions">
                <div className="segmented-toggle" role="group" aria-label="Confusion matrix display mode">
                  <button type="button" aria-pressed={matrixMode === "counts"} className={matrixMode === "counts" ? "is-active" : ""} onClick={() => setMatrixMode("counts")}>Counts</button>
                  <button type="button" aria-pressed={matrixMode === "percent"} className={matrixMode === "percent" ? "is-active" : ""} onClick={() => setMatrixMode("percent")}>Row %</button>
                </div>
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["actual\\predicted", ...classifierEval.classes],
                      classifierEval.classes.map((actual, r) => [
                        actual,
                        ...classifierEval.matrix[r],
                      ]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedMatrix(true);
                        window.setTimeout(() => setCopiedMatrix(false), 1800);
                      })
                      .catch(() => setError("Could not copy confusion matrix in this browser."));
                  }}
                >
                  {copiedMatrix ? "Copied!" : "Copy matrix"}
                </button>
                <div className="eval-score" aria-live="polite">
                  <span>Accuracy{classifierEval.macroF1 !== null ? ` · Macro F1 ${format(classifierEval.macroF1 * 100, 1)}%` : ""}</span>
                  <strong>{format(classifierEval.accuracy * 100, 1)}%</strong>
                </div>
              </div>
            </div>
            <div className="eval-class-list">
              {algorithm === "knn-class" && hyperparameterSweep && (() => {
                const active = hyperparameterSweep.find((s) => s.value === neighbors);
                if (!active) return null;
                const gapPts = (active.trainAccuracy - active.accuracy) * 100;
                return (
                  <span
                    className={gapPts >= 15 ? "overfit-chip" : "class-balance-chip"}
                    title="Difference between training accuracy and held-out CV accuracy; ≥15 pts suggests overfitting"
                  >
                    <strong>Train {format(active.trainAccuracy * 100, 1)}%</strong>
                    <span>gap {gapPts >= 0 ? "+" : ""}{format(gapPts, 1)} pts</span>
                  </span>
                );
              })()}
              {algorithm === "decision-tree" && hyperparameterSweep && (() => {
                const active = hyperparameterSweep.find((s) => s.value === treeDepth);
                if (!active) return null;
                const gapPts = (active.trainAccuracy - active.accuracy) * 100;
                return (
                  <span
                    className={gapPts >= 15 ? "overfit-chip" : "class-balance-chip"}
                    title="Difference between training accuracy and held-out CV accuracy; ≥15 pts suggests overfitting"
                  >
                    <strong>Train {format(active.trainAccuracy * 100, 1)}%</strong>
                    <span>gap {gapPts >= 0 ? "+" : ""}{format(gapPts, 1)} pts</span>
                  </span>
                );
              })()}
              {classifierEval.perClass.map((item) => {
                const color = classificationColors[classes.indexOf(item.label) % classificationColors.length];
                return <span className="class-balance-chip" key={item.label}>
                  <i style={{ backgroundColor: color }} />
                  <strong>{item.label}</strong>
                  <span>{item.correct}/{item.total} ({item.accuracy === null ? "—" : `${format(item.accuracy * 100, 0)}%`}) · F1 {item.f1 === null ? "—" : `${format(item.f1 * 100, 0)}%`}</span>
                </span>;
              })}
            </div>
            <div className="comparison-scroll">
              <table className="confusion-table" aria-label="Cross-validation confusion matrix">
                <thead>
                  <tr>
                    <th scope="col">Actual \ Predicted</th>
                    {classifierEval.classes.map((label) => <th scope="col" key={label}>{label}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {classifierEval.classes.map((actualLabel, rowIdx) => {
                    const rowSum = classifierEval.matrix[rowIdx].reduce((s, c) => s + c, 0);
                    return (
                      <tr key={actualLabel}>
                        <th scope="row">{actualLabel}</th>
                        {classifierEval.matrix[rowIdx].map((count, colIdx) => {
                          const cellText = matrixMode === "percent"
                            ? (rowSum > 0 ? `${format((count / rowSum) * 100, 1)}%` : "—")
                            : count;
                          return (
                            <td
                              key={classifierEval.classes[colIdx]}
                              title={`${actualLabel} → ${classifierEval.classes[colIdx]}: ${count}/${rowSum}`}
                              className={rowIdx === colIdx ? "is-diagonal" : count === 0 ? "is-zero" : ""}
                            >
                              {cellText}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="top-residuals">
              <div className="top-residuals-title">Per-class held-out metrics</div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Per-class precision, recall, and F1">
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">Support</th>
                      <th scope="col">Precision</th>
                      <th scope="col">Recall</th>
                      <th scope="col">F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {classifierEval.perClass.map((item) => {
                      const color = classificationColors[classes.indexOf(item.label) % classificationColors.length];
                      return (
                        <tr key={item.label}>
                          <th scope="row">
                            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                              <i style={{ width: 8, height: 8, borderRadius: "50%", backgroundColor: color, display: "inline-block" }} />
                              {item.label}
                            </span>
                          </th>
                          <td>{item.correct}/{item.total}</td>
                          <td>{item.precision === null ? "—" : `${format(item.precision * 100, 1)}%`}</td>
                          <td>{item.recall === null ? "—" : `${format(item.recall * 100, 1)}%`}</td>
                          <td>{item.f1 === null ? "—" : `${format(item.f1 * 100, 1)}%`}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>}

          {hyperparameterSweep && hyperparameterSweep.length > 1 && (() => {
            const bestItem = hyperparameterSweep.reduce((best, item) => (item.accuracy > best.accuracy ? item : best), hyperparameterSweep[0]);
            const altLabel = knnWeighting === "uniform" ? "1/d" : "uniform";
            const weightDelta = algorithm === "knn-class" && classifierEval && knnAlternateEval
              ? (knnAlternateEval.accuracy - classifierEval.accuracy) * 100
              : null;
            return (
          <section className="panel sweep-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div>
                <h3>{algorithm === "knn-class" ? "Accuracy across K values" : "Accuracy across tree depths"}</h3>
                <span>Held-out cross-validation score for each setting. Click a bar or chip to switch directly.</span>
              </div></div>
              <div className="panel-head-actions">
                {weightDelta !== null && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    title={`Switch to ${altLabel} weighting at K=${neighbors}`}
                    onClick={() => setKnnWeighting((prev) => (prev === "uniform" ? "distance" : "uniform"))}
                  >
                    {altLabel}: {weightDelta > 0 ? "+" : ""}{format(weightDelta, 1)} pts
                  </button>
                )}
                {algorithm === "knn-class" && bestItem && bestItem.value !== treeParam && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => setNeighbors(bestItem.value)}
                  >
                    Best CV: K = {bestItem.value} ({format(bestItem.accuracy * 100, 1)}%)
                  </button>
                )}
                {algorithm === "decision-tree" && bestItem && bestItem.value !== treeParam && (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => setTreeDepth(bestItem.value)}
                  >
                    Best CV: depth = {bestItem.value} ({format(bestItem.accuracy * 100, 1)}%)
                  </button>
                )}
              </div>
            </div>
            <HyperparameterChart
              scores={hyperparameterSweep}
              activeValue={treeParam}
              paramLabel={algorithm === "knn-class" ? "K" : "depth"}
              onSelect={(value) => {
                if (algorithm === "knn-class") setNeighbors(value);
                else setTreeDepth(value);
              }}
            />
          </section>
            );
          })()}
          {classifierBenchmarks.length > 0 && <section className="panel comparison-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div>
                <h3>Compare all classifiers</h3>
                <span>Held-out cross-validation accuracy on the active dataset · click a model to switch.</span>
              </div></div>
              <button
                type="button"
                className="ghost export-button"
                onClick={() => {
                  const csv = serializeCsv(
                    ["model", "setting", "correct", "evaluated", "cv_accuracy", "is_best", "delta_vs_best"],
                    classifierBenchmarks.map((row) => [
                      row.name,
                      row.setting,
                      row.correct,
                      row.evaluated,
                      row.accuracy.toFixed(4),
                      row.isBest ? "true" : "false",
                      row.deltaVsBest.toFixed(4),
                    ]),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedBenchmark("clf");
                      window.setTimeout(() => setCopiedBenchmark((prev) => (prev === "clf" ? null : prev)), 1800);
                    })
                    .catch(() => setError("Could not copy benchmark table in this browser."));
                }}
              >
                {copiedBenchmark === "clf" ? <Check size={14} /> : <Copy size={14} />} {copiedBenchmark === "clf" ? "Copied" : "Copy CSV"}
              </button>
            </div>
            <div className="comparison-scroll">
              <table className="comparison-table" aria-label="Classifier comparison benchmark">
                <thead><tr><th scope="col">Model</th><th scope="col">Setting</th><th scope="col">Correct</th><th scope="col">CV accuracy</th><th scope="col">Δ vs best</th></tr></thead>
                <tbody>
                  {classifierBenchmarks.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">
                        <button
                          type="button"
                          className={`inline-degree-btn${row.id === algorithm ? " is-active" : ""}`}
                          onClick={() => {
                            setAlgorithm(row.id);
                            setPlaying(false);
                          }}
                        >
                          {row.name}
                        </button>
                        {row.isBest && <span className="closest-badge" style={{ marginLeft: 6 }}>Best</span>}
                      </th>
                      <td>{row.setting}</td>
                      <td>{row.correct}/{row.evaluated}</td>
                      <td>{format(row.accuracy * 100, 1)}%</td>
                      <td>{row.isBest ? "—" : `${format(row.deltaVsBest * 100, 1)} pts`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>}

          {(algorithm === "linear" || algorithm === "kmeans" || algorithm === "logistic" || algorithm === "perceptron") && <section className="panel playback-panel">
            <div className="playback-main">
              <div className="playback-buttons">
                <button
                  className="play-button"
                  type="button"
                  disabled={!playback}
                  aria-label={playing ? "Pause" : "Play"}
                  onClick={() => {
                    if (playback && index >= playback.snapshots.length - 1)
                      setIndex(0);
                    setPlaying(!playing);
                  }}
                >
                  {playing ? (
                    <Pause size={18} fill="currentColor" />
                  ) : (
                    <Play size={18} fill="currentColor" />
                  )}
                </button>
                <button className="icon-button" type="button" aria-label="Previous recorded step"
                  disabled={!playback || index === 0} onClick={() => { setPlaying(false); setIndex((previous) => Math.max(0, previous - 1)); }}>
                  <ChevronLeft size={18} />
                </button>
                <button className="icon-button" type="button" aria-label="Next recorded step"
                  disabled={!playback || index >= playback.snapshots.length - 1}
                  onClick={() => {
                    if (!playback) return;
                    setPlaying(false);
                    setIndex((previous) => Math.min(playback.snapshots.length - 1, previous + 1));
                  }}>
                  <ChevronRight size={18} />
                </button>
                <button
                  className="icon-button"
                  type="button"
                  disabled={!playback}
                  title="Restart playback"
                  aria-label="Restart playback"
                  onClick={() => {
                    setIndex(0);
                    setPlaying(true);
                  }}
                >
                  <RotateCcw size={17} />
                </button>
              </div>
              <div className="timeline">
                <div className="timeline-labels">
                  <strong>{algorithm === "kmeans" ? "Clustering progress" : "Training progress"}</strong>
                  <span aria-live={playing ? "off" : "polite"}>
                    {algorithm === "kmeans" ? `Iteration ${clusterSnapshot?.iteration ?? 0} / ${clusterTraining?.total_iterations ?? maxIterations}` :
                      algorithm === "perceptron" ? `Epoch ${perceptronSnapshot?.epoch ?? 0} / ${perceptronTraining?.total_epochs ?? perceptronMaxEpochs}` :
                        algorithm === "logistic" ? `Epoch ${logisticSnapshot?.epoch ?? 0} / ${logisticTraining?.total_epochs ?? logisticEpochs}` :
                          `Epoch ${snapshot?.epoch ?? 0} / ${training?.total_epochs ?? epochs}`}
                  </span>
                </div>
                <div
                  className="timeline-track"
                  style={
                    {
                      "--progress": `${playback ? (index / Math.max(1, playback.snapshots.length - 1)) * 100 : 0}%`,
                    } as React.CSSProperties
                  }
                >
                  <input
                    type="range"
                    aria-label="Training timeline"
                    aria-valuetext={algorithm === "kmeans"
                      ? `Iteration ${clusterSnapshot?.iteration ?? 0} of ${clusterTraining?.total_iterations ?? maxIterations}`
                      : algorithm === "perceptron"
                        ? `Epoch ${perceptronSnapshot?.epoch ?? 0} of ${perceptronTraining?.total_epochs ?? perceptronMaxEpochs}`
                        : algorithm === "logistic"
                          ? `Epoch ${logisticSnapshot?.epoch ?? 0} of ${logisticTraining?.total_epochs ?? logisticEpochs}`
                          : `Epoch ${snapshot?.epoch ?? 0} of ${training?.total_epochs ?? epochs}`}
                    min={0}
                    max={Math.max(0, (playback?.snapshots.length ?? 1) - 1)}
                    value={index}
                    disabled={!playback}
                    onChange={(event) => {
                      setPlaying(false);
                      setIndex(Number(event.target.value));
                    }}
                  />
                </div>
              </div>
              <div className="speed">
                <label htmlFor="playback-speed">Speed</label>
                <div className="select-wrap">
                  <select
                    id="playback-speed"
                    value={speed}
                    onChange={(event) => setSpeed(Number(event.target.value))}
                  >
                    <option value={0.5}>0.5×</option>
                    <option value={1}>1×</option>
                    <option value={2}>2×</option>
                  </select>
                  <ChevronDown size={14} />
                </div>
              </div>
            </div>
            <div className="panel-head-row" style={{ flexWrap: "wrap", gap: 8, alignItems: "center" }}>
              <div className="playback-hints" aria-label="Playback keyboard shortcuts">
                <span><kbd>Space</kbd> Play / pause</span>
                <span><kbd>←</kbd> <kbd>→</kbd> Step</span>
                <span><kbd>Home</kbd> <kbd>End</kbd> Jump</span>
                <span><kbd>R</kbd> Restart</span>
              </div>
              {playback && playback.snapshots.length > 1 && (
                <div className="quick-presets" role="group" aria-label="Jump to playback milestone">
                  {([
                    ["Start", 0],
                    ["25%", Math.round((playback.snapshots.length - 1) * 0.25)],
                    ["50%", Math.round((playback.snapshots.length - 1) * 0.5)],
                    ["75%", Math.round((playback.snapshots.length - 1) * 0.75)],
                    ["End", playback.snapshots.length - 1],
                  ] as const).map(([label, targetIdx]) => (
                    <button
                      key={label}
                      type="button"
                      aria-pressed={index === targetIdx}
                      className={index === targetIdx ? "is-active" : ""}
                      onClick={() => { setPlaying(false); setIndex(targetIdx); }}
                    >
                      {label}
                    </button>
                  ))}
                  {algorithm === "linear" && training && convergence?.epoch95 !== null && convergence?.epoch95 !== undefined && (() => {
                    const targetIdx = nearestSnapshotIndex(training.snapshots, convergence.epoch95);
                    if (targetIdx === null) return null;
                    return (
                      <button
                        type="button"
                        aria-pressed={index === targetIdx}
                        className={index === targetIdx ? "is-active" : ""}
                        title={`Jump to epoch ${convergence.epoch95} where 95% of MSE reduction is reached`}
                        onClick={() => { setPlaying(false); setIndex(targetIdx); }}
                      >
                        95% gain
                      </button>
                    );
                  })()}
                </div>
              )}
            </div>
          </section>}

          {algorithm === "linear" && snapshot && training && <section className="panel optimizer-panel">
            <div className="panel-title"><div><h3>Inside gradient descent</h3>
              <span>One update from epoch {snapshot.epoch} · calculations use standardized X and Y</span>
            </div></div>
            <ol className="optimizer-steps">
              <li><span>1 · Predict</span><strong>ŷ = m̃x̃ + b̃</strong>
                <small>m̃ = {formatOptimizer(snapshot.normalized_slope)} · b̃ = {formatOptimizer(snapshot.normalized_intercept)}</small></li>
              <li><span>2 · Measure</span><strong>MSE = {formatOptimizer(snapshot.normalized_loss)}</strong>
                <small>Mean squared error in standardized units</small></li>
              <li><span>3 · Find direction</span><strong>∂L/∂m̃ = {formatOptimizer(snapshot.slope_gradient)}</strong>
                <small>∂L/∂b̃ = {formatOptimizer(snapshot.intercept_gradient)}</small></li>
              <li><span>4 · Update</span>{snapshot.epoch < training.total_epochs ? <>
                <strong>m̃ → {formatOptimizer(snapshot.normalized_slope - training.settings.learning_rate * snapshot.slope_gradient)}</strong>
                <small>b̃ → {formatOptimizer(snapshot.normalized_intercept - training.settings.learning_rate * snapshot.intercept_gradient)} · learning rate {training.settings.learning_rate}</small>
              </> : <><strong>Training complete</strong><small>No further parameter update</small></>}</li>
            </ol>
            <p className="optimizer-note">Each update subtracts learning rate × gradient. Replay frames may skip epochs; this shows the immediate next update from the selected state.</p>
            {convergence && (() => {
              const gradNorm = Math.hypot(snapshot.slope_gradient, snapshot.intercept_gradient);
              const stepSize = training.settings.learning_rate * gradNorm;
              const bestIdx = training.snapshots.reduce(
                (best, s, i) => (s.mse < training.snapshots[best].mse ? i : best),
                0,
              );
              return (
                <div className="convergence-strip" aria-label="Convergence summary">
                  <span className="class-balance-chip"><strong>Status</strong><span>{convergence.status === "converged" ? "Converged" : convergence.status === "flat" ? "Flat loss" : "Still descending"}</span></span>
                  <span className="class-balance-chip"><strong>MSE drop</strong><span>{format(convergence.reductionPct, 1)}% ({format(convergence.initialLoss)} → {format(convergence.finalLoss)})</span></span>
                  <span className="class-balance-chip" title="Euclidean norm of standardized gradients [∂L/∂m̃, ∂L/∂b̃]"><strong>‖∇L‖</strong><span>{formatOptimizer(gradNorm)}</span></span>
                  <span className="class-balance-chip" title="Update magnitude η · ‖∇L‖ in standardized parameter space"><strong>Step η·‖∇L‖</strong><span>{formatOptimizer(stepSize)}</span></span>
                  {convergence.epoch95 !== null && <span className="class-balance-chip"><strong>95% gain by</strong><span>Epoch {convergence.epoch95}</span></span>}
                  {bestIdx !== index && (
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => { setPlaying(false); setIndex(bestIdx); }}
                    >
                      Best epoch ({training.snapshots[bestIdx].epoch})
                    </button>
                  )}
                </div>
              );
            })()}
            {scalingStats && scalingStats.stdX > 0 && <p className="optimizer-note">
              Original units: <strong>m = m̃·(σᵧ/σₓ) = {format(snapshot.slope, 3)}</strong> · <strong>b = μᵧ + b̃·σᵧ − m·μₓ = {format(snapshot.intercept, 3)}</strong> (μₓ={format(scalingStats.meanX)}, σₓ={format(scalingStats.stdX)}, μᵧ={format(scalingStats.meanY)}, σᵧ={format(scalingStats.stdY)}).
            </p>}
            {showOlsReference && olsReference && (
              <div className="top-residuals">
                <div className="panel-head-row" style={{ alignItems: "center" }}>
                  <div className="top-residuals-title" style={{ margin: 0 }}>Gradient descent vs closed-form OLS optimum (epoch {snapshot.epoch})</div>
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => {
                      const text = equation(olsReference.slope, olsReference.intercept);
                      void navigator.clipboard.writeText(text)
                        .then(() => {
                          setCopiedOlsEq(true);
                          window.setTimeout(() => setCopiedOlsEq(false), 1800);
                        })
                        .catch(() => setError("Could not copy OLS equation in this browser."));
                    }}
                  >
                    {copiedOlsEq ? "Copied!" : "Copy OLS equation"}
                  </button>
                </div>
                <div className="comparison-scroll">
                  <table className="comparison-table" aria-label="Gradient descent versus OLS optimum">
                    <thead><tr><th scope="col">Parameter</th><th scope="col">Epoch {snapshot.epoch}</th><th scope="col">OLS optimum</th><th scope="col">Gap</th></tr></thead>
                    <tbody>
                      <tr>
                        <th scope="row">Slope (m)</th>
                        <td>{format(snapshot.slope, 4)}</td>
                        <td>{format(olsReference.slope, 4)}</td>
                        <td>{snapshot.slope - olsReference.slope >= 0 ? "+" : ""}{format(snapshot.slope - olsReference.slope, 4)}</td>
                      </tr>
                      <tr>
                        <th scope="row">Intercept (b)</th>
                        <td>{format(snapshot.intercept, 4)}</td>
                        <td>{format(olsReference.intercept, 4)}</td>
                        <td>{snapshot.intercept - olsReference.intercept >= 0 ? "+" : ""}{format(snapshot.intercept - olsReference.intercept, 4)}</td>
                      </tr>
                      <tr>
                        <th scope="row">MSE</th>
                        <td>{format(snapshot.mse, 4)}</td>
                        <td>{format(olsReference.mse, 4)}</td>
                        <td>+{format(Math.max(0, snapshot.mse - olsReference.mse), 4)}</td>
                      </tr>
                      <tr>
                        <th scope="row">R²</th>
                        <td>{format(snapshot.r2, 4)}</td>
                        <td>{format(olsReference.r2, 4)}</td>
                        <td>{snapshot.r2 !== null && olsReference.r2 !== null ? format(snapshot.r2 - olsReference.r2, 4) : "—"}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                {olsReference.seSlope !== null && olsReference.seIntercept !== null && (
                  <div className="convergence-strip" aria-label="OLS parameter uncertainty">
                    <span className="class-balance-chip" title="Standard error of closed-form OLS slope">
                      <strong>SE(m)</strong>
                      <span>{format(olsReference.seSlope, 4)}</span>
                    </span>
                    {olsReference.tSlope !== null && (
                      <span className="class-balance-chip" title="t-statistic testing H₀: slope = 0">
                        <strong>t(m)</strong>
                        <span>{format(olsReference.tSlope, 2)}</span>
                      </span>
                    )}
                    <span className="class-balance-chip" title="Standard error of closed-form OLS intercept">
                      <strong>SE(b)</strong>
                      <span>{format(olsReference.seIntercept, 4)}</span>
                    </span>
                    {olsReference.tIntercept !== null && (
                      <span className="class-balance-chip" title="t-statistic testing H₀: intercept = 0">
                        <strong>t(b)</strong>
                        <span>{format(olsReference.tIntercept, 2)}</span>
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>}
          {algorithm === "linear" && <div className="bottom-grid">
            <section className="panel metrics-panel">
              <div className="panel-title">
                <div>
                  <h3>Model metrics</h3>
                  <span>On the selected training data</span>
                </div>
              </div>
              <div className="metrics-grid">
                <div className="metric">
                  <span>Mean squared error</span>
                  <strong>{snapshot ? format(snapshot.mse) : "—"}</strong>
                  <small>
                    {snapshot
                      ? `RMSE ${format(Math.sqrt(Math.max(0, snapshot.mse)))}${points.length > 2 ? ` · RSE ${format(Math.sqrt((snapshot.mse * points.length) / (points.length - 2)))}` : ""}`
                      : "Average squared error"}
                  </small>
                </div>
                <div className="metric">
                  <span>Mean absolute error</span>
                  <strong>{snapshot ? format(snapshot.mae) : "—"}</strong>
                  <small>Average absolute error</small>
                </div>
                <div className="metric">
                  <span>R² score</span>
                  <strong>{snapshot ? format(snapshot.r2, 3) : "—"}</strong>
                  <small>{snapshot ? describeR2(snapshot.r2) : "Explained variation"}</small>
                </div>
                <div className="metric">
                  <span>Current epoch</span>
                  <strong>{snapshot?.epoch ?? "—"}</strong>
                  <small>of {training?.total_epochs ?? epochs} epochs</small>
                </div>
              </div>
              {linearMilestones.length > 0 && (
                <div className="top-residuals">
                  <div className="top-residuals-title">Epoch milestones (click to jump)</div>
                  <div className="comparison-scroll">
                    <table className="comparison-table" aria-label="Linear regression epoch milestones">
                      <thead><tr><th scope="col">Epoch</th><th scope="col">Slope (m)</th><th scope="col">Intercept (b)</th><th scope="col">MSE</th><th scope="col">R²</th></tr></thead>
                      <tbody>{linearMilestones.map(({ snapIdx, snap }) => (
                        <tr key={snapIdx}>
                          <th scope="row">
                            <button
                              type="button"
                              className={`inline-degree-btn${snapIdx === index ? " is-active" : ""}`}
                              onClick={() => { setPlaying(false); setIndex(snapIdx); }}
                            >
                              Epoch {snap.epoch}
                            </button>
                          </th>
                          <td>{format(snap.slope, 3)}</td>
                          <td>{format(snap.intercept, 3)}</td>
                          <td>{format(snap.mse)}</td>
                          <td>{format(snap.r2, 3)}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
            <section className="panel loss-panel">
              <div className="panel-head-row">
                <div className="panel-title">
                  <div>
                    <h3>
                      Training loss{" "}
                      <span title="Loss measures how far predictions are from actual values. Lower loss usually means a better fit.">
                        <CircleHelp size={13} />
                      </span>
                    </h3>
                    <span>Mean squared error over time ({lossLogScale ? "log₁₀" : "linear"} scale)</span>
                  </div>
                </div>
                <div className="panel-head-actions">
                  {training && (
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["epoch", "slope", "intercept", "mse", "mae", "r2"],
                          training.snapshots.map((s) => [
                            s.epoch,
                            s.slope.toFixed(6),
                            s.intercept.toFixed(6),
                            s.mse.toFixed(6),
                            s.mae.toFixed(6),
                            s.r2 === null ? "" : s.r2.toFixed(6),
                          ]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedCurve("linear");
                            window.setTimeout(() => setCopiedCurve((p) => (p === "linear" ? null : p)), 1800);
                          })
                          .catch(() => setError("Could not copy training curve in this browser."));
                      }}
                    >
                      {copiedCurve === "linear" ? "Copied!" : "Copy CSV"}
                    </button>
                  )}
                  <div className="segmented-toggle" role="group" aria-label="Loss chart Y scale">
                    <button type="button" aria-pressed={!lossLogScale} className={!lossLogScale ? "is-active" : ""} onClick={() => setLossLogScale(false)}>Linear</button>
                    <button type="button" aria-pressed={lossLogScale} className={lossLogScale ? "is-active" : ""} onClick={() => setLossLogScale(true)}>Log</button>
                  </div>
                </div>
              </div>
              {training ? (
                <LossChart snapshots={training.snapshots} current={snapshot}
                  comparisonSnapshots={comparisonTraining?.training.snapshots}
                  logScale={lossLogScale}
                  markerEpoch={convergence?.epoch95 ?? null}
                  markerLabel="95% gain"
                  onSelectIndex={(target) => { setPlaying(false); setIndex(target); }} />
              ) : (
                <div className="empty-loss">
                  Train the model to see loss over time.
                </div>
              )}
            </section>
          </div>}
          {algorithm === "linear" && customTraining && comparisonTraining && <section className="panel comparison-panel">
            <div className="panel-title"><div><h3>Compare regression runs</h3>
              <span>Both runs use the same selected points. Metrics use each run's final model.</span>
            </div></div>
            <div className="comparison-scroll"><table className="comparison-table">
              <thead><tr><th scope="col">Measure</th><th scope="col">Current run</th><th scope="col">{comparisonTraining.label}</th></tr></thead>
              <tbody>
                <tr><th scope="row">Learning rate</th><td>{customTraining.settings.learning_rate}</td><td>{comparisonTraining.training.settings.learning_rate}</td></tr>
                <tr><th scope="row">Epochs</th><td>{customTraining.total_epochs}</td><td>{comparisonTraining.training.total_epochs}</td></tr>
                <tr><th scope="row">Final MSE</th><td>{format(customTraining.final_metrics.mse)}</td><td>{format(comparisonTraining.training.final_metrics.mse)}</td></tr>
                <tr><th scope="row">Final RMSE</th><td>{format(Math.sqrt(Math.max(0, customTraining.final_metrics.mse)))}</td><td>{format(Math.sqrt(Math.max(0, comparisonTraining.training.final_metrics.mse)))}</td></tr>
                <tr><th scope="row">Final MAE</th><td>{format(customTraining.final_metrics.mae)}</td><td>{format(comparisonTraining.training.final_metrics.mae)}</td></tr>
                <tr><th scope="row">Final R²</th><td>{format(customTraining.final_metrics.r2, 3)}</td><td>{format(comparisonTraining.training.final_metrics.r2, 3)}</td></tr>
                <tr><th scope="row">Final slope (m)</th><td>{format(customTraining.final_slope, 4)}</td><td>{format(comparisonTraining.training.final_slope, 4)}</td></tr>
                <tr><th scope="row">Final intercept (b)</th><td>{format(customTraining.final_intercept, 4)}</td><td>{format(comparisonTraining.training.final_intercept, 4)}</td></tr>
              </tbody>
            </table></div>
            <p className="comparison-key"><span className="current-line" /> Current loss <span className="previous-line" /> {comparisonTraining.label} loss</p>
          </section>}
          {algorithm === "linear" && snapshot && training && <section className="panel residual-panel">
            <div className="panel-title"><div><h3>Parameter space trajectory</h3>
              <span>Standardized MSE surface across (m̃, b̃) · diamond marks the exact minimum (r, 0) · blue dot is epoch {snapshot.epoch}.</span>
            </div></div>
            <LossLandscapeChart
              points={points}
              snapshots={training.snapshots}
              currentIndex={index}
              onSelectIndex={(target) => { setPlaying(false); setIndex(target); }}
            />
          </section>}
          {algorithm === "linear" && snapshot && <section className="panel residual-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Residuals</h3>
                <span>Actual minus predicted at epoch {snapshot.epoch} · RMSE {format(Math.sqrt(snapshot.mse))}. Points near zero have smaller errors.</span>
              </div></div>
              <button
                type="button"
                className="inline-degree-btn"
                onClick={() => {
                  const rows = points.map((p) => {
                    const predicted = snapshot.slope * p.x + snapshot.intercept;
                    const error = p.y - predicted;
                    return { x: p.x, actual: p.y, predicted, error };
                  });
                  const totalSq = rows.reduce((acc, r) => acc + r.error * r.error, 0);
                  const csv = serializeCsv(
                    [xLabel, "actual", "predicted", "residual", "sq_error_share"],
                    rows.map((r) => [
                      r.x,
                      r.actual,
                      r.predicted.toFixed(6),
                      r.error.toFixed(6),
                      totalSq > 0 ? ((r.error * r.error) / totalSq).toFixed(6) : "0",
                    ]),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedResiduals("linear");
                      window.setTimeout(() => setCopiedResiduals((p) => (p === "linear" ? null : p)), 1800);
                    })
                    .catch(() => setError("Could not copy residuals in this browser."));
                }}
              >
                {copiedResiduals === "linear" ? "Copied!" : "Copy CSV"}
              </button>
            </div>
            <ResidualChart points={points} snapshot={snapshot} xLabel={xLabel} />
            {linearResidualStats && (
              <div className="convergence-strip" aria-label="Residual diagnostics">
                <span className="class-balance-chip">
                  <strong>Bias (mean)</strong>
                  <span>{linearResidualStats.mean > 0 ? "+" : ""}{format(linearResidualStats.mean, 3)}</span>
                </span>
                <span className="class-balance-chip">
                  <strong>Residual SD</strong>
                  <span>{format(linearResidualStats.std, 3)}</span>
                </span>
                <span className="class-balance-chip">
                  <strong>MAE</strong>
                  <span>{format(linearResidualStats.mae, 3)}</span>
                </span>
                <span className="class-balance-chip">
                  <strong>Skewness</strong>
                  <span>{format(linearResidualStats.skewness, 2)} ({describeSkewness(linearResidualStats.skewness)})</span>
                </span>
                <span className="class-balance-chip">
                  <strong>|z| &gt; 2 outliers</strong>
                  <span>{linearResidualStats.standardizedOutliers}</span>
                </span>
                <span className="class-balance-chip" title="Normal residuals typically have ~68% within ±1 SD and ~95% within ±2 SD">
                  <strong>Within ±1 / ±2 SD</strong>
                  <span>{format(linearResidualStats.within1SdShare * 100, 0)}% / {format(linearResidualStats.within2SdShare * 100, 0)}%</span>
                </span>
                {leverageSummary && (
                  <span
                    className={leverageSummary.highCount > 0 ? "overfit-chip" : "class-balance-chip"}
                    title={`Hat-matrix leverage hᵢ = 1/n + (xᵢ−μₓ)²/Sxx. Threshold = 4/n (${format(leverageSummary.threshold, 3)}).`}
                  >
                    <strong>High leverage</strong>
                    <span>{leverageSummary.highCount} (max h={format(leverageSummary.maxLeverage, 2)})</span>
                  </span>
                )}
              </div>
            )}
            {largestResiduals.length > 0 && <div className="top-residuals">
              <div className="top-residuals-title">Largest errors at epoch {snapshot.epoch}</div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Largest regression residuals">
                  <thead>
                    <tr>
                      <th scope="col">{xLabel}</th>
                      <th scope="col">Actual</th>
                      <th scope="col">Predicted</th>
                      <th scope="col">Residual</th>
                      <th scope="col">Share of MSE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {largestResiduals.map((item) => (
                      <tr key={item.index}>
                        <th scope="row">{format(item.x)}</th>
                        <td>{format(item.actual)}</td>
                        <td>{format(item.predicted)}</td>
                        <td>{item.error > 0 ? "+" : ""}{format(item.error)}</td>
                        <td>{format(item.lossShare * 100, 1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>}
          </section>}
          {algorithm === "perceptron" && perceptronTraining && perceptronSnapshot && <div className="bottom-grid">
            <section className="panel metrics-panel">
              <div className="panel-head-row">
                <div className="panel-title"><div><h3>Perceptron metrics</h3><span>Mistake-driven online updates</span></div></div>
                <button
                  type="button"
                  className="ghost export-button"
                  onClick={() => {
                    const eq = `${format(perceptronSnapshot.w1, 4)} * ${xLabel} + ${format(perceptronSnapshot.w2, 4)} * ${yLabel} + ${format(perceptronSnapshot.bias, 4)} = 0 (epoch ${perceptronSnapshot.epoch})`;
                    void navigator.clipboard.writeText(eq)
                      .then(() => {
                        setCopiedBoundary(true);
                        window.setTimeout(() => setCopiedBoundary(false), 1800);
                      })
                      .catch(() => setError("Could not copy boundary equation in this browser."));
                  }}
                >
                  {copiedBoundary ? <Check size={14} /> : <Copy size={14} />} {copiedBoundary ? "Copied" : "Copy boundary"}
                </button>
              </div>
              <div className="column-grid">
                <div>
                  <label className="field-label" htmlFor="perceptron-lr">Learning rate (η)</label>
                  <div className="select-wrap">
                    <select id="perceptron-lr" value={perceptronLr} onChange={(event) => { setPerceptronLr(Number(event.target.value)); setIndex(0); setPlaying(false); }}>
                      {[0.05, 0.1, 0.2, 0.5].map((value) => <option key={value} value={value}>η = {value}</option>)}
                    </select><ChevronDown size={14} />
                  </div>
                </div>
                <div>
                  <label className="field-label" htmlFor="perceptron-epochs">Max epochs</label>
                  <div className="select-wrap">
                    <select id="perceptron-epochs" value={perceptronMaxEpochs} onChange={(event) => { setPerceptronMaxEpochs(Number(event.target.value)); setIndex(0); setPlaying(false); }}>
                      {[15, 40, 80].map((value) => <option key={value} value={value}>{value} epochs</option>)}
                    </select><ChevronDown size={14} />
                  </div>
                </div>
              </div>
              <div className="metrics-grid">
                <div className="metric"><span>Mistakes</span><strong>{perceptronSnapshot.mistakes}</strong><small>Misclassified points</small></div>
                <div className="metric"><span>Accuracy</span><strong>{format(perceptronSnapshot.accuracy * 100, 1)}%</strong><small>On training data</small></div>
                <div className="metric"><span>Epoch</span><strong>{perceptronSnapshot.epoch}</strong><small>of {perceptronTraining.total_epochs} ({perceptronTraining.converged ? "converged" : "stopped"})</small></div>
                <div className="metric"><span>Learning rate</span><strong>{perceptronTraining.learningRate}</strong><small>Standardized coords</small></div>
              </div>
              {(() => {
                const bestIdx = perceptronTraining.snapshots.reduce(
                  (best, s, i) => (s.accuracy > perceptronTraining.snapshots[best].accuracy ? i : best),
                  0,
                );
                const bestSnap = perceptronTraining.snapshots[bestIdx];
                const weightNorm = Math.hypot(perceptronSnapshot.normalized_w1, perceptronSnapshot.normalized_w2);
                const totalMistakes = perceptronTraining.snapshots.reduce((sum, s) => sum + s.mistakes, 0);
                return (
                  <div className="convergence-strip" aria-label="Perceptron training summary">
                    <span className="class-balance-chip"><strong>Status</strong><span>{perceptronTraining.converged ? "Linearly separated" : "Not separated"}</span></span>
                    <span className="class-balance-chip"><strong>Best accuracy</strong><span>{format(bestSnap.accuracy * 100, 1)}% (ep {bestSnap.epoch})</span></span>
                    {bestIdx !== index && (
                      <button
                        type="button"
                        className="inline-degree-btn"
                        onClick={() => { setPlaying(false); setIndex(bestIdx); }}
                      >
                        Best epoch ({bestSnap.epoch})
                      </button>
                    )}
                    <span className="class-balance-chip"><strong>Weight norm ‖w‖</strong><span>{format(weightNorm, 3)}</span></span>
                    <span className="class-balance-chip"><strong>Sum mistakes</strong><span>{totalMistakes}</span></span>
                    {(Math.abs(perceptronSnapshot.w2) > 1e-12 || Math.abs(perceptronSnapshot.w1) > 1e-12) && (
                      <span className="class-balance-chip">
                        <strong>Line form</strong>
                        <span>
                          {Math.abs(perceptronSnapshot.w2) > 1e-12
                            ? (() => {
                                const m = -perceptronSnapshot.w1 / perceptronSnapshot.w2;
                                const c = -perceptronSnapshot.bias / perceptronSnapshot.w2;
                                return `y = ${format(m, 3)}x ${c < 0 ? "−" : "+"} ${format(Math.abs(c), 3)}`;
                              })()
                            : `x = ${format(-perceptronSnapshot.bias / perceptronSnapshot.w1, 3)}`}
                        </span>
                      </span>
                    )}
                  </div>
                );
              })()}
            </section>
            <section className="panel loss-panel">
              <div className="panel-head-row">
                <div className="panel-title"><div>
                  <h3>{perceptronCurveMode === "mistakes" ? "Mistakes per epoch" : "Training accuracy"}</h3>
                  <span>{perceptronCurveMode === "mistakes" ? "Click the curve to inspect any recorded epoch." : "Share of training points classified correctly per epoch."}</span>
                </div></div>
                <div className="panel-head-actions">
                  <button
                    type="button"
                    className="inline-degree-btn"
                    onClick={() => {
                      const csv = serializeCsv(
                        ["epoch", "mistakes", "accuracy", "w1", "w2", "bias"],
                        perceptronTraining.snapshots.map((s) => [
                          s.epoch,
                          s.mistakes,
                          s.accuracy.toFixed(6),
                          s.w1.toFixed(6),
                          s.w2.toFixed(6),
                          s.bias.toFixed(6),
                        ]),
                      );
                      void navigator.clipboard.writeText(csv)
                        .then(() => {
                          setCopiedCurve("perceptron");
                          window.setTimeout(() => setCopiedCurve((p) => (p === "perceptron" ? null : p)), 1800);
                        })
                        .catch(() => setError("Could not copy training curve in this browser."));
                    }}
                  >
                    {copiedCurve === "perceptron" ? "Copied!" : "Copy CSV"}
                  </button>
                  <div className="segmented-toggle" role="group" aria-label="Perceptron training chart metric">
                    <button type="button" aria-pressed={perceptronCurveMode === "mistakes"} className={perceptronCurveMode === "mistakes" ? "is-active" : ""} onClick={() => setPerceptronCurveMode("mistakes")}>Mistakes</button>
                    <button type="button" aria-pressed={perceptronCurveMode === "accuracy"} className={perceptronCurveMode === "accuracy" ? "is-active" : ""} onClick={() => setPerceptronCurveMode("accuracy")}>Accuracy</button>
                  </div>
                </div>
              </div>
              <LossChart stepLabel="Epoch"
                valueLabel={perceptronCurveMode === "mistakes" ? "Mistakes" : "Accuracy (%)"}
                snapshots={perceptronTraining.snapshots.map((item) => ({
                  epoch: item.epoch,
                  loss: perceptronCurveMode === "mistakes" ? item.mistakes : item.accuracy * 100,
                }))}
                current={{
                  epoch: perceptronSnapshot.epoch,
                  loss: perceptronCurveMode === "mistakes" ? perceptronSnapshot.mistakes : perceptronSnapshot.accuracy * 100,
                }}
                onSelectIndex={(target) => { setPlaying(false); setIndex(target); }} />
            </section>
          </div>}
          {algorithm === "perceptron" && perceptronSnapshot && perceptronEval && displayClasses.length === 2 && <section className="panel eval-panel">
            <div className="eval-head">
              <div className="panel-title"><div>
                <h3>Training confusion matrix</h3>
                <span>At epoch {perceptronSnapshot.epoch} · positive class: {displayClasses[1]} (w·x + b ≥ 0)</span>
              </div></div>
              <div className="panel-head-actions">
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["actual\\predicted", displayClasses[0], displayClasses[1]],
                      [
                        [displayClasses[0], perceptronEval.tn, perceptronEval.fp],
                        [displayClasses[1], perceptronEval.fn, perceptronEval.tp],
                      ],
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedBinaryMatrix("perceptron");
                        window.setTimeout(() => setCopiedBinaryMatrix((p) => (p === "perceptron" ? null : p)), 1800);
                      })
                      .catch(() => setError("Could not copy confusion matrix in this browser."));
                  }}
                >
                  {copiedBinaryMatrix === "perceptron" ? "Copied!" : "Copy matrix"}
                </button>
                <div className="eval-score" aria-live="polite">
                  <span>F1 score</span>
                  <strong>{perceptronEval.f1 === null ? "—" : `${format(perceptronEval.f1 * 100, 1)}%`}</strong>
                </div>
              </div>
            </div>
            <div className="dataset-summary-grid">
              <div className="summary-stat"><span>Precision</span><strong>{perceptronEval.precision === null ? "—" : `${format(perceptronEval.precision * 100, 1)}%`}</strong><small>{perceptronEval.tp} / {perceptronEval.tp + perceptronEval.fp} predicted {displayClasses[1]}</small></div>
              <div className="summary-stat"><span>Recall</span><strong>{perceptronEval.recall === null ? "—" : `${format(perceptronEval.recall * 100, 1)}%`}</strong><small>{perceptronEval.tp} / {perceptronEval.tp + perceptronEval.fn} actual {displayClasses[1]}</small></div>
              <div className="summary-stat"><span>F1 score</span><strong>{perceptronEval.f1 === null ? "—" : `${format(perceptronEval.f1 * 100, 1)}%`}</strong><small>Harmonic mean of precision &amp; recall</small></div>
            </div>
            {(() => {
              const margin = perceptronGeometricMargin(perceptronSnapshot, classPoints, [displayClasses[0], displayClasses[1]]);
              if (margin === null) return null;
              return (
                <div className="convergence-strip" aria-label="Perceptron geometric margin">
                  <span
                    className={margin >= 0 ? "class-balance-chip" : "overfit-chip"}
                    title="Signed distance min yᵢ(w·xᵢ+b)/‖w‖ from the closest point to the boundary"
                  >
                    <strong>{margin >= 0 ? "Separating margin" : "Worst violation"}</strong>
                    <span>{margin >= 0 ? "+" : ""}{format(margin, 3)}</span>
                  </span>
                </div>
              );
            })()}
            <div className="comparison-scroll">
              <table className="confusion-table" aria-label="Perceptron confusion matrix">
                <thead><tr><th scope="col">Actual \ Predicted</th><th scope="col">{displayClasses[0]}</th><th scope="col">{displayClasses[1]}</th></tr></thead>
                <tbody>
                  <tr><th scope="row">{displayClasses[0]}</th><td className="is-diagonal">{perceptronEval.tn}</td><td className={perceptronEval.fp === 0 ? "is-zero" : ""}>{perceptronEval.fp}</td></tr>
                  <tr><th scope="row">{displayClasses[1]}</th><td className={perceptronEval.fn === 0 ? "is-zero" : ""}>{perceptronEval.fn}</td><td className="is-diagonal">{perceptronEval.tp}</td></tr>
                </tbody>
              </table>
            </div>
            {perceptronMilestones.length > 0 && <div className="top-residuals">
              <div className="top-residuals-title">Epoch milestones (click to jump)</div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Perceptron epoch milestones">
                  <thead><tr><th scope="col">Epoch</th><th scope="col">Mistakes</th><th scope="col">Accuracy</th><th scope="col">F1</th><th scope="col">‖w‖</th></tr></thead>
                  <tbody>{perceptronMilestones.map((row) => (
                    <tr key={row.snapIdx}>
                      <th scope="row">
                        <button type="button" className={`inline-degree-btn${row.snapIdx === index ? " is-active" : ""}`}
                          onClick={() => { setPlaying(false); setIndex(row.snapIdx); }}>
                          Epoch {row.epoch}
                        </button>
                      </th>
                      <td>{row.mistakes}</td>
                      <td>{format(row.accuracy * 100, 1)}%</td>
                      <td>{row.f1 === null ? "—" : `${format(row.f1 * 100, 1)}%`}</td>
                      <td>{format(row.norm, 3)}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </div>}
          </section>}
          {algorithm === "logistic" && <div className="bottom-grid">
            <section className="panel metrics-panel">
              <div className="panel-head-row">
                <div className="panel-title"><div><h3>Model metrics</h3><span>On the selected labeled data</span></div></div>
                {logisticSnapshot && (
                  <button
                    type="button"
                    className="ghost export-button"
                    onClick={() => {
                      const thresholdLogit = Math.log(logisticThreshold / (1 - logisticThreshold));
                      const rhs = thresholdLogit - logisticSnapshot.bias;
                      const eq = `${format(logisticSnapshot.w1, 4)} * ${xLabel} + ${format(logisticSnapshot.w2, 4)} * ${yLabel} = ${format(rhs, 4)} (epoch ${logisticSnapshot.epoch}, P = ${logisticThreshold.toFixed(2)})`;
                      void navigator.clipboard.writeText(eq)
                        .then(() => {
                          setCopiedBoundary(true);
                          window.setTimeout(() => setCopiedBoundary(false), 1800);
                        })
                        .catch(() => setError("Could not copy boundary equation in this browser."));
                    }}
                  >
                    {copiedBoundary ? <Check size={14} /> : <Copy size={14} />} {copiedBoundary ? "Copied" : "Copy boundary"}
                  </button>
                )}
              </div>
              <div className="metrics-grid">
                <div className="metric"><span>Log loss (BCE)</span><strong>{logisticSnapshot ? format(logisticSnapshot.loss, 4) : "—"}</strong><small>Binary cross-entropy</small></div>
                <div className="metric"><span>Training accuracy</span><strong>{logisticSnapshot ? `${format(logisticSnapshot.accuracy * 100, 1)}%` : "—"}</strong><small>Classified at P ≥ 0.50</small></div>
                <div className="metric"><span>Positive class</span><strong>{displayClasses[1] ?? "—"}</strong><small>Target probability P = 1</small></div>
                <div className="metric"><span>Current epoch</span><strong>{logisticSnapshot?.epoch ?? "—"}</strong><small>of {logisticTraining?.total_epochs ?? logisticEpochs} epochs</small></div>
              </div>
              {logisticSnapshot && (Math.abs(logisticSnapshot.w1) > 1e-12 || Math.abs(logisticSnapshot.w2) > 1e-12) && (() => {
                const tLogit = Math.log(logisticThreshold / (1 - logisticThreshold));
                const shiftedBias = logisticSnapshot.bias - tLogit;
                const lineText = Math.abs(logisticSnapshot.w2) > 1e-12
                  ? (() => {
                      const m = -logisticSnapshot.w1 / logisticSnapshot.w2;
                      const c = -shiftedBias / logisticSnapshot.w2;
                      return `y = ${format(m, 3)}x ${c < 0 ? "−" : "+"} ${format(Math.abs(c), 3)}`;
                    })()
                  : `x = ${format(-shiftedBias / logisticSnapshot.w1, 3)}`;
                return (
                  <div className="convergence-strip" aria-label="Logistic boundary line geometry">
                    <span className="class-balance-chip"><strong>Line form (P={logisticThreshold.toFixed(2)})</strong><span>{lineText}</span></span>
                    <span className="class-balance-chip"><strong>Weight norm ‖w̃‖</strong><span>{format(Math.hypot(logisticSnapshot.normalized_w1, logisticSnapshot.normalized_w2), 3)}</span></span>
                    {logisticTraining && logisticTraining.snapshots.length >= 2 && (() => {
                      const first = logisticTraining.snapshots[0];
                      const last = logisticTraining.snapshots[logisticTraining.snapshots.length - 1];
                      const dropPct = first.loss > 0 ? Math.max(0, ((first.loss - last.loss) / first.loss) * 100) : 0;
                      const accGain = (last.accuracy - first.accuracy) * 100;
                      return (
                        <>
                          <span className="class-balance-chip"><strong>Log loss drop</strong><span>{format(dropPct, 1)}% ({format(first.loss, 3)} → {format(last.loss, 3)})</span></span>
                          <span className="class-balance-chip"><strong>Acc gain</strong><span>{accGain >= 0 ? "+" : ""}{format(accGain, 1)} pts</span></span>
                          {displayClasses.length === 2 && (() => {
                            const brier = computeBrierScore(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]]);
                            return brier !== null ? (
                              <span className="class-balance-chip" title="Mean squared probability error mean((p − y)²); 0 is perfect, 0.25 is coin-flip baseline">
                                <strong>Brier</strong>
                                <span>{format(brier, 4)}</span>
                              </span>
                            ) : null;
                          })()}
                        </>
                      );
                    })()}
                  </div>
                );
              })()}
            </section>
            <section className="panel loss-panel">
              <div className="panel-head-row">
                <div className="panel-title"><div>
                  <h3>{logisticCurveMode === "loss" ? "Training log loss" : "Training accuracy"}</h3>
                  <span>{logisticCurveMode === "loss" ? `Binary cross-entropy over epochs (${logisticLossLogScale ? "log₁₀" : "linear"} scale). Lower means better separation.` : "Share of points classified correctly at P ≥ 0.50."}</span>
                </div></div>
                <div className="panel-head-actions">
                  {logisticTraining && (
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["epoch", "log_loss", "accuracy", "w1", "w2", "bias"],
                          logisticTraining.snapshots.map((s) => [
                            s.epoch,
                            s.loss.toFixed(6),
                            s.accuracy.toFixed(6),
                            s.w1.toFixed(6),
                            s.w2.toFixed(6),
                            s.bias.toFixed(6),
                          ]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedCurve("logistic");
                            window.setTimeout(() => setCopiedCurve((p) => (p === "logistic" ? null : p)), 1800);
                          })
                          .catch(() => setError("Could not copy training curve in this browser."));
                      }}
                    >
                      {copiedCurve === "logistic" ? "Copied!" : "Copy CSV"}
                    </button>
                  )}
                  {logisticCurveMode === "loss" && (
                    <div className="segmented-toggle" role="group" aria-label="Log loss chart Y scale">
                      <button type="button" aria-pressed={!logisticLossLogScale} className={!logisticLossLogScale ? "is-active" : ""} onClick={() => setLogisticLossLogScale(false)}>Linear</button>
                      <button type="button" aria-pressed={logisticLossLogScale} className={logisticLossLogScale ? "is-active" : ""} onClick={() => setLogisticLossLogScale(true)}>Log</button>
                    </div>
                  )}
                  <div className="segmented-toggle" role="group" aria-label="Logistic training chart metric">
                    <button type="button" aria-pressed={logisticCurveMode === "loss"} className={logisticCurveMode === "loss" ? "is-active" : ""} onClick={() => setLogisticCurveMode("loss")}>Log loss</button>
                    <button type="button" aria-pressed={logisticCurveMode === "accuracy"} className={logisticCurveMode === "accuracy" ? "is-active" : ""} onClick={() => setLogisticCurveMode("accuracy")}>Accuracy</button>
                  </div>
                </div>
              </div>
              {logisticTraining ? <LossChart stepLabel="Epoch"
                valueLabel={logisticCurveMode === "loss" ? "Log loss" : "Accuracy (%)"}
                logScale={logisticCurveMode === "loss" && logisticLossLogScale}
                snapshots={logisticTraining.snapshots.map((item) => ({
                  epoch: item.epoch,
                  loss: logisticCurveMode === "loss" ? item.loss : item.accuracy * 100,
                }))}
                current={logisticSnapshot ? {
                  epoch: logisticSnapshot.epoch,
                  loss: logisticCurveMode === "loss" ? logisticSnapshot.loss : logisticSnapshot.accuracy * 100,
                } : null}
                onSelectIndex={(target) => { setPlaying(false); setIndex(target); }} /> :
                <div className="empty-loss">Train the model to see {logisticCurveMode === "loss" ? "log loss" : "accuracy"} over time.</div>}
            </section>
          </div>}
          {algorithm === "logistic" && logisticSnapshot && displayClasses.length === 2 && <section className="panel sigmoid-panel">
            <div className="panel-title"><div><h3>Sigmoid probability curve</h3>
              <span>Epoch {logisticSnapshot.epoch} · threshold P = {logisticThreshold.toFixed(2)} · points plotted by logit z against P({displayClasses[1]}){logisticPrediction ? " · triangle marks your query" : ""}.</span>
            </div></div>
            <SigmoidChart
              snapshot={logisticSnapshot}
              points={classPoints}
              classes={[displayClasses[0], displayClasses[1]]}
              queryLogit={logisticPrediction?.logit ?? null}
              threshold={logisticThreshold}
            />
          </section>}
          {algorithm === "logistic" && logisticSnapshot && logisticEval && displayClasses.length === 2 && <section className="panel eval-panel">
            <div className="eval-head">
              <div className="panel-title"><div>
                <h3>Training confusion matrix</h3>
                <span>At epoch {logisticSnapshot.epoch} · positive class: {displayClasses[1]} (threshold P ≥ {logisticThreshold.toFixed(2)})</span>
              </div></div>
              <div className="panel-head-actions">
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["actual\\predicted", displayClasses[0], displayClasses[1]],
                      [
                        [displayClasses[0], logisticEval.tn, logisticEval.fp],
                        [displayClasses[1], logisticEval.fn, logisticEval.tp],
                      ],
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedBinaryMatrix("logistic");
                        window.setTimeout(() => setCopiedBinaryMatrix((p) => (p === "logistic" ? null : p)), 1800);
                      })
                      .catch(() => setError("Could not copy confusion matrix in this browser."));
                  }}
                >
                  {copiedBinaryMatrix === "logistic" ? "Copied!" : "Copy matrix"}
                </button>
                <div className="eval-score" aria-live="polite">
                  <span>F1 score</span>
                  <strong>{logisticEval.f1 === null ? "—" : `${format(logisticEval.f1 * 100, 1)}%`}</strong>
                </div>
              </div>
            </div>
            <div className="threshold-row">
              <label htmlFor="logistic-threshold">Decision threshold: <strong>{logisticThreshold.toFixed(2)}</strong></label>
              <input id="logistic-threshold" type="range" min={0.1} max={0.9} step={0.05} value={logisticThreshold}
                onChange={(event) => setLogisticThreshold(Number(event.target.value))} />
              {(() => {
                const best = findBestF1Threshold(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]]);
                if (!best || Math.abs(best.threshold - logisticThreshold) < 0.001) return null;
                return (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    title={`Set threshold to ${best.threshold.toFixed(2)} for F1 = ${format(best.f1 * 100, 1)}%`}
                    onClick={() => setLogisticThreshold(best.threshold)}
                  >
                    Best F1 ({best.threshold.toFixed(2)} → {format(best.f1 * 100, 1)}%)
                  </button>
                );
              })()}
              {(() => {
                const bestJ = findBestYoudenThreshold(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]]);
                if (!bestJ || Math.abs(bestJ.threshold - logisticThreshold) < 0.001) return null;
                return (
                  <button
                    type="button"
                    className="inline-degree-btn"
                    title={`Set threshold to ${bestJ.threshold.toFixed(2)} for Youden's J = ${format(bestJ.j, 3)}`}
                    onClick={() => setLogisticThreshold(bestJ.threshold)}
                  >
                    Best J ({bestJ.threshold.toFixed(2)} → {format(bestJ.j, 2)})
                  </button>
                );
              })()}
              {logisticThreshold !== 0.5 && (
                <button type="button" className="inline-degree-btn" onClick={() => setLogisticThreshold(0.5)}>Reset 0.50</button>
              )}
            </div>
            <div className="dataset-summary-grid">
              <div className="summary-stat"><span>Precision</span><strong>{logisticEval.precision === null ? "—" : `${format(logisticEval.precision * 100, 1)}%`}</strong><small>{logisticEval.tp} / {logisticEval.tp + logisticEval.fp} predicted {displayClasses[1]}</small></div>
              <div className="summary-stat"><span>Recall</span><strong>{logisticEval.recall === null ? "—" : `${format(logisticEval.recall * 100, 1)}%`}</strong><small>{logisticEval.tp} / {logisticEval.tp + logisticEval.fn} actual {displayClasses[1]}</small></div>
              <div className="summary-stat"><span>F1 score</span><strong>{logisticEval.f1 === null ? "—" : `${format(logisticEval.f1 * 100, 1)}%`}</strong><small>Harmonic mean of precision &amp; recall</small></div>
            </div>
            <div className="comparison-scroll">
              <table className="confusion-table" aria-label="Logistic regression confusion matrix">
                <thead><tr><th scope="col">Actual \ Predicted</th><th scope="col">{displayClasses[0]}</th><th scope="col">{displayClasses[1]}</th></tr></thead>
                <tbody>
                  <tr><th scope="row">{displayClasses[0]}</th><td className="is-diagonal">{logisticEval.tn}</td><td className={logisticEval.fp === 0 ? "is-zero" : ""}>{logisticEval.fp}</td></tr>
                  <tr><th scope="row">{displayClasses[1]}</th><td className={logisticEval.fn === 0 ? "is-zero" : ""}>{logisticEval.fn}</td><td className="is-diagonal">{logisticEval.tp}</td></tr>
                </tbody>
              </table>
            </div>
          </section>}
          {algorithm === "logistic" && logisticSnapshot && logisticRoc && <section className="panel sigmoid-panel">
            <div className="eval-head">
              <div className="panel-title"><div>
                <h3>{logisticDiagnosticView === "roc" ? "ROC curve" : "Threshold sensitivity"}</h3>
                <span>{logisticDiagnosticView === "roc"
                  ? `Epoch ${logisticSnapshot.epoch} · green dot marks threshold P = ${logisticThreshold.toFixed(2)} · dashed line is random guessing`
                  : `Epoch ${logisticSnapshot.epoch} · click any point to apply a threshold (dashed line = ${logisticThreshold.toFixed(2)})`}</span>
              </div></div>
              <div className="panel-head-actions">
                <div className="segmented-toggle" role="group" aria-label="Logistic diagnostic chart view">
                  <button type="button" aria-pressed={logisticDiagnosticView === "roc"} className={logisticDiagnosticView === "roc" ? "is-active" : ""} onClick={() => setLogisticDiagnosticView("roc")}>ROC</button>
                  <button type="button" aria-pressed={logisticDiagnosticView === "threshold"} className={logisticDiagnosticView === "threshold" ? "is-active" : ""} onClick={() => setLogisticDiagnosticView("threshold")}>P / R / F1</button>
                </div>
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = logisticDiagnosticView === "roc"
                      ? serializeCsv(
                          ["fpr", "tpr"],
                          logisticRoc.points.map(([fpr, tpr]) => [fpr.toFixed(6), tpr.toFixed(6)]),
                        )
                      : serializeCsv(
                          ["threshold", "precision", "recall", "f1"],
                          sweepLogisticThresholds(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]]).map((row) => [
                            row.threshold.toFixed(2),
                            row.precision === null ? "" : row.precision.toFixed(4),
                            row.recall === null ? "" : row.recall.toFixed(4),
                            row.f1 === null ? "" : row.f1.toFixed(4),
                          ]),
                        );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedRoc(true);
                        window.setTimeout(() => setCopiedRoc(false), 1800);
                      })
                      .catch(() => setError("Could not copy curve data in this browser."));
                  }}
                >
                  {copiedRoc ? "Copied!" : logisticDiagnosticView === "roc" ? "Copy ROC CSV" : "Copy sweep CSV"}
                </button>
                <div className="eval-score" aria-live="polite">
                  <span>AUC · {describeAuc(logisticRoc.auc)}</span>
                  <strong>{format(logisticRoc.auc, 3)}</strong>
                </div>
              </div>
            </div>
            {logisticDiagnosticView === "roc" ? (
              <RocChart roc={logisticRoc} threshold={logisticThreshold} />
            ) : (
              <ThresholdCurveChart
                sweep={sweepLogisticThresholds(logisticSnapshot, classPoints, [displayClasses[0], displayClasses[1]])}
                threshold={logisticThreshold}
                onSelectThreshold={setLogisticThreshold}
              />
            )}
            <div className="convergence-strip" aria-label="ROC operating point metrics">
              <span className="class-balance-chip"><strong>TPR (recall)</strong><span>{format(logisticRoc.operatingPoint[1] * 100, 1)}%</span></span>
              <span className="class-balance-chip"><strong>FPR</strong><span>{format(logisticRoc.operatingPoint[0] * 100, 1)}%</span></span>
              <span className="class-balance-chip"><strong>Youden&apos;s J</strong><span>{format(logisticRoc.operatingPoint[1] - logisticRoc.operatingPoint[0], 3)}</span></span>
            </div>
            {logisticMilestones.length > 0 && <div className="top-residuals">
              <div className="top-residuals-title">Epoch milestones (click to jump)</div>
              <div className="comparison-scroll">
                <table className="comparison-table" aria-label="Logistic regression epoch milestones">
                  <thead><tr><th scope="col">Epoch</th><th scope="col">Log loss</th><th scope="col">Accuracy</th><th scope="col">F1</th><th scope="col">AUC</th></tr></thead>
                  <tbody>{logisticMilestones.map((row) => (
                    <tr key={row.snapIdx}>
                      <th scope="row">
                        <button type="button" className={`inline-degree-btn${row.snapIdx === index ? " is-active" : ""}`}
                          onClick={() => { setPlaying(false); setIndex(row.snapIdx); }}>
                          Epoch {row.epoch}
                        </button>
                      </th>
                      <td>{format(row.loss, 4)}</td>
                      <td>{format(row.accuracy * 100, 1)}%</td>
                      <td>{row.f1 === null ? "—" : `${format(row.f1 * 100, 1)}%`}</td>
                      <td>{row.auc === null ? "—" : format(row.auc, 3)}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </div>}
          </section>}
          {algorithm === "kmeans" && <div className="bottom-grid">
            <section className="panel metrics-panel">
              <div className="panel-title"><div><h3>Cluster summary</h3><span>At the selected iteration</span></div></div>
              <div className="metrics-grid">
                <div className="metric"><span>Inertia</span><strong>{clusterSnapshot ? format(clusterSnapshot.inertia) : "—"}</strong><small>{clusterSnapshot && clusterSnapshot.assignments.length > 0 ? `${format(clusterSnapshot.inertia / clusterSnapshot.assignments.length, 4)} per point` : "Sum of squared scaled distances"}</small></div>
                <div className="metric"><span>Iteration</span><strong>{clusterSnapshot?.iteration ?? "—"}</strong><small>of {clusterTraining?.total_iterations ?? maxIterations}</small></div>
                <div className="metric"><span>Clusters</span><strong>{clusterTraining?.settings.clusters ?? clusters}</strong><small>Requested groups</small></div>
                <div className="metric"><span>Assigned points</span><strong>{clusterSnapshot?.assignments.length ?? "—"}</strong><small>From the selected data</small></div>
              </div>
              {clusterTraining && clusterTraining.snapshots.length >= 2 && (() => {
                const start = clusterTraining.snapshots[0].inertia;
                const end = clusterTraining.snapshots[clusterTraining.snapshots.length - 1].inertia;
                const drop = start > 0 ? Math.max(0, ((start - end) / start) * 100) : 0;
                const early = clusterTraining.total_iterations < clusterTraining.settings.max_iterations;
                const prevSnap = index > 0 ? clusterTraining.snapshots[index - 1] : null;
                const reassigned = prevSnap && clusterSnapshot
                  ? clusterSnapshot.assignments.reduce(
                      (count, group, i) => count + (group !== prevSnap.assignments[i] ? 1 : 0),
                      0,
                    )
                  : null;
                const lastIdx = clusterTraining.snapshots.length - 1;
                return (
                  <div className="convergence-strip" aria-label="K-Means convergence summary">
                    <span className="class-balance-chip"><strong>Status</strong><span>{early ? "Converged early" : "Hit max iterations"}</span></span>
                    <span className="class-balance-chip"><strong>Inertia drop</strong><span>{format(drop, 1)}% ({format(start)} → {format(end)})</span></span>
                    {clusterSnapshot && (() => {
                      const vb = kmeansVarianceBreakdown(points, clusterSnapshot);
                      return vb && vb.explainedRatio !== null ? (
                        <span className="class-balance-chip" title={`BSS ${format(vb.bss, 2)} / TSS ${format(vb.tss, 2)} (WCSS ${format(vb.wcss, 2)})`}>
                          <strong>Explained var</strong>
                          <span>{format(vb.explainedRatio * 100, 1)}%</span>
                        </span>
                      ) : null;
                    })()}
                    {reassigned !== null && (
                      <span className="class-balance-chip" title="Points whose cluster assignment changed since the previous recorded iteration">
                        <strong>Reassigned</strong>
                        <span>{reassigned} pts</span>
                      </span>
                    )}
                    {index < lastIdx && (
                      <button
                        type="button"
                        className="inline-degree-btn"
                        onClick={() => { setPlaying(false); setIndex(lastIdx); }}
                      >
                        Jump to final (iter {clusterTraining.snapshots[lastIdx].iteration})
                      </button>
                    )}
                  </div>
                );
              })()}
            </section>
            <section className="panel loss-panel">
              <div className="panel-head-row">
                <div className="panel-title"><div><h3>Inertia over time</h3><span>Lower values mean points are closer to their centers ({inertiaLogScale ? "log₁₀" : "linear"} scale).</span></div></div>
                <div className="panel-head-actions">
                  {clusterTraining && (
                    <button
                      type="button"
                      className="inline-degree-btn"
                      onClick={() => {
                        const csv = serializeCsv(
                          ["iteration", "inertia"],
                          clusterTraining.snapshots.map((s) => [s.iteration, s.inertia.toFixed(6)]),
                        );
                        void navigator.clipboard.writeText(csv)
                          .then(() => {
                            setCopiedCurve("kmeans");
                            window.setTimeout(() => setCopiedCurve((p) => (p === "kmeans" ? null : p)), 1800);
                          })
                          .catch(() => setError("Could not copy inertia curve in this browser."));
                      }}
                    >
                      {copiedCurve === "kmeans" ? "Copied!" : "Copy CSV"}
                    </button>
                  )}
                  <div className="segmented-toggle" role="group" aria-label="Inertia chart Y scale">
                    <button type="button" aria-pressed={!inertiaLogScale} className={!inertiaLogScale ? "is-active" : ""} onClick={() => setInertiaLogScale(false)}>Linear</button>
                    <button type="button" aria-pressed={inertiaLogScale} className={inertiaLogScale ? "is-active" : ""} onClick={() => setInertiaLogScale(true)}>Log</button>
                  </div>
                </div>
              </div>
              {clusterTraining ? <LossChart stepLabel="Iteration" valueLabel="Inertia"
                logScale={inertiaLogScale}
                snapshots={clusterTraining.snapshots.map((item) => ({ epoch: item.iteration, loss: item.inertia }))}
                current={clusterSnapshot ? { epoch: clusterSnapshot.iteration, loss: clusterSnapshot.inertia } : null}
                onSelectIndex={(target) => { setPlaying(false); setIndex(target); }} /> :
                <div className="empty-loss">Train the model to see inertia over time.</div>}
            </section>
          </div>}
          {algorithm === "kmeans" && clusterSnapshot && <section className="panel cluster-details">
            <div className="eval-head">
              <div className="panel-title"><div><h3>Inside each cluster</h3>
                <span>At iteration {clusterSnapshot.iteration} · spread and silhouette use scaled axes{points.length > 300 ? " (silhouette skipped above 300 points)" : ""}.</span>
              </div></div>
              <div className="panel-head-actions">
                <button
                  type="button"
                  className="ghost export-button"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["cluster", `center_${xLabel}`, `center_${yLabel}`, "points", "rms_spread", "drift", "silhouette"],
                      clusterStats.map(({ group, count, rmsSpread }) => [
                        group + 1,
                        clusterSnapshot.centroids[group][0],
                        clusterSnapshot.centroids[group][1],
                        count,
                        rmsSpread === null ? "" : rmsSpread.toFixed(4),
                        centroidDrifts[group] === null || centroidDrifts[group] === undefined ? "" : centroidDrifts[group].toFixed(4),
                        silhouette?.perCluster[group] === null || silhouette?.perCluster[group] === undefined ? "" : silhouette.perCluster[group].toFixed(4),
                      ]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedClusters(true);
                        window.setTimeout(() => setCopiedClusters(false), 1800);
                      })
                      .catch(() => setError("Could not copy cluster summary in this browser."));
                  }}
                >
                  {copiedClusters ? <Check size={14} /> : <Copy size={14} />} {copiedClusters ? "Copied" : "Copy clusters"}
                </button>
                {silhouette && <div className="eval-score" aria-live="polite">
                  <span>Silhouette · {silhouette.label}</span>
                  <strong>{format(silhouette.mean, 3)}</strong>
                </div>}
              </div>
            </div>
            {clusterSnapshot.assignments.length > 0 && <div className="cluster-share-wrap" aria-label="Cluster membership balance">
              <div className="cluster-share-bar">
                {clusterStats.map(({ group, count }) => {
                  const pct = (count / clusterSnapshot.assignments.length) * 100;
                  if (count === 0) return null;
                  return (
                    <span
                      key={group}
                      title={`Cluster ${group + 1}: ${count} points (${format(pct, 1)}%)`}
                      style={{ width: `${pct}%`, backgroundColor: clusterColors[group % clusterColors.length] }}
                    />
                  );
                })}
              </div>
              <div className="cluster-share-legend">
                {clusterStats.map(({ group, count }) => (
                  <span key={group}>
                    <i style={{ backgroundColor: clusterColors[group % clusterColors.length] }} />
                    C{group + 1}: {format((count / clusterSnapshot.assignments.length) * 100, 0)}%
                  </span>
                ))}
              </div>
            </div>}
            <div className="cluster-stat-head with-drift"><span>Cluster and center</span><span>Points</span><span>RMS spread</span><span>Drift (path)</span><span>Silhouette</span></div>
            <div className="cluster-stat-rows">{clusterStats.map(({ group, count, rmsSpread }) => <div className="cluster-stat-row with-drift" key={group}>
              <div className="cluster-identity"><i style={{ backgroundColor: clusterColors[group] }} />
                <div><strong>Cluster {group + 1}</strong><small>Center ({format(clusterSnapshot.centroids[group][0])}, {format(clusterSnapshot.centroids[group][1])})</small></div>
              </div>
              <strong>{count}</strong>
              <strong>{rmsSpread === null ? "—" : format(rmsSpread, 3)}</strong>
              <strong title="Net displacement (cumulative path length) in scaled units">
                {centroidDrifts[group] === null || centroidDrifts[group] === undefined
                  ? "—"
                  : `${format(centroidDrifts[group], 3)}${centroidTotalPaths[group] !== undefined ? ` (${format(centroidTotalPaths[group], 3)})` : ""}`}
              </strong>
              <strong>{silhouette?.perCluster[group] === null || silhouette?.perCluster[group] === undefined ? "—" : format(silhouette.perCluster[group], 3)}</strong>
            </div>)}</div>
            {silhouette && <SilhouettePlot silhouette={silhouette} />}
            {silhouette && silhouette.samples.length > 0 && (() => {
              const scores = silhouette.samples.map((s) => s.score);
              const minS = Math.min(...scores);
              const maxS = Math.max(...scores);
              const negCount = scores.filter((s) => s < 0).length;
              return (
                <div className="convergence-strip" aria-label="Silhouette score range">
                  <span className="class-balance-chip"><strong>Silhouette range</strong><span>{format(minS, 3)} to {format(maxS, 3)}</span></span>
                  <span className={negCount > 0 ? "overfit-chip" : "class-balance-chip"} title="Points with negative silhouette score are closer to another cluster than their own">
                    <strong>Negative s</strong>
                    <span>{negCount} pts</span>
                  </span>
                </div>
              );
            })()}
            {(() => {
              const pair = kmeansCentroidMatrix(points, clusterSnapshot.centroids);
              if (!pair) return null;
              return (
                <div className="top-residuals">
                  <div className="panel-head-row" style={{ alignItems: "center" }}>
                    <div className="top-residuals-title" style={{ margin: 0 }}>Pairwise scaled center distances</div>
                    <div className="panel-head-actions">
                      {pair.closestPair && (
                        <span className="class-balance-chip">
                          <strong>Closest pair</strong>
                          <span>C{pair.closestPair.a + 1} ↔ C{pair.closestPair.b + 1} ({format(pair.closestPair.distance, 3)})</span>
                        </span>
                      )}
                      <button
                        type="button"
                        className="inline-degree-btn"
                        onClick={() => {
                          const labels = clusterSnapshot.centroids.map((_, idx) => `C${idx + 1}`);
                          const csv = serializeCsv(
                            ["cluster", ...labels],
                            labels.map((label, i) => [label, ...pair.matrix[i].map((d) => d.toFixed(6))]),
                          );
                          void navigator.clipboard.writeText(csv)
                            .then(() => {
                              setCopiedPairwise("kmeans");
                              window.setTimeout(() => setCopiedPairwise((p) => (p === "kmeans" ? null : p)), 1800);
                            })
                            .catch(() => setError("Could not copy pairwise center distances in this browser."));
                        }}
                      >
                        {copiedPairwise === "kmeans" ? "Copied!" : "Copy matrix"}
                      </button>
                    </div>
                  </div>
                  <div className="comparison-scroll">
                    <table className="confusion-table" aria-label="Pairwise K-Means centroid distances">
                      <thead>
                        <tr>
                          <th scope="col">Center</th>
                          {clusterSnapshot.centroids.map((_, idx) => <th scope="col" key={idx}>C{idx + 1}</th>)}
                        </tr>
                      </thead>
                      <tbody>
                        {pair.matrix.map((row, i) => (
                          <tr key={i}>
                            <th scope="row">C{i + 1}</th>
                            {row.map((dist, j) => (
                              <td key={j} className={i === j ? "is-zero" : ""}>{i === j ? "0" : format(dist, 3)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              );
            })()}
          </section>}
          {algorithm === "kmeans" && kmeansElbow.length > 1 && (() => {
            const withSil = kmeansElbow.filter((row): row is typeof row & { silhouette: number } => row.silhouette !== null);
            const bestSil = withSil.length ? withSil.reduce((best, r) => (r.silhouette > best.silhouette ? r : best)) : null;
            const elbowK = suggestElbowK(kmeansElbow);
            return (
          <section className="panel residual-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div><h3>Elbow curve preview (K = 2–5)</h3>
                <span>{elbowMetric === "inertia" ? `Final inertia across candidate cluster counts · look for the bend where extra clusters add less gain${token ? " · click a point to set K" : ""}.` : `Mean silhouette score across candidate cluster counts · higher means tighter, better-separated clusters${token ? " · click a point to set K" : ""}.`}</span>
              </div></div>
              <div className="panel-head-actions">
                {elbowK !== null && (
                  <span className="class-balance-chip" aria-live="polite" title="Geometric knee with maximum distance from the K=2..5 secant line">
                    <strong>Elbow hint</strong>
                    <span>K = {elbowK}</span>
                  </span>
                )}
                {bestSil && (
                  <span className="class-balance-chip" aria-live="polite">
                    <strong>Best silhouette</strong>
                    <span>K = {bestSil.k} ({format(bestSil.silhouette, 3)})</span>
                  </span>
                )}
                {withSil.length > 1 && (
                  <div className="segmented-toggle" role="group" aria-label="Elbow chart metric">
                    <button type="button" aria-pressed={elbowMetric === "inertia"} className={elbowMetric === "inertia" ? "is-active" : ""} onClick={() => setElbowMetric("inertia")}>Inertia</button>
                    <button type="button" aria-pressed={elbowMetric === "silhouette"} className={elbowMetric === "silhouette" ? "is-active" : ""} onClick={() => setElbowMetric("silhouette")}>Silhouette</button>
                  </div>
                )}
                <button
                  type="button"
                  className="inline-degree-btn"
                  onClick={() => {
                    const csv = serializeCsv(
                      ["k", "inertia", "silhouette", "is_elbow_hint"],
                      kmeansElbow.map((row) => [
                        row.k,
                        row.inertia.toFixed(6),
                        row.silhouette === null ? "" : row.silhouette.toFixed(4),
                        row.k === elbowK ? "true" : "false",
                      ]),
                    );
                    void navigator.clipboard.writeText(csv)
                      .then(() => {
                        setCopiedElbow(true);
                        window.setTimeout(() => setCopiedElbow(false), 1800);
                      })
                      .catch(() => setError("Could not copy elbow scores in this browser."));
                  }}
                >
                  {copiedElbow ? "Copied!" : "Copy elbow CSV"}
                </button>
              </div>
            </div>
            <ElbowChart
              rows={kmeansElbow}
              activeK={clusterTraining?.settings.clusters ?? clusters}
              mode={withSil.length > 1 ? elbowMetric : "inertia"}
              suggestedK={elbowK}
              onSelectK={token ? (nextK) => { setClusters(nextK); clearRun(); } : undefined}
            />
            <div className="convergence-strip" aria-label="Elbow candidate scores">
              {kmeansElbow.map((row) => (
                <span className="class-balance-chip" key={row.k}>
                  <strong>K = {row.k}</strong>
                  <span>inertia {format(row.inertia, 2)}{row.silhouette !== null ? ` · sil ${format(row.silhouette, 3)}` : ""}</span>
                </span>
              ))}
            </div>
          </section>
            );
          })()}
          {regressorBenchmarks.length > 0 && <section className="panel comparison-panel">
            <div className="panel-head-row">
              <div className="panel-title"><div>
                <h3>Compare regressors</h3>
                <span>Held-out cross-validation error across linear, polynomial, and KNN models · click a model to switch.</span>
              </div></div>
              <button
                type="button"
                className="ghost export-button"
                onClick={() => {
                  const csv = serializeCsv(
                    ["model", "setting", "cv_rmse", "delta_vs_best", "is_best", "cv_mae", "cv_r2"],
                    regressorBenchmarks.map((row) => [
                      row.name,
                      row.setting,
                      row.rmse.toFixed(4),
                      row.deltaVsBest.toFixed(4),
                      row.isBest ? "true" : "false",
                      row.mae.toFixed(4),
                      row.r2 === null ? "" : row.r2.toFixed(4),
                    ]),
                  );
                  void navigator.clipboard.writeText(csv)
                    .then(() => {
                      setCopiedBenchmark("reg");
                      window.setTimeout(() => setCopiedBenchmark((prev) => (prev === "reg" ? null : prev)), 1800);
                    })
                    .catch(() => setError("Could not copy benchmark table in this browser."));
                }}
              >
                {copiedBenchmark === "reg" ? <Check size={14} /> : <Copy size={14} />} {copiedBenchmark === "reg" ? "Copied" : "Copy CSV"}
              </button>
            </div>
            <div className="comparison-scroll">
              <table className="comparison-table" aria-label="Regressor comparison benchmark">
                <thead><tr><th scope="col">Model</th><th scope="col">Setting</th><th scope="col">CV RMSE</th><th scope="col">Δ vs best</th><th scope="col">CV MAE</th><th scope="col">CV R²</th></tr></thead>
                <tbody>
                  {regressorBenchmarks.map((row) => {
                    const isCurrent =
                      row.algorithm === algorithm &&
                      (row.algorithm === "linear" ||
                        (row.algorithm === "polynomial" && row.settingValue === polyDegree) ||
                        (row.algorithm === "knn" && row.settingValue === neighbors));
                    return (
                      <tr key={row.key}>
                        <th scope="row">
                          <button
                            type="button"
                            className={`inline-degree-btn${isCurrent ? " is-active" : ""}`}
                            onClick={() => {
                              setAlgorithm(row.algorithm);
                              if (row.algorithm === "polynomial") setPolyDegree(row.settingValue);
                              if (row.algorithm === "knn") setNeighbors(row.settingValue);
                              setPlaying(false);
                            }}
                          >
                            {row.name}
                          </button>
                          {row.isBest && <span className="closest-badge" style={{ marginLeft: 6 }}>Best</span>}
                        </th>
                        <td>{row.setting}</td>
                        <td>{format(row.rmse)}</td>
                        <td>{row.isBest ? "—" : `+${format(row.deltaVsBest)}`}</td>
                        <td>{format(row.mae)}</td>
                        <td>{format(row.r2, 3)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>}
          {datasetSummary && <section className="panel dataset-summary-panel">
            <div className="panel-head-row">
              <div className="panel-title">
                <div>
                  <h3>Dataset profile</h3>
                  <span>
                    {datasetSummary.count} usable observations · {xLabel} and {yLabel} summary
                    {datasetSummary.duplicateCount > 0 ? ` · ${datasetSummary.duplicateCount} duplicate (X, Y)` : ""}
                  </span>
                </div>
              </div>
              <button
                type="button"
                className="ghost export-button"
                onClick={() => {
                  const fmtAxis = (name: string, st: typeof datasetSummary.x) =>
                    `${name}: mean ${format(st.mean)}, median ${format(st.median)}, Q1 ${format(st.q1)}, Q3 ${format(st.q3)}, IQR ${format(st.iqr)}, SD ${format(st.std)}, range [${format(st.min)}, ${format(st.max)}], ${describeSkewness(st.skewness)}, ${st.outlierCount} outlier${st.outlierCount === 1 ? "" : "s"}`;
                  const cleanR = tukeyOutliers.length > 0
                    ? correlationWithoutOutliers(usesLabeledData ? classPoints : points, tukeyOutliers)
                    : null;
                  const lines = [
                    `Dataset: ${dataset?.name ?? example.title} (${datasetSummary.count} rows)`,
                    fmtAxis(xLabel, datasetSummary.x),
                    fmtAxis(yLabel, datasetSummary.y),
                    `Correlation: r = ${format(datasetSummary.correlation, 3)} (${describeCorrelation(datasetSummary.correlation)})${datasetSummary.correlation !== null ? `, r² = ${format(datasetSummary.correlation ** 2, 3)}` : ""}`,
                  ];
                  if (cleanR !== null) {
                    const deltaR = datasetSummary.correlation !== null ? cleanR - datasetSummary.correlation : null;
                    lines.push(`Correlation w/o Tukey outliers: r = ${format(cleanR, 3)}${deltaR !== null ? ` (${deltaR >= 0 ? "+" : ""}${format(deltaR, 3)})` : ""}`);
                  }
                  if (datasetSummary.classCounts) {
                    lines.push(`Classes: ${datasetSummary.classCounts.map((c) => `${c.label}=${c.count} (${format(c.share * 100, 0)}%)`).join(", ")}`);
                  }
                  void navigator.clipboard.writeText(lines.join("\n"))
                    .then(() => {
                      setCopiedStats(true);
                      window.setTimeout(() => setCopiedStats(false), 1800);
                    })
                    .catch(() => setError("Could not copy dataset profile in this browser."));
                }}
              >
                {copiedStats ? <Check size={14} /> : <Copy size={14} />} {copiedStats ? "Copied" : "Copy stats"}
              </button>
            </div>
            <div className="dataset-summary-grid">
              <div className="summary-stat">
                <span>{xLabel}</span>
                <strong>Mean {format(datasetSummary.x.mean)}</strong>
                <small>Median {format(datasetSummary.x.median)} · Q1 {format(datasetSummary.x.q1)} / Q3 {format(datasetSummary.x.q3)} · IQR {format(datasetSummary.x.iqr)}</small>
                <small>SD {format(datasetSummary.x.std)}{datasetSummary.x.cv !== null ? ` (CV ${format(datasetSummary.x.cv * 100, 1)}%)` : ""} · Range {format(datasetSummary.x.min)} to {format(datasetSummary.x.max)} · {describeSkewness(datasetSummary.x.skewness)} · Kurt {format(datasetSummary.x.kurtosis, 2)}{datasetSummary.x.outlierCount > 0 ? ` · ${datasetSummary.x.outlierCount} outlier${datasetSummary.x.outlierCount === 1 ? "" : "s"}` : ""}</small>
              </div>
              <div className="summary-stat">
                <span>{yLabel}</span>
                <strong>Mean {format(datasetSummary.y.mean)}</strong>
                <small>Median {format(datasetSummary.y.median)} · Q1 {format(datasetSummary.y.q1)} / Q3 {format(datasetSummary.y.q3)} · IQR {format(datasetSummary.y.iqr)}</small>
                <small>SD {format(datasetSummary.y.std)}{datasetSummary.y.cv !== null ? ` (CV ${format(datasetSummary.y.cv * 100, 1)}%)` : ""} · Range {format(datasetSummary.y.min)} to {format(datasetSummary.y.max)} · {describeSkewness(datasetSummary.y.skewness)} · Kurt {format(datasetSummary.y.kurtosis, 2)}{datasetSummary.y.outlierCount > 0 ? ` · ${datasetSummary.y.outlierCount} outlier${datasetSummary.y.outlierCount === 1 ? "" : "s"}` : ""}</small>
              </div>
              <div className="summary-stat">
                <span>Linear correlation (r)</span>
                <strong>{format(datasetSummary.correlation, 3)}</strong>
                <small>
                  {describeCorrelation(datasetSummary.correlation)}
                  {datasetSummary.correlation !== null ? ` · r² = ${format(datasetSummary.correlation ** 2, 3)}` : ""}
                  {datasetSummary.spearman !== null ? ` · Spearman ρ = ${format(datasetSummary.spearman, 3)}` : ""}
                </small>
              </div>
            </div>
            {datasetSummary.classCounts && (
              <>
                <div className="cluster-share-wrap" aria-label="Class distribution bar">
                  <div className="cluster-share-bar">
                    {datasetSummary.classCounts.map((item) => {
                      const color = classificationColors[displayClasses.indexOf(item.label) % classificationColors.length];
                      return (
                        <span
                          key={item.label}
                          title={`${item.label}: ${item.count} points (${format(item.share * 100, 1)}%)`}
                          style={{ width: `${item.share * 100}%`, backgroundColor: color }}
                        />
                      );
                    })}
                  </div>
                </div>
                <div className="class-balance" aria-label="Class distribution">
                  {datasetSummary.classCounts.map((item) => {
                    const color = classificationColors[displayClasses.indexOf(item.label) % classificationColors.length];
                    return <span className="class-balance-chip" key={item.label}>
                      <i style={{ backgroundColor: color }} />
                      <strong>{item.label}</strong>
                      <span>{item.count} ({format(item.share * 100, 0)}%)</span>
                    </span>;
                  })}
                </div>
              </>
            )}
            {tukeyOutliers.length > 0 && (() => {
              const cleanR = correlationWithoutOutliers(usesLabeledData ? classPoints : points, tukeyOutliers);
              const deltaR = cleanR !== null && datasetSummary.correlation !== null
                ? cleanR - datasetSummary.correlation
                : null;
              return (
                <div className="convergence-strip" aria-label="Flagged Tukey outliers">
                  <span className="overfit-chip">
                    {tukeyOutliers.length} Tukey outlier{tukeyOutliers.length === 1 ? "" : "s"}
                  </span>
                  {cleanR !== null && (
                    <span className="class-balance-chip" title="Pearson correlation recomputed after removing flagged Tukey outliers">
                      <strong>r w/o outliers</strong>
                      <span>{format(cleanR, 3)}{deltaR !== null ? ` (${deltaR >= 0 ? "+" : ""}${format(deltaR, 3)})` : ""}</span>
                    </span>
                  )}
                  {tukeyOutliers.slice(0, 5).map((item) => (
                    <span className="class-balance-chip" key={item.index}>
                      <strong>#{item.index + 1}</strong>
                      <span>({format(item.x)}, {format(item.y)}) · {item.axes.map((a) => (a === "x" ? xLabel : yLabel)).join(" & ")}</span>
                    </span>
                  ))}
                  {tukeyOutliers.length > 5 && (
                    <span className="class-balance-chip"><strong>+{tukeyOutliers.length - 5} more</strong></span>
                  )}
                </div>
              );
            })()}
            <details className="histogram-details">
              <summary className="histogram-summary">
                <span>Feature distributions (histograms)</span>
                <ChevronDown size={14} />
              </summary>
              <HistogramCharts
                xValues={points.map((p) => p.x)}
                yValues={points.map((p) => p.y)}
                xLabel={xLabel}
                yLabel={yLabel}
              />
            </details>
            <DataTablePanel
              points={usesLabeledData ? classPoints : points}
              xLabel={xLabel}
              yLabel={yLabel}
              hasLabels={usesLabeledData}
            />
          </section>}
          {algorithmGuides[algorithm] && <details className="panel guide-panel">
            <summary className="guide-summary">
              <span>How {algorithmNames[algorithm].toLowerCase()} works</span>
              <ChevronDown size={15} />
            </summary>
            <div className="guide-body">
              <p>{algorithmGuides[algorithm].summary}</p>
              <div className="panel-head-row" style={{ alignItems: "center" }}>
                <code className="guide-formula">{algorithmGuides[algorithm].formula}</code>
                <div className="quick-presets">
                  <button
                    type="button"
                    onClick={() => {
                      const guide = algorithmGuides[algorithm];
                      void navigator.clipboard.writeText(`${algorithmNames[algorithm]}\n${guide.formula}\n${guide.summary}`)
                        .then(() => {
                          setCopiedFormula(true);
                          window.setTimeout(() => setCopiedFormula(false), 1800);
                        })
                        .catch(() => setError("Could not copy formula in this browser."));
                    }}
                  >
                    {copiedFormula ? "Copied!" : "Copy formula"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const g = algorithmGuides[algorithm];
                      const md = [
                        `### ${algorithmNames[algorithm]}`,
                        "",
                        g.summary,
                        "",
                        `\`${g.formula}\``,
                        "",
                        g.intuition,
                        "",
                        "**Strengths**",
                        ...g.strengths.map((s) => `- ${s}`),
                        "",
                        "**Limitations**",
                        ...g.limitations.map((l) => `- ${l}`),
                      ].join("\n");
                      void navigator.clipboard.writeText(md)
                        .then(() => {
                          setCopiedGuideMd(true);
                          window.setTimeout(() => setCopiedGuideMd(false), 1800);
                        })
                        .catch(() => setError("Could not copy algorithm guide in this browser."));
                    }}
                  >
                    {copiedGuideMd ? "MD copied!" : "Copy Markdown"}
                  </button>
                </div>
              </div>
              <p className="guide-intuition">{algorithmGuides[algorithm].intuition}</p>
              <div className="guide-columns">
                <div>
                  <strong>Strengths</strong>
                  <ul>{algorithmGuides[algorithm].strengths.map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
                <div>
                  <strong>Limitations</strong>
                  <ul>{algorithmGuides[algorithm].limitations.map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
              </div>
            </div>
          </details>}
          <footer className="app-footer">
            <span>
              <span className="footer-dot" /> {algorithm === "linear" ? "Batch gradient descent" : algorithm === "polynomial" ? "Centered normal equations" : algorithm === "dbscan" ? "Density-based clustering" : algorithm === "perceptron" ? "Rosenblatt Perceptron updates" : algorithm === "logistic" ? "Logistic gradient descent" : algorithm === "kmeans" ? "K-Means iterations" : algorithm === "knn" ? "Nearest neighbor averaging" : algorithm === "knn-class" ? "Nearest neighbor voting" : algorithm === "centroid" ? "Class mean distance" : algorithm === "decision-tree" ? "CART Gini splitting" : "Gaussian likelihood & Bayes' theorem"} · Computed from scratch
            </span>
            <span>
              {token ? "Admin session" : "Public demo"}{" "}
              <span className="footer-separator">·</span> ML LAB v1.0
            </span>
          </footer>
        </main>
      </div>

      <Dialog.Root
        open={loginOpen}
        onOpenChange={(open) => {
          setLoginOpen(open);
          if (open) {
            setBackendStatus("checking");
          } else {
            setBackendStatus(null);
            setLoginError("");
            setPassword("");
            setShowPassword(false);
          }
        }}
      >
        <Dialog.Portal>
          <Dialog.Overlay className="dialog-overlay" />
          <Dialog.Content className="dialog-content">
            <div className="dialog-icon">
              <LockKeyhole size={22} />
            </div>
            <Dialog.Title>Admin sign in</Dialog.Title>
            <Dialog.Description>
              Enter your administrator password to train models and use your own
              datasets.
            </Dialog.Description>
            <form onSubmit={(event) => void submitLogin(event)}>
              <label htmlFor="admin-password">Password</label>
              <div className="password-wrap"><input
                id="admin-password"
                type={showPassword ? "text" : "password"}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                autoComplete="current-password"
                required
                autoFocus
                placeholder="Enter your password"
              /><button type="button" className="password-toggle" aria-label={showPassword ? "Hide password" : "Show password"}
                onClick={() => setShowPassword((value) => !value)}>
                {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
              </button></div>
              {loginError && (
                <p className="field-error" role="alert">
                  {loginError}
                </p>
              )}
              {slow && (
                <p className="dialog-slow">
                  The free server may be starting. Please wait…
                </p>
              )}
              <Button className="primary" type="submit" disabled={loginBusy}>
                {loginBusy ? (
                  <>
                    <span className="spinner" /> Connecting…
                  </>
                ) : (
                  <>
                    Sign in <ArrowRight size={16} />
                  </>
                )}
              </Button>
            </form>
            <Dialog.Close className="dialog-close" aria-label="Close">
              <X size={18} />
            </Dialog.Close>
            <div className="dialog-foot">
              <Check size={14} /> Secure, short-lived session
              {backendStatus && (
                <span style={{ marginLeft: "auto", fontSize: 12, color: backendStatus === "online" ? "#4e9a81" : "var(--muted)" }}>
                  {backendStatus === "checking" ? "Checking API…" : backendStatus === "online" ? "Backend online" : "Backend starting / offline"}
                </span>
              )}
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
      <Dialog.Root open={shortcutsOpen} onOpenChange={setShortcutsOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="dialog-overlay" />
          <Dialog.Content className="dialog-content">
            <Dialog.Title>Keyboard shortcuts &amp; tips</Dialog.Title>
            <Dialog.Description>
              Speed up playback inspection and interactive querying across ML Lab.
            </Dialog.Description>
            <dl className="shortcut-list">
              <div><dt><kbd>Space</kbd></dt><dd>Play or pause training replay</dd></div>
              <div><dt><kbd>←</kbd> <kbd>→</kbd></dt><dd>Step backward or forward one recorded frame</dd></div>
              <div><dt><kbd>Shift</kbd>+<kbd>←</kbd>/<kbd>→</kbd></dt><dd>Jump backward or forward five recorded frames</dd></div>
              <div><dt><kbd>Home</kbd> <kbd>End</kbd></dt><dd>Jump to first or final snapshot</dd></div>
              <div><dt><kbd>R</kbd></dt><dd>Restart playback from step 0</dd></div>
              <div><dt><kbd>?</kbd></dt><dd>Toggle this shortcuts dialog</dd></div>
              <div><dt><kbd>[</kbd> <kbd>]</kbd></dt><dd>Switch to previous or next algorithm</dd></div>
              <div><dt>Click plot</dt><dd>Query a point on prediction charts or scrub a loss curve</dd></div>
            </dl>
            <div className="panel-head-row" style={{ marginTop: 12, justifyContent: "flex-end" }}>
              <button
                type="button"
                className="inline-degree-btn"
                onClick={() => {
                  const text = [
                    "ML Lab Keyboard Shortcuts",
                    "- Space: Play or pause training replay",
                    "- ← / →: Step backward or forward one recorded frame",
                    "- Shift+← / →: Jump backward or forward five recorded frames",
                    "- Home / End: Jump to first or final snapshot",
                    "- R: Restart playback from step 0",
                    "- [ / ]: Switch to previous or next algorithm",
                    "- ?: Toggle shortcuts dialog",
                    "- Click plot: Query a point or scrub a loss/landscape curve",
                  ].join("\n");
                  void navigator.clipboard.writeText(text)
                    .then(() => {
                      setCopiedShortcuts(true);
                      window.setTimeout(() => setCopiedShortcuts(false), 1800);
                    })
                    .catch(() => setError("Could not copy shortcuts in this browser."));
                }}
              >
                {copiedShortcuts ? "Copied!" : "Copy cheat sheet"}
              </button>
            </div>
            <Dialog.Close className="dialog-close" aria-label="Close">
              <X size={18} />
            </Dialog.Close>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
    </ThemeContext.Provider>
  );
}

export default App;
