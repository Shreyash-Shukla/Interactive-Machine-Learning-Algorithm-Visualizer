import { useCallback, useRef, useState, type MouseEvent } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { ScatterChart, LineChart, CustomChart } from "echarts/charts";
import { GridComponent, TooltipComponent, DataZoomComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { CustomSeriesRenderItem, EChartsOption } from "echarts";
import type { ClusterSnapshot, LabeledPoint, LogisticSnapshot, Point } from "../types";
import { knnCurvePoints, type Neighbor } from "../lib/knn";
import type { ClassNeighbor } from "../lib/knn-classification";
import type { ClassCentroid } from "../lib/nearest-centroid";
import { classificationColors, clusterColors } from "../lib/chartColors";
import { centroidPaths } from "../lib/centroid-paths";
import type { DecisionRegions } from "../lib/decision-regions";
import { logisticBoundarySegment } from "../lib/logistic";
import { treeSplitSegments, type TreeNode } from "../lib/decision-tree";
import { formatQueryCoordinate } from "../lib/chart-query";
import { buildCentroidLinks, buildNeighborLinks, type QueryLink } from "../lib/query-links";
import { useChartPalette } from "./ThemeContext";
import { ChartToolbar } from "./ChartToolbar";
import type { ChartPalette } from "../lib/theme";

echarts.use([ScatterChart, LineChart, CustomChart, GridComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);

const colors = clusterColors;
function regionColorsFor(palette: ChartPalette): string[] {
  const [br, bg, bb] = palette.regionMixBase;
  return classificationColors.map((color) => {
    const channels = [1, 3, 5].map((start) => Number.parseInt(color.slice(start, start + 2), 16));
    return `rgb(${channels.map((channel, index) => {
      const base = index === 0 ? br : index === 1 ? bg : bb;
      return Math.round(base + (channel - base) * 0.18);
    }).join(", ")})`;
  });
}
const axisFor = (palette: ChartPalette) => ({
  axisLine: { lineStyle: { color: palette.axisLine } },
  axisTick: { show: false },
  axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (value: number) => fmt(value) },
  splitLine: { lineStyle: { color: palette.splitLine } },
});
const fmt = (value: number) => new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
const escapeHtml = (value: string) => value.replace(/[&<>"']/g, (char) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char);

function bounds(values: number[]): [number, number] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = (max - min || Math.max(Math.abs(min) * 0.1, 1)) * 0.12;
  return [min - pad, max + pad];
}

function baseOption(points: Point[], xLabel: string, yLabel: string, palette: ChartPalette, extraX: number[] = [], extraY: number[] = []): EChartsOption {
  const [minX, maxX] = bounds([...points.map((point) => point.x), ...extraX]);
  const [minY, maxY] = bounds([...points.map((point) => point.y), ...extraY]);
  const axis = axisFor(palette);
  return {
    backgroundColor: "transparent",
    animationDuration: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 220,
    animationDurationUpdate: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 180,
    grid: { left: 65, right: 26, top: 28, bottom: 55 },
    tooltip: {
      trigger: "item", backgroundColor: palette.tooltipBg, borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const item = params as { seriesName: string; value: [number, number] };
        return `${escapeHtml(item.seriesName)}<br/>${escapeHtml(xLabel)}: <b>${fmt(item.value[0])}</b><br/>${escapeHtml(yLabel)}: <b>${fmt(item.value[1])}</b>`;
      },
    },
    xAxis: { type: "value", name: xLabel, nameLocation: "middle", nameGap: 36,
      nameTextStyle: { color: palette.nameText, fontSize: 12 }, min: minX, max: maxX, ...axis, splitLine: { show: false } },
    yAxis: { type: "value", name: yLabel, nameLocation: "middle", nameGap: 51,
      nameTextStyle: { color: palette.nameText, fontSize: 12 }, min: minY, max: maxY, ...axis },
    dataZoom: [
      { type: "inside", xAxisIndex: 0, filterMode: "none" },
      { type: "inside", yAxisIndex: 0, filterMode: "none" },
    ],
  };
}

function ResetZoomButton({ chartRef, filename, datasetName }: { chartRef: React.RefObject<ReactEChartsCore | null>; filename: string; datasetName?: string }) {
  return <ChartToolbar chartRef={chartRef} filename={filename} datasetName={datasetName} resetBothAxes />;
}

function useChartGridClick(onGridClick?: (coord: [number, number]) => void) {
  const chartRef = useRef<ReactEChartsCore>(null);
  const [ready, setReady] = useState(false);

  const onChartReady = useCallback(() => {
    setReady(true);
  }, []);

  const onClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!onGridClick) return;
      const chart = chartRef.current?.getEchartsInstance();
      if (!chart) return;
      const rect = chart.getDom().getBoundingClientRect();
      const px = [event.clientX - rect.left, event.clientY - rect.top];
      try {
        if (!chart.containPixel("grid", px)) return;
        const coord = chart.convertFromPixel("grid", px) as [number, number] | undefined;
        if (!coord || !Number.isFinite(coord[0]) || !Number.isFinite(coord[1])) return;
        onGridClick(coord);
      } catch {
        // Chart option may not have mounted its grid yet.
      }
    },
    [onGridClick],
  );

  return { chartRef, ready, onChartReady, onClick };
}

function pointClickCallback(points: Point[], onSelectPoint?: (x: string, y: string) => void) {
  return onSelectPoint
    ? ([x, y]: [number, number]) => {
        const formattedX = formatQueryCoordinate(x, points.map((point) => point.x));
        const formattedY = formatQueryCoordinate(y, points.map((point) => point.y));
        if (formattedX && formattedY) onSelectPoint(formattedX, formattedY);
      }
    : undefined;
}

function regionSeries(regions: DecisionRegions | null, palette: ChartPalette) {
  if (!regions) return [];
  const regionColors = regionColorsFor(palette);
  const cellWidth = regions.cells[1][0] - regions.cells[0][0];
  const cellHeight = regions.cells[regions.columns][1] - regions.cells[0][1];
  const renderRegion: CustomSeriesRenderItem = (_params, api) => {
    const x = Number(api.value(0));
    const y = Number(api.value(1));
    const topLeft = api.coord([x - cellWidth / 2, y + cellHeight / 2]);
    const bottomRight = api.coord([x + cellWidth / 2, y - cellHeight / 2]);
    return {
      type: "rect",
      z2: -100,
      shape: {
        x: topLeft[0],
        y: topLeft[1],
        width: bottomRight[0] - topLeft[0],
        height: bottomRight[1] - topLeft[1],
      },
      style: { fill: regionColors[Number(api.value(2))] },
    };
  };
  return [{
    name: "Decision regions",
    type: "custom" as const,
    silent: true,
    animation: false,
    zlevel: -1,
    z: -100,
    data: regions.cells,
    renderItem: renderRegion,
  }];
}

function linkSeries(links: QueryLink[], name: string, primaryColor = "#f5f5f3", secondaryColor = "#9d9da5") {
  if (!links.length) return [];
  const renderLink: CustomSeriesRenderItem = (_params, api) => {
    const start = api.coord([Number(api.value(0)), Number(api.value(1))]);
    const end = api.coord([Number(api.value(2)), Number(api.value(3))]);
    const primary = Number(api.value(4)) === 1;
    return {
      type: "line",
      shape: { x1: start[0], y1: start[1], x2: end[0], y2: end[1] },
      style: {
        stroke: primary ? primaryColor : secondaryColor,
        lineWidth: primary ? 1.7 : 1.2,
        lineDash: primary ? [4, 3] : [3, 4],
        opacity: primary ? 0.8 : 0.45,
      },
    };
  };
  return [{
    name,
    type: "custom" as const,
    silent: true,
    animation: false,
    data: links,
    renderItem: renderLink,
    zlevel: 1,
    z: 3,
  }];
}

function classPointSeries(points: LabeledPoint[], classes: string[], palette: ChartPalette) {
  return classes.map((label, index) => ({
    name: label,
    type: "scatter" as const,
    data: points.filter((point) => point.label === label).map((point) => [point.x, point.y]),
    symbolSize: points.length > 500 ? 5 : points.length > 100 ? 8 : 12,
    itemStyle: { color: classificationColors[index], borderColor: palette.borderContrast, borderWidth: 1 },
    zlevel: 1,
    z: 4,
  }));
}

export function ClusterChart({ points, snapshot, history, clusters, xLabel, yLabel, exportName }: {
  points: Point[]; snapshot: ClusterSnapshot | null; history: ClusterSnapshot[]; clusters: number; xLabel: string; yLabel: string; exportName?: string;
}) {
  const chartRef = useRef<ReactEChartsCore>(null);
  const palette = useChartPalette();
  const paths = snapshot ? centroidPaths(history, snapshot.iteration) : [];
  const option: EChartsOption = {
    ...baseOption(points, xLabel, yLabel, palette),
    series: snapshot
      ? [
          ...paths.map((path, group) => ({
            name: `Center ${group + 1} path`, type: "line" as const, data: path,
            showSymbol: true, symbolSize: 7, smooth: false,
            lineStyle: { color: colors[group], width: 2.5, opacity: 0.9, type: "dashed" as const },
            itemStyle: { color: colors[group] }, z: 3,
          })),
          ...Array.from({ length: clusters }, (_, group) => ({
            name: `Cluster ${group + 1}`, type: "scatter" as const,
            data: points.filter((_, index) => snapshot.assignments[index] === group).map((point) => [point.x, point.y]),
            symbolSize: 9, itemStyle: { color: colors[group], opacity: 0.85 },
          })),
          ...snapshot.centroids.map((center, group) => ({
            name: `Center ${group + 1}`, type: "scatter" as const, data: [center],
            symbol: "diamond", symbolSize: 22,
            itemStyle: { color: colors[group], borderColor: palette.borderContrast, borderWidth: 2 }, z: 5,
          })),
        ]
      : [{ name: "Data points", type: "scatter", data: points.map((point) => [point.x, point.y]),
          symbolSize: 9, itemStyle: { color: palette.dataPoint, opacity: 0.86 } }],
  };
  return <div className="chart-wrap" role="img" aria-label={`Cluster map with ${points.length} points and ${clusters} clusters. ${snapshot ? `Selected iteration ${snapshot.iteration}.` : "No clustering result."}`}>
    <ResetZoomButton chartRef={chartRef} filename="ml-lab-kmeans" datasetName={exportName} />
    <ReactEChartsCore ref={chartRef} echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
    {snapshot && <p className="chart-hint">Diamond = cluster center · dashed line = recorded path through iteration {snapshot.iteration}.</p>}
  </div>;
}

export function KnnChart({ points, query, prediction, neighbors, k = 3, weighting = "uniform", showCurve = false, xLabel, yLabel, onSelectX, exportName }: {
  points: Point[]; query: number | null; prediction: number | null; neighbors: Neighbor[];
  k?: number; weighting?: "uniform" | "distance"; showCurve?: boolean; xLabel: string; yLabel: string; onSelectX?: (x: string) => void; exportName?: string;
}) {
  const palette = useChartPalette();
  const { chartRef, ready, onChartReady, onClick } = useChartGridClick(onSelectX
    ? ([x]) => {
        const formattedX = formatQueryCoordinate(x, points.map((point) => point.x));
        if (formattedX) onSelectX(formattedX);
      }
    : undefined);
  const chosen = new Set(neighbors.map((neighbor) => neighbor.index));
  const [minX, maxX] = bounds([...points.map((point) => point.x), ...(query === null ? [] : [query])]);
  const curve = showCurve && points.length >= k ? knnCurvePoints(points, k, minX, maxX, 160, weighting) : [];
  const links = query !== null && prediction !== null
    ? buildNeighborLinks({ x: query, y: prediction }, neighbors.map(({ point }) => point))
    : [];
  const option: EChartsOption = {
    ...baseOption(points, xLabel, yLabel, palette, query === null ? [] : [query], prediction === null ? [] : [prediction]),
    series: [
      ...(curve.length ? [{
        name: `KNN curve (K=${k}${weighting === "distance" ? ", 1/d" : ""})`,
        type: "line" as const,
        data: curve,
        showSymbol: false,
        smooth: false,
        silent: true,
        lineStyle: { color: colors[0], width: 2, opacity: 0.78 },
        z: 1,
      }] : []),
      ...linkSeries(links, "Neighbor distances", colors[0], palette.axisLabel),
      { name: "Other points", type: "scatter", data: points.filter((_, index) => !chosen.has(index)).map((point) => [point.x, point.y]),
        symbolSize: 9, itemStyle: { color: palette.dataPoint, opacity: 0.65 } },
      { name: "Nearest neighbors", type: "scatter", data: neighbors.map(({ point }) => [point.x, point.y]),
        symbolSize: 14, itemStyle: { color: colors[0], borderColor: palette.borderContrast, borderWidth: 1 } },
      ...(query === null || prediction === null ? [] : [{ name: "Predicted point", type: "scatter" as const,
        data: [[query, prediction]], symbol: "diamond", symbolSize: 22,
        itemStyle: { color: colors[1], borderColor: palette.borderContrast, borderWidth: 2 }, z: 5 }]),
    ],
  };
  return <div onClick={onClick} className={`chart-wrap${ready && onSelectX ? " interactive" : ""}`} role="img" aria-label={`Neighbor map with ${points.length} points. ${prediction === null ? "Enter X or click the chart to see a prediction." : `${neighbors.length} selected neighbors predict ${fmt(prediction)} at X ${fmt(query!)}.`}`}>
    <ResetZoomButton chartRef={chartRef} filename="ml-lab-knn-regression" datasetName={exportName} />
    <ReactEChartsCore ref={chartRef} onChartReady={onChartReady} echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
    <p className="chart-hint">Diamond = predicted query ({weighting === "distance" ? "1/d weighted" : "uniform mean"}) · highlighted circles = K nearest neighbors.</p>
  </div>;
}

export function ClassificationChart({ points, classes, query, prediction, neighbors, centroids = [], showCentroidLinks = false, splitTree = null, misclassified = [], regions, xLabel, yLabel, onSelectPoint, exportName }: {
  points: LabeledPoint[]; classes: string[]; query: Point | null; prediction: string | null;
  neighbors: ClassNeighbor[]; centroids?: ClassCentroid[]; showCentroidLinks?: boolean; splitTree?: TreeNode | null; misclassified?: LabeledPoint[]; regions: DecisionRegions | null; xLabel: string; yLabel: string;
  onSelectPoint?: (x: string, y: string) => void; exportName?: string;
}) {
  const palette = useChartPalette();
  const { chartRef, ready, onChartReady, onClick } = useChartGridClick(pointClickCallback(points, onSelectPoint));
  const [minX, maxX] = bounds([...points.map((point) => point.x), ...(query ? [query.x] : [])]);
  const [minY, maxY] = bounds([...points.map((point) => point.y), ...(query ? [query.y] : [])]);
  const splitSegments = splitTree ? treeSplitSegments(splitTree, minX, maxX, minY, maxY) : [];
  const links = query
    ? neighbors.length
      ? buildNeighborLinks(query, neighbors.map(({ point }) => point))
      : showCentroidLinks && centroids.length
        ? buildCentroidLinks(query, centroids, prediction)
        : []
    : [];
  const winningColor = prediction ? classificationColors[classes.indexOf(prediction)] ?? palette.dataPoint : palette.dataPoint;
  const option: EChartsOption = {
    ...baseOption(points, xLabel, yLabel, palette, query ? [query.x] : [], query ? [query.y] : []),
    series: [
      ...regionSeries(regions, palette),
      ...linkSeries(links, neighbors.length ? "Neighbor distances" : "Center distances", winningColor, palette.axisLabel),
      ...splitSegments.map((segment, index) => ({
        name: `Split ${index + 1}`,
        type: "line" as const,
        silent: true,
        data: segment.coords,
        showSymbol: false,
        smooth: false,
        lineStyle: {
          color: palette.dataPoint,
          width: segment.depth === 0 ? 2 : 1.5,
          opacity: Math.max(0.45, 0.9 - segment.depth * 0.15),
          type: "dashed" as const,
        },
        zlevel: 1,
        z: 3,
      })),
      ...classPointSeries(points, classes, palette),
      ...centroids.map((center) => ({
        name: `${center.label} center (${center.count})`, type: "scatter" as const,
        data: [[center.x, center.y]], symbol: "diamond", symbolSize: 20,
        itemStyle: { color: classificationColors[classes.indexOf(center.label)], borderColor: palette.borderContrast, borderWidth: 2 }, z: 5,
      })),
      ...(neighbors.length ? [{
        name: "Selected neighbors", type: "scatter" as const,
        data: neighbors.map(({ point }) => [point.x, point.y]), symbolSize: 18,
        itemStyle: { color: "transparent", borderColor: palette.dataPoint, borderWidth: 2 }, z: 6,
      }] : []),
      ...(misclassified.length ? [{
        name: "Misclassified", type: "scatter" as const,
        data: misclassified.map((point) => [point.x, point.y]), symbolSize: 20,
        itemStyle: { color: "transparent", borderColor: "#e56b6f", borderWidth: 2.2 }, zlevel: 1, z: 6,
      }] : []),
      ...(query && prediction ? [{
        name: `Predicted: ${prediction}`, type: "scatter" as const, data: [[query.x, query.y]],
        symbol: centroids.length || splitTree ? "triangle" : "diamond", symbolSize: 24,
        itemStyle: { color: classificationColors[classes.indexOf(prediction)], borderColor: palette.borderContrast, borderWidth: 2 }, z: 7,
      }] : []),
    ],
  };
  return <div onClick={onClick} className={`chart-wrap${ready && onSelectPoint ? " interactive" : ""}`} role="img" aria-label={`Class map with ${points.length} labeled points across ${classes.length} classes. ${regions ? "Sampled decision regions are shown. " : ""}${prediction ? `The query is classified as ${prediction}.` : "Enter both features or click the chart to classify a point."}`}>
    <ResetZoomButton chartRef={chartRef} filename="ml-lab-classification" datasetName={exportName} />
    <ReactEChartsCore ref={chartRef} onChartReady={onChartReady} echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
    <p className="chart-hint">
      Triangle = query{centroids.length ? " · diamond = class mean" : ""}{splitTree ? " · dashed lines = tree splits" : ""}{misclassified.length ? " · red ring = misclassified" : ""}.
    </p>
  </div>;
}

export function LogisticChart({ points, classes, snapshot, regions, misclassified = [], threshold = 0.5, query, prediction, xLabel, yLabel, onSelectPoint, exportName }: {
  points: LabeledPoint[]; classes: string[]; snapshot: LogisticSnapshot | null; regions: DecisionRegions | null; misclassified?: LabeledPoint[];
  threshold?: number; query: Point | null; prediction: string | null; xLabel: string; yLabel: string;
  onSelectPoint?: (x: string, y: string) => void; exportName?: string;
}) {
  const palette = useChartPalette();
  const { chartRef, ready, onChartReady, onClick } = useChartGridClick(pointClickCallback(points, onSelectPoint));
  const [minX, maxX] = bounds([...points.map((point) => point.x), ...(query ? [query.x] : [])]);
  const [minY, maxY] = bounds([...points.map((point) => point.y), ...(query ? [query.y] : [])]);
  const boundary = snapshot ? logisticBoundarySegment(snapshot, minX, maxX, minY, maxY, threshold) : [];
  const option: EChartsOption = {
    ...baseOption(points, xLabel, yLabel, palette, query ? [query.x] : [], query ? [query.y] : []),
    series: [
      ...regionSeries(regions, palette),
      ...classPointSeries(points, classes, palette),
      ...(boundary.length === 2 ? [{
        name: `${Math.round(threshold * 100)}% boundary`, type: "line" as const, data: boundary,
        showSymbol: false, smooth: false,
        lineStyle: { color: palette.dataPoint, width: 2.2, type: "dashed" as const }, zlevel: 1, z: 5,
      }] : []),
      ...(misclassified.length ? [{
        name: "Misclassified", type: "scatter" as const,
        data: misclassified.map((point) => [point.x, point.y]), symbolSize: 20,
        itemStyle: { color: "transparent", borderColor: "#e56b6f", borderWidth: 2.2 }, zlevel: 1, z: 6,
      }] : []),
      ...(query && prediction ? [{
        name: `Predicted: ${prediction}`, type: "scatter" as const, data: [[query.x, query.y]],
        symbol: "triangle", symbolSize: 24,
        itemStyle: { color: classificationColors[classes.indexOf(prediction)], borderColor: palette.borderContrast, borderWidth: 2 }, zlevel: 1, z: 7,
      }] : []),
    ],
  };
  return <div onClick={onClick} className={`chart-wrap${ready && onSelectPoint ? " interactive" : ""}`} role="img" aria-label={`Logistic regression boundary map with ${points.length} labeled points. ${snapshot ? `Epoch ${snapshot.epoch}, training accuracy ${Math.round(snapshot.accuracy * 100)}%.` : "No model loaded."}`}>
    <ResetZoomButton chartRef={chartRef} filename="ml-lab-decision-boundary" datasetName={exportName} />
    <ReactEChartsCore ref={chartRef} onChartReady={onChartReady} echarts={echarts} option={option} notMerge style={{ height: "100%", width: "100%" }} />
    <p className="chart-hint">
      Dashed line = {Math.round(threshold * 100)}% decision boundary{query && prediction ? " · triangle = query" : ""}{misclassified.length ? " · red ring = misclassified" : ""}.
    </p>
  </div>;
}
