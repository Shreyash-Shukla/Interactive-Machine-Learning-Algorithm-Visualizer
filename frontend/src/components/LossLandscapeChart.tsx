import { useCallback, useMemo, useRef, type MouseEvent } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { CustomChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { CustomSeriesRenderItem, EChartsOption } from "echarts";
import { buildLossLandscape } from "../lib/loss-landscape";
import type { Point, Snapshot } from "../types";
import { useChartPalette } from "./ThemeContext";
import type { Theme } from "../lib/theme";

echarts.use([CustomChart, LineChart, ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

function lossColor(normalized: number, theme: Theme): string {
  const t = Math.max(0, Math.min(1, Math.sqrt(normalized)));
  if (theme === "light") {
    // Pale slate-blue (low loss) → cool light gray (high loss)
    const r = Math.round(176 + (236 - 176) * t);
    const g = Math.round(205 + (237 - 205) * t);
    const b = Math.round(235 + (241 - 235) * t);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const r = Math.round(31 + (62 - 31) * (1 - t));
  const g = Math.round(32 + (98 - 32) * (1 - t));
  const b = Math.round(38 + (136 - 38) * (1 - t));
  return `rgb(${r}, ${g}, ${b})`;
}

export function LossLandscapeChart({
  points,
  snapshots,
  currentIndex,
  onSelectIndex,
}: {
  points: readonly Point[];
  snapshots: readonly Snapshot[];
  currentIndex: number;
  onSelectIndex?: (index: number) => void;
}) {
  const ref = useRef<ReactEChartsCore>(null);
  const palette = useChartPalette();
  const theme: Theme = palette.regionMixBase[0] > 200 ? "light" : "dark";
  const landscape = useMemo(
    () => buildLossLandscape(points, snapshots, 26, 20),
    [points, snapshots],
  );
  const handleClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!onSelectIndex || !snapshots.length) return;
      const chart = ref.current?.getEchartsInstance();
      if (!chart) return;
      const rect = chart.getDom().getBoundingClientRect();
      const px = [event.clientX - rect.left, event.clientY - rect.top];
      try {
        if (!chart.containPixel("grid", px)) return;
        const coord = chart.convertFromPixel("grid", px) as [number, number] | undefined;
        if (!coord || !Number.isFinite(coord[0]) || !Number.isFinite(coord[1])) return;
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let i = 0; i < snapshots.length; i += 1) {
          const d = Math.hypot(
            snapshots[i].normalized_slope - coord[0],
            snapshots[i].normalized_intercept - coord[1],
          );
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
        onSelectIndex(bestIdx);
      } catch {
        // Chart grid may not be ready yet.
      }
    },
    [onSelectIndex, snapshots],
  );
  if (!landscape) return null;

  const cellW = (landscape.maxM - landscape.minM) / landscape.columns;
  const cellH = (landscape.maxB - landscape.minB) / landscape.rows;
  const lossSpan = landscape.maxLoss - landscape.minLoss || 1;
  const current = snapshots[Math.min(currentIndex, snapshots.length - 1)];
  const currentStdLoss = Math.max(
    0,
    (current.normalized_slope - landscape.optimum[0]) ** 2
      + (1 - landscape.optimum[0] ** 2)
      + current.normalized_intercept ** 2,
  );
  const optimumStdLoss = Math.max(0, 1 - landscape.optimum[0] ** 2);
  const pathSoFar = snapshots
    .slice(0, currentIndex + 1)
    .map((s) => [s.normalized_slope, s.normalized_intercept]);

  const renderCell: CustomSeriesRenderItem = (_params, api) => {
    const m = Number(api.value(0));
    const b = Number(api.value(1));
    const loss = Number(api.value(2));
    const tl = api.coord([m - cellW / 2, b + cellH / 2]);
    const br = api.coord([m + cellW / 2, b - cellH / 2]);
    return {
      type: "rect",
      shape: {
        x: tl[0],
        y: tl[1],
        width: Math.max(1, br[0] - tl[0] + 0.5),
        height: Math.max(1, br[1] - tl[1] + 0.5),
      },
      style: { fill: lossColor((loss - landscape.minLoss) / lossSpan, theme) },
    };
  };

  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 56, right: 20, top: 18, bottom: 44 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const item = params as { seriesName: string; value: number[] };
        const [m, b, cellLoss] = item.value;
        const lossLine = item.seriesName === "Loss surface" && Number.isFinite(cellLoss)
          ? `<br/>Std MSE: <b>${fmt(cellLoss, 4)}</b>`
          : item.seriesName === "Optimum (r, 0)"
            ? `<br/>Min std MSE: <b>${fmt(optimumStdLoss, 4)}</b>`
            : item.seriesName.startsWith("Epoch ")
              ? `<br/>Std MSE: <b>${fmt(currentStdLoss, 4)}</b>`
              : "";
        return `${escapeHtml(item.seriesName)}<br/>m̃: <b>${fmt(m)}</b><br/>b̃: <b>${fmt(b)}</b>${lossLine}`;
      },
    },
    xAxis: {
      type: "value",
      name: "Standardized slope (m̃)",
      nameLocation: "middle",
      nameGap: 28,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: landscape.minM,
      max: landscape.maxM,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: "Intercept (b̃)",
      nameLocation: "middle",
      nameGap: 40,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: landscape.minB,
      max: landscape.maxB,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { show: false },
    },
    series: [
      {
        name: "Loss surface",
        type: "custom",
        zlevel: -1,
        z: -10,
        data: landscape.cells,
        renderItem: renderCell,
      },
      {
        name: "Start (epoch 0)",
        type: "scatter",
        symbol: "circle",
        symbolSize: 10,
        data: [[snapshots[0].normalized_slope, snapshots[0].normalized_intercept]],
        itemStyle: { color: "transparent", borderColor: palette.dataPoint, borderWidth: 2 },
        z: 4,
      },
      {
        name: "Optimum (r, 0)",
        type: "scatter",
        symbol: "diamond",
        symbolSize: 14,
        data: [landscape.optimum],
        itemStyle: { color: "#4e9a81", borderColor: palette.borderContrast, borderWidth: 1.5 },
        z: 4,
      },
      {
        name: "Descent path",
        type: "line",
        data: pathSoFar,
        showSymbol: false,
        smooth: false,
        lineStyle: { color: palette.dataPoint, width: 2, opacity: 0.9 },
        z: 3,
      },
      {
        name: `Epoch ${current.epoch}`,
        type: "scatter",
        symbolSize: 11,
        data: [[current.normalized_slope, current.normalized_intercept]],
        itemStyle: { color: palette.primaryLine, borderColor: palette.borderContrast, borderWidth: 2 },
        z: 5,
      },
    ],
  };

  return (
    <div
      className={onSelectIndex ? "loss-chart-wrap interactive" : undefined}
      onClick={handleClick}
      role="img"
      aria-label={`Standardized MSE loss surface plotting gradient descent path through epoch ${current.epoch}. Optimum is at m̃ ${fmt(landscape.optimum[0], 2)}, b̃ 0.${onSelectIndex ? " Click near the trajectory to jump to that epoch." : ""}`}
    >
      <ReactEChartsCore ref={ref} echarts={echarts} option={option} notMerge style={{ height: 215, width: "100%" }} />
      {onSelectIndex && <p className="chart-hint">Click near the descent path to jump to the nearest recorded epoch.</p>}
    </div>
  );
}
