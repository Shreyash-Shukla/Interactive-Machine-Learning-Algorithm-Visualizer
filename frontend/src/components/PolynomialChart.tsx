import { useCallback, useRef, useState, type MouseEvent } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { CustomChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent, DataZoomComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { CustomSeriesRenderItem, EChartsOption } from "echarts";
import { RotateCcw } from "lucide-react";
import { polynomialCurvePoints, predictPolynomial, type PolynomialModel } from "../lib/polynomial";
import { formatQueryCoordinate } from "../lib/chart-query";
import { useChartPalette } from "./ThemeContext";

echarts.use([CustomChart, LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function PolynomialChart({
  points,
  model,
  query,
  xLabel,
  yLabel,
  showResiduals = false,
  outliers = [],
  onSelectX,
}: {
  points: { x: number; y: number }[];
  model: PolynomialModel | null;
  query: number | null;
  xLabel: string;
  yLabel: string;
  showResiduals?: boolean;
  outliers?: { x: number; y: number }[];
  onSelectX?: (x: string) => void;
}) {
  const palette = useChartPalette();
  const chartRef = useRef<ReactEChartsCore>(null);
  const [ready, setReady] = useState(false);

  const onClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!onSelectX) return;
      const chart = chartRef.current?.getEchartsInstance();
      if (!chart) return;
      const rect = chart.getDom().getBoundingClientRect();
      const px = [event.clientX - rect.left, event.clientY - rect.top];
      try {
        if (!chart.containPixel("grid", px)) return;
        const coord = chart.convertFromPixel("grid", px) as [number, number] | undefined;
        if (!coord || !Number.isFinite(coord[0])) return;
        const fx = formatQueryCoordinate(coord[0], points.map((p) => p.x));
        if (fx) onSelectX(fx);
      } catch {
        // Chart not mounted yet.
      }
    },
    [onSelectX, points],
  );

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const xPad = (maxX - minX || 1) * 0.1;
  const curve = model ? polynomialCurvePoints(model, minX - xPad, maxX + xPad, 120) : [];
  const queryY = model && query !== null && Number.isFinite(query) ? predictPolynomial(model, query) : null;
  const allY = [...ys, ...curve.map((pt) => pt[1]), ...(queryY !== null && Number.isFinite(queryY) ? [queryY] : [])];
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const yPad = (maxY - minY || 1) * 0.12;

  const residualData = model && showResiduals
    ? points.map((p) => [p.x, p.y, predictPolynomial(model, p.x)])
    : [];
  const renderResidual: CustomSeriesRenderItem = (_params, api) => {
    const start = api.coord([Number(api.value(0)), Number(api.value(1))]);
    const end = api.coord([Number(api.value(0)), Number(api.value(2))]);
    return {
      type: "line",
      shape: { x1: start[0], y1: start[1], x2: end[0], y2: end[1] },
      style: {
        stroke: "#e58d82",
        lineWidth: 1.5,
        lineDash: [3, 3],
        opacity: points.length > 250 ? 0.32 : 0.72,
      },
    };
  };

  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 2,
      left: 8,
      textStyle: { color: palette.legendText, fontSize: 12 },
      data: model
        ? ["Data points", `Degree ${model.degree} fit`, ...(showResiduals ? ["Residuals"] : []), ...(outliers.length ? ["Tukey outliers"] : [])]
        : ["Data points", ...(outliers.length ? ["Tukey outliers"] : [])],
    },
    grid: { left: 65, right: 26, top: 40, bottom: 55 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const p = params as { seriesName: string; value: [number, number] };
        const base = `${escapeHtml(p.seriesName)}<br/>${escapeHtml(xLabel)}: <b>${fmt(p.value[0])}</b><br/>${escapeHtml(yLabel)}: <b>${fmt(p.value[1])}</b>`;
        if (model && p.seriesName === "Data points") {
          const pred = predictPolynomial(model, p.value[0]);
          const err = p.value[1] - pred;
          return `${base}<br/>Predicted: <b>${fmt(pred)}</b><br/>Residual: <b>${err > 0 ? "+" : ""}${fmt(err)}</b>`;
        }
        return base;
      },
    },
    xAxis: {
      type: "value",
      name: xLabel,
      nameLocation: "middle",
      nameGap: 36,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minX - xPad,
      max: maxX + xPad,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => fmt(v) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      name: yLabel,
      nameLocation: "middle",
      nameGap: 51,
      nameTextStyle: { color: palette.nameText, fontSize: 12 },
      min: minY - yPad,
      max: maxY + yPad,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 11, formatter: (v: number) => fmt(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    dataZoom: [{ type: "inside", xAxisIndex: 0, filterMode: "none" }],
    series: [
      ...(model && showResiduals
        ? [
            {
              name: "Residuals",
              type: "custom" as const,
              silent: true,
              clip: true,
              animation: false,
              itemStyle: { color: "#e58d82" },
              data: residualData,
              renderItem: renderResidual,
              z: 1,
            },
          ]
        : []),
      {
        name: "Data points",
        type: "scatter",
        data: points.map((p) => [p.x, p.y]),
        symbolSize: 9,
        itemStyle: { color: palette.dataPoint, opacity: 0.86 },
        z: 2,
      },
      ...(outliers.length
        ? [
            {
              name: "Tukey outliers",
              type: "scatter" as const,
              data: outliers.map((p) => [p.x, p.y]),
              symbolSize: 18,
              itemStyle: { color: "transparent", borderColor: "#d69e2e", borderWidth: 2.2 },
              z: 4,
            },
          ]
        : []),
      ...(curve.length
        ? [
            {
              name: `Degree ${model!.degree} fit`,
              type: "line" as const,
              data: curve,
              showSymbol: false,
              smooth: true,
              silent: true,
              lineStyle: { color: palette.primaryLine, width: 2.5 },
              z: 3,
            },
          ]
        : []),
      ...(query !== null && queryY !== null && Number.isFinite(queryY)
        ? [
            {
              name: "Predicted point",
              type: "scatter" as const,
              data: [[query, queryY]],
              symbol: "diamond",
              symbolSize: 20,
              itemStyle: { color: "#4e9a81", borderColor: palette.borderContrast, borderWidth: 2 },
              z: 5,
            },
          ]
        : []),
    ],
  };

  return (
    <div
      onClick={onClick}
      className={`chart-wrap${ready && onSelectX ? " interactive" : ""}`}
      role="img"
      aria-label={`Polynomial regression plot with ${points.length} points.${model ? ` Degree ${model.degree}, R² ${fmt(model.r2 ?? 0)}.` : ""}`}
    >
      <button
        className="chart-reset"
        type="button"
        title="Reset graph zoom"
        aria-label="Reset graph zoom"
        onClick={(event) => {
          event.stopPropagation();
          chartRef.current
            ?.getEchartsInstance()
            .dispatchAction({ type: "dataZoom", start: 0, end: 100 });
        }}
      >
        <RotateCcw size={14} /> Reset view
      </button>
      <ReactEChartsCore
        ref={chartRef}
        onChartReady={() => setReady(true)}
        echarts={echarts}
        option={option}
        notMerge
        style={{ height: "100%", width: "100%" }}
      />
    </div>
  );
}
