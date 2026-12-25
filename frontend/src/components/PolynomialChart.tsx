import { useCallback, useRef, useState, type MouseEvent } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { polynomialCurvePoints, predictPolynomial, type PolynomialModel } from "../lib/polynomial";
import { formatQueryCoordinate } from "../lib/chart-query";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);

export function PolynomialChart({
  points,
  model,
  query,
  xLabel,
  yLabel,
  onSelectX,
}: {
  points: { x: number; y: number }[];
  model: PolynomialModel | null;
  query: number | null;
  xLabel: string;
  yLabel: string;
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

  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 2,
      left: 8,
      textStyle: { color: palette.legendText, fontSize: 12 },
      data: model ? ["Data points", `Degree ${model.degree} fit`] : ["Data points"],
    },
    grid: { left: 65, right: 26, top: 40, bottom: 55 },
    tooltip: {
      trigger: "item",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const p = params as { seriesName: string; value: [number, number] };
        return `${p.seriesName}<br/>${xLabel}: <b>${fmt(p.value[0])}</b><br/>${yLabel}: <b>${fmt(p.value[1])}</b>`;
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
    series: [
      {
        name: "Data points",
        type: "scatter",
        data: points.map((p) => [p.x, p.y]),
        symbolSize: 9,
        itemStyle: { color: palette.dataPoint, opacity: 0.86 },
        z: 2,
      },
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
