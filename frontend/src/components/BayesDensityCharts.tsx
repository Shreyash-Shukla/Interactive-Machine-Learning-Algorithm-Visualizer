import { useState } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { classificationColors } from "../lib/chartColors";
import { gaussianCurveSamples } from "../lib/bayes-breakdown";
import type { NaiveBayesClassStats } from "../lib/naive-bayes";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

function SingleDensityChart({
  classes,
  classOrder,
  feature,
  label,
  values,
  queryValue,
  showMeans,
}: {
  classes: readonly NaiveBayesClassStats[];
  classOrder: readonly string[];
  feature: "x" | "y";
  label: string;
  values: readonly number[];
  queryValue: number | null;
  showMeans: boolean;
}) {
  const palette = useChartPalette();
  const sample = gaussianCurveSamples(classes, feature, values, queryValue, 96);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 48, right: 16, top: 18, bottom: 42 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = (params as { seriesName: string; value: [number, number] }[]).filter(
          (item) => item.seriesName !== "Query" && !item.seriesName.endsWith(" mean"),
        );
        if (!items.length) return "";
        return `${escapeHtml(label)}: <b>${fmt(items[0].value[0], 2)}</b><br/>${items
          .map((item) => `${escapeHtml(item.seriesName)}: <b>${fmt(item.value[1], 4)}</b>`)
          .join("<br/>")}`;
      },
    },
    xAxis: {
      type: "value",
      name: label,
      nameLocation: "middle",
      nameGap: 26,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      min: sample.min,
      max: sample.max,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 1) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: sample.maxDensity * 1.12,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      ...sample.curves.map((curve) => {
        const color = classificationColors[classOrder.indexOf(curve.label) % classificationColors.length];
        return {
          name: curve.label,
          type: "line" as const,
          data: curve.points,
          showSymbol: false,
          smooth: true,
          lineStyle: { color, width: 2 },
          areaStyle: { color, opacity: 0.08 },
        };
      }),
      ...(showMeans
        ? classes.map((cls) => {
            const color = classificationColors[classOrder.indexOf(cls.label) % classificationColors.length];
            const mean = feature === "x" ? cls.meanX : cls.meanY;
            return {
              name: `${cls.label} mean`,
              type: "line" as const,
              data: [
                [mean, 0],
                [mean, sample.maxDensity * 1.04],
              ],
              showSymbol: false,
              silent: true,
              lineStyle: { color, width: 1.2, type: "dotted" as const, opacity: 0.78 },
              z: 4,
            };
          })
        : []),
      ...(queryValue !== null && Number.isFinite(queryValue)
        ? [
            {
              name: "Query",
              type: "line" as const,
              data: [
                [queryValue, 0],
                [queryValue, sample.maxDensity * 1.12],
              ],
              showSymbol: false,
              silent: true,
              lineStyle: { color: palette.dataPoint, width: 1.6, type: "dashed" as const },
              z: 6,
            },
          ]
        : []),
    ],
  };

  return (
    <div className="density-chart-item" role="img" aria-label={`Gaussian density curves for ${label} across ${classes.length} classes.`}>
      <div className="density-chart-title">{label}</div>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 185, width: "100%" }} />
    </div>
  );
}

export function BayesDensityCharts({
  classes,
  classOrder,
  xValues,
  yValues,
  xLabel,
  yLabel,
  query,
}: {
  classes: readonly NaiveBayesClassStats[];
  classOrder: readonly string[];
  xValues: readonly number[];
  yValues: readonly number[];
  xLabel: string;
  yLabel: string;
  query: { x: number; y: number } | null;
}) {
  const [showMeans, setShowMeans] = useState(false);
  return (
    <div>
      <div className="panel-head-row" style={{ marginTop: 8, alignItems: "center" }}>
        <span className="field-label" style={{ margin: 0 }}>Mean lines (μ)</span>
        <div className="segmented-toggle" role="group" aria-label="Show class mean reference lines">
          <button type="button" aria-pressed={!showMeans} className={!showMeans ? "is-active" : ""} onClick={() => setShowMeans(false)}>Hide</button>
          <button type="button" aria-pressed={showMeans} className={showMeans ? "is-active" : ""} onClick={() => setShowMeans(true)}>Show μ</button>
        </div>
      </div>
      <div className="density-grid">
        <SingleDensityChart
          classes={classes}
          classOrder={classOrder}
          feature="x"
          label={xLabel}
          values={xValues}
          queryValue={query?.x ?? null}
          showMeans={showMeans}
        />
        <SingleDensityChart
          classes={classes}
          classOrder={classOrder}
          feature="y"
          label={yLabel}
          values={yValues}
          queryValue={query?.y ?? null}
          showMeans={showMeans}
        />
      </div>
    </div>
  );
}
