import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { classificationColors } from "../lib/chartColors";
import { gaussianCurveSamples } from "../lib/bayes-breakdown";
import type { NaiveBayesClassStats } from "../lib/naive-bayes";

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
}: {
  classes: readonly NaiveBayesClassStats[];
  classOrder: readonly string[];
  feature: "x" | "y";
  label: string;
  values: readonly number[];
  queryValue: number | null;
}) {
  const sample = gaussianCurveSamples(classes, feature, values, queryValue, 96);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 48, right: 16, top: 18, bottom: 42 },
    tooltip: {
      trigger: "axis",
      backgroundColor: "#27272b",
      borderColor: "#55555a",
      textStyle: { color: "#f5f5f3" },
      formatter: (params: unknown) => {
        const items = (params as { seriesName: string; value: [number, number] }[]).filter(
          (item) => item.seriesName !== "Query",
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
      nameTextStyle: { color: "#c3c3c8", fontSize: 11 },
      min: sample.min,
      max: sample.max,
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#a7a7ad", fontSize: 10, formatter: (v: number) => fmt(v, 1) },
      splitLine: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: sample.maxDensity * 1.12,
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#a7a7ad", fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { lineStyle: { color: "#303034" } },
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
              lineStyle: { color: "#f5f5f3", width: 1.6, type: "dashed" as const },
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
  return (
    <div className="density-grid">
      <SingleDensityChart
        classes={classes}
        classOrder={classOrder}
        feature="x"
        label={xLabel}
        values={xValues}
        queryValue={query?.x ?? null}
      />
      <SingleDensityChart
        classes={classes}
        classOrder={classOrder}
        feature="y"
        label={yLabel}
        values={yValues}
        queryValue={query?.y ?? null}
      />
    </div>
  );
}
