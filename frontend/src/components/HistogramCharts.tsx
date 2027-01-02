import { useState } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import { computeHistogram } from "../lib/dataset-stats";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

function SingleHistogram({
  values,
  label,
  binCount,
  cumulative,
}: {
  values: readonly number[];
  label: string;
  binCount?: number;
  cumulative: boolean;
}) {
  const palette = useChartPalette();
  const bins = computeHistogram(values, binCount);
  const total = values.length || 1;
  const cumulativePcts = bins.reduce<number[]>((acc, bin) => {
    const prev = acc.length ? acc[acc.length - 1] : 0;
    acc.push(prev + (bin.count / total) * 100);
    return acc;
  }, []);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 42, right: 14, top: 14, bottom: 38 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const idx = items[0].dataIndex;
        const bin = bins[idx];
        const share = (bin.count / total) * 100;
        const cum = cumulativePcts[idx];
        return `${escapeHtml(label)}: <b>${fmt(bin.start)} – ${fmt(bin.end)}</b><br/>Count: <b>${bin.count}</b> (${fmt(share)}%)<br/>Cumulative: <b>${fmt(cum)}%</b>`;
      },
    },
    xAxis: {
      type: "category",
      data: bins.map((b) => fmt((b.start + b.end) / 2)),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: cumulative ? 100 : undefined,
      minInterval: cumulative ? undefined : 1,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: {
        color: palette.axisLabel,
        fontSize: 10,
        formatter: cumulative ? (v: number) => `${v}%` : undefined,
      },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: cumulative ? "Cumulative %" : "Count",
        type: "bar",
        barCategoryGap: "12%",
        itemStyle: { color: palette.primaryLine, opacity: 0.82, borderRadius: [2, 2, 0, 0] },
        data: cumulative ? cumulativePcts.map((p) => Number(p.toFixed(2))) : bins.map((b) => b.count),
      },
    ],
  };

  return (
    <div className="density-chart-item" role="img" aria-label={`${cumulative ? "Cumulative distribution" : "Histogram"} of ${label} across ${bins.length} bins.`}>
      <div className="density-chart-title">{label} {cumulative ? "cumulative %" : "distribution"} ({bins.length} bins)</div>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 155, width: "100%" }} />
    </div>
  );
}

const BIN_OPTIONS: { label: string; value: number | undefined }[] = [
  { label: "Auto", value: undefined },
  { label: "6", value: 6 },
  { label: "10", value: 10 },
  { label: "14", value: 14 },
];

export function HistogramCharts({
  xValues,
  yValues,
  xLabel,
  yLabel,
}: {
  xValues: readonly number[];
  yValues: readonly number[];
  xLabel: string;
  yLabel: string;
}) {
  const [binCount, setBinCount] = useState<number | undefined>(undefined);
  const [cumulative, setCumulative] = useState(false);
  return (
    <div>
      <div className="panel-head-row" style={{ marginTop: 8, alignItems: "center" }}>
        <span className="field-label" style={{ margin: 0 }}>Histogram bins</span>
        <div className="panel-head-actions">
          <div className="segmented-toggle" role="group" aria-label="Histogram display mode">
            <button type="button" aria-pressed={!cumulative} className={!cumulative ? "is-active" : ""} onClick={() => setCumulative(false)}>Count</button>
            <button type="button" aria-pressed={cumulative} className={cumulative ? "is-active" : ""} onClick={() => setCumulative(true)}>Cumulative %</button>
          </div>
          <div className="segmented-toggle" role="group" aria-label="Histogram bin count">
            {BIN_OPTIONS.map((opt) => (
              <button
                key={opt.label}
                type="button"
                aria-pressed={binCount === opt.value}
                className={binCount === opt.value ? "is-active" : ""}
                onClick={() => setBinCount(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="density-grid">
        <SingleHistogram values={xValues} label={xLabel} binCount={binCount} cumulative={cumulative} />
        <SingleHistogram values={yValues} label={yLabel} binCount={binCount} cumulative={cumulative} />
      </div>
    </div>
  );
}
