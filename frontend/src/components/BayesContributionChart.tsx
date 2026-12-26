import { useState } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { BayesEvidence } from "../lib/bayes-breakdown";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);

const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function BayesContributionChart({
  evidence,
  xLabel,
  yLabel,
}: {
  evidence: readonly BayesEvidence[];
  xLabel: string;
  yLabel: string;
}) {
  const [viewMode, setViewMode] = useState<"log" | "posterior">("log");
  const palette = useChartPalette();
  const labels = evidence.map((row) => row.label);
  const logOption: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: palette.legendText, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    grid: { left: 82, right: 20, top: 30, bottom: 34 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { axisValue: string; seriesName: string; value: number; dataIndex: number }[];
        if (!items.length) return "";
        const row = evidence[items[0].dataIndex];
        const total = row ? Math.log(row.prior) + row.logDensityX + row.logDensityY : null;
        return `<b>${escapeHtml(items[0].axisValue)}</b><br/>${items
          .map((item) => `${escapeHtml(item.seriesName)}: <b>${fmt(item.value)}</b>`)
          .join("<br/>")}${total !== null ? `<br/>Total log score: <b>${fmt(total)}</b>` : ""}`;
      },
    },
    xAxis: {
      type: "value",
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10 },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: labels,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    series: [
      {
        name: "log(prior)",
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: "#85858b" },
        data: evidence.map((row) => Math.log(row.prior)),
      },
      {
        name: xLabel,
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: palette.primaryLine },
        data: evidence.map((row) => row.logDensityX),
      },
      {
        name: yLabel,
        type: "bar",
        barMaxWidth: 14,
        itemStyle: { color: "#4e9a81" },
        data: evidence.map((row) => row.logDensityY),
      },
    ],
  };

  const posteriorOption: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 82, right: 26, top: 14, bottom: 34 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { axisValue: string; value: number }[];
        if (!items.length) return "";
        return `<b>${escapeHtml(items[0].axisValue)}</b><br/>Posterior: <b>${fmt(items[0].value)}%</b>`;
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => `${v}%` },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: labels,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    series: [
      {
        name: "Posterior",
        type: "bar",
        barMaxWidth: 20,
        data: evidence.map((row, idx) => ({
          value: Math.round(row.posterior * 1000) / 10,
          itemStyle: {
            color: idx === 0 ? palette.primaryLine : "#4e9a81",
            opacity: idx === 0 ? 0.95 : 0.65,
            borderRadius: [0, 3, 3, 0],
          },
        })),
      },
    ],
  };

  return (
    <div
      className="top-residuals"
      role="group"
      aria-label={viewMode === "log"
        ? `Grouped bar chart comparing log prior, ${xLabel}, and ${yLabel} log-density contributions for each class.`
        : "Horizontal bar chart comparing normalized posterior probabilities for each class."}
    >
      <div className="panel-head-row" style={{ alignItems: "center", marginBottom: 4 }}>
        <div className="top-residuals-title" style={{ margin: 0 }}>
          {viewMode === "log"
            ? "Log-score contribution breakdown (higher / less negative wins)"
            : "Normalized posterior probabilities (sum to 100%)"}
        </div>
        <div className="segmented-toggle" role="group" aria-label="Bayes contribution chart mode">
          <button type="button" aria-pressed={viewMode === "log"} className={viewMode === "log" ? "is-active" : ""} onClick={() => setViewMode("log")}>Log scores</button>
          <button type="button" aria-pressed={viewMode === "posterior"} className={viewMode === "posterior" ? "is-active" : ""} onClick={() => setViewMode("posterior")}>Posterior %</button>
        </div>
      </div>
      <ReactEChartsCore
        echarts={echarts}
        option={viewMode === "log" ? logOption : posteriorOption}
        notMerge
        style={{ height: Math.max(170, evidence.length * 52 + 46), width: "100%" }}
      />
    </div>
  );
}
