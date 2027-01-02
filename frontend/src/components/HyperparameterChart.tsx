import { useState } from "react";
import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { HyperparameterScore } from "../lib/classifier-eval";
import type { KnnSweepRow } from "../lib/knn";
import type { PolynomialDegreeScore } from "../lib/polynomial";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

const fmtPct = (value: number) => `${Math.round(value * 1000) / 10}%`;
const fmtNum = (value: number) => new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);
const escapeHtml = (value: string) =>
  value.replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char] ?? char,
  );

export function HyperparameterChart({
  scores,
  activeValue,
  paramLabel,
  onSelect,
}: {
  scores: readonly HyperparameterScore[];
  activeValue: number;
  paramLabel: string;
  onSelect: (value: number) => void;
}) {
  const palette = useChartPalette();
  const inactiveBar = palette.splitLine;
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: palette.legendText, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    grid: { left: 48, right: 16, top: 32, bottom: 38 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const item = scores[items[0].dataIndex];
        const gap = (item.trainAccuracy - item.accuracy) * 100;
        const warn = gap >= 15 ? "<br/><i>Possible overfitting (gap ≥ 15 pts)</i>" : "";
        return `${escapeHtml(paramLabel)} = <b>${item.value}</b><br/>Train accuracy: <b>${fmtPct(item.trainAccuracy)}</b><br/>CV accuracy: <b>${fmtPct(item.accuracy)}</b> (${item.correct}/${item.evaluated})<br/>Gap (train − CV): <b>${gap >= 0 ? "+" : ""}${Math.round(gap * 10) / 10}%</b>${warn}`;
      },
    },
    xAxis: {
      type: "category",
      data: scores.map((item) => `${paramLabel}=${item.value}`),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => `${v}%` },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Train",
        type: "bar",
        barMaxWidth: 24,
        cursor: "pointer",
        itemStyle: { color: "#4e9a81", borderRadius: [3, 3, 0, 0] },
        data: scores.map((item) => ({
          value: Math.round(item.trainAccuracy * 1000) / 10,
          itemStyle: { opacity: item.value === activeValue ? 0.92 : 0.42 },
        })),
      },
      {
        name: "Held-out CV",
        type: "bar",
        barMaxWidth: 24,
        cursor: "pointer",
        data: scores.map((item) => ({
          value: Math.round(item.accuracy * 1000) / 10,
          itemStyle: {
            color: item.value === activeValue ? palette.primaryLine : inactiveBar,
            borderRadius: [3, 3, 0, 0],
          },
        })),
      },
    ],
  };

  const onEvents = {
    click: (params: { dataIndex?: number }) => {
      if (typeof params.dataIndex === "number" && scores[params.dataIndex]) {
        onSelect(scores[params.dataIndex].value);
      }
    },
  };

  return (
    <div
      className="sweep-wrap"
      role="group"
      aria-label={`Cross-validation accuracy across ${paramLabel} values.`}
    >
      <ReactEChartsCore
        echarts={echarts}
        option={option}
        onEvents={onEvents}
        notMerge
        style={{ height: 185, width: "100%" }}
      />
      <div className="sweep-pills" aria-label={`Select ${paramLabel}`}>
        {(() => {
          const bestAcc = Math.max(...scores.map((s) => s.accuracy));
          return scores.map((item) => {
            const isBest = Math.abs(item.accuracy - bestAcc) < 1e-9;
            const gapPts = (item.trainAccuracy - item.accuracy) * 100;
            const overfit = gapPts >= 15;
            const title = [
              `Train ${fmtPct(item.trainAccuracy)} · CV ${fmtPct(item.accuracy)}`,
              isBest ? "Best CV accuracy" : "",
              overfit ? `Possible overfitting (+${Math.round(gapPts * 10) / 10} pts gap)` : "",
            ].filter(Boolean).join(" · ");
            return (
              <button
                key={item.value}
                type="button"
                title={title}
                className={item.value === activeValue ? "is-active" : ""}
                onClick={() => onSelect(item.value)}
              >
                {isBest ? "★ " : ""}{paramLabel}={item.value} · {fmtPct(item.accuracy)}{overfit ? " ⚠" : ""}
              </button>
            );
          });
        })()}
      </div>
    </div>
  );
}

export function KnnSweepChart({
  rows,
  activeK,
  onSelect,
}: {
  rows: readonly KnnSweepRow[];
  activeK: number;
  onSelect: (k: number) => void;
}) {
  const [metric, setMetric] = useState<"rmse" | "mae" | "r2">("rmse");
  const palette = useChartPalette();
  const metricLabel = metric === "rmse" ? "RMSE" : metric === "mae" ? "MAE" : "R²";
  const valueOf = (row: KnnSweepRow) => (metric === "rmse" ? row.rmse : metric === "mae" ? row.mae : row.r2);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 56, right: 16, top: 20, bottom: 38 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const row = rows[items[0].dataIndex];
        return `K = <b>${row.k}</b><br/>CV RMSE: <b>${fmtNum(row.rmse)}</b><br/>CV MAE: <b>${fmtNum(row.mae)}</b><br/>CV R²: <b>${row.r2 === null ? "Not defined" : fmtNum(row.r2)}</b>`;
      },
    },
    xAxis: {
      type: "category",
      data: rows.map((row) => `K=${row.k}`),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    yAxis: {
      type: "value",
      name: metricLabel,
      max: metric === "r2" ? 1 : undefined,
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmtNum(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: `CV ${metricLabel}`,
        type: "bar",
        barMaxWidth: 46,
        cursor: "pointer",
        data: rows.map((row) => ({
          value: valueOf(row),
          itemStyle: {
            color: row.k === activeK ? palette.primaryLine : palette.splitLine,
            borderRadius: [3, 3, 0, 0],
          },
        })),
      },
    ],
  };

  const onEvents = {
    click: (params: { dataIndex?: number }) => {
      if (typeof params.dataIndex === "number" && rows[params.dataIndex]) {
        onSelect(rows[params.dataIndex].k);
      }
    },
  };

  return (
    <div className="sweep-wrap" role="group" aria-label={`KNN regression cross-validation ${metricLabel} across K values.`}>
      <div className="panel-head-row" style={{ marginBottom: 4, alignItems: "center" }}>
        <span className="field-label" style={{ margin: 0 }}>Sweep metric</span>
        <div className="segmented-toggle" role="group" aria-label="KNN sweep metric">
          <button type="button" aria-pressed={metric === "rmse"} className={metric === "rmse" ? "is-active" : ""} onClick={() => setMetric("rmse")}>RMSE</button>
          <button type="button" aria-pressed={metric === "mae"} className={metric === "mae" ? "is-active" : ""} onClick={() => setMetric("mae")}>MAE</button>
          <button type="button" aria-pressed={metric === "r2"} className={metric === "r2" ? "is-active" : ""} onClick={() => setMetric("r2")}>R²</button>
        </div>
      </div>
      <ReactEChartsCore
        echarts={echarts}
        option={option}
        onEvents={onEvents}
        notMerge
        style={{ height: 185, width: "100%" }}
      />
      <div className="sweep-pills" aria-label="Select K neighbors">
        {rows.map((row) => {
          const val = valueOf(row);
          return (
            <button
              key={row.k}
              type="button"
              className={row.k === activeK ? "is-active" : ""}
              onClick={() => onSelect(row.k)}
            >
              K={row.k} · {metricLabel} {val === null ? "—" : fmtNum(val)}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function PolynomialSweepChart({
  rows,
  activeDegree,
  onSelect,
}: {
  rows: readonly PolynomialDegreeScore[];
  activeDegree: number;
  onSelect: (degree: number) => void;
}) {
  const palette = useChartPalette();
  const inactiveBar = palette.splitLine;
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    legend: {
      top: 0,
      left: 0,
      textStyle: { color: palette.legendText, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    grid: { left: 56, right: 16, top: 32, bottom: 34 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const row = rows[items[0].dataIndex];
        const gap = row.cvRmse !== null ? row.cvRmse - row.trainRmse : null;
        return [
          `Degree <b>${row.degree}</b>`,
          `Train RMSE: <b>${fmtNum(row.trainRmse)}</b>`,
          `CV RMSE: <b>${row.cvRmse === null ? "Not defined" : fmtNum(row.cvRmse)}</b>`,
          ...(gap !== null ? [`Gap (CV − Train): <b>${gap >= 0 ? "+" : ""}${fmtNum(gap)}</b>`] : []),
          ...(row.adjR2 !== null ? [`Adj R²: <b>${fmtNum(row.adjR2)}</b>`] : []),
          ...(row.aic !== null ? [`AIC: <b>${fmtNum(row.aic)}</b>`] : []),
          ...(row.bic !== null ? [`BIC: <b>${fmtNum(row.bic)}</b>`] : []),
        ].join("<br/>");
      },
    },
    xAxis: {
      type: "category",
      data: rows.map((row) => `Degree ${row.degree}`),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    yAxis: {
      type: "value",
      name: "RMSE",
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmtNum(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Train RMSE",
        type: "bar",
        barMaxWidth: 24,
        cursor: "pointer",
        itemStyle: { color: "#4e9a81", borderRadius: [3, 3, 0, 0] },
        data: rows.map((row) => ({
          value: row.trainRmse,
          itemStyle: { opacity: row.degree === activeDegree ? 0.92 : 0.42 },
        })),
      },
      {
        name: "Held-out CV RMSE",
        type: "bar",
        barMaxWidth: 24,
        cursor: "pointer",
        data: rows.map((row) => ({
          value: row.cvRmse,
          itemStyle: {
            color: row.degree === activeDegree ? palette.primaryLine : inactiveBar,
            borderRadius: [3, 3, 0, 0],
          },
        })),
      },
    ],
  };

  const onEvents = {
    click: (params: { dataIndex?: number }) => {
      if (typeof params.dataIndex === "number" && rows[params.dataIndex]) {
        onSelect(rows[params.dataIndex].degree);
      }
    },
  };

  return (
    <div
      className="sweep-wrap"
      role="group"
      aria-label="Polynomial regression train versus cross-validation RMSE across degrees."
    >
      <ReactEChartsCore
        echarts={echarts}
        option={option}
        onEvents={onEvents}
        notMerge
        style={{ height: 185, width: "100%" }}
      />
    </div>
  );
}
