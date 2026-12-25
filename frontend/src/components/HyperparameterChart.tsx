import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { HyperparameterScore } from "../lib/classifier-eval";
import type { KnnSweepRow } from "../lib/knn";
import { useChartPalette } from "./ThemeContext";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmtPct = (value: number) => `${Math.round(value * 1000) / 10}%`;
const fmtNum = (value: number) => new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 }).format(value);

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
    grid: { left: 48, right: 16, top: 20, bottom: 38 },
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
        return `${paramLabel} = <b>${item.value}</b><br/>CV accuracy: <b>${fmtPct(item.accuracy)}</b> (${item.correct}/${item.evaluated})`;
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
        name: "CV accuracy",
        type: "bar",
        barMaxWidth: 46,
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
        {scores.map((item) => (
          <button
            key={item.value}
            type="button"
            className={item.value === activeValue ? "is-active" : ""}
            onClick={() => onSelect(item.value)}
          >
            {paramLabel}={item.value} · {fmtPct(item.accuracy)}
          </button>
        ))}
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
  const palette = useChartPalette();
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
      name: "RMSE",
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmtNum(v) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "CV RMSE",
        type: "bar",
        barMaxWidth: 46,
        cursor: "pointer",
        data: rows.map((row) => ({
          value: row.rmse,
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
    <div className="sweep-wrap" role="group" aria-label="KNN regression cross-validation RMSE across K values.">
      <ReactEChartsCore
        echarts={echarts}
        option={option}
        onEvents={onEvents}
        notMerge
        style={{ height: 185, width: "100%" }}
      />
      <div className="sweep-pills" aria-label="Select K neighbors">
        {rows.map((row) => (
          <button
            key={row.k}
            type="button"
            className={row.k === activeK ? "is-active" : ""}
            onClick={() => onSelect(row.k)}
          >
            K={row.k} · RMSE {fmtNum(row.rmse)}
          </button>
        ))}
      </div>
    </div>
  );
}
