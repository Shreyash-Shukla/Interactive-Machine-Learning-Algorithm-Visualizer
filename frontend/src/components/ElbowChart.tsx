import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { ElbowPoint } from "../lib/kmeans-elbow";
import { useChartPalette } from "./ThemeContext";

echarts.use([LineChart, ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmt = (value: number, digits = 3) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);

export function ElbowChart({
  rows,
  activeK,
  mode = "inertia",
  suggestedK = null,
  onSelectK,
}: {
  rows: readonly ElbowPoint[];
  activeK: number;
  mode?: "inertia" | "silhouette";
  suggestedK?: number | null;
  onSelectK?: (k: number) => void;
}) {
  const palette = useChartPalette();
  const isSilhouette = mode === "silhouette";
  const valueOf = (row: ElbowPoint) => (isSilhouette ? row.silhouette : row.inertia);
  const active = rows.find((row) => row.k === activeK);
  const activeVal = active ? valueOf(active) : null;
  const suggested = suggestedK !== null ? rows.find((row) => row.k === suggestedK) : undefined;
  const suggestedVal = suggested ? valueOf(suggested) : null;
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 56, right: 20, top: 18, bottom: 40 },
    tooltip: {
      trigger: "axis",
      backgroundColor: palette.tooltipBg,
      borderColor: palette.tooltipBorder,
      textStyle: { color: palette.tooltipText },
      formatter: (params: unknown) => {
        const items = params as { dataIndex: number }[];
        if (!items.length) return "";
        const idx = items[0].dataIndex;
        const row = rows[idx];
        const prev = idx > 0 ? rows[idx - 1] : null;
        const dropPct =
          prev && prev.inertia > 0
            ? Math.max(0, ((prev.inertia - row.inertia) / prev.inertia) * 100)
            : null;
        const hint = row.k === suggestedK ? "<br/><i>Suggested elbow bend</i>" : "";
        const dropLine = dropPct !== null ? `<br/>Inertia drop vs K=${prev!.k}: <b>${fmt(dropPct, 1)}%</b>` : "";
        const clickLine = onSelectK ? "<br/><i>Click to set training K</i>" : "";
        return `K = <b>${row.k}</b><br/>Inertia: <b>${fmt(row.inertia, 3)}</b>${dropLine}${row.silhouette !== null ? `<br/>Silhouette: <b>${fmt(row.silhouette, 3)}</b>` : ""}${hint}${clickLine}`;
      },
    },
    xAxis: {
      type: "category",
      name: "Clusters (K)",
      nameLocation: "middle",
      nameGap: 25,
      nameTextStyle: { color: palette.nameText, fontSize: 11 },
      data: rows.map((row) => `K=${row.k}`),
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.nameText, fontSize: 11 },
    },
    yAxis: {
      type: "value",
      name: isSilhouette ? "Silhouette" : "Inertia",
      min: isSilhouette ? -1 : undefined,
      max: isSilhouette ? 1 : undefined,
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: isSilhouette ? "Silhouette" : "Inertia",
        type: "line",
        data: rows.map((row) => valueOf(row)),
        smooth: false,
        symbolSize: 8,
        cursor: onSelectK ? "pointer" : "default",
        lineStyle: { color: isSilhouette ? "#4e9a81" : palette.axisLabel, width: 2 },
        itemStyle: { color: palette.nameText },
      },
      ...(suggested && suggestedVal !== null && suggested.k !== activeK && !isSilhouette
        ? [
            {
              name: "Suggested elbow",
              type: "scatter" as const,
              data: [[`K=${suggested.k}`, suggestedVal]],
              symbolSize: 15,
              cursor: onSelectK ? "pointer" : "default",
              itemStyle: {
                color: "transparent",
                borderColor: "#d69e2e",
                borderWidth: 2,
              },
              z: 4,
            },
          ]
        : []),
      ...(active && activeVal !== null
        ? [
            {
              name: "Active K",
              type: "scatter" as const,
              data: [[`K=${active.k}`, activeVal]],
              symbolSize: 14,
              cursor: onSelectK ? "pointer" : "default",
              itemStyle: {
                color: palette.primaryLine,
                borderColor: palette.borderContrast,
                borderWidth: 2,
              },
              z: 5,
            },
          ]
        : []),
    ],
  };

  const onEvents = onSelectK
    ? {
        click: (params: { dataIndex?: number }) => {
          if (typeof params.dataIndex === "number" && rows[params.dataIndex]) {
            onSelectK(rows[params.dataIndex].k);
          }
        },
      }
    : undefined;

  return (
    <div role="img" aria-label={`K-Means ${isSilhouette ? "silhouette" : "elbow inertia"} curve comparing candidate K values ${rows.map((r) => r.k).join(", ")}.${suggestedK !== null ? ` Suggested elbow at K=${suggestedK}.` : ""}`}>
      <ReactEChartsCore echarts={echarts} option={option} onEvents={onEvents} notMerge style={{ height: 190, width: "100%" }} />
    </div>
  );
}
