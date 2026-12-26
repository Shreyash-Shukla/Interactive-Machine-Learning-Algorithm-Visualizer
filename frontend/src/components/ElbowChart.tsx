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
}: {
  rows: readonly ElbowPoint[];
  activeK: number;
  mode?: "inertia" | "silhouette";
}) {
  const palette = useChartPalette();
  const isSilhouette = mode === "silhouette";
  const valueOf = (row: ElbowPoint) => (isSilhouette ? row.silhouette : row.inertia);
  const active = rows.find((row) => row.k === activeK);
  const activeVal = active ? valueOf(active) : null;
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
        const row = rows[items[0].dataIndex];
        return `K = <b>${row.k}</b><br/>Inertia: <b>${fmt(row.inertia, 3)}</b>${row.silhouette !== null ? `<br/>Silhouette: <b>${fmt(row.silhouette, 3)}</b>` : ""}`;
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
        lineStyle: { color: isSilhouette ? "#4e9a81" : palette.axisLabel, width: 2 },
        itemStyle: { color: palette.nameText },
      },
      ...(active && activeVal !== null
        ? [
            {
              name: "Active K",
              type: "scatter" as const,
              data: [[`K=${active.k}`, activeVal]],
              symbolSize: 14,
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

  return (
    <div role="img" aria-label={`K-Means ${isSilhouette ? "silhouette" : "elbow inertia"} curve comparing candidate K values ${rows.map((r) => r.k).join(", ")}.`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 190, width: "100%" }} />
    </div>
  );
}
