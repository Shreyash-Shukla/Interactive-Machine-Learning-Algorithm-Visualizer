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
}: {
  rows: readonly ElbowPoint[];
  activeK: number;
}) {
  const palette = useChartPalette();
  const active = rows.find((row) => row.k === activeK);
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
      name: "Inertia",
      nameTextStyle: { color: palette.axisLabel, fontSize: 10 },
      axisLine: { lineStyle: { color: palette.axisLine } },
      axisTick: { show: false },
      axisLabel: { color: palette.axisLabel, fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { lineStyle: { color: palette.splitLine } },
    },
    series: [
      {
        name: "Inertia",
        type: "line",
        data: rows.map((row) => row.inertia),
        smooth: false,
        symbolSize: 8,
        lineStyle: { color: palette.axisLabel, width: 2 },
        itemStyle: { color: palette.nameText },
      },
      ...(active
        ? [
            {
              name: "Active K",
              type: "scatter" as const,
              data: [[`K=${active.k}`, active.inertia]],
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
    <div role="img" aria-label={`K-Means elbow curve comparing final inertia across K values ${rows.map((r) => r.k).join(", ")}.`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge style={{ height: 190, width: "100%" }} />
    </div>
  );
}
