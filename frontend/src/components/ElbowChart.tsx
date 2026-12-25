import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { ElbowPoint } from "../lib/kmeans-elbow";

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
  const active = rows.find((row) => row.k === activeK);
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 56, right: 20, top: 18, bottom: 40 },
    tooltip: {
      trigger: "axis",
      backgroundColor: "#27272b",
      borderColor: "#55555a",
      textStyle: { color: "#f5f5f3" },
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
      nameTextStyle: { color: "#c3c3c8", fontSize: 11 },
      data: rows.map((row) => `K=${row.k}`),
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#c3c3c8", fontSize: 11 },
    },
    yAxis: {
      type: "value",
      name: "Inertia",
      nameTextStyle: { color: "#a7a7ad", fontSize: 10 },
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#a7a7ad", fontSize: 10, formatter: (v: number) => fmt(v, 2) },
      splitLine: { lineStyle: { color: "#303034" } },
    },
    series: [
      {
        name: "Inertia",
        type: "line",
        data: rows.map((row) => row.inertia),
        smooth: false,
        symbolSize: 8,
        lineStyle: { color: "#85858b", width: 2 },
        itemStyle: { color: "#c3c3c8" },
      },
      ...(active
        ? [
            {
              name: "Active K",
              type: "scatter" as const,
              data: [[`K=${active.k}`, active.inertia]],
              symbolSize: 14,
              itemStyle: {
                color: "#7cb5ef",
                borderColor: "#f5f5f3",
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
