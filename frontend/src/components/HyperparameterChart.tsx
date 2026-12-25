import ReactEChartsCore from "echarts-for-react/esm/core";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsOption } from "echarts";
import type { HyperparameterScore } from "../lib/classifier-eval";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

const fmtPct = (value: number) => `${Math.round(value * 1000) / 10}%`;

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
  const option: EChartsOption = {
    animation: false,
    backgroundColor: "transparent",
    grid: { left: 48, right: 16, top: 20, bottom: 38 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: "#27272b",
      borderColor: "#55555a",
      textStyle: { color: "#f5f5f3" },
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
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#c3c3c8", fontSize: 11 },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLine: { lineStyle: { color: "#444449" } },
      axisTick: { show: false },
      axisLabel: { color: "#a7a7ad", fontSize: 10, formatter: (v: number) => `${v}%` },
      splitLine: { lineStyle: { color: "#303034" } },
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
            color: item.value === activeValue ? "#7cb5ef" : "#424249",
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
