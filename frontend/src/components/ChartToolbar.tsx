import type { RefObject } from "react";
import type ReactEChartsCore from "echarts-for-react/esm/core";
import { ImageDown, RotateCcw } from "lucide-react";
import { useChartPalette } from "./ThemeContext";

function sanitizeChartSlug(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "chart";
}

export function ChartToolbar({
  chartRef,
  filename = "ml-lab-chart",
  datasetName,
  resetBothAxes = false,
}: {
  chartRef: RefObject<ReactEChartsCore | null>;
  filename?: string;
  datasetName?: string;
  resetBothAxes?: boolean;
}) {
  const palette = useChartPalette();
  const isLight = palette.regionMixBase[0] > 200;
  const exportBg = isLight ? "#ffffff" : "#111216";
  const resolvedName = datasetName
    ? `${filename}-${sanitizeChartSlug(datasetName)}`
    : filename;

  function handleReset(event: React.MouseEvent<HTMLButtonElement>) {
    event.stopPropagation();
    const instance = chartRef.current?.getEchartsInstance();
    if (!instance) return;
    if (resetBothAxes) {
      instance.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, start: 0, end: 100 });
      instance.dispatchAction({ type: "dataZoom", dataZoomIndex: 1, start: 0, end: 100 });
    } else {
      instance.dispatchAction({ type: "dataZoom", start: 0, end: 100 });
    }
  }

  function handleDownloadPng(event: React.MouseEvent<HTMLButtonElement>) {
    event.stopPropagation();
    const instance = chartRef.current?.getEchartsInstance();
    if (!instance) return;
    const dataUrl = instance.getDataURL({
      type: "png",
      pixelRatio: 2,
      backgroundColor: exportBg,
    });
    const link = document.createElement("a");
    link.href = dataUrl;
    link.download = `${resolvedName}.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  return (
    <div
      className="chart-reset"
      style={{ display: "inline-flex", gap: 6, padding: 0, background: "transparent", border: "none" }}
    >
      <button
        className="chart-reset"
        style={{ position: "static" }}
        type="button"
        title="Save chart as PNG"
        aria-label="Save chart as PNG"
        onClick={handleDownloadPng}
      >
        <ImageDown size={14} /> PNG
      </button>
      <button
        className="chart-reset"
        style={{ position: "static" }}
        type="button"
        title="Reset graph zoom"
        aria-label="Reset graph zoom"
        onClick={handleReset}
      >
        <RotateCcw size={14} /> Reset view
      </button>
    </div>
  );
}
