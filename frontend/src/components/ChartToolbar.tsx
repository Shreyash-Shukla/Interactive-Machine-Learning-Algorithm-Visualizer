import { useState, type RefObject } from "react";
import type ReactEChartsCore from "echarts-for-react/esm/core";
import { Check, Copy, ImageDown, RotateCcw } from "lucide-react";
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
  const [copiedPng, setCopiedPng] = useState(false);
  const palette = useChartPalette();
  const isLight = palette.regionMixBase[0] > 200;
  const exportBg = isLight ? "#f6f6f8" : "#131316";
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

  async function handleCopyPng(event: React.MouseEvent<HTMLButtonElement>) {
    event.stopPropagation();
    const instance = chartRef.current?.getEchartsInstance();
    if (!instance || typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) return;
    try {
      const dataUrl = instance.getDataURL({
        type: "png",
        pixelRatio: 2,
        backgroundColor: exportBg,
      });
      const blob = await (await fetch(dataUrl)).blob();
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      setCopiedPng(true);
      window.setTimeout(() => setCopiedPng(false), 1800);
    } catch {
      // Clipboard image write may be blocked by browser policy.
    }
  }

  const canCopyImage = typeof ClipboardItem !== "undefined" && typeof navigator !== "undefined" && !!navigator.clipboard?.write;

  return (
    <div
      className="chart-reset"
      style={{ display: "inline-flex", gap: 6, padding: 0, background: "transparent", border: "none" }}
    >
      {canCopyImage && (
        <button
          className="chart-reset"
          style={{ position: "static" }}
          type="button"
          title="Copy chart image to clipboard"
          aria-label="Copy chart image to clipboard"
          onClick={(event) => void handleCopyPng(event)}
        >
          {copiedPng ? <Check size={14} /> : <Copy size={14} />} {copiedPng ? "Copied" : "Copy"}
        </button>
      )}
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
