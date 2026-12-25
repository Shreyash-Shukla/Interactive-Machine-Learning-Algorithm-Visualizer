export type Theme = "dark" | "light";

export const THEME_STORAGE_KEY = "ml-lab-theme";

export function loadInitialTheme(): Theme {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // Ignore storage access errors in private or restricted contexts.
  }
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function saveTheme(theme: Theme): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Ignore storage access errors.
  }
}

export type ChartPalette = {
  axisLine: string;
  axisLabel: string;
  splitLine: string;
  nameText: string;
  legendText: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
  dataPoint: string;
  primaryLine: string;
  borderContrast: string;
  regionMixBase: [number, number, number];
};

export function nextTheme(current: Theme): Theme {
  return current === "dark" ? "light" : "dark";
}

export function getChartPalette(theme: Theme): ChartPalette {
  if (theme === "light") {
    return {
      axisLine: "#b8b8c0",
      axisLabel: "#4a4a52",
      splitLine: "#e2e2e7",
      nameText: "#2c2c32",
      legendText: "#2c2c32",
      tooltipBg: "#ffffff",
      tooltipBorder: "#c8c8d0",
      tooltipText: "#18181b",
      dataPoint: "#2a2d34",
      primaryLine: "#2d6cb5",
      borderContrast: "#ffffff",
      regionMixBase: [246, 246, 248],
    };
  }
  return {
    axisLine: "#444449",
    axisLabel: "#a7a7ad",
    splitLine: "#303034",
    nameText: "#c3c3c8",
    legendText: "#c3c3c8",
    tooltipBg: "#27272b",
    tooltipBorder: "#55555a",
    tooltipText: "#f5f5f3",
    dataPoint: "#e6e6e8",
    primaryLine: "#7cb5ef",
    borderContrast: "#131316",
    regionMixBase: [19, 19, 22],
  };
}
