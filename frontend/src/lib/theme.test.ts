import { beforeEach, describe, expect, it } from "vitest";
import { getChartPalette, loadInitialTheme, nextTheme, saveTheme, THEME_STORAGE_KEY } from "./theme";

describe("theme helpers", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("toggles cleanly between dark and light", () => {
    expect(nextTheme("dark")).toBe("light");
    expect(nextTheme("light")).toBe("dark");
  });

  it("returns distinct high-contrast palettes for dark and light modes", () => {
    const dark = getChartPalette("dark");
    const light = getChartPalette("light");
    expect(dark.tooltipBg).not.toBe(light.tooltipBg);
    expect(dark.dataPoint).not.toBe(light.dataPoint);
    expect(dark.splitLine).not.toBe(light.splitLine);
    expect(light.regionMixBase[0]).toBeGreaterThan(200);
    expect(dark.regionMixBase[0]).toBeLessThan(40);
  });

  it("persists and restores theme preferences safely", () => {
    saveTheme("light");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
    expect(loadInitialTheme()).toBe("light");
    saveTheme("dark");
    expect(loadInitialTheme()).toBe("dark");
  });
});
