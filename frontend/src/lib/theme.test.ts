import { describe, expect, it } from "vitest";
import { getChartPalette, nextTheme } from "./theme";

describe("theme helpers", () => {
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
});
