import { createContext, useContext } from "react";
import { getChartPalette, type ChartPalette, type Theme } from "../lib/theme";

export const ThemeContext = createContext<Theme>("dark");

export function useTheme(): Theme {
  return useContext(ThemeContext);
}

export function useChartPalette(): ChartPalette {
  return getChartPalette(useContext(ThemeContext));
}
