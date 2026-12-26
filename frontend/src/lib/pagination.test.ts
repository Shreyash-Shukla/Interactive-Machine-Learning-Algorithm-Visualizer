import { describe, expect, it } from "vitest";
import { computePageWindow } from "./pagination";

describe("computePageWindow", () => {
  it("computes clamped ranges across multiple pages", () => {
    expect(computePageWindow(60, 1, 25)).toEqual({
      page: 1,
      totalPages: 3,
      startIndex: 0,
      endIndex: 25,
      totalItems: 60,
    });
    expect(computePageWindow(60, 3, 25)).toEqual({
      page: 3,
      totalPages: 3,
      startIndex: 50,
      endIndex: 60,
      totalItems: 60,
    });
    expect(computePageWindow(60, 99, 25).page).toBe(3);
    expect(computePageWindow(60, 0, 25).page).toBe(1);
  });

  it("handles empty datasets cleanly", () => {
    expect(computePageWindow(0, 1, 25)).toEqual({
      page: 1,
      totalPages: 1,
      startIndex: 0,
      endIndex: 0,
      totalItems: 0,
    });
  });
});
