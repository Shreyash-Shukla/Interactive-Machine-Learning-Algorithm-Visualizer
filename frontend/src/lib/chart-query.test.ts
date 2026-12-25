import { describe, expect, it } from "vitest";
import { formatQueryCoordinate, nearestSnapshotIndex } from "./chart-query";

describe("formatQueryCoordinate", () => {
  it("adapts decimal precision to the axis span", () => {
    expect(formatQueryCoordinate(1.4567, [1.1, 6.5])).toBe("1.46");
    expect(formatQueryCoordinate(142.38, [110, 185])).toBe("142.4");
    expect(formatQueryCoordinate(52400.7, [20000, 120000])).toBe("52401");
    expect(formatQueryCoordinate(0.0023456, [0.001, 0.005])).toBe("0.0023");
  });

  it("handles zero spans, negative zero, clamping, and non-finite inputs", () => {
    expect(formatQueryCoordinate(-0.0001, [0, 0])).toBe("0");
    expect(formatQueryCoordinate(1e15, [0, 1000])).toBe("1000000000000");
    expect(formatQueryCoordinate(NaN, [0, 10])).toBe("");
    expect(formatQueryCoordinate(Infinity, [0, 10])).toBe("");
  });
});

describe("nearestSnapshotIndex", () => {
  it("selects the recorded snapshot closest to the clicked step", () => {
    const snapshots = [{ epoch: 0 }, { epoch: 10 }, { epoch: 25 }, { epoch: 50 }];
    expect(nearestSnapshotIndex(snapshots, -5)).toBe(0);
    expect(nearestSnapshotIndex(snapshots, 14)).toBe(1);
    expect(nearestSnapshotIndex(snapshots, 19)).toBe(2);
    expect(nearestSnapshotIndex(snapshots, 99)).toBe(3);
  });

  it("returns null for empty histories or non-finite values", () => {
    expect(nearestSnapshotIndex([], 10)).toBeNull();
    expect(nearestSnapshotIndex([{ epoch: 0 }], NaN)).toBeNull();
  });
});
