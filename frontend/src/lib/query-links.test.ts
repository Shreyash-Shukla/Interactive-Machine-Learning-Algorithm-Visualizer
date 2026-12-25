import { describe, expect, it } from "vitest";
import { buildCentroidLinks, buildNeighborLinks } from "./query-links";

describe("query-links", () => {
  it("connects a query point to each nearest neighbor", () => {
    const links = buildNeighborLinks(
      { x: 2, y: 5 },
      [
        { x: 1, y: 4 },
        { x: 3, y: 6 },
      ],
    );
    expect(links).toEqual([
      [2, 5, 1, 4, 1],
      [2, 5, 3, 6, 1],
    ]);
  });

  it("marks only the winning centroid link as primary", () => {
    const links = buildCentroidLinks(
      { x: 0, y: 0 },
      [
        { label: "A", x: 1, y: 2, count: 3 },
        { label: "B", x: 5, y: 6, count: 4 },
      ],
      "B",
    );
    expect(links).toEqual([
      [0, 0, 1, 2, 0],
      [0, 0, 5, 6, 1],
    ]);
  });
});
