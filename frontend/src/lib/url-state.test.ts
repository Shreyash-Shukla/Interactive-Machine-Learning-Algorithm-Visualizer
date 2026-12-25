import { describe, expect, it } from "vitest";
import { buildUrlSearch, readUrlState } from "./url-state";

describe("url-state", () => {
  const algos = ["linear", "polynomial", "knn", "knn-class", "decision-tree"];

  it("reads valid allow-listed params and ignores invalid ones", () => {
    expect(readUrlState("?algo=decision-tree&example=iris&depth=4&k=99", algos)).toEqual({
      algorithm: "decision-tree",
      exampleId: "iris",
      depth: 4,
    });
    expect(readUrlState("?algo=unknown&example=../bad&degree=9", algos)).toEqual({});
  });

  it("serializes only relevant hyperparameters for the selected algorithm", () => {
    expect(
      buildUrlSearch({ algorithm: "knn-class", exampleId: "fruits", k: 5, depth: 3, degree: 2 }),
    ).toBe("?algo=knn-class&example=fruits&k=5");
    expect(
      buildUrlSearch({ algorithm: "polynomial", exampleId: "hours", k: 5, depth: 3, degree: 3 }),
    ).toBe("?algo=polynomial&example=hours&degree=3");
    expect(
      buildUrlSearch({ algorithm: "linear", exampleId: "hours", k: 5 }),
    ).toBe("?algo=linear&example=hours");
  });
});
