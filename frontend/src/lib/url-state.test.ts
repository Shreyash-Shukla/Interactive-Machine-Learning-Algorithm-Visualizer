import { describe, expect, it } from "vitest";
import { buildUrlSearch, readUrlState } from "./url-state";

describe("url-state", () => {
  const algos = ["linear", "polynomial", "knn", "knn-class", "decision-tree", "dbscan", "perceptron", "logistic"];

  it("reads valid allow-listed params and ignores invalid ones", () => {
    expect(readUrlState("?algo=decision-tree&example=iris&depth=4&k=99", algos)).toEqual({
      algorithm: "decision-tree",
      exampleId: "iris",
      depth: 4,
    });
    expect(readUrlState("?algo=unknown&example=../bad&degree=9&weight=invalid&alpha=99", algos)).toEqual({});
    expect(readUrlState("?algo=knn&weight=distance&alpha=0.1", algos)).toEqual({
      algorithm: "knn",
      weight: "distance",
      alpha: 0.1,
    });
    expect(readUrlState("?algo=dbscan&eps=0.45&minPts=5&plr=0.1&pepochs=80&threshold=0.65", algos)).toEqual({
      algorithm: "dbscan",
      eps: 0.45,
      minPts: 5,
      plr: 0.1,
      pepochs: 80,
      threshold: 0.65,
    });
    expect(readUrlState("?algo=dbscan&eps=0.33&minPts=99&plr=0.7&pepochs=12&threshold=0.95", algos)).toEqual({
      algorithm: "dbscan",
    });
  });

  it("serializes only relevant hyperparameters for the selected algorithm", () => {
    expect(
      buildUrlSearch({ algorithm: "knn-class", exampleId: "fruits", k: 5, weight: "distance", depth: 3, degree: 2 }),
    ).toBe("?algo=knn-class&example=fruits&k=5&weight=distance");
    expect(
      buildUrlSearch({ algorithm: "polynomial", exampleId: "hours", k: 5, depth: 3, degree: 3, alpha: 1 }),
    ).toBe("?algo=polynomial&example=hours&degree=3&alpha=1");
    expect(
      buildUrlSearch({ algorithm: "linear", exampleId: "hours", k: 5, weight: "distance", alpha: 5 }),
    ).toBe("?algo=linear&example=hours");
    expect(
      buildUrlSearch({ algorithm: "dbscan", exampleId: "blobs", eps: 0.45, minPts: 5 }),
    ).toBe("?algo=dbscan&example=blobs&eps=0.45&minPts=5");
    expect(
      buildUrlSearch({ algorithm: "dbscan", exampleId: "blobs", eps: 0.35, minPts: 3 }),
    ).toBe("?algo=dbscan&example=blobs");
    expect(
      buildUrlSearch({ algorithm: "perceptron", exampleId: "exam", plr: 0.5, pepochs: 80 }),
    ).toBe("?algo=perceptron&example=exam&plr=0.5&pepochs=80");
    expect(
      buildUrlSearch({ algorithm: "logistic", exampleId: "exam", threshold: 0.35 }),
    ).toBe("?algo=logistic&example=exam&threshold=0.35");
  });
});
