import { describe, expect, it } from "vitest";
import { algorithmShortcutDelta, playbackShortcutAction, shouldIgnorePlaybackKey } from "./playback-shortcuts";

describe("playback-shortcuts", () => {
  it("maps navigation and playback keys accurately", () => {
    expect(playbackShortcutAction(" ", 2, 10)).toEqual({ type: "toggle-play" });
    expect(playbackShortcutAction("ArrowLeft", 0, 10)).toEqual({ type: "step", index: 0 });
    expect(playbackShortcutAction("ArrowLeft", 4, 10)).toEqual({ type: "step", index: 3 });
    expect(playbackShortcutAction("ArrowRight", 9, 10)).toEqual({ type: "step", index: 9 });
    expect(playbackShortcutAction("ArrowRight", 4, 10)).toEqual({ type: "step", index: 5 });
    expect(playbackShortcutAction("ArrowLeft", 7, 10, true)).toEqual({ type: "step", index: 2 });
    expect(playbackShortcutAction("ArrowLeft", 2, 10, true)).toEqual({ type: "step", index: 0 });
    expect(playbackShortcutAction("ArrowRight", 3, 10, true)).toEqual({ type: "step", index: 8 });
    expect(playbackShortcutAction("ArrowRight", 7, 10, true)).toEqual({ type: "step", index: 9 });
    expect(playbackShortcutAction("Home", 5, 10)).toEqual({ type: "step", index: 0 });
    expect(playbackShortcutAction("End", 5, 10)).toEqual({ type: "step", index: 9 });
    expect(playbackShortcutAction("r", 5, 10)).toEqual({ type: "restart" });
    expect(playbackShortcutAction("R", 5, 10)).toEqual({ type: "restart" });
    expect(playbackShortcutAction("a", 5, 10)).toBeNull();
    expect(playbackShortcutAction(" ", 0, 0)).toBeNull();
  });

  it("ignores keys originating from form controls, dialogs, or space on buttons", () => {
    const input = document.createElement("input");
    const select = document.createElement("select");
    const button = document.createElement("button");
    const dialog = document.createElement("div");
    dialog.setAttribute("role", "dialog");
    const spanInDialog = document.createElement("span");
    dialog.append(spanInDialog);

    expect(shouldIgnorePlaybackKey(input, "ArrowRight")).toBe(true);
    expect(shouldIgnorePlaybackKey(select, "r")).toBe(true);
    expect(shouldIgnorePlaybackKey(button, " ")).toBe(true);
    expect(shouldIgnorePlaybackKey(button, "ArrowRight")).toBe(false);
    expect(shouldIgnorePlaybackKey(spanInDialog, " ")).toBe(true);
    expect(shouldIgnorePlaybackKey(document.body, " ")).toBe(false);
  });

  it("maps bracket keys to previous/next algorithm navigation deltas", () => {
    expect(algorithmShortcutDelta("[")).toBe(-1);
    expect(algorithmShortcutDelta("]")).toBe(1);
    expect(algorithmShortcutDelta("x")).toBeNull();
  });
});
