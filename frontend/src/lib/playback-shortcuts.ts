export type PlaybackAction =
  | { type: "toggle-play" }
  | { type: "step"; index: number }
  | { type: "restart" };

/** Map a keyboard event key to a playback action, or null when unrelated. */
export function playbackShortcutAction(
  key: string,
  currentIndex: number,
  snapshotCount: number,
  shiftKey = false,
): PlaybackAction | null {
  if (snapshotCount <= 0) return null;
  const maxIndex = snapshotCount - 1;
  const delta = shiftKey ? 5 : 1;
  switch (key) {
    case " ":
      return { type: "toggle-play" };
    case "ArrowLeft":
      return { type: "step", index: Math.max(0, currentIndex - delta) };
    case "ArrowRight":
      return { type: "step", index: Math.min(maxIndex, currentIndex + delta) };
    case "Home":
      return { type: "step", index: 0 };
    case "End":
      return { type: "step", index: maxIndex };
    case "r":
    case "R":
      return { type: "restart" };
    default:
      return null;
  }
}

/** Return true when keyboard focus is inside a control or dialog that owns keys. */
export function shouldIgnorePlaybackKey(target: EventTarget | null, key: string): boolean {
  if (!(target instanceof Element)) return false;
  if (target.closest("[role='dialog']")) return true;
  if (target.closest("input, textarea, select, [contenteditable='true']")) return true;
  if (key === " " && target.closest("button, a, summary")) return true;
  return false;
}

/** Map bracket keys (`[` / `]`) to previous/next algorithm step deltas, or null. */
export function algorithmShortcutDelta(key: string): -1 | 1 | null {
  if (key === "[") return -1;
  if (key === "]") return 1;
  return null;
}
