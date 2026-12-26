export type PageWindow = {
  page: number;
  totalPages: number;
  startIndex: number;
  endIndex: number;
  totalItems: number;
};

/** Compute a clamped 1-indexed pagination window for a list of items. */
export function computePageWindow(
  totalItems: number,
  requestedPage: number,
  pageSize: number,
): PageWindow {
  const safeSize = Math.max(1, Math.floor(pageSize));
  const safeTotal = Math.max(0, Math.floor(totalItems));
  const totalPages = Math.max(1, Math.ceil(safeTotal / safeSize));
  const page = Math.min(totalPages, Math.max(1, Math.floor(requestedPage)));
  const startIndex = (page - 1) * safeSize;
  const endIndex = Math.min(safeTotal, startIndex + safeSize);
  return { page, totalPages, startIndex, endIndex, totalItems: safeTotal };
}
