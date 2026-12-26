export type SummaryInput = {
  algorithmName: string;
  datasetName: string;
  pointCount: number;
  xLabel: string;
  yLabel: string;
  headline: string;
  metrics: { label: string; value: string }[];
};

/** Build a concise plain-text experiment summary suitable for notes or reports. */
export function formatExperimentSummary(input: SummaryInput): string {
  const lines = [
    `ML Lab — ${input.algorithmName}`,
    `Dataset: ${input.datasetName} (${input.pointCount} points, ${input.xLabel} / ${input.yLabel})`,
    input.headline,
  ];
  if (input.metrics.length > 0) {
    lines.push("Metrics: " + input.metrics.map((m) => `${m.label}: ${m.value}`).join(" | "));
  }
  return lines.join("\n");
}

function escapeMdCell(value: string): string {
  return value.replace(/\|/g, "\\|").replace(/[\r\n]+/g, " ");
}

/** Build a GitHub-flavored Markdown experiment report suitable for lab reports, PRs, or Notion. */
export function formatExperimentMarkdown(input: SummaryInput): string {
  const lines = [
    `### ML Lab — ${escapeMdCell(input.algorithmName)}`,
    "",
    `- **Dataset:** ${escapeMdCell(input.datasetName)} (${input.pointCount} points, \`${escapeMdCell(input.xLabel)}\` / \`${escapeMdCell(input.yLabel)}\`)`,
    `- **Result:** ${escapeMdCell(input.headline)}`,
  ];
  if (input.metrics.length > 0) {
    lines.push("", "| Metric | Value |", "| --- | --- |");
    for (const metric of input.metrics) {
      lines.push(`| ${escapeMdCell(metric.label)} | ${escapeMdCell(metric.value)} |`);
    }
  }
  return lines.join("\n");
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Serialize headers and row arrays into RFC 4180 CSV text. */
export function serializeCsv(
  headers: readonly string[],
  rows: readonly (readonly (string | number | null | undefined)[])[],
): string {
  return [
    headers.map(escapeCsvCell).join(","),
    ...rows.map((row) => row.map(escapeCsvCell).join(",")),
  ].join("\n");
}
