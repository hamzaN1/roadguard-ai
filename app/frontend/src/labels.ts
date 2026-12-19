import type { LocationInfo, ReviewStatus } from "./api/types";

export const CLASS_LABELS: Record<string, string> = {
  D00: "Longitudinal crack",
  D10: "Transverse crack",
  D20: "Alligator crack",
  D40: "Pothole",
};
export const CLASS_NAMES = Object.keys(CLASS_LABELS);

export const STATUS_LABELS: Record<ReviewStatus, string> = {
  pending: "Unreviewed",
  accepted: "Confirmed",
  rejected: "Rejected",
  reclassified: "Confirmed (reclassified)",
  flagged: "Needs further review",
};
export const STATUSES = Object.keys(STATUS_LABELS) as ReviewStatus[];

export function classLabel(code: string): string {
  const name = CLASS_LABELS[code];
  return name ? `${code} · ${name}` : code;
}

export function formatScore(confidence: number): string {
  return confidence.toFixed(2);
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

const SOURCE_LABELS: Record<string, string> = {
  gps: "device GPS",
  exif: "photo EXIF",
  manual: "entered manually",
  unknown: "unknown source",
};

/** Location with its provenance and uncertainty, never as an exact point. */
export function describeLocation(location: LocationInfo | null): string {
  if (!location) return "No location recorded";
  const accuracy =
    location.accuracy_m === null ? "accuracy unknown" : `±${Math.round(location.accuracy_m)} m`;
  return `${location.latitude.toFixed(5)}, ${location.longitude.toFixed(5)} (approximate: ${
    SOURCE_LABELS[location.source] ?? location.source
  }, ${accuracy})`;
}
