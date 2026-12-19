import { vi } from "vitest";

import type { Detection, DetectionDetail, Overview } from "../api/types";

type Handler = (url: URL, init?: RequestInit) => unknown;

/** Route fetch calls by "METHOD /path" (path relative to /api/v1). Returns the mock. */
export function mockApi(routes: Record<string, Handler | unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = new URL(String(input), "http://test");
    const key = `${init?.method ?? "GET"} ${url.pathname.replace("/api/v1", "")}`;
    if (!(key in routes)) return new Response(JSON.stringify({ detail: `unmocked ${key}` }), { status: 500 });
    const route = routes[key];
    const body = typeof route === "function" ? (route as Handler)(url, init) : route;
    if (body instanceof Response) return body;
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  });
}

export const detection: Detection = {
  id: 7,
  image_id: 3,
  survey_id: 1,
  class_name: "D40",
  reviewed_class_name: null,
  effective_class_name: "D40",
  confidence: 0.42,
  box: { x1: 10, y1: 10, x2: 60, y2: 40 },
  review_status: "pending",
  model_version: "yolo11n-rdd2022",
  location: { latitude: 24.9, longitude: 67.05, srid: 4326, accuracy_m: 8, source: "gps" },
  image_captured_at: null,
  created_at: "2026-12-19T10:00:00Z",
  updated_at: "2026-12-19T10:00:00Z",
};

export const detail: DetectionDetail = {
  ...detection,
  image: {
    id: 3,
    survey_id: 1,
    original_filename: "frame.jpg",
    content_type: "image/jpeg",
    width: 120,
    height: 80,
    captured_at: null,
    status: "processed",
    error: null,
    created_at: "2026-12-19T10:00:00Z",
    location: detection.location,
    file_url: "/api/v1/images/3/file",
  },
  review_events: [],
};

export const overview: Overview = {
  images: 4,
  detections: 9,
  by_status: { pending: 5, flagged: 1, accepted: 2, reclassified: 1, rejected: 0 },
  confirmed_reports: 3,
  confirmed_by_class: { D00: 2, D20: 1 },
  unreviewed_by_class: { D40: 6 },
  recent_reviews: [],
};
