import type {
  Detection,
  DetectionCollection,
  DetectionDetail,
  ImageInfo,
  ModelsInfo,
  Overview,
  Page,
  ReviewEvent,
  ReviewInput,
  ReviewStatus,
  Survey,
  SurveyInput,
  SurveySummary,
  UploadResult,
} from "./types";

export const API_BASE = "/api/v1";
const KEY_STORAGE = "roadguard.apiKey";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getApiKey(): string {
  return sessionStorage.getItem(KEY_STORAGE) ?? "";
}

export function setApiKey(key: string): void {
  if (key) sessionStorage.setItem(KEY_STORAGE, key);
  else sessionStorage.removeItem(KEY_STORAGE);
}

type QueryValue = string | number | boolean | null | undefined;

export function queryString(params: Record<string, QueryValue>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") search.set(key, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

function errorMessage(status: number, body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String(d.msg) : String(d)))
        .join("; ");
    }
  }
  return `Request failed (${status})`;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  const key = getApiKey();
  if (key) headers.set("X-API-Key", key);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, "Cannot reach the API. Is the backend running?");
  }
  const text = await response.text();
  const body: unknown = text ? JSON.parse(text) : null;
  if (!response.ok) throw new ApiError(response.status, errorMessage(response.status, body));
  return body as T;
}

function postJson<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export interface DetectionQuery {
  status?: ReviewStatus | "";
  class_name?: string;
  survey_id?: number | null;
  image_id?: number | null;
  min_confidence?: number | null;
  max_confidence?: number | null;
  bbox?: string;
  sort?: "-created_at" | "created_at" | "confidence" | "-confidence";
  limit?: number;
  offset?: number;
}

export const api = {
  overview: () => request<Overview>("/stats/overview"),
  detections: (query: DetectionQuery = {}) =>
    request<Page<Detection>>(`/detections${queryString({ ...query })}`),
  detection: (id: number) => request<DetectionDetail>(`/detections/${id}`),
  review: (id: number, input: ReviewInput) =>
    postJson<ReviewEvent>(`/detections/${id}/reviews`, input),
  mapDetections: (bbox: string, query: { status?: string; survey_id?: number | null } = {}) =>
    request<DetectionCollection>(`/map/detections${queryString({ bbox, ...query })}`),
  surveys: (limit = 50, offset = 0) =>
    request<Page<Survey>>(`/surveys${queryString({ limit, offset })}`),
  survey: (id: number) => request<SurveySummary>(`/surveys/${id}`),
  createSurvey: (input: SurveyInput) => postJson<Survey>("/surveys", input),
  images: (query: { survey_id?: number; limit?: number; offset?: number } = {}) =>
    request<Page<ImageInfo>>(`/images${queryString({ ...query })}`),
  uploadImage: (form: FormData, infer: boolean) =>
    request<UploadResult>(`/images${queryString({ infer })}`, { method: "POST", body: form }),
  runInference: (imageId: number) =>
    request<UploadResult>(`/images/${imageId}/inference`, { method: "POST" }),
  models: () => request<ModelsInfo>("/models"),
};
