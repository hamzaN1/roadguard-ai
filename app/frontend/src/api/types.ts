// Mirrors the backend response schemas (app/backend/app/schemas.py).

export type ReviewStatus = "pending" | "accepted" | "rejected" | "reclassified" | "flagged";
export type Decision = "accept" | "reject" | "reclassify" | "flag";
export type LocationSource = "gps" | "exif" | "manual" | "unknown";

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface LocationInfo {
  latitude: number;
  longitude: number;
  srid: number;
  accuracy_m: number | null;
  source: LocationSource;
}

export interface ImageInfo {
  id: number;
  survey_id: number | null;
  original_filename: string | null;
  content_type: string;
  width: number;
  height: number;
  captured_at: string | null;
  status: string;
  error: string | null;
  created_at: string;
  location: LocationInfo | null;
  file_url: string;
}

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  id: number;
  image_id: number;
  survey_id: number | null;
  class_name: string;
  reviewed_class_name: string | null;
  effective_class_name: string;
  confidence: number;
  box: Box;
  review_status: ReviewStatus;
  model_version: string;
  location: LocationInfo | null;
  image_captured_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ReviewEvent {
  id: number;
  detection_id: number;
  decision: Decision;
  new_class_name: string | null;
  note: string | null;
  reviewer: string | null;
  created_at: string;
}

export interface DetectionDetail extends Detection {
  image: ImageInfo;
  review_events: ReviewEvent[];
}

export interface ReviewInput {
  decision: Decision;
  new_class_name?: string | null;
  note?: string | null;
  reviewer?: string | null;
}

export interface Overview {
  images: number;
  detections: number;
  by_status: Record<ReviewStatus, number>;
  confirmed_reports: number;
  confirmed_by_class: Record<string, number>;
  unreviewed_by_class: Record<string, number>;
  recent_reviews: ReviewEvent[];
}

export interface Survey {
  id: number;
  name: string;
  route_id: string | null;
  captured_at: string | null;
  device: string | null;
  notes: string | null;
  created_at: string;
}

export interface SurveySummary extends Survey {
  image_count: number;
  detection_count: number;
  by_status: Record<string, number>;
  by_class: Record<string, number>;
}

export interface SurveyInput {
  name: string;
  route_id?: string | null;
  captured_at?: string | null;
  device?: string | null;
  notes?: string | null;
}

export interface UploadResult {
  image: ImageInfo;
  detections: Detection[];
  inference: "completed" | "skipped";
}

export interface ModelVersion {
  id: number;
  name: string;
  artifact_uri: string;
  sha256: string | null;
  class_names: string[];
  provenance: Record<string, unknown>;
  created_at: string;
}

export interface ModelsInfo {
  active: { loaded: boolean; error?: string | null; name?: string; sha256?: string | null };
  versions: ModelVersion[];
  evaluation: Record<string, unknown> | null;
  evaluation_source: string | null;
}

export interface DetectionFeature {
  type: "Feature";
  geometry: { type: "Point"; coordinates: [number, number] };
  properties: Omit<Detection, "location"> & {
    location_source: LocationSource;
    location_accuracy_m: number | null;
  };
}

export interface DetectionCollection {
  type: "FeatureCollection";
  features: DetectionFeature[];
  total: number;
  truncated: boolean;
}
