import "leaflet/dist/leaflet.css";

import { useState } from "react";
import { CircleMarker, MapContainer, Popup, TileLayer, useMapEvents } from "react-leaflet";
import { Link } from "react-router-dom";

import { api } from "../api/client";
import type { DetectionFeature, ReviewStatus } from "../api/types";
import { ErrorBox, Loading, StatusBadge } from "../components/common";
import { useApi } from "../hooks";
import { STATUSES, STATUS_LABELS, classLabel, describeLocation, formatScore } from "../labels";

const STATUS_COLORS: Record<ReviewStatus, string> = {
  pending: "#d97706",
  flagged: "#7c3aed",
  accepted: "#15803d",
  reclassified: "#0f766e",
  rejected: "#6b7280",
};
// Initial view; the map reloads detections for whatever area is visible.
const START: [number, number] = [24.86, 67.01];
const WORLD = "-180,-90,180,90";

function BoundsWatcher({ onChange }: { onChange: (bbox: string) => void }) {
  const map = useMapEvents({
    moveend: () => {
      const b = map.getBounds();
      const clamp = (v: number, lim: number) => Math.max(-lim, Math.min(lim, v));
      onChange(
        [clamp(b.getWest(), 180), clamp(b.getSouth(), 90), clamp(b.getEast(), 180), clamp(b.getNorth(), 90)]
          .map((v) => v.toFixed(5))
          .join(","),
      );
    },
  });
  return null;
}

export function DetectionPopup({ feature }: { feature: DetectionFeature }) {
  const p = feature.properties;
  const [lon, lat] = feature.geometry.coordinates;
  return (
    <div className="popup">
      <strong>{classLabel(p.effective_class_name)}</strong>
      <div>
        <StatusBadge status={p.review_status} />
      </div>
      <div>Detector score {formatScore(p.confidence)} (raw, not a probability)</div>
      <div>
        {describeLocation({
          latitude: lat,
          longitude: lon,
          srid: 4326,
          accuracy_m: p.location_accuracy_m,
          source: p.location_source,
        })}
      </div>
      <div>Model {p.model_version}</div>
      <Link to={`/detections/${p.id}`}>Open detection #{p.id}</Link>
    </div>
  );
}

export function MapPage() {
  const [bbox, setBbox] = useState(WORLD);
  const [status, setStatus] = useState<ReviewStatus | "">("");
  const { data, error, loading, reload } = useApi(`map-${bbox}-${status}`, () =>
    api.mapDetections(bbox, { status: status || undefined }),
  );

  return (
    <section>
      <h1>Map</h1>
      <p className="muted">
        Points show where an image was taken, not the exact position of the damage. GPS is
        approximate; each popup shows the location source and accuracy.
      </p>
      <div className="filters">
        <label>
          Review status
          <select value={status} onChange={(e) => setStatus(e.target.value as ReviewStatus | "")}>
            <option value="">All</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {STATUS_LABELS[s]}
              </option>
            ))}
          </select>
        </label>
        <span className="muted" aria-live="polite">
          {loading ? "Loading…" : data ? `${data.features.length} shown${data.truncated ? ` of ${data.total} (zoom in)` : ""}` : ""}
        </span>
      </div>
      {error && <ErrorBox error={error} onRetry={reload} />}
      {!data && loading && <Loading />}
      <div className="map" data-testid="map">
        <MapContainer center={START} zoom={12} scrollWheelZoom>
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          <BoundsWatcher onChange={setBbox} />
          {data?.features.map((f) => (
            <CircleMarker
              key={f.properties.id}
              center={[f.geometry.coordinates[1], f.geometry.coordinates[0]]}
              radius={7}
              pathOptions={{ color: STATUS_COLORS[f.properties.review_status], fillOpacity: 0.7 }}
            >
              <Popup>
                <DetectionPopup feature={f} />
              </Popup>
            </CircleMarker>
          ))}
        </MapContainer>
      </div>
      <ul className="legend" aria-label="Legend">
        {STATUSES.map((s) => (
          <li key={s}>
            <span className="swatch" style={{ background: STATUS_COLORS[s] }} /> {STATUS_LABELS[s]}
          </li>
        ))}
      </ul>
    </section>
  );
}
