import { Link, useParams } from "react-router-dom";

import { api } from "../api/client";
import { AnnotatedImage, Empty, ErrorBox, KeyValue, Loading, StatusBadge } from "../components/common";
import { ReviewPanel } from "../components/ReviewPanel";
import { useApi } from "../hooks";
import { classLabel, describeLocation, formatDate, formatScore } from "../labels";

export function DetectionDetailPage() {
  const id = Number(useParams().id);
  const detail = useApi(`detection-${id}`, () => api.detection(id));
  const siblings = useApi(`siblings-${detail.data?.image_id ?? "none"}`, () =>
    detail.data ? api.detections({ image_id: detail.data.image_id, limit: 200 }) : Promise.resolve(undefined),
  );

  if (!Number.isInteger(id)) return <Empty>Invalid detection id.</Empty>;
  if (detail.loading && !detail.data) return <Loading />;
  if (detail.error) return <ErrorBox error={detail.error} onRetry={detail.reload} />;
  const d = detail.data;
  if (!d) return null;

  const others = siblings.data?.items ?? [d];
  const boxes = others.map((o) => ({
    id: o.id,
    ...o.box,
    label: `${o.effective_class_name} ${formatScore(o.confidence)}`,
    highlight: o.id === d.id,
  }));

  return (
    <section>
      <p>
        <Link to="/detections">← All detections</Link>
      </p>
      <h1>
        Detection #{d.id}: {classLabel(d.effective_class_name)}
      </h1>
      <div className="detail">
        <AnnotatedImage
          src={d.image.file_url}
          width={d.image.width}
          height={d.image.height}
          boxes={boxes}
          alt={`Road image ${d.image.id} with detection ${d.id} highlighted`}
        />
        <div>
          <KeyValue
            items={[
              ["Review status", <StatusBadge key="s" status={d.review_status} />],
              ["Detected class", classLabel(d.class_name)],
              ["Reviewed class", d.reviewed_class_name ? classLabel(d.reviewed_class_name) : "—"],
              ["Detector score", `${formatScore(d.confidence)} (raw score, not a probability)`],
              ["Model version", d.model_version],
              ["Location", describeLocation(d.location)],
              ["Captured", formatDate(d.image_captured_at)],
              [
                "Survey",
                d.survey_id ? <Link key="sv" to={`/surveys/${d.survey_id}`}>Survey #{d.survey_id}</Link> : "—",
              ],
              ["Image", `${d.image.original_filename ?? `#${d.image.id}`} (${d.image.width}×${d.image.height})`],
            ]}
          />
          <ReviewPanel detection={d} onReviewed={detail.reload} />
        </div>
      </div>
      <h2>Review history</h2>
      {d.review_events.length === 0 ? (
        <Empty>Not reviewed yet.</Empty>
      ) : (
        <ol className="activity">
          {d.review_events.map((e) => (
            <li key={e.id}>
              {formatDate(e.created_at)}: <strong>{e.decision}</strong>
              {e.new_class_name ? ` → ${classLabel(e.new_class_name)}` : ""}
              {e.reviewer ? ` by ${e.reviewer}` : ""}
              {e.note ? ` (“${e.note}”)` : ""}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
