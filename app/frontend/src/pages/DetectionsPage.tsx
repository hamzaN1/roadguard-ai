import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api, type DetectionQuery } from "../api/client";
import type { ReviewStatus } from "../api/types";
import { Empty, ErrorBox, Loading, Pagination, StatusBadge } from "../components/common";
import { useApi } from "../hooks";
import { CLASS_NAMES, STATUSES, STATUS_LABELS, classLabel, formatDate, formatScore } from "../labels";

const LIMIT = 25;

export function DetectionsPage() {
  const [status, setStatus] = useState<ReviewStatus | "">("");
  const [className, setClassName] = useState("");
  const [minConfidence, setMinConfidence] = useState("");
  const [offset, setOffset] = useState(0);
  const surveyParam = useSearchParams()[0].get("survey");
  const surveyId = surveyParam ? Number(surveyParam) : null;

  const query: DetectionQuery = {
    status,
    class_name: className,
    min_confidence: minConfidence === "" ? null : Number(minConfidence),
    survey_id: surveyId,
    limit: LIMIT,
    offset,
  };
  const { data, error, loading, reload } = useApi(JSON.stringify(query), () =>
    api.detections(query),
  );

  function update<T>(setter: (value: T) => void) {
    return (value: T) => {
      setter(value);
      setOffset(0);
    };
  }

  return (
    <section>
      <h1>Detections</h1>
      {surveyId !== null && (
        <p className="muted">
          Survey #{surveyId} only. <Link to="/detections">Show all</Link>
        </p>
      )}
      <form className="filters" onSubmit={(e) => e.preventDefault()} aria-label="Filters">
        <label>
          Review status
          <select value={status} onChange={(e) => update(setStatus)(e.target.value as ReviewStatus | "")}>
            <option value="">All</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {STATUS_LABELS[s]}
              </option>
            ))}
          </select>
        </label>
        <label>
          Class
          <select value={className} onChange={(e) => update(setClassName)(e.target.value)}>
            <option value="">All</option>
            {CLASS_NAMES.map((c) => (
              <option key={c} value={c}>
                {classLabel(c)}
              </option>
            ))}
          </select>
        </label>
        <label>
          Minimum score
          <input
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={minConfidence}
            onChange={(e) => update(setMinConfidence)(e.target.value)}
          />
        </label>
      </form>

      {loading && !data && <Loading />}
      {error && <ErrorBox error={error} onRetry={reload} />}
      {data && data.items.length === 0 && <Empty>No detections match these filters.</Empty>}
      {data && data.items.length > 0 && (
        <>
          <table>
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">Class</th>
                <th scope="col">Score</th>
                <th scope="col">Status</th>
                <th scope="col">Location</th>
                <th scope="col">Detected</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((d) => (
                <tr key={d.id}>
                  <td>
                    <Link to={`/detections/${d.id}`}>{d.id}</Link>
                  </td>
                  <td>{classLabel(d.effective_class_name)}</td>
                  <td>{formatScore(d.confidence)}</td>
                  <td>
                    <StatusBadge status={d.review_status} />
                  </td>
                  <td>{d.location ? "Recorded (approximate)" : "None"}</td>
                  <td>{formatDate(d.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Pagination total={data.total} limit={LIMIT} offset={offset} onChange={setOffset} />
        </>
      )}
    </section>
  );
}
