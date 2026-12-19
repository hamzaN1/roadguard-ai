import { useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";

import { api } from "../api/client";
import { Empty, ErrorBox, KeyValue, Loading, Pagination } from "../components/common";
import { useApi } from "../hooks";
import { STATUS_LABELS, classLabel, describeLocation, formatDate } from "../labels";
import type { ReviewStatus } from "../api/types";

const LIMIT = 25;

export function SurveysPage() {
  const [offset, setOffset] = useState(0);
  const [version, setVersion] = useState(0);
  const { data, error, loading, reload } = useApi(`surveys-${offset}-${version}`, () =>
    api.surveys(LIMIT, offset),
  );
  const [name, setName] = useState("");
  const [routeId, setRouteId] = useState("");
  const [device, setDevice] = useState("");
  const [formError, setFormError] = useState<string>();

  async function create(event: FormEvent) {
    event.preventDefault();
    setFormError(undefined);
    try {
      await api.createSurvey({ name, route_id: routeId || null, device: device || null });
      setName("");
      setRouteId("");
      setDevice("");
      setVersion((v) => v + 1);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <section>
      <h1>Surveys</h1>
      <form className="filters" onSubmit={create} aria-label="New survey">
        <label>
          Name
          <input value={name} required maxLength={200} onChange={(e) => setName(e.target.value)} />
        </label>
        <label>
          Route id
          <input value={routeId} maxLength={100} onChange={(e) => setRouteId(e.target.value)} />
        </label>
        <label>
          Device
          <input value={device} maxLength={200} onChange={(e) => setDevice(e.target.value)} />
        </label>
        <button type="submit" className="primary">
          Create survey
        </button>
      </form>
      {formError && (
        <p className="error" role="alert">
          {formError}
        </p>
      )}
      {loading && !data && <Loading />}
      {error && <ErrorBox error={error} onRetry={reload} />}
      {data && data.items.length === 0 && <Empty>No surveys yet.</Empty>}
      {data && data.items.length > 0 && (
        <>
          <table>
            <thead>
              <tr>
                <th scope="col">Survey</th>
                <th scope="col">Route</th>
                <th scope="col">Device</th>
                <th scope="col">Created</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((s) => (
                <tr key={s.id}>
                  <td>
                    <Link to={`/surveys/${s.id}`}>{s.name}</Link>
                  </td>
                  <td>{s.route_id ?? "—"}</td>
                  <td>{s.device ?? "—"}</td>
                  <td>{formatDate(s.created_at)}</td>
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

export function SurveyDetailPage() {
  const id = Number(useParams().id);
  const survey = useApi(`survey-${id}`, () => api.survey(id));
  const images = useApi(`survey-images-${id}`, () => api.images({ survey_id: id, limit: 100 }));

  if (survey.loading && !survey.data) return <Loading />;
  if (survey.error) return <ErrorBox error={survey.error} onRetry={survey.reload} />;
  const s = survey.data;
  if (!s) return null;

  return (
    <section>
      <p>
        <Link to="/surveys">← All surveys</Link>
      </p>
      <h1>{s.name}</h1>
      <KeyValue
        items={[
          ["Route", s.route_id ?? "—"],
          ["Captured", formatDate(s.captured_at)],
          ["Device", s.device ?? "—"],
          ["Images", s.image_count],
          ["Model detections", s.detection_count],
          [
            "By status",
            Object.entries(s.by_status)
              .map(([k, v]) => `${STATUS_LABELS[k as ReviewStatus] ?? k}: ${v}`)
              .join(", ") || "—",
          ],
          ["By class", Object.entries(s.by_class).map(([k, v]) => `${classLabel(k)}: ${v}`).join(", ") || "—"],
          ["Notes", s.notes ?? "—"],
        ]}
      />
      <p>
        <Link to={`/detections?survey=${s.id}`}>Detections</Link> ·{" "}
        <Link to={`/upload?survey=${s.id}`}>Upload images to this survey</Link>
      </p>
      <h2>Images</h2>
      {images.error && <ErrorBox error={images.error} onRetry={images.reload} />}
      {images.data && images.data.items.length === 0 && <Empty>No images in this survey yet.</Empty>}
      {images.data && images.data.items.length > 0 && (
        <table>
          <thead>
            <tr>
              <th scope="col">Image</th>
              <th scope="col">Status</th>
              <th scope="col">Location</th>
              <th scope="col">Captured</th>
            </tr>
          </thead>
          <tbody>
            {images.data.items.map((img) => (
              <tr key={img.id}>
                <td>
                  <a href={img.file_url} target="_blank" rel="noreferrer">
                    {img.original_filename ?? `#${img.id}`}
                  </a>
                </td>
                <td>{img.status}</td>
                <td>{describeLocation(img.location)}</td>
                <td>{formatDate(img.captured_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
