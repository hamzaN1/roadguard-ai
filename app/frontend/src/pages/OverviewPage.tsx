import { Link } from "react-router-dom";

import { api } from "../api/client";
import { Empty, ErrorBox, Loading } from "../components/common";
import { useApi } from "../hooks";
import { CLASS_NAMES, STATUS_LABELS, STATUSES, classLabel, formatDate } from "../labels";

export function OverviewPage() {
  const { data, error, loading, reload } = useApi("overview", api.overview);
  if (loading && !data) return <Loading />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;

  const unreviewed = (data.by_status.pending ?? 0) + (data.by_status.flagged ?? 0);
  const classes = [
    ...new Set([...CLASS_NAMES, ...Object.keys(data.confirmed_by_class), ...Object.keys(data.unreviewed_by_class)]),
  ];

  return (
    <section>
      <h1>Overview</h1>
      <p className="muted">
        Model detections are suggestions. Only detections a reviewer has accepted count as
        confirmed damage reports.
      </p>
      <div className="cards">
        <article className="card">
          <h2>Images</h2>
          <p className="big">{data.images}</p>
        </article>
        <article className="card">
          <h2>Model detections</h2>
          <p className="big">{data.detections}</p>
          <p className="muted">all statuses</p>
        </article>
        <article className="card card-warn">
          <h2>Awaiting review</h2>
          <p className="big">{unreviewed}</p>
          <Link to="/review">Open review queue</Link>
        </article>
        <article className="card card-ok">
          <h2>Confirmed reports</h2>
          <p className="big">{data.confirmed_reports}</p>
          <p className="muted">accepted or reclassified by a person</p>
        </article>
      </div>

      {data.detections === 0 ? (
        <Empty>
          No detections yet. Upload road images with inference enabled once a trained model is
          configured.
        </Empty>
      ) : (
        <div className="two-col">
          <table>
            <caption>By class</caption>
            <thead>
              <tr>
                <th scope="col">Class</th>
                <th scope="col">Confirmed</th>
                <th scope="col">Unreviewed or flagged</th>
              </tr>
            </thead>
            <tbody>
              {classes.map((c) => (
                <tr key={c}>
                  <td>{classLabel(c)}</td>
                  <td>{data.confirmed_by_class[c] ?? 0}</td>
                  <td>{data.unreviewed_by_class[c] ?? 0}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table>
            <caption>By review status</caption>
            <tbody>
              {STATUSES.map((s) => (
                <tr key={s}>
                  <td>{STATUS_LABELS[s]}</td>
                  <td>{data.by_status[s] ?? 0}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <h2>Recent review activity</h2>
      {data.recent_reviews.length === 0 ? (
        <Empty>No review decisions recorded yet.</Empty>
      ) : (
        <ul className="activity">
          {data.recent_reviews.map((r) => (
            <li key={r.id}>
              <Link to={`/detections/${r.detection_id}`}>Detection #{r.detection_id}</Link>:{" "}
              {r.decision}
              {r.new_class_name ? ` → ${r.new_class_name}` : ""}
              {r.reviewer ? ` by ${r.reviewer}` : ""} · {formatDate(r.created_at)}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
