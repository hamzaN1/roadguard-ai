import { api } from "../api/client";
import { Empty, ErrorBox, KeyValue, Loading } from "../components/common";
import { useApi } from "../hooks";
import { formatDate } from "../labels";

function renderValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(4);
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function ModelPage() {
  const { data, error, loading, reload } = useApi("models", api.models);
  if (loading && !data) return <Loading />;
  if (error) return <ErrorBox error={error} onRetry={reload} />;
  if (!data) return null;
  const active = data.active;

  return (
    <section>
      <h1>Model and evaluation</h1>
      <h2>Active model</h2>
      {active.loaded ? (
        <KeyValue
          items={[
            ["Name", active.name ?? "—"],
            ["Weights SHA-256", active.sha256 ?? "—"],
          ]}
        />
      ) : (
        <p className="notice" role="status">
          No model loaded: {active.error ?? "unknown reason"}
        </p>
      )}

      <h2>Measured evaluation</h2>
      {data.evaluation ? (
        <>
          <p className="muted">From the saved evaluation artifact {data.evaluation_source}.</p>
          <KeyValue items={Object.entries(data.evaluation).map(([k, v]) => [k, renderValue(v)])} />
        </>
      ) : (
        <Empty>
          No saved evaluation summary is configured. Metrics appear here only from a saved
          evaluation artifact, never as live estimates.
        </Empty>
      )}

      <h2>Model versions that produced detections</h2>
      {data.versions.length === 0 ? (
        <Empty>None yet.</Empty>
      ) : (
        <table>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Artifact</th>
              <th scope="col">Classes</th>
              <th scope="col">First used</th>
            </tr>
          </thead>
          <tbody>
            {data.versions.map((v) => (
              <tr key={v.id}>
                <td>{v.name}</td>
                <td className="mono">{v.sha256 ? `${v.sha256.slice(0, 12)}…` : v.artifact_uri}</td>
                <td>{v.class_names.join(", ")}</td>
                <td>{formatDate(v.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
