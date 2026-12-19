import { useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api } from "../api/client";
import type { UploadResult } from "../api/types";
import { useApi } from "../hooks";
import { classLabel, formatScore } from "../labels";

export function UploadPage() {
  const [params] = useSearchParams();
  const surveys = useApi("upload-surveys", () => api.surveys(200, 0));
  const models = useApi("upload-models", api.models);
  const [surveyId, setSurveyId] = useState(params.get("survey") ?? "");
  const [file, setFile] = useState<File | null>(null);
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [accuracy, setAccuracy] = useState("");
  const [source, setSource] = useState("gps");
  const [capturedAt, setCapturedAt] = useState("");
  const [infer, setInfer] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [result, setResult] = useState<UploadResult>();

  const modelLoaded = models.data?.active.loaded ?? false;

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file) return;
    if ((latitude === "") !== (longitude === "")) {
      setError("Enter both latitude and longitude, or neither.");
      return;
    }
    const form = new FormData();
    form.set("file", file);
    if (surveyId) form.set("survey_id", surveyId);
    if (latitude !== "") {
      form.set("latitude", latitude);
      form.set("longitude", longitude);
      form.set("location_source", source);
      if (accuracy !== "") form.set("accuracy_m", accuracy);
    }
    if (capturedAt) form.set("captured_at", new Date(capturedAt).toISOString());
    setBusy(true);
    setError(undefined);
    setResult(undefined);
    try {
      setResult(await api.uploadImage(form, infer && modelLoaded));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h1>Upload road image</h1>
      {models.data && !modelLoaded && (
        <p className="notice" role="status">
          No detection model is loaded ({models.data.active.error ?? "unknown reason"}). Images can
          be stored now and processed once a trained model is configured.
        </p>
      )}
      <form className="stack" onSubmit={submit}>
        <label>
          Image (JPEG or PNG)
          <input
            type="file"
            accept="image/jpeg,image/png"
            required
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </label>
        <label>
          Survey
          <select value={surveyId} onChange={(e) => setSurveyId(e.target.value)}>
            <option value="">None</option>
            {surveys.data?.items.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
        <fieldset>
          <legend>Location (optional, WGS 84)</legend>
          <label>
            Latitude
            <input type="number" step="any" min={-90} max={90} value={latitude} onChange={(e) => setLatitude(e.target.value)} />
          </label>
          <label>
            Longitude
            <input type="number" step="any" min={-180} max={180} value={longitude} onChange={(e) => setLongitude(e.target.value)} />
          </label>
          <label>
            Accuracy (m)
            <input type="number" step="any" min={0} value={accuracy} onChange={(e) => setAccuracy(e.target.value)} />
          </label>
          <label>
            Source
            <select value={source} onChange={(e) => setSource(e.target.value)}>
              <option value="gps">Device GPS</option>
              <option value="exif">Photo EXIF</option>
              <option value="manual">Entered manually</option>
              <option value="unknown">Unknown</option>
            </select>
          </label>
        </fieldset>
        <label>
          Captured at
          <input type="datetime-local" value={capturedAt} onChange={(e) => setCapturedAt(e.target.value)} />
        </label>
        <label className="radio">
          <input
            type="checkbox"
            checked={infer && modelLoaded}
            disabled={!modelLoaded}
            onChange={(e) => setInfer(e.target.checked)}
          />
          Run damage detection after upload
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="primary" disabled={busy || !file}>
          {busy ? "Uploading…" : "Upload"}
        </button>
      </form>
      {result && (
        <div className="notice" role="status">
          Stored image #{result.image.id}.{" "}
          {result.inference === "completed"
            ? `${result.detections.length} detection(s), all awaiting review.`
            : "Detection was not run."}
          <ul>
            {result.detections.map((d) => (
              <li key={d.id}>
                <Link to={`/detections/${d.id}`}>
                  #{d.id} {classLabel(d.class_name)} (score {formatScore(d.confidence)})
                </Link>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
