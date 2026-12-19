import { useState, type FormEvent } from "react";

import { api } from "../api/client";
import type { Decision, Detection, ReviewEvent } from "../api/types";
import { CLASS_NAMES, classLabel } from "../labels";

const DECISIONS: { value: Decision; label: string; hint: string }[] = [
  { value: "accept", label: "Accept", hint: "This is real damage of the detected class" },
  { value: "reject", label: "Reject", hint: "Not damage, or not visible" },
  { value: "reclassify", label: "Reclassify", hint: "Real damage, but a different class" },
  { value: "flag", label: "Flag", hint: "Unsure; needs further review" },
];

/** Records a human review decision for one detection. */
export function ReviewPanel({
  detection,
  onReviewed,
}: {
  detection: Detection;
  onReviewed: (event: ReviewEvent) => void;
}) {
  const [decision, setDecision] = useState<Decision>("accept");
  const [newClass, setNewClass] = useState("");
  const [note, setNote] = useState("");
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("roadguard.reviewer") ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  const otherClasses = CLASS_NAMES.filter((c) => c !== detection.effective_class_name);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (decision === "reclassify" && !newClass) {
      setError("Choose the correct class to reclassify.");
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      if (reviewer) localStorage.setItem("roadguard.reviewer", reviewer);
      const result = await api.review(detection.id, {
        decision,
        new_class_name: decision === "reclassify" ? newClass : null,
        note: note || null,
        reviewer: reviewer || null,
      });
      setNote("");
      setNewClass("");
      onReviewed(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="review-panel" onSubmit={submit} aria-label="Review decision">
      <fieldset>
        <legend>Your decision</legend>
        {DECISIONS.map((d) => (
          <label key={d.value} className="radio">
            <input
              type="radio"
              name={`decision-${detection.id}`}
              value={d.value}
              checked={decision === d.value}
              onChange={() => setDecision(d.value)}
            />
            <span>
              <strong>{d.label}</strong> <span className="muted">{d.hint}</span>
            </span>
          </label>
        ))}
      </fieldset>
      {decision === "reclassify" && (
        <label>
          Correct class
          <select value={newClass} onChange={(e) => setNewClass(e.target.value)} required>
            <option value="">Choose…</option>
            {otherClasses.map((c) => (
              <option key={c} value={c}>
                {classLabel(c)}
              </option>
            ))}
          </select>
        </label>
      )}
      <label>
        Note (optional)
        <textarea value={note} maxLength={2000} rows={2} onChange={(e) => setNote(e.target.value)} />
      </label>
      <label>
        Reviewer (optional)
        <input value={reviewer} maxLength={100} onChange={(e) => setReviewer(e.target.value)} />
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" className="primary" disabled={busy}>
        {busy ? "Saving…" : "Save decision"}
      </button>
    </form>
  );
}
