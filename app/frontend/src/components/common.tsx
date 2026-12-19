import type { ReactNode } from "react";

import type { Box, ReviewStatus } from "../api/types";
import { STATUS_LABELS } from "../labels";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <p className="muted" role="status" aria-live="polite">
      {label}
    </p>
  );
}

export function ErrorBox({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  return (
    <div className="error" role="alert">
      <strong>Something went wrong.</strong> {error.message}
      {onRetry && (
        <button type="button" className="link" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

export function StatusBadge({ status }: { status: ReviewStatus }) {
  return <span className={`badge badge-${status}`}>{STATUS_LABELS[status]}</span>;
}

export function Pagination({
  total,
  limit,
  offset,
  onChange,
}: {
  total: number;
  limit: number;
  offset: number;
  onChange: (offset: number) => void;
}) {
  if (total <= limit) return null;
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.ceil(total / limit);
  return (
    <nav className="pagination" aria-label="Pagination">
      <button type="button" disabled={offset === 0} onClick={() => onChange(offset - limit)}>
        Previous
      </button>
      <span>
        Page {page} of {pages} ({total} total)
      </span>
      <button
        type="button"
        disabled={offset + limit >= total}
        onClick={() => onChange(offset + limit)}
      >
        Next
      </button>
    </nav>
  );
}

export interface OverlayBox extends Box {
  id: number;
  label: string;
  highlight?: boolean;
}

/** The source image with detection boxes drawn in image-pixel coordinates. */
export function AnnotatedImage({
  src,
  width,
  height,
  boxes,
  alt,
}: {
  src: string;
  width: number;
  height: number;
  boxes: OverlayBox[];
  alt: string;
}) {
  return (
    <figure className="annotated">
      <div className="annotated-frame">
        <img src={src} alt={alt} />
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
          {boxes.map((b) => (
            <g key={b.id} className={b.highlight ? "box box-active" : "box"}>
              <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} />
              <text x={b.x1 + 4} y={Math.max(b.y1 - 6, 14)}>
                {b.label}
              </text>
            </g>
          ))}
        </svg>
      </div>
      <figcaption className="muted">
        {boxes.length} detection{boxes.length === 1 ? "" : "s"} drawn. Scores are raw detector
        confidence, not probabilities.
      </figcaption>
    </figure>
  );
}

export function KeyValue({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([key, value]) => (
        <div key={key}>
          <dt>{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
