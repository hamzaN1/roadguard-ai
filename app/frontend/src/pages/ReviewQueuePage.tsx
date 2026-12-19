import { useState } from "react";
import { Link } from "react-router-dom";

import { api } from "../api/client";
import type { ReviewStatus } from "../api/types";
import { AnnotatedImage, Empty, ErrorBox, KeyValue, Loading } from "../components/common";
import { ReviewPanel } from "../components/ReviewPanel";
import { useApi } from "../hooks";
import { classLabel, describeLocation, formatScore } from "../labels";

/** Least-confident unreviewed detections first: where a person's check matters most. */
export function ReviewQueuePage() {
  const [queue, setQueue] = useState<Extract<ReviewStatus, "pending" | "flagged">>("pending");
  const [done, setDone] = useState(0);
  const list = useApi(`queue-${queue}-${done}`, () =>
    api.detections({ status: queue, sort: "confidence", limit: 20 }),
  );
  const current = list.data?.items[0];
  const image = useApi(`queue-image-${current?.id ?? "none"}`, () =>
    current ? api.detection(current.id) : Promise.resolve(undefined),
  );

  return (
    <section>
      <h1>Review queue</h1>
      <div className="tabs" role="tablist" aria-label="Queue">
        {(["pending", "flagged"] as const).map((q) => (
          <button
            key={q}
            type="button"
            role="tab"
            aria-selected={queue === q}
            className={queue === q ? "tab active" : "tab"}
            onClick={() => setQueue(q)}
          >
            {q === "pending" ? "Unreviewed" : "Flagged for further review"}
          </button>
        ))}
      </div>
      {list.loading && !list.data && <Loading />}
      {list.error && <ErrorBox error={list.error} onRetry={list.reload} />}
      {list.data && !current && <Empty>Nothing to review in this queue.</Empty>}
      {current && (
        <>
          <p className="muted">
            {list.data?.total} in this queue, lowest detector score first. Reviewing #{current.id}.
          </p>
          <div className="detail">
            {image.data ? (
              <AnnotatedImage
                src={image.data.image.file_url}
                width={image.data.image.width}
                height={image.data.image.height}
                boxes={[
                  {
                    id: current.id,
                    ...current.box,
                    label: `${current.effective_class_name} ${formatScore(current.confidence)}`,
                    highlight: true,
                  },
                ]}
                alt={`Road image for detection ${current.id}`}
              />
            ) : image.error ? (
              <ErrorBox error={image.error} onRetry={image.reload} />
            ) : (
              <Loading label="Loading image…" />
            )}
            <div>
              <KeyValue
                items={[
                  ["Detected class", classLabel(current.effective_class_name)],
                  ["Detector score", `${formatScore(current.confidence)} (raw, not a probability)`],
                  ["Location", describeLocation(current.location)],
                  ["Details", <Link key="d" to={`/detections/${current.id}`}>Open detection #{current.id}</Link>],
                ]}
              />
              <ReviewPanel
                key={current.id}
                detection={current}
                onReviewed={() => setDone((n) => n + 1)}
              />
            </div>
          </div>
        </>
      )}
      {done > 0 && <p className="muted">{done} decision{done === 1 ? "" : "s"} saved this session.</p>}
    </section>
  );
}
