import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";

import { DetectionPopup } from "../pages/MapPage";
import { DetectionDetailPage } from "../pages/DetectionDetailPage";
import { ModelPage } from "../pages/ModelPage";
import { OverviewPage } from "../pages/OverviewPage";
import { ReviewQueuePage } from "../pages/ReviewQueuePage";
import { detail, detection, mockApi, overview } from "./fixtures";

function renderAt(path: string, route: string, element: React.ReactNode) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path={route} element={element} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("Overview", () => {
  it("keeps model detections and confirmed reports apart", async () => {
    mockApi({ "GET /stats/overview": overview });
    renderAt("/", "/", <OverviewPage />);
    expect(await screen.findByText("Confirmed reports")).toBeInTheDocument();
    expect(screen.getByText("Model detections").nextSibling).toHaveTextContent("9");
    expect(screen.getByText("Confirmed reports").nextSibling).toHaveTextContent("3");
    expect(screen.getByText("Awaiting review").nextSibling).toHaveTextContent("6");
    expect(screen.getByText(/Only detections a reviewer has accepted/)).toBeInTheDocument();
  });

  it("shows an error with retry when the API fails", async () => {
    mockApi({ "GET /stats/overview": new Response(JSON.stringify({ detail: "Database unavailable" }), { status: 503 }) });
    renderAt("/", "/", <OverviewPage />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Database unavailable");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });
});

describe("Detection detail and review", () => {
  it("shows the source image, location provenance and records a decision", async () => {
    let reviewed = false;
    const posted: unknown[] = [];
    const fetchMock = mockApi({
      "GET /detections/7": () =>
        reviewed ? { ...detail, review_status: "accepted", review_events: [{ id: 1, detection_id: 7, decision: "accept", new_class_name: null, note: null, reviewer: "qa", created_at: "2026-12-19T11:00:00Z" }] } : detail,
      "GET /detections": { items: [detection], total: 1, limit: 200, offset: 0 },
      "POST /detections/7/reviews": (_url: URL, init?: RequestInit) => {
        posted.push(JSON.parse(String(init?.body)));
        reviewed = true;
        return { id: 1, detection_id: 7, decision: "accept", new_class_name: null, note: null, reviewer: "qa", created_at: "2026-12-19T11:00:00Z" };
      },
    });
    const user = userEvent.setup();
    renderAt("/detections/7", "/detections/:id", <DetectionDetailPage />);

    expect(await screen.findByRole("img", { name: /Road image 3/ })).toHaveAttribute("src", "/api/v1/images/3/file");
    expect(screen.getByText(/approximate: device GPS, ±8 m/)).toBeInTheDocument();
    expect(screen.getByText(/raw score, not a probability/)).toBeInTheDocument();

    // Reclassify without choosing a class is refused before any request.
    await user.click(screen.getByRole("radio", { name: /Reclassify/ }));
    await user.click(screen.getByRole("button", { name: "Save decision" }));
    expect(posted).toHaveLength(0);

    await user.click(screen.getByRole("radio", { name: /Accept/ }));
    await user.type(screen.getByLabelText(/Reviewer/), "qa");
    await user.click(screen.getByRole("button", { name: "Save decision" }));
    await waitFor(() => expect(screen.getAllByText("Confirmed").length).toBeGreaterThan(0));
    expect(posted).toEqual([{ decision: "accept", new_class_name: null, note: null, reviewer: "qa" }]);
    expect(screen.getByText(/by qa/)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalled();
  });
});

describe("Review queue", () => {
  it("says so when there is nothing to review", async () => {
    mockApi({ "GET /detections": { items: [], total: 0, limit: 20, offset: 0 } });
    renderAt("/review", "/review", <ReviewQueuePage />);
    expect(await screen.findByText("Nothing to review in this queue.")).toBeInTheDocument();
  });

  it("asks for the least confident detections first", async () => {
    const fetchMock = mockApi({
      "GET /detections": { items: [detection], total: 1, limit: 20, offset: 0 },
      "GET /detections/7": detail,
    });
    renderAt("/review", "/review", <ReviewQueuePage />);
    expect(await screen.findByText(/Reviewing #7/)).toBeInTheDocument();
    const url = new URL(String(fetchMock.mock.calls[0]?.[0]), "http://test");
    expect(url.searchParams.get("sort")).toBe("confidence");
    expect(url.searchParams.get("status")).toBe("pending");
  });
});

describe("Model page", () => {
  it("explains a missing model and never invents metrics", async () => {
    mockApi({
      "GET /models": {
        active: { loaded: false, error: "No model configured (set ROADGUARD_MODEL_PATH)" },
        versions: [],
        evaluation: null,
        evaluation_source: null,
      },
    });
    renderAt("/model", "/model", <ModelPage />);
    expect(await screen.findByText(/No model loaded: No model configured/)).toBeInTheDocument();
    expect(screen.getByText(/never as live estimates/)).toBeInTheDocument();
  });
});

describe("Map popup", () => {
  it("shows provenance and uncertainty of the location", () => {
    render(
      <MemoryRouter>
        <DetectionPopup
          feature={{
            type: "Feature",
            geometry: { type: "Point", coordinates: [67.05, 24.9] },
            properties: { ...detection, location_source: "manual", location_accuracy_m: null },
          }}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText(/approximate: entered manually, accuracy unknown/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open detection #7" })).toHaveAttribute("href", "/detections/7");
  });
});
