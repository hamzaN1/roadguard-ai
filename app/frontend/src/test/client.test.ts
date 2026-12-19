import { describe, expect, it, vi } from "vitest";

import { ApiError, api, queryString, setApiKey } from "../api/client";
import { mockApi } from "./fixtures";

describe("api client", () => {
  it("builds query strings without empty values", () => {
    expect(queryString({ status: "", limit: 25, survey_id: null, sort: "confidence" })).toBe(
      "?limit=25&sort=confidence",
    );
    expect(queryString({})).toBe("");
  });

  it("raises ApiError with the server's message", async () => {
    mockApi({
      "GET /detections/1": new Response(JSON.stringify({ detail: "Detection not found" }), { status: 404 }),
      "POST /detections/1/reviews": new Response(
        JSON.stringify({ detail: [{ msg: "new_class_name is required" }] }),
        { status: 422 },
      ),
    });
    await expect(api.detection(1)).rejects.toEqual(new ApiError(404, "Detection not found"));
    await expect(api.review(1, { decision: "reclassify" })).rejects.toThrow("new_class_name is required");
  });

  it("sends the API key when one is set and explains network failures", async () => {
    const fetchMock = mockApi({ "GET /stats/overview": { images: 0 } });
    setApiKey("k1");
    await api.overview();
    const headers = new Headers(fetchMock.mock.calls[0]?.[1]?.headers);
    expect(headers.get("X-API-Key")).toBe("k1");

    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(api.overview()).rejects.toThrow("Cannot reach the API");
  });
});
