import { useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";

import { getApiKey, setApiKey } from "./api/client";
import { Empty } from "./components/common";
import { DetectionDetailPage } from "./pages/DetectionDetailPage";
import { DetectionsPage } from "./pages/DetectionsPage";
import { MapPage } from "./pages/MapPage";
import { ModelPage } from "./pages/ModelPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReviewQueuePage } from "./pages/ReviewQueuePage";
import { SurveyDetailPage, SurveysPage } from "./pages/SurveysPage";
import { UploadPage } from "./pages/UploadPage";

const NAV = [
  ["/", "Overview"],
  ["/review", "Review queue"],
  ["/detections", "Detections"],
  ["/map", "Map"],
  ["/surveys", "Surveys"],
  ["/upload", "Upload"],
  ["/model", "Model"],
] as const;

function ApiKeyField() {
  const [value, setValue] = useState(getApiKey);
  return (
    <label className="api-key">
      API key
      <input
        type="password"
        value={value}
        autoComplete="off"
        placeholder="only if the server requires one"
        onChange={(e) => {
          setValue(e.target.value);
          setApiKey(e.target.value);
        }}
      />
    </label>
  );
}

export function App() {
  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header>
        <span className="brand">RoadGuard AI</span>
        <nav aria-label="Main">
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"}>
              {label}
            </NavLink>
          ))}
        </nav>
        <ApiKeyField />
      </header>
      <main id="main">
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/review" element={<ReviewQueuePage />} />
          <Route path="/detections" element={<DetectionsPage />} />
          <Route path="/detections/:id" element={<DetectionDetailPage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/surveys" element={<SurveysPage />} />
          <Route path="/surveys/:id" element={<SurveyDetailPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/model" element={<ModelPage />} />
          <Route path="*" element={<Empty>Page not found.</Empty>} />
        </Routes>
      </main>
      <footer className="muted">
        Detections are model suggestions until a person reviews them. Not an engineering
        assessment of road condition or severity.
      </footer>
    </div>
  );
}
