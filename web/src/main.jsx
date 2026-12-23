import React from "react";
import { createRoot } from "react-dom/client";
import { HashRouter } from "react-router-dom";
import App from "./App.jsx";
import { isDemo } from "./api.js";
import "./styles.css";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <HashRouter>
      {isDemo && <div className="demo-banner">Sample data only. Changes last until you reload.</div>}
      <App />
    </HashRouter>
  </React.StrictMode>
);
