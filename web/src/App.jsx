import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import DataPage from "./pages/DataPage.jsx";
import MachinePage from "./pages/MachinePage.jsx";
import ResultsPage from "./pages/ResultsPage.jsx";

const NAV = [
  ["/data", "Benchmark data"],
  ["/results", "Results"],
  ["/machine", "Machine"],
];

// The app shell: side navigation and the screens. No sign-in yet (see README, "Web app").
export default function App() {
  return (
    <div className="shell">
      <aside className="side">
        <div className="brand">
          Proximal
          <span>benchmarking</span>
        </div>
        <nav>
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={to}>
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<Navigate to="/machine" replace />} />
          <Route path="/data" element={<DataPage />} />
          <Route path="/results" element={<ResultsPage />} />
          <Route path="/results/:id" element={<ResultsPage />} />
          <Route path="/machine" element={<MachinePage />} />
          <Route path="*" element={<p>Page not found.</p>} />
        </Routes>
      </main>
    </div>
  );
}
