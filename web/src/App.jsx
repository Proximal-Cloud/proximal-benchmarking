import { useEffect } from "react";
import { NavLink, Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import proximalIcon from "./proximal-icon.png";
import HistoryPage from "./pages/HistoryPage.jsx";
import ResultsPage from "./pages/ResultsPage.jsx";
import MachinePage from "./pages/MachinePage.jsx";
import DataPage from "./pages/DataPage.jsx";

function Detail({ redirect }) {
  const { id } = useParams();
  return redirect ? (
    <Navigate replace to={"/results/" + encodeURIComponent(id)} />
  ) : (
    <ResultsPage key={id} id={id} />
  );
}

export default function App() {
  const { pathname, search } = useLocation();
  const params = new URLSearchParams(search);
  const page = params.get("page");
  const group = params.get("group");
  const comparing = params.has("compare");
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname, page, comparing, group]);
  return (
    <>
      <a
        className="skip"
        href="#content"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("content").focus();
        }}
      >
        Skip to content
      </a>
      <header>
        <nav aria-label="Benchmark dashboard">
          <div className="brand">
            <img src={proximalIcon} alt="" width="34" height="34" />
            <strong>Proximal</strong> benchmarking
          </div>
          <NavLink to="/results">Run results</NavLink>
          <NavLink to="/data">Benchmark data</NavLink>
          <NavLink to="/machine">Machines</NavLink>
        </nav>
      </header>
      <main id="content" tabIndex={-1}>
        <Routes>
          <Route path="/results" element={<HistoryPage />} />
          <Route path="/results/:id" element={<Detail />} />
          <Route path="/detail/:id" element={<Detail redirect />} />
          <Route path="/data" element={<DataPage />} />
          <Route path="/machine" element={<MachinePage />} />
          <Route path="*" element={<Navigate replace to="/results" />} />
        </Routes>
      </main>
    </>
  );
}
