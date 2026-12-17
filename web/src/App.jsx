import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api.js";
import { Loading } from "./ui.jsx";
import Login from "./pages/Login.jsx";
import RunPage from "./pages/RunPage.jsx";
import RunStatus from "./pages/RunStatus.jsx";
import DataPage from "./pages/DataPage.jsx";
import ResultsPage from "./pages/ResultsPage.jsx";
import DetailPage from "./pages/DetailPage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";
import ComparePage from "./pages/ComparePage.jsx";
import MachinePage from "./pages/MachinePage.jsx";
import UsersPage from "./pages/UsersPage.jsx";
import AccountPage from "./pages/AccountPage.jsx";

const Session = createContext(null);
export const useSession = () => useContext(Session);

const NAV = [
  ["/", "Run"],
  ["/data", "Benchmark data"],
  ["/results", "Results"],
  ["/history", "Run history"],
  ["/machine", "Machine"],
];

export default function App() {
  const [state, setState] = useState(null);
  const refresh = useCallback(() => api.get("/api/state").then(setState), []);
  useEffect(() => {
    refresh();
  }, [refresh]);

  if (!state) return <div className="center"><Loading /></div>;
  if (!state.user) return <Login needsSetup={state.needs_setup} google={state.google} onDone={refresh} />;
  const user = state.user;
  const logout = () => api.post("/api/auth/logout").then(refresh);

  return (
    <Session.Provider value={{ user, refresh, google: state.google }}>
      <div className="shell">
        <aside className="side">
          <div className="brand">
            Proximal
            <span>benchmarking</span>
          </div>
          <nav>
            {NAV.map(([to, label]) => (
              <NavLink key={to} to={to} end={to === "/"}>
                {label}
              </NavLink>
            ))}
            {user.role === "admin" && <NavLink to="/users">Users</NavLink>}
          </nav>
          <div className="who">
            <div title={user.email}>{user.name || user.email}</div>
            <div className="muted small">
              {user.role === "admin" ? "admin" : [user.can_run && "can run", user.can_view_datasets && "datasets"].filter(Boolean).join(" · ") || "view only"}
            </div>
            <NavLink to="/account" className="plain">Account</NavLink>
            {" · "}
            <button className="link" onClick={logout}>
              Sign out
            </button>
          </div>
        </aside>
        <main className="main">
          <Routes>
            <Route path="/" element={<RunPage />} />
            <Route path="/runs/:id" element={<RunStatus />} />
            <Route path="/data" element={<DataPage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="/results/:id" element={<ResultsPage />} />
            <Route path="/detail/:id" element={<DetailPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/compare/:a/:b" element={<ComparePage />} />
            <Route path="/machine" element={<MachinePage />} />
            <Route path="/users" element={<UsersPage />} />
            <Route path="/account" element={<AccountPage />} />
            <Route path="*" element={<p>Page not found.</p>} />
          </Routes>
        </main>
      </div>
    </Session.Provider>
  );
}
