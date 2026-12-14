import { useState } from "react";
import { api } from "../api.js";
import { ErrorNote, Field } from "../ui.jsx";

// A failed Google sign-in comes back as /?login_error=...; show it once, then tidy the URL.
function takeLoginError() {
  const q = new URLSearchParams(window.location.search);
  const msg = q.get("login_error");
  if (!msg) return null;
  q.delete("login_error");
  window.history.replaceState(null, "", window.location.pathname + (q.toString() ? `?${q}` : ""));
  return new Error(msg);
}

// Sign-in (Google, when set up, or email + password), or (on a fresh install) creating
// the first admin with the setup code from the server log.
export default function Login({ needsSetup, google, onDone }) {
  const [f, setF] = useState({ email: "", password: "", name: "", code: "" });
  const [error, setError] = useState(takeLoginError);
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.post(needsSetup ? "/api/auth/setup" : "/api/auth/login", f);
      await onDone();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="center">
      <form className="card login" onSubmit={submit}>
        <div className="brand">
          Proximal
          <span>benchmarking</span>
        </div>
        <p className="muted">
          {needsSetup
            ? "First run: create the admin account. The setup code is printed in the server log when the app starts."
            : "Sign in to run benchmarks and see results."}
        </p>
        {google && !needsSetup && (
          <>
            <a className="button primary block" href="/api/auth/google">
              Sign in with Google
            </a>
            <p className="muted small center-text">or with an email and password an admin gave you</p>
          </>
        )}
        {needsSetup && (
          <>
            <Field label="Setup code">
              <input value={f.code} onChange={set("code")} required autoFocus autoComplete="off" />
            </Field>
            <Field label="Your name">
              <input value={f.name} onChange={set("name")} autoComplete="name" />
            </Field>
          </>
        )}
        <Field label="Email">
          <input type="email" value={f.email} onChange={set("email")} required autoComplete="username" autoFocus={!needsSetup} />
        </Field>
        <Field label="Password" hint={needsSetup ? "At least 10 characters." : null}>
          <input type="password" value={f.password} onChange={set("password")} required autoComplete={needsSetup ? "new-password" : "current-password"} />
        </Field>
        <ErrorNote error={error} />
        <button className="primary" disabled={busy}>
          {needsSetup ? "Create admin account" : "Sign in"}
        </button>
      </form>
    </div>
  );
}
