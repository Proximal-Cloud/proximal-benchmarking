import { useState } from "react";
import { api } from "../api.js";
import { useSession } from "../App.jsx";
import { Card, ErrorNote, Field, Notice } from "../ui.jsx";

// Account: change your own password (e.g. the initial one an admin gave you).
export default function AccountPage() {
  const { user } = useSession();
  const [f, setF] = useState({ current: "", new: "" });
  const [error, setError] = useState(null);
  const [done, setDone] = useState(false);
  const submit = (e) => {
    e.preventDefault();
    setError(null);
    setDone(false);
    api.post("/api/me/password", f).then(() => { setDone(true); setF({ current: "", new: "" }); }).catch(setError);
  };
  return (
    <>
      <h1>Account</h1>
      <p className="muted">{user.email} · {user.role}</p>
      {user.sso ? (
        <Notice tone="info">You sign in with Google, so this account has no password to change.</Notice>
      ) : (
      <Card title="Change password">
        <form className="grid4" onSubmit={submit}>
          <Field label="Current password"><input type="password" value={f.current} onChange={(e) => setF({ ...f, current: e.target.value })} required autoComplete="current-password" /></Field>
          <Field label="New password" hint="At least 10 characters."><input type="password" value={f.new} onChange={(e) => setF({ ...f, new: e.target.value })} required autoComplete="new-password" /></Field>
          <div><button className="primary">Change password</button></div>
        </form>
        <ErrorNote error={error} />
        {done && <Notice tone="info">Password changed.</Notice>}
      </Card>
      )}
    </>
  );
}
