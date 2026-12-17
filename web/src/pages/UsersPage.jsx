import { useState } from "react";
import { api } from "../api.js";
import { useSession } from "../App.jsx";
import { Badge, Card, ErrorNote, Field, Loading, Notice, useLoad } from "../ui.jsx";

// "default" follows the email domain; "yes"/"no" is an explicit grant by an admin.
function Grant({ user, col, onChange }) {
  const v = user.grants[col];
  return (
    <select value={v == null ? "default" : v ? "yes" : "no"} disabled={user.role === "admin"} onChange={(e) => onChange({ [col]: e.target.value === "default" ? null : e.target.value === "yes" })}>
      <option value="default">default ({user.employee ? "yes" : "no"})</option>
      <option value="yes">yes</option>
      <option value="no">no</option>
    </select>
  );
}

// Admin: accounts, and who may start runs or see the research-only datasets.
export default function UsersPage() {
  const { user: me, google } = useSession();
  const users = useLoad("/api/users");
  const [error, setError] = useState(null);
  const [f, setF] = useState({ email: "", name: "", password: "", role: "user" });
  if (users.error) return <ErrorNote error={users.error} />;
  if (!users.data) return <Loading />;
  const domains = users.data.employee_domains;
  const patch = (id, body) => api.patch(`/api/users/${id}`, body).then(users.reload).catch(setError);
  const add = (e) => {
    e.preventDefault();
    setError(null);
    api.post("/api/users", f).then(() => { setF({ email: "", name: "", password: "", role: "user" }); users.reload(); }).catch(setError);
  };
  const resetPassword = (u) => {
    const password = window.prompt(`New password for ${u.email} (at least 10 characters). They will be signed out.`);
    if (password) patch(u.id, { password });
  };

  return (
    <>
      <h1>Users</h1>
      <Notice>
        {domains.length
          ? `Accounts on ${domains.map((d) => "@" + d).join(", ")} can start runs and see the datasets by default. Grant either permission to anyone else below.`
          : "No employee email domain is configured (BENCH_EMPLOYEE_DOMAINS), so nobody gets permissions by default: grant them per account below."}
      </Notice>
      <ErrorNote error={error} />
      <Card>
        <table>
          <thead><tr><th>Email</th><th>Name</th><th>Role</th><th>Can start runs</th><th>Can see datasets</th><th></th></tr></thead>
          <tbody>
            {users.data.users.map((u) => (
              <tr key={u.id} className={u.active ? "" : "muted"}>
                <td>{u.email} {u.employee && <Badge tone="info">employee</Badge>} {u.sso && <Badge title="Signs in with Google; no password">Google</Badge>} {u.google_linked && <Badge title="Linked to one Google account; only that account can sign in with Google">Google linked</Badge>} {!u.active && <Badge>deactivated</Badge>}</td>
                <td>{u.name}</td>
                <td>
                  <select value={u.role} disabled={u.id === me.id} onChange={(e) => patch(u.id, { role: e.target.value })}>
                    <option value="user">user</option>
                    <option value="admin">admin</option>
                  </select>
                </td>
                <td><Grant user={u} col="can_run" onChange={(b) => patch(u.id, b)} /></td>
                <td><Grant user={u} col="can_view_datasets" onChange={(b) => patch(u.id, b)} /></td>
                <td className="nowrap">
                  <button className="link" onClick={() => resetPassword(u)}>reset password</button>{" "}
                  {u.google_linked && (
                    <button className="link" title="Use when the person's Google account has changed: the next Google sign-in with this email links again" onClick={() => patch(u.id, { google_unlink: true })}>
                      unlink Google
                    </button>
                  )}{" "}
                  {u.id !== me.id && <button className="link" onClick={() => patch(u.id, { active: !u.active })}>{u.active ? "deactivate" : "reactivate"}</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <Card title="Add an account">
        <form className="grid4" onSubmit={add}>
          <Field label="Email"><input type="email" value={f.email} onChange={(e) => setF({ ...f, email: e.target.value })} required autoComplete="off" /></Field>
          <Field label="Name"><input value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} autoComplete="off" /></Field>
          <Field label="Initial password" hint={google ? "Leave blank for someone who signs in with Google." : "At least 10 characters; share it privately."}><input type="password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} required={!google} autoComplete="new-password" /></Field>
          <Field label="Role">
            <select value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}>
              <option value="user">user</option>
              <option value="admin">admin</option>
            </select>
          </Field>
          <div><button className="primary">Add account</button></div>
        </form>
      </Card>
    </>
  );
}
