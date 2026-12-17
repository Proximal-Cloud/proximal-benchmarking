"""Login and permissions (roadmap 1.1).

Two permissions matter: starting runs, and seeing the research-only datasets.
Accounts on an employee email domain (BENCH_EMPLOYEE_DOMAINS) have both by
default; an admin can grant or remove either one for any account.

Passwords are stored only as salted PBKDF2 hashes; session cookies only as SHA-256 hashes.

Google sign-in (OpenID Connect, authorization-code flow) is optional: see the
BENCH_GOOGLE_* settings in app/config.py. Accounts made by Google sign-in have
no password (pw_hash SSO_HASH, which no password can match)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

from fastapi import HTTPException, Request

from . import config, db

COOKIE = "bench_session"
OAUTH_COOKIE = "bench_oauth"          # state + nonce for one Google sign-in, 10 minutes
SSO_HASH = "!google"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")
ITERATIONS = 600_000
_fails: dict[str, list[float]] = {}     # login attempts per email, for a simple lockout
# Creating the first admin needs this code, printed once in the server log, so that
# whoever reaches a fresh install first can't just claim it.
SETUP_CODE = secrets.token_urlsafe(9)


def hash_password(pw: str) -> str:
    """A salted PBKDF2-SHA256 hash of a password, as stored in users.pw_hash
    (algorithm, iterations, salt and hash joined by '$')."""
    salt = secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${h.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    """True when a password matches a stored hash. False for anything that isn't a valid
    hash, such as the SSO_HASH of a Google sign-in account."""
    try:
        _, iters, salt, h = stored.split("$")
        got = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(got.hex(), h)
    except Exception:
        return False


def check_password_rules(pw: str):
    """Raise a 400 error unless the password has at least 10 characters."""
    if len(pw or "") < 10:
        raise HTTPException(400, "Use a password of at least 10 characters.")


def is_employee(email: str) -> bool:
    """True when the email's domain is one of the employee domains (BENCH_EMPLOYEE_DOMAINS)."""
    return email.lower().rsplit("@", 1)[-1] in config.EMPLOYEE_DOMAINS


def public(u: dict) -> dict:
    """A user row as the UI sees it, with the effective permissions."""
    admin = u["role"] == "admin"
    emp = is_employee(u["email"])

    def eff(col):
        """The effective value of one permission column: always true for an admin, else the
        explicit grant if one is set, else the employee-domain default."""
        return admin or (bool(u[col]) if u[col] is not None else emp)
    return {"id": u["id"], "email": u["email"], "name": u["name"], "role": u["role"], "active": bool(u["active"]),
            "employee": emp, "can_run": eff("can_run"), "can_view_datasets": eff("can_view_datasets"),
            "sso": u["pw_hash"] == SSO_HASH, "google_linked": bool(u.get("google_sub")),
            "grants": {"can_run": u["can_run"], "can_view_datasets": u["can_view_datasets"]}}


def create_user(email: str, password: str | None, name: str = "", role: str = "user", google_sub: str | None = None) -> dict:
    """password None = a Google sign-in account (only when Google sign-in is on). google_sub links
    the account to that Google account from the start (an account Google sign-in creates)."""
    email = (email or "").strip().lower()
    if "@" not in email or len(email) > 200:
        raise HTTPException(400, "Enter a valid email address.")
    if password is None and not google_enabled():
        raise HTTPException(400, "Give the account a password (Google sign-in isn't set up).")
    if password is not None:
        check_password_rules(password)
    if db.query_one("SELECT id FROM users WHERE email=?", (email,)):
        raise HTTPException(409, "That email already has an account.")
    db.execute("INSERT INTO users (email, name, pw_hash, google_sub, role, created) VALUES (?,?,?,?,?,?)",
          (email, (name or "").strip()[:100], SSO_HASH if password is None else hash_password(password), google_sub, role,
           db.timestamp_now()))
    return public(db.query_one("SELECT * FROM users WHERE email=?", (email,)))


def start_session(u: dict) -> tuple[str, dict]:
    """Open a session for a user row and drop expired sessions. Returns (the session token for
    the cookie, the user as the UI sees it); only the token's SHA-256 hash is stored."""
    token = secrets.token_urlsafe(32)
    db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
    db.execute("INSERT INTO sessions (token_hash, user_id, expires) VALUES (?,?,?)",
          (hashlib.sha256(token.encode()).hexdigest(), u["id"], time.time() + config.SESSION_HOURS * 3600))
    return token, public(u)


def login(email: str, password: str) -> tuple[str, dict]:
    """Sign in an active account with email and password and start its session. A wrong email
    or password gives 401; five failures for one email within five minutes give 429."""
    email = (email or "").strip().lower()
    recent = [t for t in _fails.get(email, []) if time.time() - t < 300]
    if len(recent) >= 5:
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")
    u = db.query_one("SELECT * FROM users WHERE email=? AND active=1", (email,))
    if not u or not verify_password(password or "", u["pw_hash"]):
        _fails[email] = recent + [time.time()]
        raise HTTPException(401, "Wrong email or password.")
    _fails.pop(email, None)
    return start_session(u)


# ---------------------------------------------------------------- Google sign-in

def google_enabled() -> bool:
    """True when Google sign-in is set up: the client id, the client secret and the app's public URL are all configured."""
    return bool(config.GOOGLE_CLIENT_ID and config.GOOGLE_CLIENT_SECRET and config.PUBLIC_URL)


def google_redirect_uri() -> str:
    """The callback URL Google sends the browser back to after sign-in."""
    return config.PUBLIC_URL + "/api/auth/google/callback"


def google_start() -> tuple[str, str]:
    """(URL to send the browser to, value for OAUTH_COOKIE)."""
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    params = {"client_id": config.GOOGLE_CLIENT_ID, "redirect_uri": google_redirect_uri(), "response_type": "code",
              "scope": "openid email profile", "state": state, "nonce": nonce, "prompt": "select_account"}
    if len(config.GOOGLE_DOMAINS) == 1:
        params["hd"] = config.GOOGLE_DOMAINS[0]       # only a hint to Google's account picker; checked again below
    return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}", f"{state}.{nonce}"


def _exchange_code(code: str) -> dict:
    """Trade the authorization code for tokens at Google's token endpoint."""
    body = urllib.parse.urlencode({"code": code, "client_id": config.GOOGLE_CLIENT_ID, "client_secret": config.GOOGLE_CLIENT_SECRET,
                                   "redirect_uri": google_redirect_uri(), "grant_type": "authorization_code"}).encode()
    req = urllib.request.Request(GOOGLE_TOKEN_URL, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, ValueError) as e:
        raise HTTPException(502, f"Google sign-in failed: couldn't reach Google ({type(e).__name__}).")


def google_claims(code: str, nonce: str) -> dict:
    """The verified identity from Google's ID token.

    The token comes straight from Google's token endpoint over TLS, so (OpenID Connect
    Core 3.1.3.7) TLS stands in for checking its signature; the claims are still checked."""
    idt = (_exchange_code(code) or {}).get("id_token") or ""
    try:
        seg = idt.split(".")[1]
        c = json.loads(base64.urlsafe_b64decode(seg + "=" * (-len(seg) % 4)))
    except (IndexError, ValueError):
        raise HTTPException(401, "Google sign-in failed: no valid ID token came back.")
    aud = c.get("aud")
    if (c.get("iss") not in GOOGLE_ISSUERS or config.GOOGLE_CLIENT_ID not in (aud if isinstance(aud, list) else [aud])
            or float(c.get("exp") or 0) < time.time() or not hmac.compare_digest(str(c.get("nonce") or ""), nonce)):
        raise HTTPException(401, "Google sign-in failed: the ID token didn't check out. Try again.")
    if not str(c.get("sub") or "").strip():
        raise HTTPException(401, "Google sign-in failed: the ID token names no Google account.")
    if c.get("email_verified") not in (True, "true") or "@" not in str(c.get("email") or ""):
        raise HTTPException(403, "Your Google account has no verified email address.")
    return c


def google_vouches(c: dict) -> bool:
    """True when Google is the authority for the token's email address, so the person signing in
    owns it now: a Gmail address, or a Google Workspace account (the `hd` claim). For any other
    address, a verified email only means its owner confirmed it once, perhaps long ago.
    https://developers.google.com/identity/gsi/web/guides/verify-google-id-token"""
    email = str(c.get("email") or "").strip().lower()
    return email.endswith("@gmail.com") or bool(str(c.get("hd") or "").strip())


def google_login(c: dict) -> tuple[str, dict]:
    """Sign in the account for a verified Google identity, creating it for allowed Workspace domains.

    An account is bound to one Google account, by its `sub` (Google's id for it, which never changes
    or moves to another person, unlike an email address). The first Google sign-in to an existing
    account links it, and only when Google vouches for the email (google_vouches). After that only
    the linked Google account signs in to it: another one with the same email is refused, and an
    admin can unlink the account when its owner's Google account has really changed."""
    if not db.query_one("SELECT id FROM users LIMIT 1"):
        raise HTTPException(403, "Create the admin account first, with the setup code from the server log.")
    sub, email = str(c["sub"]).strip(), c["email"].strip().lower()
    with db.transaction():          # a check and a link that two sign-ins at once can't interleave
        u = db.query_one("SELECT * FROM users WHERE google_sub=?", (sub,))
        if not u:
            u = db.query_one("SELECT * FROM users WHERE email=?", (email,))
            if u and u["google_sub"]:
                raise HTTPException(403, f"{email} is linked to a different Google account. Sign in with that one, "
                                         "or ask an admin to unlink it.")
            if u and not google_vouches(c):
                raise HTTPException(403, f"Google can't confirm you own {email} (it isn't a Gmail or Google Workspace "
                                         "address). Sign in with your password, or ask an admin.")
        if u and not u["active"]:
            raise HTTPException(403, "This account is deactivated. Ask an admin.")
        if not u:
            hd = str(c.get("hd") or "").lower()     # set only for Google Workspace accounts
            if not hd or hd not in config.GOOGLE_DOMAINS:
                raise HTTPException(403, f"{email} has no account here. Ask an admin to add it.")
            create_user(email, None, str(c.get("name") or ""), google_sub=sub)
            u = db.query_one("SELECT * FROM users WHERE email=?", (email,))
        elif not u["google_sub"]:
            db.execute("UPDATE users SET google_sub=? WHERE id=?", (sub, u["id"]))
    return start_session(u)


def logout(request: Request):
    """End the session named by the request's session cookie, if it has one."""
    token = request.cookies.get(COOKIE)
    if token:
        db.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))


def current_user(request: Request) -> dict:
    """FastAPI dependency: the signed-in user, as the UI sees it, from the session cookie.
    Raises 401 when there is no session, it has expired or the account is deactivated."""
    token = request.cookies.get(COOKIE)
    if token:
        u = db.query_one("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash=? AND s.expires>? AND u.active=1",
                   (hashlib.sha256(token.encode()).hexdigest(), time.time()))
        if u:
            return public(u)
    raise HTTPException(401, "Sign in first.")


def need(perm: str):
    """FastAPI dependency: the signed-in user must hold `perm` (can_run, can_view_datasets or admin)."""
    def dep(request: Request) -> dict:
        """The signed-in user if they hold the permission; otherwise a 403 error that says which one is missing."""
        u = current_user(request)
        ok = u["role"] == "admin" if perm == "admin" else u[perm]
        if not ok:
            raise HTTPException(403, {"can_run": "Your account can't start runs. Ask an admin for the permission.",
                                      "can_view_datasets": "Your account can't see the benchmark datasets. Ask an admin for the permission.",
                                      "admin": "Admins only."}[perm])
        return u
    return dep
