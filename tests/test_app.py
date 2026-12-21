#!/usr/bin/env python3
"""Web app test, no GPU needed (~2 min): signs in, starts a demo-engine run from
the API, waits for it, then checks results, history and compare.

    python tests/test_app.py          # needs: fastapi, httpx, pyyaml, aiohttp
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="benchapp-"))
os.environ.update(DATA_ROOT=str(tmp / "data"), BENCH_RESULTS=str(tmp / "results"), BENCH_PLANS=str(tmp / "plans"),
                  BENCH_EMPLOYEE_DOMAINS="proximal.test", BENCH_MACHINE="cdac",
                  BENCH_GOOGLE_CLIENT_ID="test-client.apps.googleusercontent.com", BENCH_GOOGLE_CLIENT_SECRET="test-secret",
                  BENCH_PUBLIC_URL="http://testserver")
# What scripts/env.sh exports would point the test at the real data, model cache and index.
for key in ("TF_HOME", "HF_HOME", "VENVS", "INPUTS", "BENCH_DB"):
    os.environ.pop(key, None)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import base64  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import urllib.parse  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app import auth, main  # noqa: E402
from app import config as app_config  # noqa: E402

assert Path(tempfile.gettempdir()).resolve() in app_config.DB_PATH.resolve().parents, f"refusing to test against {app_config.DB_PATH}"

# An Intel (XPU) machine is recognised through bench/core/hardware.py's detection, like an NVIDIA one.
from bench.core import hardware
from app import machine  # noqa: E402

_saved = {name: getattr(hardware, name, None) for name in ("gpu_backend", "xpu_device_lines")}
hardware.gpu_backend = lambda: "xpu"
hardware.xpu_device_lines = lambda: ["0, Intel(R) Arc(TM) Pro B70 Graphics, 32768 MiB, 1.6.1", "1, Intel XPU, unknown, unknown"]
intel = machine.detect_gpus()
assert [(g["name"], g["backend"], g["memory_gb"], g["driver"], g["tier"]) for g in intel] == [
    ("Intel(R) Arc(TM) Pro B70 Graphics", "xpu", 32.0, "1.6.1", 0), ("Intel XPU", "xpu", None, None, 0)], intel
assert machine.check_machine()["gpu_backend"] == "xpu" and machine.check_machine()["steps"][0]["ok"]
hardware.gpu_backend = lambda: "none"
assert machine.detect_gpus() == []
for name, value in _saved.items():
    if value is None:
        delattr(hardware, name)
    else:
        setattr(hardware, name, value)


def google_signin(client, claims, state=None):
    """Go through /api/auth/google with Google's token endpoint stubbed to return `claims`.
    The Google account id (`sub`) is one per email unless the claims give their own."""
    r = client.get("/api/auth/google", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"].startswith(auth.GOOGLE_AUTH_URL)
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))
    c = {"iss": "https://accounts.google.com", "aud": os.environ["BENCH_GOOGLE_CLIENT_ID"], "exp": time.time() + 600,
         "nonce": q["nonce"], "email_verified": True, "sub": f"google-{claims['email'].lower()}", **claims}
    seg = base64.urlsafe_b64encode(json.dumps(c).encode()).decode().rstrip("=")
    auth._exchange_code = lambda code: {"id_token": f"e30.{seg}.sig"}
    r = client.get("/api/auth/google/callback", params={"code": "x", "state": state or q["state"]}, follow_redirects=False)
    assert r.status_code == 302
    return urllib.parse.parse_qs(urllib.parse.urlsplit(r.headers["location"]).query).get("login_error", [None])[0]

PLAN = {"name": "t", "machine": "cdac", "engine": "demo", "mode": "quick",
        "cells": {"socratic": ["gemma31b-w4"], "asr": ["indic-transcribe"], "ocr": ["indic-ocr"]}}


def wait(c, rid, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/runs/{rid}").json()
        if r["status"] not in ("queued", "running"):
            return r
        time.sleep(1)
    raise AssertionError(f"{rid} still {r['status']} after {timeout}s")


with TestClient(main.app) as c:
    assert c.get("/api/state").json() == {"needs_setup": True, "user": None, "google": True}
    assert c.get("/api/meta").status_code == 401
    # Google sign-in can't claim a fresh install: the first admin needs the setup code
    assert "admin account first" in google_signin(TestClient(main.app), {"email": "x@proximal.test", "hd": "proximal.test"})
    bad = {"code": "nope", "email": "admin@proximal.test", "password": "correct-horse-1"}
    assert c.post("/api/auth/setup", json=bad).status_code == 403
    assert c.post("/api/auth/setup", json={**bad, "code": auth.SETUP_CODE}).status_code == 200
    assert c.post("/api/auth/setup", json={**bad, "code": auth.SETUP_CODE}).status_code == 409

    # Google sign-in: a Workspace account on an allowed domain gets an account with the domain's permissions
    s = TestClient(main.app)
    assert google_signin(s, {"email": "Sam@proximal.test", "hd": "proximal.test", "name": "Sam"}) is None
    me = s.get("/api/state").json()["user"]
    assert me["email"] == "sam@proximal.test" and me["sso"] and me["can_run"]
    assert s.post("/api/auth/login", json={"email": "sam@proximal.test", "password": "!google"}).status_code == 401
    assert "no account" in google_signin(TestClient(main.app), {"email": "eve@gmail.com"})           # not Workspace
    assert "no account" in google_signin(TestClient(main.app), {"email": "eve@other.test", "hd": "other.test"})
    assert "Try again" in google_signin(TestClient(main.app), {"email": "sam@proximal.test", "hd": "proximal.test"}, state="forged")
    c.post("/api/users", json={"email": "partner@other.test"}).raise_for_status()               # admin adds a Google-only account
    assert google_signin(TestClient(main.app), {"email": "partner@other.test", "hd": "other.test"}) is None

    # An account is bound to one Google account (its `sub`), not to an email address
    taken = google_signin(TestClient(main.app), {"email": "sam@proximal.test", "hd": "proximal.test", "sub": "someone-else"})
    assert taken.startswith("sam@proximal.test is linked to a different Google account"), taken
    assert "names no Google account" in google_signin(TestClient(main.app), {"email": "sam@proximal.test", "hd": "proximal.test", "sub": None})
    moved = TestClient(main.app)          # Google changed the account's address: the same Google account still signs in
    assert google_signin(moved, {"email": "samuel@proximal.test", "hd": "proximal.test", "sub": "google-sam@proximal.test"}) is None
    assert moved.get("/api/state").json()["user"]["email"] == "sam@proximal.test"
    # The first Google sign-in links an existing account only when Google vouches for the address (Gmail or Workspace)
    c.post("/api/users", json={"email": "pat@example.org", "password": "pat-password-1"}).raise_for_status()
    assert "can't confirm you own pat@example.org" in google_signin(TestClient(main.app), {"email": "pat@example.org"})
    c.post("/api/users", json={"email": "kim@gmail.com"}).raise_for_status()
    assert google_signin(TestClient(main.app), {"email": "kim@gmail.com"}) is None
    assert "different Google account" in google_signin(TestClient(main.app), {"email": "kim@gmail.com", "sub": "not-kim"})
    # an admin unlinks it when the owner's Google account has really changed; the next sign-in links again
    kim = next(u for u in c.get("/api/users").json()["users"] if u["email"] == "kim@gmail.com")
    assert kim["google_linked"] and not next(u for u in c.get("/api/users").json()["users"] if u["email"] == "pat@example.org")["google_linked"]
    assert c.patch(f"/api/users/{kim['id']}", json={"google_unlink": True}).json()["google_linked"] is False
    assert google_signin(TestClient(main.app), {"email": "kim@gmail.com", "sub": "kim-new"}) is None

    # permissions: an outside account can't run or see datasets until an admin grants it
    c.post("/api/users", json={"email": "guest@example.org", "password": "guest-pass-123"}).raise_for_status()
    g = TestClient(main.app)
    assert g.post("/api/auth/login", json={"email": "guest@example.org", "password": "wrong"}).status_code == 401
    me = g.post("/api/auth/login", json={"email": "guest@example.org", "password": "guest-pass-123"}).json()
    assert not me["can_run"] and not me["can_view_datasets"]
    assert g.post("/api/runs", json={"plan": PLAN}).status_code == 403
    assert g.get("/api/data").status_code == 403
    assert g.get("/api/users").status_code == 403
    c.patch(f"/api/users/{me['id']}", json={"can_view_datasets": True}).raise_for_status()
    assert g.get("/api/data").status_code == 200
    # a rejected change changes nothing: a role change sent with a too-short password keeps the old role
    assert c.patch(f"/api/users/{me['id']}", json={"role": "admin", "password": "short"}).status_code == 400
    assert next(u for u in c.get("/api/users").json()["users"] if u["id"] == me["id"])["role"] == "user"
    assert g.get("/api/users").status_code == 403                        # still signed in, still not an admin
    assert g.get("/api/data/file", params={"path": "../../etc/passwd"}).status_code == 404

    meta = c.get("/api/meta").json()
    assert "gemma31b-w4" in meta["registry"]["models"] and meta["registry"]["workloads"]["grading"]["planned"]
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "cells": {"socratic": ["indic-ocr"]}}}).status_code == 400
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "cells": {"grading": ["gemma31b-w4"]}}}).status_code == 400
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "engine": "vllm"}}).json()["minutes"] > 20
    c.post("/api/plans", json={"plan": PLAN}).raise_for_status()
    assert (tmp / "plans" / "t.yaml").exists()

    # one app = one server: a plan naming another machine still runs (and is priced) as this one
    assert meta["this_machine"] == "cdac"
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "machine": "ryzen"}}).json()["plan"]["machine"] == "cdac"

    # compaction off: the whole session must fit the server's context
    nc = {**PLAN, "engine": "vllm", "profile": "tutor_master_plan", "compaction": False, "cells": {"socratic": ["gemma31b-w4"]}}
    err = c.post("/api/plans/check", json={"plan": nc})
    assert err.status_code == 400 and "42,600" in err.json()["detail"], err.json()
    assert c.post("/api/plans/check", json={"plan": {**nc, "serving": {"max_model_len": 49152}}}).status_code == 200
    assert c.post("/api/plans/check", json={"plan": {**nc, "compaction": True}}).status_code == 200

    # load levels as typed on the Run page, and the plan's own price, are checked with a message
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "levels": {"socratic": "2, 8,"}}}).json()["plan"]["levels"] == {"socratic": [2, 8]}
    for bad_plan in ({"levels": {"socratic": "2,x"}}, {"usd_per_gpu_hour": "abc"}, {"usd_per_gpu_hour": 0}):
        r = c.post("/api/plans/check", json={"plan": {**PLAN, **bad_plan}})
        assert r.status_code == 400 and r.json()["detail"], (bad_plan, r.status_code)

    a = c.post("/api/runs", json={"plan": PLAN}).json()
    # a price set in the UI is the one later runs use
    c.put("/api/machines/cdac", json={"label": "Lab box", "usd_per_gpu_hour": 0.4}).raise_for_status()
    b = c.post("/api/runs", json={"plan": {**PLAN, "compaction": False}}).json()
    q = c.post("/api/runs", json={"plan": PLAN}).json()
    assert c.post(f"/api/runs/{q['id']}/cancel").json()["status"] in ("cancelled", "running")
    ra, rb = wait(c, a["id"]), wait(c, b["id"])
    assert ra["status"] == "done" and rb["status"] == "done", (ra["status"], rb["status"])
    wait(c, q["id"])
    assert "Cost report" in c.get(f"/api/runs/{a['id']}/log").json()["text"]

    d = c.get(f"/api/runs/{a['id']}/detail").json()
    s = d["summary"]
    assert s["total_usd_month_at_util"] > 0 and s["usd_per_gpu_hour"] == 0.2 and s["demo"]
    soc = next(x for x in d["benchmarks"] if x["workload"] == "socratic")
    trace = soc["trace"]
    assert trace["steps"] >= trace["trajectories"] > 0
    url = f"/api/runs/{a['id']}/traces/{trace['trial']}"
    page = c.get(url).json()
    assert 0 < len(page["rows"]) <= page["page_size"]
    assert page["rows"][0]["duration_ms"] > 0
    following = c.get(url, params={"offset": page["page_size"]}).json()
    assert following["rows"] and following["rows"][0] != page["rows"][0]
    assert TestClient(main.app).get(url).status_code == 401
    assert not {"text", "content", "extensions", "model"} & page["rows"][0].keys()
    assert c.get(url + "?offset=-1").status_code == 422
    assert c.get(url.replace(a['id'], b['id'])).status_code == 404
    m = next(x for x in soc["levels"][0]["metrics"] if x["key"] == "ttft_s")
    assert all(m[k] is not None for k in ("p50", "p95", "p99", "mean", "max")) and m["p99_low_confidence"]
    assert soc["samples"] and soc["samples"][0]["output"]
    assert d["run"]["setup"]["serving"]["prefix_cache"] is True and d["run"]["steps"][-1]["state"] == "done"
    assert c.get(f"/api/runs/{a['id']}/report").status_code == 200
    db_ = c.get(f"/api/runs/{b['id']}/detail").json()
    assert db_["summary"]["usd_per_gpu_hour"] == 0.4 and db_["summary"]["machine_label"] == "Lab box"
    assert db_["run"]["setup"]["compaction"] is False and d["run"]["setup"]["compaction"] is True

    c.patch(f"/api/runs/{a['id']}", json={"is_baseline": True}).raise_for_status()
    runs = {r["id"]: r for r in c.get("/api/runs").json()["runs"]}
    assert runs[a["id"]]["is_baseline"] and runs[b["id"]]["vs_baseline"]["delta"] is None and runs[b["id"]]["vs_baseline"]["cheaper"] is None
    base_card = c.get(f"/api/runs/{b['id']}/detail").json()["baseline"]       # the Results page's "vs baseline"
    assert base_card["id"] == a["id"] and base_card["delta"] is None and "profiles" in base_card["note"]
    assert runs[a["id"]]["baseline_group"]["label"] == "gemma31b-w4 on cdac (demo)"
    cmp_ = c.get("/api/compare", params={"a": a["id"], "b": b["id"]}).json()
    cost = cmp_["rows"][0]
    assert cost["better"] is None and cost["delta"] is None and any("priced differently" in w for w in cmp_["warnings"])
    assert next(x for x in cmp_["setup"] if x["key"] == "history compaction")["changed"]

    # three repeats: the middle result is the one reported (ASR only, so it takes seconds)
    r3 = c.post("/api/runs", json={"plan": {**PLAN, "cells": {"asr": ["indic-transcribe"]}, "repeats": 3}}).json()
    assert wait(c, r3["id"])["status"] == "done"
    d3 = c.get(f"/api/runs/{r3['id']}/detail").json()
    assert len(d3["repeats"]["repeats"]) == 3 and d3["repeats"]["reported"] in ("rep1", "rep2", "rep3")

    # baselines are per model per machine: an ASR-only baseline doesn't replace the tutor one
    c.patch(f"/api/runs/{r3['id']}", json={"is_baseline": True}).raise_for_status()
    runs = {r["id"]: r for r in c.get("/api/runs").json()["runs"]}
    assert runs[a["id"]]["is_baseline"] and runs[r3["id"]]["is_baseline"] and runs[b["id"]]["vs_baseline"]["baseline"] == a["id"]
    assert any("different baseline groups" in w for w in c.get("/api/compare", params={"a": a["id"], "b": r3["id"]}).json()["warnings"])
    c.patch(f"/api/runs/{b['id']}", json={"is_baseline": True}).raise_for_status()                # replaces a in its group
    runs = {r["id"]: r for r in c.get("/api/runs").json()["runs"]}
    assert not runs[a["id"]]["is_baseline"] and runs[b["id"]]["is_baseline"] and runs[r3["id"]]["is_baseline"]
    # baseline changes at the same moment still leave one baseline per group
    from app import baselines, db
    swaps = [threading.Thread(target=baselines.set_baseline, args=(rid, True)) for rid in (a["id"], b["id"]) * 4]
    for t in swaps:
        t.start()
    for t in swaps:
        t.join()
    runs = {r["id"]: r for r in c.get("/api/runs").json()["runs"]}
    assert runs[a["id"]]["is_baseline"] + runs[b["id"]]["is_baseline"] == 1 and runs[r3["id"]]["is_baseline"]
    db.execute("UPDATE runs SET is_baseline=1 WHERE id IN (?, ?)", (a["id"], b["id"]))     # two in a group, as the old code could leave
    c.patch(f"/api/runs/{b['id']}", json={"is_baseline": True}).raise_for_status()
    runs = {r["id"]: r for r in c.get("/api/runs").json()["runs"]}
    assert not runs[a["id"]]["is_baseline"] and runs[b["id"]]["is_baseline"]

    # a plan with nothing in the cost total (ShareGPT only) still reports its middle repeat
    z = c.post("/api/runs", json={"plan": {**PLAN, "cells": {"chatbot_sharegpt": ["gemma31b-w4"]}, "repeats": 3}}).json()
    assert wait(c, z["id"])["status"] == "done"
    dz = c.get(f"/api/runs/{z['id']}/detail").json()
    assert dz["summary"]["total_usd_month_at_util"] == 0 and dz["repeats"]["reported"] == "rep2"
    # same model and machine as the tutor baseline, but its total leaves the tutor out: not compared
    listed = next(r for r in c.get("/api/runs").json()["runs"] if r["id"] == z["id"])
    assert listed["vs_baseline"]["delta"] is None and "different workloads" in listed["vs_baseline"]["note"], listed["vs_baseline"]
    assert dz["baseline"]["delta"] is None and dz["baseline"]["note"] == listed["vs_baseline"]["note"]

    # cancel a running job: it ends as cancelled and stops its steps
    rc = c.post("/api/runs", json={"plan": {**PLAN, "cells": {"socratic": ["gemma31b-w4"]}}}).json()
    for _ in range(60):
        if c.get(f"/api/runs/{rc['id']}").json()["progress"]["current"]:
            break
        time.sleep(0.5)
    # the list of runs is what the Run page shows as active, with a Cancel button per run
    listed = next(r for r in c.get("/api/runs").json()["runs"] if r["id"] == rc["id"])
    assert listed["status"] == "running" and listed["cancelling"] is False and listed["progress"]["total"]
    assert c.post(f"/api/runs/{rc['id']}/cancel").json()["cancelling"] is True
    listed = next(r for r in c.get("/api/runs").json()["runs"] if r["id"] == rc["id"])
    assert listed["status"] != "running" or listed["cancelling"] is True
    end = wait(c, rc["id"], 120)
    assert end["status"] == "cancelled", end["status"]
    assert c.get(f"/api/runs/{rc['id']}").json()["progress"]["steps"][-1]["state"] == "cancelled"

    # ---- review fixes on the Machine, Benchmark data and Results screens
    from app import config, registry, results
    step = next(x for x in c.get("/api/machine").json()["steps"] if x["key"] == "inputs")
    assert isinstance(step["ok"], bool) and step["detail"]
    assert machine._input_detail(True, False, True) == "OCR needs a page image in pages/"
    assert machine._input_detail(False, True, False).startswith("ASR needs audio/manifest.tsv; Chatbot needs")
    assert machine._input_detail(True, True, True) == str(config.INPUTS)
    pages = config.INPUTS / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    had_page = machine._has_page_image()
    (pages / "review-check.bmp").write_bytes(b"BM")              # not a type the OCR benchmark reads
    assert machine._has_page_image() is had_page
    (pages / "review-check.bmp").unlink()

    snap = config.HF_HOME / "hub" / "models--org--tiny" / "snapshots" / "sha"
    snap.mkdir(parents=True)
    (snap / "tokenizer.json").write_text("{}")
    assert registry.have_weights("org/tiny") is False            # an interrupted download: tokenizer only
    (snap / "model.safetensors").write_bytes(b"x" * 1_000_001)
    assert registry.have_weights("org/tiny") is True

    # From the review: TTS also needs its audio decoder in the cache, because runs are offline.
    hub = config.HF_HOME / "hub"

    def add_weights(repo):
        folder = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / "sha"
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(b"x" * 1_000_001)

    add_weights("bodhan-ai/indic-speak")
    tts_model = registry.load_registry()["models"]["indic-speak"]
    assert tts_model["downloaded"] is False
    assert tts_model["missing_repos"] == ["hubertsiuzdak/snac_24khz"]
    assert machine._weights_detail(tts_model) == "missing hubertsiuzdak/snac_24khz"
    add_weights("hubertsiuzdak/snac_24khz")
    tts_model = registry.load_registry()["models"]["indic-speak"]
    assert tts_model["downloaded"] is True and tts_model["missing_repos"] == []
    assert machine._weights_detail(tts_model) == "ok"
    for repo in ("bodhan-ai/indic-speak", "hubertsiuzdak/snac_24khz"):
        shutil.rmtree(hub / ("models--" + repo.replace("/", "--")))
    assert machine._weights_detail(registry.load_registry()["models"]["indic-speak"]) == "missing"

    tts = next(w for w in c.get("/api/data").json()["workloads"] if w["key"] == "tts")
    assert tts["records"] == 12 and tts["defaults"] is True and tts["samples"][0]["text"] and "--texts" in tts["note"]

    q = results._level_quality({"workers": 2, "quality": {"region_cer": 0, "reference_chars": 12, "reference_regions": 3, "matched_regions": 3}})
    assert q == {"region_cer": 0, "workers": 2, "reference_chars": 12, "reference_regions": 3, "matched_regions": 3}
    assert results._level_quality({"workers": 4, "quality": {"reference_chars": 0}}) is None

    # ---- tutor judge and TTS intelligibility in the quality table
    bad = c.post("/api/plans/check", json={"plan": {**PLAN, "judge": True, "cells": {"asr": ["indic-transcribe"]}}})
    assert bad.status_code == 400 and "tutor judge" in bad.json()["detail"], bad.json()
    assert c.post("/api/plans/check", json={"plan": {**PLAN, "judge": True}}).status_code == 200
    qdir = tmp / "quality-run"
    (qdir / "tts_intelligibility").mkdir(parents=True)
    (qdir / "tutor_judge_gemma31b-w4.json").write_text(json.dumps({
        "bench": "tutor_judge", "target_name": "gemma31b-w4", "score": 0.7, "rubric": {"draft": True},
        "samples": [{"id": "c1", "input": "why?", "output": "what do you think?", "score": 0.75}]}))
    (qdir / "tts_intelligibility" / "quality.json").write_text(json.dumps({"groups": [
        {"words": 80, "chars": 400, "word_edits": 8, "char_edits": 20}, {"words": 20, "chars": 100, "word_edits": 2, "char_edits": 5}]}))
    q = results.quality(qdir, {"tutor_judge_min": 0.8, "tts_wer_max": 0.2})
    judge = q["tutor_judge_gemma31b-w4"]
    assert judge["value"] == 0.7 and judge["below_floor"] and judge["lower_is_better"] is False and "draft rubric" in judge["label"]
    assert q["tts_wer"]["value"] == 0.1 and not q["tts_wer"]["below_floor"] and q["tts_cer"]["value"] == 0.05
    assert results.quality(qdir, {})["tutor_judge_gemma31b-w4"]["below_floor"] is False
    jb = next(b for b in results.benchmarks(qdir, 1000) if b["file"].startswith("tutor_judge_"))
    assert jb["workload"] == "socratic" and jb["quality"]["judge_score"] == 0.7 and jb["samples"][0]["score"] == 0.75
print("WEB APP TEST PASSED")
