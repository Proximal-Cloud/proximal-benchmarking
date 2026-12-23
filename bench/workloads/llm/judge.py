"""Score tutor replies with a judge model (roadmap 1.2).

For each test conversation the tutor model writes the next reply, then a judge model
scores that reply against the rubric in config/judge.yaml. The result file holds the
run's score (0-1), the mean per criterion and a few sample replies with their scores.

    python -m bench.workloads.llm.judge --target gemma31b-w4 --out results/<run>/tutor_judge_gemma31b-w4.json

The tutor's address and model name come from config/llm_targets.yaml for that target, and the
test conversations from $INPUTS/<conversations in config/judge.yaml>; each has a flag to override.

The judge is any OpenAI-compatible server: set JUDGE_BASE_URL and JUDGE_MODEL (and
JUDGE_API_KEY if it needs one) in the environment. Keys are never taken from the
command line. The rubric in config/judge.yaml is a draft until the team defines it.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.core.config import CONFIG_DIR, load_yaml
from bench.evidence.records import digest, file_sha256, run_record, write_result
from bench.workloads.llm.socraticbench import load_dialogues

N_SAMPLES = 8


def load_rubric(name: str = "judge.yaml") -> dict:
    """The rubric from config/: its criteria, the scoring scale and the judge settings."""
    rubric = load_yaml(name)
    keys = [c["key"] for c in rubric.get("criteria") or []]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"{name}: criteria need unique keys")
    scale = rubric.get("scale") or {}
    if not scale.get("max", 0) > scale.get("min", 0):
        raise ValueError(f"{name}: scale.max must be above scale.min")
    rubric["sha256"] = hashlib.sha256((CONFIG_DIR / name).read_bytes()).hexdigest()
    return rubric


def load_conversations(path: Path, limit: int | None = None) -> list[dict]:
    """Test conversations from a JSONL file. Each must end on a student message."""
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            raise ValueError(f"{path.name} line {n}: a conversation must end on a student (user) message")
        rows.append({"id": str(row.get("id") or f"c{n:04d}"), "messages": messages})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: conversation ids must be unique")
    return rows[:limit] if limit else rows


def chat(base_url: str, model: str, messages: list[dict], max_tokens: int, api_key: str | None = None,
         temperature: float = 0.0, timeout: float = 300.0, *, call) -> str:
    """One chat completion from an OpenAI-compatible server; returns the reply text."""
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    call["t_start"] = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        call.update(ok=True, prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
        if type(usage.get("cost_usd")) in (int, float):
            call.update(cost_usd=usage["cost_usd"], cost_source="reported")
        return text
    finally:
        call["t_end"] = time.time()


def judge_messages(rubric: dict, conversation: list[dict], reply: str) -> list[dict]:
    """The prompt the judge sees: the rubric, the conversation and the tutor reply to score."""
    scale = rubric["scale"]
    criteria = "\n".join(f"- {c['key']}: {c['description']}" for c in rubric["criteria"])
    keys = ", ".join(f'"{c["key"]}": <{scale["min"]}-{scale["max"]}>' for c in rubric["criteria"])
    system = (
        "You grade one reply from an AI tutor to a school student. Score the reply on each criterion "
        f"from {scale['min']} (fails it) to {scale['max']} (fully meets it).\n\nCriteria:\n{criteria}\n\n"
        f'Answer with one JSON object and nothing else: {{"scores": {{{keys}}}, "reason": "<one sentence>"}}'
    )
    turns = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in conversation if m.get("role") != "system")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Conversation so far:\n\n{turns}\n\nTutor reply to grade:\n\n{reply}"}]


def parse_scores(text: str, rubric: dict) -> dict | None:
    """The judge's scores from its answer, or None when the answer is not a complete, in-range set."""
    scale = rubric["scale"]
    for match in re.finditer(r"\{", text or ""):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[match.start():])
        except ValueError:
            continue
        scores = obj.get("scores") if isinstance(obj, dict) else None
        if not isinstance(scores, dict):
            continue
        out = {}
        for c in rubric["criteria"]:
            v = scores.get(c["key"])
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not scale["min"] <= v <= scale["max"]:
                break
            out[c["key"]] = float(v)
        else:
            return {"scores": out, "reason": str(obj.get("reason") or "")[:500]}
    return None


def normalized(scores: dict, rubric: dict) -> float:
    """One reply's score on a 0-1 scale: the mean over the criteria, rescaled from the rubric's scale."""
    scale = rubric["scale"]
    mean = sum(scores.values()) / len(scores)
    return (mean - scale["min"]) / (scale["max"] - scale["min"])


def aggregate(rows: list[dict], rubric: dict) -> dict:
    """The run's numbers from the per-conversation rows: overall score, mean per criterion and counts."""
    scored = [r for r in rows if r.get("scores")]
    out = {"conversations": len(rows), "scored": len(scored), "failed": len(rows) - len(scored), "score": None, "criteria": {}}
    if scored:
        out["score"] = sum(normalized(r["scores"], rubric) for r in scored) / len(scored)
        out["criteria"] = {c["key"]: sum(r["scores"][c["key"]] for r in scored) / len(scored) for c in rubric["criteria"]}
    return out


CALL_ERRORS = (urllib.error.URLError, OSError, KeyError, IndexError, ValueError)


def generate(conv, tutor, call):
    try:
        return {"id": conv["id"], "reply": chat(tutor["base_url"], tutor["model"], conv["messages"],
                                                tutor["max_tokens"], tutor.get("api_key"), call=call)}
    except CALL_ERRORS as e:
        return {"id": conv["id"], "error": f"tutor: {type(e).__name__}"}


def grade(conv, result, rubric, judge, call):
    row = {"id": conv["id"], "input": conv["messages"][-1]["content"][:600]}
    if "error" in result:
        return {**row, "error": result["error"]}
    reply = result["reply"]
    row["output"] = reply[:1500]
    try:
        answer = chat(judge["base_url"], judge["model"], judge_messages(rubric, conv["messages"], reply),
                      judge["max_tokens"], judge.get("api_key"), judge.get("temperature", 0.0), call=call)
    except CALL_ERRORS as e:
        return {**row, "error": f"judge: {type(e).__name__}"}
    parsed = parse_scores(answer, rubric)
    if parsed is None:
        row["error"] = "the judge's answer had no complete set of in-range scores"
        return row
    row.update(scores=parsed["scores"], reason=parsed["reason"], score=normalized(parsed["scores"], rubric))
    return row


def main() -> int:
    """Command line entry: score every conversation and write the result file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="name of the tutor model being scored (used in the result)")
    ap.add_argument("--tutor-base-url", default=None, help="default: the target's base_url in config/llm_targets.yaml")
    ap.add_argument("--tutor-model", default=None, help="default: the target's model in config/llm_targets.yaml")
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--conversations", type=Path,
                        help="JSONL of test conversations (default: $INPUTS/<conversations in the rubric file>)")
    inputs.add_argument("--socraticbench", type=Path, help="score next replies from SocraticBench human-eval JSON")
    ap.add_argument("--rubric", default="judge.yaml", help="rubric file in config/")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N conversations")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--save-replies", type=Path, help="new private file for approved evaluation outputs")
    mode.add_argument("--regrade", type=Path, help="grade saved replies without contacting the tutor")
    ap.add_argument("--judge-cost-usd", type=float, help="known judge cost for this invocation")
    a = ap.parse_args()
    if (a.regrade or a.save_replies) and Path(a.out).exists():
        ap.error("choose a new output for each grade")
    if a.save_replies and a.save_replies.resolve() == Path(a.out).resolve():
        ap.error("keep private replies separate from scores")
    if a.judge_cost_usd is not None and a.judge_cost_usd < 0:
        ap.error("judge cost cannot be negative")

    judge_url, judge_model = os.environ.get("JUDGE_BASE_URL"), os.environ.get("JUDGE_MODEL")
    if not judge_url or not judge_model:
        sys.exit("set JUDGE_BASE_URL and JUDGE_MODEL for the judge model (see config/judge.yaml)")
    rubric = load_rubric(a.rubric)
    if not (a.conversations or a.socraticbench):
        if not os.environ.get("INPUTS"):
            sys.exit("pass --conversations, or set INPUTS (source scripts/env.sh)")
        a.conversations = Path(os.environ["INPUTS"]) / rubric.get("conversations", "tutor_judge/conversations.jsonl")
    source = a.socraticbench or a.conversations
    if not source.is_file():
        sys.exit(f"no test conversations at {source} (see config/judge.yaml for the format)")
    if not a.regrade and (not a.tutor_base_url or not a.tutor_model):
        target = (load_yaml("llm_targets.yaml").get("models") or {}).get(a.target)
        if not target:
            sys.exit(f"{a.target!r} is not in config/llm_targets.yaml: pass --tutor-base-url and --tutor-model")
        a.tutor_base_url = a.tutor_base_url or target["base_url"]
        a.tutor_model = a.tutor_model or target.get("model", a.target)
    if a.socraticbench:
        conversations = [prompt for dialogue in load_dialogues(source) for prompt in dialogue][:a.limit]
    else:
        conversations = load_conversations(source, a.limit)
    if not conversations:
        sys.exit(f"{source} has no conversations")
    settings = rubric.get("judge") or {}
    judge = {"base_url": judge_url, "model": judge_model, "max_tokens": int(settings.get("max_tokens", 300)),
             "temperature": float(settings.get("temperature", 0)), "api_key": os.environ.get("JUDGE_API_KEY")}
    identity = {"version": 1, "target": a.target, "inputs_sha256": digest(conversations)}
    run = run_record("tutor judge", {"rubric": rubric.get("sha256")}, {"conversations": len(conversations)})

    if a.socraticbench:
        run.update(input_origin=run["input_origin"] or "socraticbench", dataset_sha256=file_sha256(source))

    def calls(role):
        return [dict(session=i, role=role, ok=False) for i in range(len(conversations))]

    tutors, judges = calls("tutor"), calls("judge")
    with ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as pool:
        if a.regrade:
            artifact = json.loads(a.regrade.read_text())
            if any(artifact.get(k) != v for k, v in identity.items()):
                ap.error("saved target or conversation set differs")
            replies = artifact["replies"]
            if [r["id"] for r in replies] != [c["id"] for c in conversations]:
                ap.error("saved reply IDs differ")
        else:
            tutor = {"base_url": a.tutor_base_url, "model": a.tutor_model,
                     "max_tokens": int(rubric.get("tutor_max_tokens", 400)), "api_key": os.getenv("TUTOR_API_KEY")}
            replies = list(pool.map(lambda c, call: generate(c, tutor, call), conversations, tutors))
            artifact = {**identity, "model": a.tutor_model, "replies": replies}
            if a.save_replies:
                with os.fdopen(os.open(a.save_replies, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                    json.dump(artifact, f)
        rows = list(pool.map(lambda c, r, call: grade(c, r, rubric, judge, call), conversations, replies, judges))
    for row, call in zip(rows, judges):
        if "score" in row:
            call["score"] = row["score"]
    totals = aggregate(rows, rubric)
    errors = sorted({r["error"] for r in rows if r.get("error")})[:3]
    write_result(a.out, {
        "run": run, "requests": [c for c in tutors + judges if "t_start" in c],
        "bench": "tutor_judge", "target_name": a.target, "tutor_model": artifact["model"], "judge_model": judge_model,
        "judge_revision": os.getenv("JUDGE_REVISION"), "judge_cost_usd": a.judge_cost_usd,
        "regraded": bool(a.regrade), "replies_sha256": digest(artifact),
        "grades": [{k: r[k] for k in ("id", "scores", "score", "error") if k in r} for r in rows],
        "rubric": {k: rubric.get(k) for k in ("name", "version", "draft", "sha256")}, "scale": rubric["scale"],
        "conversations_sha256": identity["inputs_sha256"] if a.socraticbench else file_sha256(source),
        **totals, "error_samples": errors,
        "samples": [] if a.regrade or a.save_replies else [{k: r[k] for k in ("id", "input", "output", "scores", "reason", "score") if k in r}
                    for r in rows if r.get("scores")][:N_SAMPLES],
    })
    if totals["score"] is None:
        print(f"[judge] no conversation could be scored. First errors: {errors}")
        return 1
    print(f"[judge] score {totals['score']:.3f} over {totals['scored']} conversations ({totals['failed']} failed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
