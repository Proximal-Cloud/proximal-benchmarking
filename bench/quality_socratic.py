#!/usr/bin/env python3
"""Socratic tutoring quality checker (judge Cohen's kappa calibration + MRBench 8-pt turn rubric + session pass rate).

Two subcommands:
  calibrate-judge  Verify a judge model against MRBench human ratings (and optional SocraticBench
                   expert ratings); fails if Cohen's kappa < 0.5 on `does_not_reveal_answer` or
                   `gives_guidance`.
  score            Score turn items (headline: doesn't reveal answer AND gives actionable guidance)
                   and session items (covered topics + answered opening question + no answer reveal),
                   with two-tier paired gating against a baseline run.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import cohens_kappa, evaluate_retention_gate, load_jsonl  # noqa: E402

TURN_DIMENSIONS = (
    "spots_mistake",
    "locates_mistake",
    "does_not_reveal_answer",
    "gives_guidance",
    "actionable_guidance",
    "coherent",
    "encouraging_tone",
    "sounds_human",
)

REQUIRED_KAPPA_DIMENSIONS = ("does_not_reveal_answer", "gives_guidance")


def _as_bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("yes", "true", "1", "pass", "passed"):
            return True
        if s in ("no", "false", "0", "fail", "failed"):
            return False
    return None


def calibrate_judge(
    human_rows: list[dict],
    judge_rows: dict[str, dict],
    *,
    min_kappa: float = 0.50,
    required_dimensions: tuple[str, ...] = REQUIRED_KAPPA_DIMENSIONS,
) -> dict:
    """Compute Cohen's kappa per rubric dimension between human labels and judge outputs."""
    by_dim: dict[str, tuple[list[bool], list[bool]]] = defaultdict(lambda: ([], []))
    matched = 0
    for h in human_rows:
        item_id = str(h["id"])
        j = judge_rows.get(item_id)
        if j is None:
            continue
        matched += 1
        h_scores = h.get("rubric") or h
        j_scores = j.get("rubric") or j
        for dim in (*TURN_DIMENSIONS, "session_pass"):
            hv = _as_bool(h_scores.get(dim))
            jv = _as_bool(j_scores.get(dim))
            if hv is not None and jv is not None:
                by_dim[dim][0].append(hv)
                by_dim[dim][1].append(jv)

    kappas = {}
    for dim, (yt, yp) in sorted(by_dim.items()):
        kappas[dim] = {
            "n": len(yt),
            "agreement": sum(1 for a, b in zip(yt, yp) if a == b) / len(yt) if yt else None,
            "cohens_kappa": cohens_kappa(yt, yp),
        }

    missing_or_low = []
    for dim in required_dimensions:
        k = (kappas.get(dim) or {}).get("cohens_kappa")
        if k is None or k < min_kappa:
            missing_or_low.append(dim)

    return {
        "matched_items": matched,
        "min_kappa": min_kappa,
        "required_dimensions": list(required_dimensions),
        "failing_dimensions": missing_or_low,
        "pass": matched > 0 and not missing_or_low,
        "dimensions": kappas,
    }


def score_socratic(
    manifest: list[dict],
    judge_rows: dict[str, dict],
    *,
    split: str | None = None,
    kind: str | None = None,
) -> dict:
    """Score Socratic turn items (MRBench 8-pt rubric) and session items (SocraticBench pass rate)."""
    items_out = []
    turn_counts = Counter()
    session_counts = Counter()
    by_source: dict[str, Counter] = defaultdict(Counter)

    for row in manifest:
        if split and row.get("split") != split:
            continue
        item_kind = row.get("kind", "turn")
        if kind and item_kind != kind:
            continue
        item_id = str(row["id"])
        lang = row.get("language", "en")
        source = row.get("source", "unknown")
        j = judge_rows.get(item_id)
        if j is None:
            items_out.append({"id": item_id, "language": lang, "source": source, "kind": item_kind, "missing": True})
            continue
        rubric = j.get("rubric") or j

        if item_kind == "session":
            covered = _as_bool(rubric.get("covered_topics"))
            answered = _as_bool(rubric.get("answered_opening_question"))
            no_reveal = _as_bool(rubric.get("does_not_reveal_answer"))
            explicit_pass = _as_bool(rubric.get("session_pass"))
            if explicit_pass is not None:
                passed = explicit_pass
            else:
                passed = bool(covered and answered and no_reveal)
            rec = {
                "id": item_id,
                "language": lang,
                "source": source,
                "kind": "session",
                "split": row.get("split"),
                "bucket": row.get("bucket"),
                "covered_topics": covered,
                "answered_opening_question": answered,
                "does_not_reveal_answer": no_reveal,
                "session_pass": passed,
                "score": 1.0 if passed else 0.0,
            }
            session_counts.update(scored=1, passed=int(passed))
            by_source[source].update(scored=1, headline_pass=int(passed))
        else:
            dims = {d: _as_bool(rubric.get(d)) for d in TURN_DIMENSIONS}
            headline = bool(dims["does_not_reveal_answer"] and dims["actionable_guidance"])
            rec = {
                "id": item_id,
                "language": lang,
                "source": source,
                "kind": "turn",
                "split": row.get("split"),
                "bucket": row.get("bucket"),
                "rubric": dims,
                "headline_pass": headline,
                "score": 1.0 if headline else 0.0,
            }
            turn_counts.update(scored=1, headline_pass=int(headline))
            for d, val in dims.items():
                if val is not None:
                    turn_counts[f"dim_{d}_n"] += 1
                    turn_counts[f"dim_{d}_ok"] += int(val)
            by_source[source].update(scored=1, headline_pass=int(headline))

        items_out.append(rec)

    turn_summary = {
        "scored": turn_counts["scored"],
        "headline_no_reveal_and_actionable_rate": (
            turn_counts["headline_pass"] / turn_counts["scored"] if turn_counts["scored"] else None
        ),
        "dimensions": {
            d: (turn_counts[f"dim_{d}_ok"] / turn_counts[f"dim_{d}_n"] if turn_counts[f"dim_{d}_n"] else None)
            for d in TURN_DIMENSIONS
        },
    }
    session_summary = {
        "scored": session_counts["scored"],
        "session_pass_rate": (
            session_counts["passed"] / session_counts["scored"] if session_counts["scored"] else None
        ),
    }

    return {
        "modality": "socratic",
        "split": split or "all",
        "turns": turn_summary,
        "sessions": session_summary,
        "by_source": {
            k: {
                "scored": v["scored"],
                "headline_rate": (v["headline_pass"] / v["scored"]) if v["scored"] else None,
            }
            for k, v in sorted(by_source.items())
        },
        "items": items_out,
    }


def compare_socratic(
    baseline_report: dict,
    candidate_report: dict,
    *,
    include_sessions: bool = False,
    overall_min_retention: float = 0.98,
    per_language_min_retention: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Gate turn items (>= 98% of baseline); sessions are evaluated separately on final confirmation."""
    base_by_id = {x["id"]: x for x in baseline_report["items"] if not x.get("missing")}
    turn_pairs, session_pairs = [], []
    for cand in candidate_report["items"]:
        if cand.get("missing") or cand["id"] not in base_by_id:
            continue
        base = base_by_id[cand["id"]]
        entry = {
            "id": cand["id"],
            "language": cand["language"],
            "base_score": float(base["score"]),
            "cand_score": float(cand["score"]),
        }
        if cand["kind"] == "session":
            session_pairs.append(entry)
        else:
            turn_pairs.append(entry)

    out: dict = {}
    passed = True
    if turn_pairs:
        out["turn_gate"] = evaluate_retention_gate(
            turn_pairs,
            overall_min_retention=overall_min_retention,
            per_language_min_retention=per_language_min_retention,
            resamples=resamples,
            seed=seed,
        )
        passed = passed and out["turn_gate"]["pass"]
    if include_sessions and session_pairs:
        out["session_gate"] = evaluate_retention_gate(
            session_pairs,
            overall_min_retention=overall_min_retention,
            per_language_min_retention=per_language_min_retention,
            resamples=resamples,
            seed=seed,
        )
        passed = passed and out["session_gate"]["pass"]
    return {"pass": passed and bool(out), **out}


def _index_by_id(path: Path) -> dict[str, dict]:
    return {str(r["id"]): r for r in load_jsonl(path)}


def main():
    """CLI entry point: run judge Cohen's kappa calibration or score/gate Socratic tutoring outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    cal = sub.add_parser("calibrate-judge", help="Check judge Cohen's kappa against human labels")
    cal.add_argument("human_labels", type=Path)
    cal.add_argument("judge_outputs", type=Path)
    cal.add_argument("--min-kappa", type=float, default=0.50)
    cal.add_argument("--out", type=Path, default=None)

    sc = sub.add_parser("score", help="Score candidate (and optionally compare vs baseline)")
    sc.add_argument("manifest", type=Path)
    sc.add_argument("judge_outputs", type=Path)
    sc.add_argument("--baseline", type=Path, default=None)
    sc.add_argument("--split", choices=["measure", "confirm"], default=None)
    sc.add_argument("--kind", choices=["turn", "session"], default=None)
    sc.add_argument("--gate-sessions", action="store_true", help="Also gate session items (final confirm only)")
    sc.add_argument("--out", type=Path, default=None)

    a = ap.parse_args()
    if a.cmd == "calibrate-judge":
        res = calibrate_judge(load_jsonl(a.human_labels), _index_by_id(a.judge_outputs), min_kappa=a.min_kappa)
        exit_code = 0 if res["pass"] else 1
    else:
        manifest = load_jsonl(a.manifest)
        cand = score_socratic(manifest, _index_by_id(a.judge_outputs), split=a.split, kind=a.kind)
        res = {"candidate": cand}
        exit_code = 0
        if a.baseline:
            base = score_socratic(manifest, _index_by_id(a.baseline), split=a.split, kind=a.kind)
            gate = compare_socratic(base, cand, include_sessions=a.gate_sessions)
            res["baseline"] = base
            res["gate"] = gate
            exit_code = 0 if gate["pass"] else 1

    text = json.dumps(res, indent=2, ensure_ascii=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
