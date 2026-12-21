"""Online transcription includes queue and upload latency."""
import unicodedata


def served_pass(level, limit):
    p95 = level["e2e_s"].get("p95")
    return bool(level["sent"] and level["completed"] == level["sent"] and p95 is not None and p95 <= limit)


def norm_words(s: str) -> list[str]:
    s = "".join(ch for ch in unicodedata.normalize("NFC", s) if not unicodedata.category(ch).startswith("P"))
    return s.lower().split()
