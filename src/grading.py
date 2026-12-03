"""Answer parsing and grading.

Gold label: `exe_ans` (result of executing FinQA's gold program; the value FinQA's official
execution accuracy uses). Numeric answers are correct if they match the gold value within a
1% relative tolerance (min absolute 0.005), allowing the percent/decimal scale ambiguity
(0.0322 vs 3.22%) since FinQA stores percentages as fractions. Booleans: exact yes/no match.
"""
import re

ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*(.+)", re.IGNORECASE)
NUM_RE = re.compile(r"[-−]?\(?\$?\s*\d[\d,]*(?:\.\d+)?\)?\s*%?")


def extract_answer(raw):
    """Final answer string from model output: last 'ANSWER:' line; else None."""
    hits = ANSWER_RE.findall(raw or "")
    return hits[-1].strip() if hits else None


def to_number(s):
    """'$ (1,234.5)' -> -1234.5 ; '-3.2%' -> (-3.2, True). Returns (value, is_percent) or (None, False)."""
    if s is None:
        return None, False
    m = NUM_RE.search(s.replace("−", "-"))
    if not m:
        return None, False
    t = m.group(0)
    neg = t.strip().startswith("-") or ("(" in t and ")" in t)
    pct = t.strip().endswith("%")
    digits = re.sub(r"[^\d.]", "", t)
    try:
        v = float(digits)
    except ValueError:
        return None, False
    return (-v if neg else v), pct


def to_bool(s):
    if s is None:
        return None
    w = re.findall(r"[a-z]+", s.lower())
    if not w:
        return None
    if w[0] in ("yes", "true"):
        return "yes"
    if w[0] in ("no", "false"):
        return "no"
    return None


def _decimals_and_sig(s):
    t = re.sub(r"[^\d.]", "", s or "")
    dec = len(t.split(".")[1]) if "." in t else 0
    sig = len(t.replace(".", "").lstrip("0"))
    return dec, sig


def numbers_match(pred, gold, pred_str=None, rel_tol=0.01, abs_tol=1e-9):
    """Match within 1% relative tolerance, or equal after rounding gold to the number of
    decimals the model wrote (only if the model's number has >= 2 significant digits).
    Gold is also compared at x100 and /100 (percent vs fraction ambiguity)."""
    dec, sig = _decimals_and_sig(pred_str) if pred_str else (None, 0)
    for g in (gold, gold * 100, gold / 100):
        if abs(pred - g) <= max(rel_tol * abs(g), abs_tol):
            return True
        if dec is not None and sig >= 2 and abs(round(g, dec) - pred) < 10 ** (-dec) / 2 + 1e-12:
            return True
    return False


def grade(raw_output, exe_ans):
    """Returns dict(pred_str, parsed, correct). Unparseable output counts as wrong."""
    ans = extract_answer(raw_output)
    if isinstance(exe_ans, str):                       # boolean question
        b = to_bool(ans)
        return {"pred": ans, "parsed": b is not None, "correct": b == exe_ans.lower()}
    v, _ = to_number(ans)
    if v is None:
        return {"pred": ans, "parsed": False, "correct": False}
    num_str = NUM_RE.search(ans.replace("−", "-")).group(0)
    return {"pred": ans, "parsed": True, "correct": numbers_match(v, float(exe_ans), num_str)}


def _self_test():
    cases = [
        ("... ANSWER: -3.2%", -0.03219, True),
        ("ANSWER: 53%", 0.53232, True),
        ("ANSWER: 0.532", 0.53232, True),
        ("ANSWER: $ 41,932 million", 41932.20339, True),
        ("ANSWER: 7.4", 7.385, True),
        ("ANSWER: 7.6", 7.385, False),
        ("ANSWER: (134)", -134.0, True),
        ("no answer line here 380", 3.8, False),
        ("ANSWER: Yes, it did.", "yes", True),
        ("ANSWER: no", "yes", False),
        ("first ANSWER: 1\nfinal ANSWER: 2", 2.0, True),
        ("ANSWER: 0.54%", 0.00543, True),          # rounding, 2 sig digits
        ("ANSWER: 0.5%", 0.00543, False),          # 1 sig digit: too coarse
        ("ANSWER: 0", 0.003, False),
        ("ANSWER: 12.0%", 0.12032, True),
        ("ANSWER: 2.9%", 0.02899, True),
    ]
    for raw, gold, exp in cases:
        got = grade(raw, gold)["correct"]
        assert got == exp, (raw, gold, got)
    return "grading self-test passed"
