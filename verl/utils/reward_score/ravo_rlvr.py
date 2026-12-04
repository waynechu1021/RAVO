"""Deterministic RLVR grader for RAVO visual question answering."""

from __future__ import annotations

import re
import string
import unicodedata
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

try:
    from mathruler.grader import grade_answer
except Exception:  # pragma: no cover - optional dependency
    grade_answer = None


_ANSWER_MARKER_RE = re.compile(
    r"(?:final\s+answer|final\s+choice|correct\s+answer|correct\s+option|"
    r"answer(?!\s+with\b)|答案|选择)\s*(?:is|为|是)?\s*[:：]?\s*(.*)",
    flags=re.IGNORECASE,
)
_OPTION_RE = re.compile(r"(?im)^\s*[\(\[]?([A-F])[\)\].:：、]\s*(.+?)\s*$")
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


def _last_match(pattern: str, text: str, flags: int = 0) -> str:
    matches = re.findall(pattern, text, flags=flags)
    if not matches:
        return ""
    value = matches[-1]
    return value[-1] if isinstance(value, tuple) else value


def extract_final_answer(text: Any) -> str:
    """Prefer explicit final-answer regions and never grade hidden reasoning."""
    if not isinstance(text, str):
        return ""
    value = text.strip()
    if "</think>" in value.lower():
        value = re.split(r"</think>", value, flags=re.IGNORECASE)[-1].strip()

    answer_block = _last_match(r"<answer\b[^>]*>(.*?)</answer>", value, re.IGNORECASE | re.DOTALL)
    if answer_block:
        value = answer_block.strip()

    boxed = _last_match(r"\\boxed\s*\{([^{}]+)\}", value, re.DOTALL)
    if boxed:
        return boxed.strip()

    marker_matches = list(_ANSWER_MARKER_RE.finditer(value))
    if marker_matches:
        marked = marker_matches[-1].group(1).strip()
        if marked:
            return marked

    nonempty_lines = [line.strip() for line in value.splitlines() if line.strip()]
    return nonempty_lines[-1] if nonempty_lines else value


def _normalize_text(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower().strip()
    value = re.sub(r"</?[^>]+>", " ", value)
    value = value.replace("−", "-").replace("–", "-").replace("—", "-")
    value = "".join(" " if ch in string.punctuation else ch for ch in value)
    value = re.sub(r"\b(?:the|a|an)\b", " ", value)
    return " ".join(value.split())


def _extract_gt_option(ground_truth: Any) -> str:
    value = str(ground_truth or "").strip()
    match = re.match(r"^\s*[\(\[]?\s*([A-F])(?:\s*[\)\].:：、]|\s*$)", value, re.IGNORECASE)
    return match.group(1).upper() if match else ""


def _extract_final_option(answer: str) -> str:
    """Extract only an explicitly final option, avoiding letters in reasoning."""
    final = extract_final_answer(answer)
    patterns = [
        r"^\s*[^A-Za-z0-9]{0,8}\s*(?:\*\*)?\s*(?:option|choice)?\s*[\(\[]?\s*([A-F])\s*[\)\]]?"
        r"(?:\s*[\.\-:：、]|\s*$)",
        r"(?:final\s+answer|final\s+choice|correct\s+answer|correct\s+option|answer)"
        r"\s*(?:is)?\s*[:：]?\s*(?:\*\*)?\s*[\(\[]?([A-F])[\)\]]?",
        r"(?:therefore|thus|so)\s*,?\s*(?:the\s+)?(?:answer|choice|option)\s*(?:is)?"
        r"\s*[:：]?\s*[\(\[]?([A-F])[\)\]]?",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, final, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper()

    lines = [line.strip() for line in final.splitlines() if line.strip()]
    for line in reversed(lines):
        match = re.fullmatch(r"(?:\*\*)?\s*[\(\[]?([A-F])[\)\]]?\s*[\.]?\s*(?:\*\*)?", line, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return ""


def _parse_choices(question: str) -> dict[str, str]:
    return {letter.upper(): text.strip() for letter, text in _OPTION_RE.findall(question or "")}


def _option_from_text(answer: str, choices: dict[str, str]) -> str:
    normalized_answer = _normalize_text(extract_final_answer(answer))
    if not normalized_answer:
        return ""
    exact = [letter for letter, text in choices.items() if normalized_answer == _normalize_text(text)]
    if len(exact) == 1:
        return exact[0]

    suffix = [
        letter
        for letter, text in choices.items()
        if _normalize_text(text) and normalized_answer.endswith(_normalize_text(text))
    ]
    return suffix[0] if len(suffix) == 1 else ""


def _parse_number(text: Any) -> Fraction | Decimal | None:
    value = _normalize_text(text)
    if value in _NUMBER_WORDS:
        return Decimal(_NUMBER_WORDS[value])

    fraction = re.fullmatch(r"[-+]?\s*(\d+)\s*/\s*(\d+)", value)
    if fraction and int(fraction.group(2)) != 0:
        return Fraction(int(fraction.group(1)), int(fraction.group(2)))

    number = re.fullmatch(
        r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%)?(?:\s+[a-zA-Z°]+)?",
        str(text or "").strip(),
    )
    if not number:
        return None
    raw = re.search(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", number.group(0))
    try:
        result = Decimal(raw.group(0).replace(",", ""))
        return result / 100 if "%" in number.group(0) else result
    except (InvalidOperation, AttributeError):
        return None


def _yes_no(text: Any) -> str:
    value = _normalize_text(text)
    yes = {"yes", "true", "correct", "是", "对", "正确"}
    no = {"no", "false", "incorrect", "否", "不", "错", "错误"}
    if value in yes:
        return "yes"
    if value in no:
        return "no"
    return ""


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Return a binary, conservative reward; unmatched answers are incorrect."""
    extra_info = extra_info or {}
    final_answer = extract_final_answer(solution_str)
    gt_text = str(ground_truth or "").strip()
    question = str(extra_info.get("question") or extra_info.get("problem") or "")
    choices = _parse_choices(question)

    gt_option = _extract_gt_option(gt_text)
    if gt_option:
        pred_option = _extract_final_option(solution_str)
        source = "final_option"
        if not pred_option and choices:
            pred_option = _option_from_text(solution_str, choices)
            source = "option_text"
        correct = bool(pred_option and pred_option == gt_option)
        return {
            "score": float(correct),
            "acc": float(correct),
            "pred": pred_option or final_answer,
            "extracted_answer": final_answer,
            "judge_source": source if pred_option else "no_rule_match",
        }

    if grade_answer is not None:
        try:
            if bool(grade_answer(gt_text, final_answer)):
                return {
                    "score": 1.0,
                    "acc": 1.0,
                    "pred": final_answer,
                    "extracted_answer": final_answer,
                    "judge_source": "mathruler",
                }
        except Exception:
            pass

    pred_number, gt_number = _parse_number(final_answer), _parse_number(gt_text)
    if pred_number is not None and gt_number is not None:
        correct = pred_number == gt_number
        source = "numeric"
    elif _yes_no(final_answer) and _yes_no(gt_text):
        correct = _yes_no(final_answer) == _yes_no(gt_text)
        source = "yes_no"
    else:
        pred_normalized, gt_normalized = _normalize_text(final_answer), _normalize_text(gt_text)
        correct = bool(pred_normalized and pred_normalized == gt_normalized)
        source = "normalized_exact" if correct else "no_rule_match"

    return {
        "score": float(correct),
        "acc": float(correct),
        "pred": final_answer,
        "extracted_answer": final_answer,
        "judge_source": source,
        "data_source": data_source,
    }
