"""Fixed prompt, target text and parsers for panoramic multi-label set generation."""

import re

from panoramic.labels import CLASSES, DISPLAY

NONE = "No listed findings"
NAMES = [DISPLAY[c] for c in CLASSES]
QUESTION = (
    "This is a dental panoramic radiograph. Which of the following findings are visible: "
    + "; ".join(NAMES) + ". Reply with the visible findings in exactly that order, separated by "
    "semicolons. Reply '" + NONE + "' if none are visible. Do not add explanations.")
PROMPT_VERSION = 1


def answer(labels):
    if len(set(labels)) != len(labels) or any(c not in CLASSES for c in labels):
        raise ValueError(f"Invalid unified label set {labels}")
    return "; ".join(DISPLAY[c] for c in CLASSES if c in labels) or NONE


_BY_NAME = {DISPLAY[c].casefold(): c for c in CLASSES}


def parse(text):
    """Strict parser: the exact trained format, else None (counted as invalid)."""
    value = text.strip().strip(".").strip()
    if value.casefold() == NONE.casefold():
        return []
    parts = [p.strip() for p in value.split(";")]
    if not parts or any(p.casefold() not in _BY_NAME for p in parts):
        return None
    found = [_BY_NAME[p.casefold()] for p in parts]
    if len(found) != len(set(found)):
        return None
    return [c for c in CLASSES if c in found]


_LENIENT = {
    "caries": [r"\bcaries\b", r"\bcarious\b", r"\bdecay"],
    "missing_tooth": [r"\bmissing (tooth|teeth)\b", r"\bedentulous\b", r"\btooth loss\b"],
    "root_canal_treated": [r"\broot canal", r"\bendodontic", r"\brct\b"],
    "impacted_tooth": [r"\bimpact(ed|ion)\b"],
    "periapical_lesion": [r"\bperiapical (lesion|radiolucenc|abscess|pathos)", r"\bapical (lesion|abscess)"],
    "retained_root": [r"\bretained root", r"\broot (remnant|stump|tip)"],
    "tooth_fracture": [r"\bfracture"],
}
_NEGATION = re.compile(r"\b(no|not|without|absent|absence of|negative for)\b[^.;\n]{0,40}$")


def parse_lenient(text):
    """Secondary, keyword-based reading for zero-shot prose. Never used for training targets.

    A keyword counts only if the 40 characters before it hold no negation cue. Returns
    [] when nothing matches (so it never produces an invalid answer).
    """
    lowered = text.casefold()
    strict = parse(text)
    if strict is not None:
        return strict
    found = set()
    for cls, patterns in _LENIENT.items():
        for pattern in patterns:
            for match in re.finditer(pattern, lowered):
                window = lowered[max(0, match.start() - 40):match.start()]
                if not _NEGATION.search(window):
                    found.add(cls)
    return [c for c in CLASSES if c in found]
