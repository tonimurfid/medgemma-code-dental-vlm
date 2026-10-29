"""Conservative formatting repair, with no clinical synonym expansion."""

import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_six_class import ALIASES
from visit_multilabel import CLASSES

VERSION = "label_text_v2"


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


HEADERS = {normalize(x) for x in json.loads(Path(__file__).with_name("label_headers.json").read_text(encoding="utf-8"))}
LOOKUP = {normalize(alias): label for alias, label in ALIASES.items()}


def parse_target(text):
    text = unicodedata.normalize("NFKC", text).strip()
    # Remove exactly one reviewed affirmative list header at the beginning only.
    # Unknown headers, negation, prose and substring matches are never accepted.
    match = re.match(r"^([^\n:]+):[ \t]*\n[ \t]*", text)
    stripped = bool(match and normalize(match.group(1)) in HEADERS)
    if stripped:
        text = text[match.end():]
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("Empty diagnosis component")
    found = {LOOKUP[normalize(part)] for part in parts if normalize(part) in LOOKUP}
    unknown = tuple(sorted({part for part in parts if normalize(part) not in LOOKUP}))
    return tuple(label for label in CLASSES if label in found), unknown, stripped
