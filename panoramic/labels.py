"""Unified multi-label scheme for panoramic findings and per-dataset name mappings.

Mapping is by *class name*, never by numeric index, and fails closed: any source class
that is neither mapped nor explicitly ignored stops preparation. Each mapping carries a
strength. ``exact`` means the source definition matches the unified finding; ``approximate``
means a related but not identical definition (reported only as a secondary analysis).
"""

import re
import unicodedata

# Order is the answer order in prompts and the column order in every metric.
CLASSES = (
    "caries",
    "missing_tooth",
    "root_canal_treated",
    "impacted_tooth",
    "periapical_lesion",
    "retained_root",
    "tooth_fracture",
)
DISPLAY = {
    "caries": "Dental caries",
    "missing_tooth": "Missing tooth",
    "root_canal_treated": "Root canal treated tooth",
    "impacted_tooth": "Impacted tooth",
    "periapical_lesion": "Periapical lesion",
    "retained_root": "Retained root",
    "tooth_fracture": "Tooth fracture",
}
EXACT, APPROXIMATE = "exact", "approximate"


def norm(name):
    """Case/format-insensitive class name key ("Missing_Tooth" == "missing tooth")."""
    text = unicodedata.normalize("NFKC", str(name)).casefold()
    text = re.sub(r"[_\-/]+", " ", text)
    return " ".join(text.split())


# source class name -> (unified class, strength). Names are matched after ``norm``.
MAPPINGS = {
    # PanoraDent v1 (Mendeley 2w8ppb94s4), README class table: 7 target + 4 non-target classes.
    "panoradent": {
        "map": {
            "Dental Caries": ("caries", EXACT),
            "Missing Tooth": ("missing_tooth", EXACT),
            "Endodontically Treated Tooth": ("root_canal_treated", EXACT),
            "Impacted Third Molar": ("impacted_tooth", EXACT),
            "Periapical Lesion": ("periapical_lesion", EXACT),
            "Retained Root": ("retained_root", EXACT),
            "Tooth Fracture": ("tooth_fracture", EXACT),
        },
        # Non-target classes: too few boxes for a benchmark (README); not part of the scheme.
        "ignore": ["Attrition", "Cyst", "Periapical Abnormality", "Periodontal Pocket"],
        "negative": [],
    },
    # Multi-clinic Bangladesh MOPG-7 (Mendeley 24wytrvtcz), README class table.
    "mopg7": {
        "map": {
            "Caries": ("caries", EXACT),
            "Missing Teeth": ("missing_tooth", EXACT),
            "Root Canal": ("root_canal_treated", EXACT),
            # Grossly broken-down crowns overlap with, but are not identical to, retained roots.
            "Broken Down Teeth": ("retained_root", APPROXIMATE),
        },
        # "Wisdom Teeth" marks third molars, not impaction; crowns are restorations outside the scheme.
        "ignore": ["Dental Crown", "Wisdom Teeth"],
        # Image-level negative label stored as one large box.
        "negative": ["No Target Findings"],
    },
    # DentalOPG-1550 v3 (Mendeley rtt726b26d), Roboflow YOLOv8 export, 14 classes.
    "dentalopg": {
        "map": {
            "Caries": ("caries", EXACT),
            "Missing Teeth": ("missing_tooth", EXACT),
            "Root Canal Treatment": ("root_canal_treated", EXACT),
            # PanoraDent restricts impaction to third molars; these boxes are not restricted.
            "Distoangular Impaction": ("impacted_tooth", APPROXIMATE),
            "Horizontal Impaction": ("impacted_tooth", APPROXIMATE),
            # An abscess is one kind of periapical radiolucency.
            "Apical Abscess": ("periapical_lesion", APPROXIMATE),
            # BDR = broken-down root.
            "BDR": ("retained_root", APPROXIMATE),
        },
        "ignore": ["Bridge", "Cap", "Filling", "Mixed Dentition", "Normal Teeth", "Periodontitis",
                   "Unerupted Wisdom Teeth"],
        "negative": [],
        # The Roboflow data.yaml misspells three class names that the dataset page spells correctly.
        "aliases": {"Rootcanel": "Root Canal Treatment", "apical abscss": "Apical Abscess",
                    "Periodontities": "Periodontitis"},
    },
    # DENTEX 2023 challenge, Zenodo record 7812323 (CC BY 4.0), diagnosis categories.
    "dentex": {
        "map": {
            "Caries": ("caries", EXACT),
            "Deep Caries": ("caries", EXACT),
            "Periapical Lesion": ("periapical_lesion", EXACT),
            # DENTEX impacted teeth are not restricted to third molars.
            "Impacted": ("impacted_tooth", APPROXIMATE),
        },
        "ignore": [],
        "negative": [],
    },
}


class UnmappedClassError(ValueError):
    pass


def lookup(dataset):
    spec = MAPPINGS[dataset]
    table = {norm(k): v for k, v in spec["map"].items()}
    ignore = {norm(x) for x in spec["ignore"]}
    negative = {norm(x) for x in spec["negative"]}
    for alias, canonical in spec.get("aliases", {}).items():
        key = norm(canonical)
        if key in table:
            table[norm(alias)] = table[key]
        elif key in ignore:
            ignore.add(norm(alias))
        elif key in negative:
            negative.add(norm(alias))
        else:
            raise ValueError(f"{dataset}: alias {alias!r} points to unknown class {canonical!r}")
    if table.keys() & ignore or table.keys() & negative or ignore & negative:
        raise ValueError(f"{dataset}: a class is listed twice in its mapping")
    return table, ignore, negative


def check_vocabulary(dataset, source_names):
    """Fail closed if the dataset ships a class this module has not reviewed."""
    table, ignore, negative = lookup(dataset)
    known = set(table) | ignore | negative
    unknown = sorted({n for n in source_names if norm(n) not in known})
    if unknown:
        raise UnmappedClassError(
            f"{dataset}: unreviewed source classes {unknown}. Add them to panoramic/labels.py "
            "MAPPINGS (map, ignore or negative) after reading the dataset's definitions.")
    present = {norm(n) for n in source_names}
    aliases = MAPPINGS[dataset].get("aliases", {})
    missing = sorted(k for k in spec_names(dataset)
                     if norm(k) not in present
                     and not any(norm(c) == norm(k) and norm(a) in present for a, c in aliases.items()))
    return {"unknown": unknown, "expected_but_absent": missing}


def spec_names(dataset):
    spec = MAPPINGS[dataset]
    return list(spec["map"]) + list(spec["ignore"]) + list(spec["negative"])


def unify(dataset, source_names):
    """Map one image's set of source class names to sorted unified labels."""
    table, ignore, negative = lookup(dataset)
    found, is_negative = set(), False
    for name in source_names:
        key = norm(name)
        if key in table:
            found.add(table[key][0])
        elif key in negative:
            is_negative = True
        elif key not in ignore:
            raise UnmappedClassError(f"{dataset}: unreviewed source class {name!r}")
    if is_negative and found:
        raise ValueError(f"{dataset}: image has a negative label and target findings")
    return [c for c in CLASSES if c in found]


def scored_classes(dataset, include_approximate=False):
    """Unified classes a dataset annotates (absence of a box is a true negative only for these)."""
    out = {}
    for unified, strength in MAPPINGS[dataset]["map"].values():
        if out.get(unified) == EXACT:
            continue
        out[unified] = strength
    allowed = {EXACT, APPROXIMATE} if include_approximate else {EXACT}
    return [c for c in CLASSES if out.get(c) in allowed]


def mapping_table():
    """Rows for documentation: dataset, source name, unified class, strength."""
    rows = []
    for dataset, spec in MAPPINGS.items():
        for name, (unified, strength) in spec["map"].items():
            rows.append((dataset, name, unified, strength))
        for name in spec["ignore"]:
            rows.append((dataset, name, None, "ignored"))
        for name in spec["negative"]:
            rows.append((dataset, name, None, "image_negative"))
    return rows
