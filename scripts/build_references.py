"""Build paper/references.bib from publisher (Crossref), DataCite and arXiv records.

Nothing is typed by hand except the citation keys, identifiers and the web-page entry, so a wrong
identifier shows up as a wrong title. Run: python scripts/build_references.py
"""
import html
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

CROSSREF = {
    "sellergren2026medgemma": "10.1038/s41591-026-04626-w",
    "krois2021generalizability": "10.1038/s41598-021-85454-5",
    "muresanu2024automating": "10.3390/diagnostics14202336",
    "yu2022external": "10.1148/ryai.210064",
    "schwendicke2015caries": "10.1016/j.jdent.2015.02.009",
    "akarslan2008comparison": "10.1259/dmfr/84698143",
    "kamburoglu2012proximal": "10.1259/dmfr/30526171",
    "maierhein2024metrics": "10.1038/s41592-023-02151-z",
    "brodersen2010balanced": "10.1109/ICPR.2010.764",
    "he2016resnet": "10.1109/CVPR.2016.90",
    "deng2009imagenet": "10.1109/CVPR.2009.5206848",
    "elfadaly2026multimodal": "10.1007/s10266-026-01569-z",
}
# Index Medicus abbreviations, as the journal asks.
ABBREVIATIONS = {
    "sellergren2026medgemma": "Nat Med",
    "krois2021generalizability": "Sci Rep",
    "muresanu2024automating": "Diagnostics (Basel)",
    "yu2022external": "Radiol Artif Intell",
    "schwendicke2015caries": "J Dent",
    "akarslan2008comparison": "Dentomaxillofac Radiol",
    "kamburoglu2012proximal": "Dentomaxillofac Radiol",
    "maierhein2024metrics": "Nat Methods",
    "elfadaly2026multimodal": "Odontology",
}
DATACITE = {
    "panoradent2026": "10.17632/2w8ppb94s4.1",
    "mopg2026": "10.17632/24wytrvtcz.1",
    "dentalopg2026": "10.17632/rtt726b26d.3",
}
ARXIV = {
    "sellergren2026medgemma15": "2604.05081",
    "hao2025mmoral": "2509.09254",
    "fan2026oralgptplus": "2603.06366",
    "meng2025dentvlm": "2509.23344",
    "li2026pandent": "2607.27378",
    "yu2026opgagent": "2603.00462",
    "bian2026pocketdentist": "2605.29299",
    "wang2025multinational": "2502.10277",
    "liu2025cnnllm": "2509.10683",
    "godau2023prevalence": "2303.12540",
    "jasim2026dentunity": "2612.03671",
    "dettmers2023qlora": "2305.14314",
    "hamamci2023dentex": "2305.19112",
}
MANUAL = """@misc{medgemma2card,
  title = {{MedGemma 2 model card}},
  author = {{Google Health AI Developer Foundations}},
  year = {2026},
  url = {https://developers.google.com/health-ai-developer-foundations/medgemma/model-card},
  note = {Accessed 15 December 2026}
}"""


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "reference-builder/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                return response.read().decode("utf-8")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)


def clean(text):
    text = re.sub(r"<[^>]+>", "", html.unescape(text))
    text = unicodedata.normalize("NFC", re.sub(r"\s+", " ", text)).strip()
    return re.sub(r"(?<!\\)([&%#_])", r"\\\1", text)


def entry(kind, key, fields):
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields if value)
    return f"@{kind}{{{key},\n{body}\n}}"


def crossref(key, doi):
    m = json.loads(get(f"https://api.crossref.org/works/{doi}"))["message"]
    authors = " and ".join(
        f"{a['family']}, {a.get('given', '')}".rstrip(", ") if "family" in a else "{" + a["name"].strip() + "}"
        for a in m["author"]
    )
    article = m["type"] == "journal-article"
    return entry("article" if article else "inproceedings", key, [
        ("title", "{" + clean(m["title"][0]) + "}"), ("author", clean(authors)),
        ("journal" if article else "booktitle", clean(m["container-title"][0])),
        ("shortjournal", ABBREVIATIONS[key] if article else ""),
        ("year", m["issued"]["date-parts"][0][0]), ("volume", m.get("volume")), ("number", m.get("issue")),
        ("pages", (m.get("page") or m.get("article-number") or "").replace("-", "--")), ("doi", m["DOI"]),
    ])


def datacite(key, doi):
    a = json.loads(get(f"https://api.datacite.org/dois/{doi}"))["data"]["attributes"]
    return entry("misc", key, [
        ("title", "{" + clean(a["titles"][0]["title"]) + "}"),
        # Some depositors typed surnames in capitals.
        ("author", clean(" and ".join(re.sub(r"\b[A-Z]{4,}\b", lambda m: m.group().title(), c["name"])
                                      for c in a["creators"]))),
        ("year", a["publicationYear"]), ("howpublished", "Mendeley Data"), ("version", doi.rsplit(".", 1)[1]),
        ("doi", doi), ("note", "Dataset"),
    ])


def arxiv():
    ids = ",".join(ARXIV.values())
    feed = get(f"https://export.arxiv.org/api/query?max_results=50&id_list={ids}")
    keys = {v: k for k, v in ARXIV.items()}
    found = {}
    for block in re.findall(r"<entry>.*?</entry>", feed, re.S):
        number = re.search(r"abs/([\d.]+?)v\d+</id>", block).group(1)
        found[number] = entry("misc", keys[number], [
            ("title", "{" + clean(re.search(r"<title>(.*?)</title>", block, re.S).group(1)) + "}"),
            ("author", clean(" and ".join(re.findall(r"<name>(.*?)</name>", block)))),
            ("year", re.search(r"<published>(\d{4})", block).group(1)),
            ("eprint", number), ("archiveprefix", "arXiv"), ("url", f"https://arxiv.org/abs/{number}"),
        ])
    missing = set(keys) - set(found)
    if missing:
        raise SystemExit(f"arXiv returned no record for {sorted(missing)}")
    return [found[n] for n in ARXIV.values()]


def main():
    entries = []
    for key, doi in CROSSREF.items():
        entries.append(crossref(key, doi))
        time.sleep(1)
    entries += [datacite(k, d) for k, d in DATACITE.items()] + arxiv() + [MANUAL]
    out = Path(__file__).resolve().parents[1] / "paper" / "references.bib"
    out.write_text("% Generated by scripts/build_references.py from Crossref, DataCite and arXiv records.\n\n"
                   + "\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"{len(entries)} entries written to {out}")


if __name__ == "__main__":
    main()
