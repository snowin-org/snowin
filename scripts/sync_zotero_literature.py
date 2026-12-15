"""Sync the SnowIn InSAR SWE bibliography from the public Zotero group library.

Fetches top-level bibliographic items from the public ``SnowIn InSAR SWE Literature``
Zotero group via Zotero Web API v3 (no API key required), optionally fills
missing or malformed volume/page metadata via CrossRef for items with DOIs,
and regenerates ``docs/insar_swe_literature.md`` and
``docs/insar_swe_literature.csv`` deterministically in reverse chronological
order.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_GROUP_ID = 6801133
DEFAULT_GROUP_URL = (
    f"https://www.zotero.org/groups/{DEFAULT_GROUP_ID}/snowin_insar_swe_literature"
)
ZOTERO_API_BASE = "https://api.zotero.org"
CROSSREF_API_BASE = "https://api.crossref.org/works"
USER_AGENT = "snowin-zotero-sync/0.1 (https://github.com/snowin-org/snowin)"

_IGNORED_ITEM_TYPES = frozenset({"attachment", "note", "annotation"})

_TYPE_MAP = {
    "journalArticle": "journal_article",
    "conferencePaper": "conference_paper",
    "preprint": "preprint",
    "bookSection": "book_chapter",
    "book": "book",
    "report": "report",
    "thesis": "thesis",
}

_SURNAME_FIXES = {
    "TORUN": "Torun",
    "EKERCİN": "Ekercin",
    "Molg": "Mölg",
    "Hogda": "Høgda",
}

_ACRONYMS = (
    "InSAR",
    "D-InSAR",
    "DInSAR",
    "PolInSAR",
    "D-Pol-InSAR",
    "SAR",
    "SWE",
    "GNSS",
    "RCM",
    "RADARSAT",
    "Sentinel-1",
    "UAVSAR",
    "NISAR",
    "ALOS-2",
    "LuTan-1",
    "SNOWWI",
    "ROSE-L",
    "L-band",
    "C-band",
    "X-band",
    "P-band",
    "Ka-band",
    "DEM",
)

# Historical DOI-less proceedings details not carried uniformly by Zotero fields.
_DOILESS_VENUE_OVERRIDES: dict[str, tuple[str, str]] = {
    "snow water equivalent (swe) of dry snow derived from insar": (
        "Proceedings of the FRINGE '99 Workshop",
        "",
    ),
    "snow mass retrieval by means of sar interferometry": (
        "Proceedings of the FRINGE '03 Workshop: Advances in SAR Interferometry "
        "from ERS and ENVISAT Missions (ESA SP-550)",
        "1\u20136",
    ),
    "a mission to measure mountain snow water equivalent using signals of opportunity": (
        "Frontiers in Hydrology 2022",
        "Abstract 421-01",
    ),
    "airborne and spaceborne snow remote sensing with optical and microwave sensors": (
        "Proceedings of the International Snow Science Workshop 2023",
        "",
    ),
}


def fetch_zotero_group_items(
    group_id: int = DEFAULT_GROUP_ID,
    *,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Fetch all top-level bibliographic items from a public Zotero group."""
    items: list[dict[str, Any]] = []
    start = 0
    while True:
        url = (
            f"{ZOTERO_API_BASE}/groups/{group_id}/items/top"
            f"?format=json&limit=100&start={start}"
        )
        req = urllib.request.Request(
            url,
            headers={"Zotero-API-Version": "3", "User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Total-Results", "0"))
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        items.extend(batch)
        start += len(batch)
        if start >= total:
            break
    return [
        it["data"]
        for it in items
        if isinstance(it, dict)
        and isinstance(it.get("data"), dict)
        and it["data"].get("itemType") not in _IGNORED_ITEM_TYPES
    ]


def _extract_year(raw_date: str, *, context: str = "") -> int:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", raw_date or "")
    if not match:
        suffix = f" for {context!r}" if context else ""
        raise ValueError(
            f"Could not extract 4-digit year from date {raw_date!r}{suffix}"
        )
    return int(match.group(1))


def _format_initials(given: str) -> str:
    given = re.sub(r"\.(?=[A-Za-z])", ". ", given.strip().rstrip("."))
    if not given:
        return ""
    parts = re.split(r"\s+", given)
    out: list[str] = []
    for part in parts:
        cleaned = part.strip().rstrip(".")
        if not cleaned:
            continue
        if "-" in cleaned:
            subs = [sub[0].upper() + "." for sub in cleaned.split("-") if sub]
            if subs:
                out.append("-".join(subs))
        elif len(cleaned) <= 2 and cleaned.isupper() and "." not in cleaned:
            out.append(" ".join(ch + "." for ch in cleaned))
        else:
            out.append(cleaned[0].upper() + ".")
    return " ".join(out)


def _format_creators(creators: list[dict[str, Any]]) -> str:
    authors = [c for c in creators if c.get("creatorType", "author") == "author"]
    if not authors:
        authors = creators
    formatted: list[str] = []
    for creator in authors:
        if creator.get("name"):
            formatted.append(str(creator["name"]).strip())
            continue
        last = str(creator.get("lastName") or "").strip().replace("\u2010", "-")
        first = str(creator.get("firstName") or "").strip().replace("\u2010", "-")
        if not last:
            continue
        last = _SURNAME_FIXES.get(last, last)
        inits = _format_initials(first)
        if last == "Marshall" and inits in ("H.", "H. P."):
            inits = "H.-P."
        if last == "Høgda" and inits == "K.":
            inits = "K. A."
        formatted.append(f"{last}, {inits}" if inits else last)
    if not formatted:
        return "Unknown"
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]}, & {formatted[1]}"
    return ", ".join(formatted[:-1]) + f", & {formatted[-1]}"


def _clean_title(raw_title: str) -> str:
    title = re.sub(r"<[^>]+>", "", raw_title or "")
    title = re.sub(r"\s+", " ", title).strip().replace("\u2010", "-")
    if title.isupper() and len(title) > 15:
        title = title.capitalize()
        for acr in _ACRONYMS:
            title = re.sub(rf"\b{re.escape(acr)}\b", acr, title, flags=re.IGNORECASE)
    title = title.replace("P -Band", "P-Band")
    title = title.replace("InSAR -theory", "InSAR \u2013 theory")
    title = title.replace("C-and X-Bands", "C- and X-Bands")
    title = re.sub(r"\bSar\b", "SAR", title)
    title = re.sub(r"\bInsar\b", "InSAR", title)
    title = re.sub(r"\bDem\b", "DEM", title)
    title = re.sub(r"\bKA-band\b", "Ka-band", title)
    return title.rstrip(".")


def _clean_pages(raw_pages: str) -> str:
    pages = re.sub(r"\s+vol\.?\s*\d+\b", "", (raw_pages or "").strip(), flags=re.I)
    pages = pages.replace("--", "-").replace("\u2013", "-").strip()
    if not pages:
        return ""
    if "-" in pages:
        start, end = [p.strip() for p in pages.split("-", 1)]
        if start == end:
            return start
        return f"{start}\u2013{end}"
    return pages


def _pages_look_malformed(raw_pages: str) -> bool:
    cleaned = _clean_pages(raw_pages)
    if not cleaned:
        return True
    if cleaned == "1":
        return True
    if "\u2013" in cleaned:
        start, end = cleaned.split("\u2013", 1)
        if start.isdigit() and end.isdigit() and int(end) < int(start):
            return True
    return False


def _normalize_doi(raw_doi: str) -> str:
    doi = (raw_doi or "").strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    return doi.strip()


def _fetch_crossref_fields(doi: str, *, timeout: float = 15.0) -> dict[str, str]:
    """Fetch canonical volume, issue, and pages from CrossRef for a single DOI."""
    url = f"{CROSSREF_API_BASE}/{urllib.parse.quote(doi, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            msg = json.loads(resp.read().decode("utf-8")).get("message", {})
    except Exception:
        return {}
    return {
        "volume": str(msg.get("volume") or "").strip(),
        "issue": str(msg.get("issue") or "").strip(),
        "pages": str(msg.get("page") or msg.get("article-number") or "").strip(),
    }


def _needs_crossref_enrichment(item: dict[str, Any], doi: str) -> bool:
    if not doi or doi.lower().startswith("10.48550/arxiv"):
        return False
    itype = item.get("itemType", "")
    pages = str(item.get("pages") or "")
    volume = str(item.get("volume") or "").strip()
    if itype == "journalArticle" and (not volume or _pages_look_malformed(pages)):
        return True
    return itype == "conferencePaper" and _pages_look_malformed(pages) and bool(pages)


def format_item(
    item: dict[str, Any],
    *,
    enrich_crossref: bool = True,
) -> tuple[int, str, str, str, str]:
    """Format one Zotero item dict into ``(year, type, plain, markdown, url)``."""
    raw_type = str(item.get("itemType") or "")
    doi = _normalize_doi(str(item.get("DOI") or ""))
    doi_l = doi.lower()
    ctype = (
        "conference_paper"
        if "isprs-archives" in doi_l
        else _TYPE_MAP.get(raw_type, "other")
    )

    title = _clean_title(str(item.get("title") or ""))
    year = _extract_year(str(item.get("date") or ""), context=title)
    authors = _format_creators(list(item.get("creators") or []))

    volume = str(item.get("volume") or "").strip()
    issue = str(item.get("issue") or "").strip()
    raw_pages = str(item.get("pages") or "").strip()

    if enrich_crossref and _needs_crossref_enrichment(item, doi):
        cr = _fetch_crossref_fields(doi)
        if not volume and cr.get("volume"):
            volume = cr["volume"]
        if not issue and cr.get("issue"):
            issue = cr["issue"]
        if _pages_look_malformed(raw_pages) and cr.get("pages"):
            raw_pages = cr["pages"]

    pages = _clean_pages(raw_pages)
    if pages == "1" and ctype == "journal_article":
        pages = ""

    url = f"https://doi.org/{doi}" if doi else str(item.get("url") or "").strip()
    link_md = f"[{url}]({url})" if url else ""

    venue = (
        str(
            item.get("publicationTitle")
            or item.get("proceedingsTitle")
            or item.get("conferenceName")
            or item.get("bookTitle")
            or item.get("repository")
            or item.get("institution")
            or item.get("university")
            or item.get("publisher")
            or ""
        )
        .strip()
        .rstrip(".")
    )

    # Override venue/pages cleanly for known DOI-less historical workshop papers
    if not doi:
        tl = title.lower()
        for prefix, (ov_venue, ov_pages) in _DOILESS_VENUE_OVERRIDES.items():
            if tl.startswith(prefix):
                venue = ov_venue
                if ov_pages:
                    pages = ov_pages
                break

    if doi_l == "10.1117/12.2278511":
        venue = (
            "Sensors, Systems, and Next-Generation Satellites XXI "
            "(Proc. SPIE 10423, 104230L)"
        )
        pages = pages or "114\u2013123"

    if ctype == "preprint":
        if "egusphere" in doi_l:
            repo_plain, repo_md = "EGUsphere [preprint]", "*EGUsphere* [preprint]"
        elif "arxiv" in doi_l:
            repo_plain, repo_md = "arXiv [preprint]", "*arXiv* [preprint]"
        elif venue:
            repo_plain, repo_md = f"{venue} [preprint]", f"*{venue}* [preprint]"
        else:
            repo_plain, repo_md = "Preprint", "Preprint"
        plain = f"{authors} ({year}). {title}. {repo_plain}."
        md = f"{authors} ({year}). {title}. {repo_md}."
    elif ctype == "book_chapter":
        pg_part = f" (pp. {pages})" if pages else ""
        plain = f"{authors} ({year}). {title}. In {venue}{pg_part}."
        md = f"{authors} ({year}). {title}. In *{venue}*{pg_part}."
    elif ctype == "conference_paper":
        if "isprs-archives" in doi_l and volume:
            pg_part = f", {pages}" if pages else ""
            plain = f"{authors} ({year}). {title}. {venue}, {volume}{pg_part}."
            md = f"{authors} ({year}). {title}. *{venue}*, {volume}{pg_part}."
        else:
            if pages.startswith("Abstract "):
                pg_part = f" ({pages})"
            elif pages:
                pg_part = f" (pp. {pages})"
            else:
                pg_part = ""
            plain = f"{authors} ({year}). {title}. In {venue}{pg_part}."
            md = f"{authors} ({year}). {title}. In *{venue}*{pg_part}."
    else:
        vol_plain = (
            f", {volume}({issue})"
            if (volume and issue)
            else (f", {volume}" if volume else "")
        )
        vol_md = (
            f", *{volume}*({issue})"
            if (volume and issue)
            else (f", *{volume}*" if volume else "")
        )
        pg_part = f", {pages}" if pages else ""
        if venue:
            plain = f"{authors} ({year}). {title}. {venue}{vol_plain}{pg_part}."
            md = f"{authors} ({year}). {title}. *{venue}*{vol_md}{pg_part}."
        else:
            plain = f"{authors} ({year}). {title}."
            md = f"{authors} ({year}). {title}."

    if url:
        plain = f"{plain} {url}"
        md = f"{md} {link_md}"
    return year, ctype, plain, md, url


def build_records(
    items: Iterable[dict[str, Any]],
    *,
    enrich_crossref: bool = True,
) -> list[tuple[int, str, str, str, str]]:
    """Format, deduplicate, and sort Zotero bibliographic items."""
    records: list[tuple[int, str, str, str, str]] = []
    seen_keys: set[str] = set()
    for item in items:
        if item.get("itemType") in _IGNORED_ITEM_TYPES:
            continue
        rec = format_item(item, enrich_crossref=enrich_crossref)
        year, _, _, _, url = rec
        if url:
            dedup_key = url.lower()
        else:
            norm_title = re.sub(
                r"[^a-z0-9]+", "", str(item.get("title") or "").lower()
            )[:60]
            dedup_key = f"{year}:{norm_title}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        records.append(rec)

    records.sort(key=lambda r: (-r[0], r[2].lower()))
    return records


def render_csv(records: list[tuple[int, str, str, str, str]]) -> str:
    """Render records as a deterministic UTF-8 CSV string."""
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["year", "type", "citation", "url"])
    for year, ctype, plain, _, url in records:
        writer.writerow([year, ctype, plain, url])
    return buf.getvalue()


def _pluralize(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def render_markdown(
    records: list[tuple[int, str, str, str, str]],
    *,
    group_url: str = DEFAULT_GROUP_URL,
) -> str:
    """Render records as a GitHub-native, print-to-PDF Markdown bibliography."""
    by_year: dict[int, list[tuple[int, str, str, str, str]]] = defaultdict(list)
    for rec in records:
        by_year[rec[0]].append(rec)
    years_desc = sorted(by_year.keys(), reverse=True)
    counts = Counter(r[1] for r in records)

    breakdown_parts = [
        _pluralize(counts[key], singular, plural)
        for key, singular, plural in (
            ("journal_article", "journal article", "journal articles"),
            ("conference_paper", "conference paper", "conference papers"),
            ("preprint", "preprint", "preprints"),
            ("book_chapter", "book chapter", "book chapters"),
            ("report", "report", "reports"),
            ("thesis", "thesis", "theses"),
            ("book", "book", "books"),
        )
        if counts[key]
    ]
    if len(breakdown_parts) > 1:
        breakdown = ", ".join(breakdown_parts[:-1]) + f", and {breakdown_parts[-1]}"
    else:
        breakdown = breakdown_parts[0] if breakdown_parts else "0 entries"

    span = f"{years_desc[-1]}\u2013{years_desc[0]}" if years_desc else "N/A"
    year_nav = " · ".join(f"[{yr}](#{yr})" for yr in years_desc)

    lines = [
        "# InSAR & Phase-Based Seasonal Snow (SWE) Literature",
        "",
        (
            f"A curated bibliography of **{len(records)}** interferometric and "
            f"phase-based seasonal snow (SWE and snow-depth) studies spanning "
            f"**{span}** ({breakdown}), grouped in reverse chronological order."
        ),
        "",
        (
            "This list builds on the 95-study synthesis in **Tarricone et al. (2026)**, "
            "*Interferometric Synthetic Aperture Radar (InSAR) for Monitoring Seasonal Snow*, "
            "*Water Resources Research*, 62(9), e2025WR042866 "
            "([`10.1029/2025WR042866`](https://doi.org/10.1029/2025WR042866)) and its "
            "Zenodo reproducibility archive "
            "([`10.5281/zenodo.21776012`](https://doi.org/10.5281/zenodo.21776012)), and is "
            "synced automatically from the public "
            f"[SnowIn InSAR SWE Literature Zotero Group]({group_url})."
        ),
        "",
        "- **Machine-readable table:** [`insar_swe_literature.csv`](insar_swe_literature.csv)",
        (
            "- **Zotero group library:** "
            f"[SnowIn InSAR SWE Literature]({group_url}) (public read access)"
        ),
        (
            "- **Export to PDF:** Open this page on GitHub and use your browser's "
            "**Print → Save as PDF** (or convert locally with "
            "`pandoc docs/insar_swe_literature.md -o insar_swe_literature.pdf`)."
        ),
        (
            "- **Updates & additions:** Missing a study or noticed a preprint that has "
            "been published? Open an "
            "[issue](https://github.com/snowin-org/snowin/issues) or submit a pull request."
        ),
        "",
        f"**Jump to year:** {year_nav}",
        "",
        "---",
        "",
    ]

    for yr in years_desc:
        lines.append(f"## {yr}")
        lines.append("")
        for _, _, _, cit_md, _ in by_year[yr]:
            lines.append(f"- {cit_md}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group-id",
        type=int,
        default=DEFAULT_GROUP_ID,
        help=f"Public Zotero group ID (default: {DEFAULT_GROUP_ID}).",
    )
    parser.add_argument(
        "--group-url",
        default=DEFAULT_GROUP_URL,
        help="Public Zotero group URL linked in the generated Markdown header.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("docs/insar_swe_literature.md"),
        help="Output Markdown bibliography path.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("docs/insar_swe_literature.csv"),
        help="Output CSV bibliography path.",
    )
    parser.add_argument(
        "--no-crossref",
        action="store_true",
        help="Skip CrossRef fallback enrichment for missing/malformed pages.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if generated files differ from disk without writing.",
    )
    args = parser.parse_args(argv)

    items = fetch_zotero_group_items(args.group_id)
    if not items:
        print(
            f"Error: Zotero group {args.group_id} returned 0 items.",
            file=sys.stderr,
        )
        return 1

    records = build_records(items, enrich_crossref=not args.no_crossref)
    md_text = render_markdown(records, group_url=args.group_url)
    csv_text = render_csv(records)

    if args.check:
        md_ok = (
            args.md_out.exists() and args.md_out.read_text(encoding="utf-8") == md_text
        )
        csv_ok = (
            args.csv_out.exists()
            and args.csv_out.read_text(encoding="utf-8") == csv_text
        )
        if md_ok and csv_ok:
            print(f"Up to date ({len(records)} studies).")
            return 0
        print(f"Out of date ({len(records)} studies in Zotero group {args.group_id}).")
        return 1

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md_text, encoding="utf-8")
    args.csv_out.write_text(csv_text, encoding="utf-8")
    print(
        f"Synced {len(records)} studies from Zotero group {args.group_id} -> "
        f"{args.md_out} and {args.csv_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
