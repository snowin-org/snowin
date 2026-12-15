"""Offline unit tests for the Zotero InSAR SWE literature sync script."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts import sync_zotero_literature as szl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_journal_item() -> dict:
    return {
        "itemType": "journalArticle",
        "title": "Estimating snow accumulation and ablation with L-band InSAR.",
        "date": "2023-05-15",
        "publicationTitle": "The Cryosphere",
        "volume": "17",
        "issue": "5",
        "pages": "1997-2019",
        "DOI": "https://doi.org/10.5194/tc-17-1997-2023",
        "creators": [
            {"creatorType": "author", "firstName": "Jack", "lastName": "Tarricone"},
            {
                "creatorType": "author",
                "firstName": "Hans-Peter",
                "lastName": "Marshall",
            },
        ],
    }


def test_format_initials_and_creators() -> None:
    assert szl._format_initials("P.N.") == "P. N."
    assert szl._format_initials("Hans-Peter") == "H.-P."
    assert szl._format_initials("Zachary.") == "Z."
    assert szl._format_initials("AK") == "A. K."

    creators = [
        {"creatorType": "author", "firstName": "Tore", "lastName": "Hogda"},
        {"creatorType": "author", "firstName": "A.T.", "lastName": "TORUN"},
        {"creatorType": "author", "firstName": "S.", "lastName": "EKERCİN"},
        {"creatorType": "editor", "firstName": "Ignored", "lastName": "Editor"},
    ]
    assert szl._format_creators(creators) == "Høgda, T., Torun, A. T., & Ekercin, S."
    assert szl._format_creators([{"creatorType": "author", "name": "NASA"}]) == "NASA"
    assert szl._format_creators([]) == "Unknown"


def test_clean_title_and_pages() -> None:
    raw = "MONITORING SNOW COVER USING RADAR INTERFEROMETRY: APPLICATION TO RCM."
    cleaned = szl._clean_title(raw)
    assert cleaned == (
        "Monitoring snow cover using radar interferometry: application to RCM"
    )
    assert (
        szl._clean_title("<i>KA-band</i> Insar and C-and X-Bands Dem.")
        == "Ka-band InSAR and C- and X-Bands DEM"
    )

    assert szl._clean_pages("463-466 vol.2") == "463\u2013466"
    assert szl._clean_pages("2000905-2000905") == "2000905"
    assert szl._pages_look_malformed("")
    assert szl._pages_look_malformed("1-1")
    assert szl._pages_look_malformed("4029-1032")
    assert not szl._pages_look_malformed("125-129")


def test_extract_year_includes_context_on_error() -> None:
    assert szl._extract_year("2026, September 23") == 2026
    with pytest.raises(ValueError, match="Missing Year Paper"):
        szl._extract_year("in press", context="Missing Year Paper")


def test_format_item_types_and_crossref_enrichment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cr_calls: list[str] = []

    def fake_crossref(doi: str, *, timeout: float = 15.0) -> dict[str, str]:
        cr_calls.append(doi)
        return {"volume": "60", "issue": "", "pages": "1-13"}

    monkeypatch.setattr(szl, "_fetch_crossref_fields", fake_crossref)

    malformed_journal = {
        "itemType": "journalArticle",
        "title": "Adapting InSAR Phase-Linking for Seasonally Snow-Covered Terrain",
        "date": "2022",
        "publicationTitle": "IEEE Transactions on Geoscience and Remote Sensing",
        "volume": "",
        "pages": "1-1",
        "DOI": "10.1109/TGRS.2022.3186522",
        "creators": [
            {"creatorType": "author", "firstName": "J.", "lastName": "Eppler"},
            {"creatorType": "author", "firstName": "B. T.", "lastName": "Rabus"},
        ],
    }
    year, ctype, plain, md, url = szl.format_item(
        malformed_journal, enrich_crossref=True
    )
    assert cr_calls == ["10.1109/TGRS.2022.3186522"]
    assert (year, ctype) == (2022, "journal_article")
    assert "*60*, 1\u201313." in md
    assert url == "https://doi.org/10.1109/TGRS.2022.3186522"
    assert plain.endswith(url)

    preprint = {
        "itemType": "preprint",
        "title": "Deep Learning-Based Snow Depth Retrieval",
        "date": "2026-04-18",
        "DOI": "10.48550/arXiv.2604.17128",
        "creators": [{"creatorType": "author", "firstName": "N.", "lastName": "Yadav"}],
    }
    _, ptype, pplain, pmd, _ = szl.format_item(preprint, enrich_crossref=True)
    assert ptype == "preprint"
    assert "*arXiv* [preprint]." in pmd
    assert "arXiv [preprint]." in pplain
    assert len(cr_calls) == 1  # arXiv preprints do not hit CrossRef

    chapter = {
        "itemType": "bookSection",
        "title": "Snow Chapter",
        "date": "2026",
        "bookTitle": "SAR Book",
        "pages": "181-203",
        "DOI": "10.1002/example",
        "creators": [{"creatorType": "author", "firstName": "D.", "lastName": "Nasar"}],
    }
    _, btype, _, bmd, _ = szl.format_item(chapter, enrich_crossref=False)
    assert btype == "book_chapter"
    assert "In *SAR Book* (pp. 181\u2013203)." in bmd

    isprs = {
        "itemType": "conferencePaper",
        "title": "Direct Retrieval of SWE",
        "date": "2026",
        "proceedingsTitle": "ISPRS Archives",
        "volume": "XLVIII-M-11-2026",
        "pages": "31-37",
        "DOI": "10.5194/isprs-archives-XLVIII-M-11-2026-31-2026",
        "creators": [
            {"creatorType": "author", "firstName": "P.", "lastName": "Perret"}
        ],
    }
    _, itype, _, imd, _ = szl.format_item(isprs, enrich_crossref=False)
    assert itype == "conference_paper"
    assert "*ISPRS Archives*, XLVIII-M-11-2026, 31\u201337." in imd


def test_build_records_dedup_sort_and_render() -> None:
    item_2023 = _sample_journal_item()
    item_2023_dup = dict(item_2023)
    item_2023_dup["DOI"] = "10.5194/TC-17-1997-2023"
    item_2026 = {
        "itemType": "conferencePaper",
        "title": "Challenges for Automated Phase Referencing",
        "date": "2026",
        "proceedingsTitle": "IGARSS 2026",
        "pages": "1564-1567",
        "DOI": "10.1109/IGARSS60577.2026.11730892",
        "creators": [
            {"creatorType": "author", "firstName": "Zachary.", "lastName": "Hoppinen"}
        ],
    }
    ignored = {"itemType": "attachment", "title": "PDF"}

    records = szl.build_records(
        [item_2023, item_2023_dup, item_2026, ignored], enrich_crossref=False
    )
    assert [r[0] for r in records] == [2026, 2023]
    assert [r[1] for r in records] == ["conference_paper", "journal_article"]

    csv_text = szl.render_csv(records)
    assert "\r\n" not in csv_text
    rows = list(csv.DictReader(csv_text.splitlines()))
    assert len(rows) == 2
    assert rows[0]["year"] == "2026"
    assert rows[1]["year"] == "2023"

    md_text = szl.render_markdown(records, group_url="https://example.org/group")
    assert "**2**" in md_text
    assert "1 journal article, and 1 conference paper" in md_text
    assert "**2023\u20132026**" in md_text
    assert "[2026](#2026) · [2023](#2023)" in md_text
    assert "https://example.org/group" in md_text
    assert md_text.index("## 2026") < md_text.index("## 2023")


def test_main_write_check_and_empty_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    md_out = tmp_path / "lit.md"
    csv_out = tmp_path / "lit.csv"

    monkeypatch.setattr(szl, "fetch_zotero_group_items", lambda group_id: [])
    assert (
        szl.main(["--md-out", str(md_out), "--csv-out", str(csv_out), "--no-crossref"])
        == 1
    )

    monkeypatch.setattr(
        szl, "fetch_zotero_group_items", lambda group_id: [_sample_journal_item()]
    )
    assert (
        szl.main(
            [
                "--md-out",
                str(md_out),
                "--csv-out",
                str(csv_out),
                "--no-crossref",
                "--check",
            ]
        )
        == 1
    )
    assert (
        szl.main(["--md-out", str(md_out), "--csv-out", str(csv_out), "--no-crossref"])
        == 0
    )
    assert (
        szl.main(
            [
                "--md-out",
                str(md_out),
                "--csv-out",
                str(csv_out),
                "--no-crossref",
                "--check",
            ]
        )
        == 0
    )


def test_repo_bibliography_files_are_consistent() -> None:
    csv_path = REPO_ROOT / "docs" / "insar_swe_literature.csv"
    md_path = REPO_ROOT / "docs" / "insar_swe_literature.md"
    assert csv_path.exists()
    assert md_path.exists()

    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 100
    assert list(rows[0].keys()) == ["year", "type", "citation", "url"]

    years = [int(r["year"]) for r in rows]
    assert years == sorted(years, reverse=True)

    md_text = md_path.read_text(encoding="utf-8")
    assert f"**{len(rows)}**" in md_text
    assert szl.DEFAULT_GROUP_URL in md_text
