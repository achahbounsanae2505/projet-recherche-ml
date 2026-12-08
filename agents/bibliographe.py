"""Recherche de références vérifiables dans arXiv et Semantic Scholar."""
from __future__ import annotations

import hashlib
import html
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


class BibliographeAgent:
    ARXIV_URL = "https://export.arxiv.org/api/query"
    SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

    def __init__(self, *, timeout=15, max_results=8):
        self.timeout = float(timeout)
        self.max_results = max(1, int(max_results))

    def search(self, research_question: str, *, offline=False) -> dict[str, Any]:
        question = research_question.strip()
        if not question:
            raise ValueError("La question de recherche est obligatoire.")
        if offline:
            return {"records": [], "sources": {}, "errors": []}

        records, sources, errors = [], {}, []
        try:
            arxiv_records = self._search_arxiv(question)
            records.extend(arxiv_records)
            sources["arxiv"] = {"status": "ok", "count": len(arxiv_records)}
        except (OSError, ValueError, ET.ParseError) as exc:
            sources["arxiv"] = {"status": "unavailable", "count": 0}
            errors.append(f"arXiv : {exc}")

        try:
            semantic_records = self._search_semantic_scholar(question)
            records.extend(semantic_records)
            sources["semantic_scholar"] = {
                "status": "ok", "count": len(semantic_records)
            }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sources["semantic_scholar"] = {"status": "unavailable", "count": 0}
            errors.append(f"Semantic Scholar : {exc}")

        unique_records = self._deduplicate(records)
        unique_records.sort(key=lambda record: record.get("year") or 0, reverse=True)
        return {
            "records": unique_records[: self.max_results * 2],
            "sources": sources,
            "errors": errors,
        }

    def _request(self, url: str) -> bytes:
        request = urllib.request.Request(
            url, headers={"User-Agent": "projet-recherche-ml/2.0 (research tool)"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def _search_arxiv(self, query: str) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": self.max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        root = ET.fromstring(self._request(f"{self.ARXIV_URL}?{params}"))
        ns = {"atom": "http://www.w3.org/2005/Atom",
              "arxiv": "http://arxiv.org/schemas/atom"}
        records = []
        for item in root.findall("atom:entry", ns):
            identifier = (item.findtext("atom:id", default="", namespaces=ns)
                          .rsplit("/abs/", 1)[-1])
            records.append({
                "title": self._clean(item.findtext("atom:title", default="", namespaces=ns)),
                "authors": [
                    author.findtext("atom:name", default="", namespaces=ns)
                    for author in item.findall("atom:author", ns)
                ],
                "year": self._year(item.findtext("atom:published", default="", namespaces=ns)),
                "abstract": self._clean(
                    item.findtext("atom:summary", default="", namespaces=ns)
                ),
                "doi": item.findtext("arxiv:doi", default="", namespaces=ns) or None,
                "arxiv_id": identifier or None,
                "url": f"https://arxiv.org/abs/{identifier}" if identifier else None,
                "source": "arXiv",
            })
        return [record for record in records if record["title"]]

    def _search_semantic_scholar(self, query: str) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "query": query, "limit": self.max_results,
            "fields": "title,authors,year,abstract,externalIds,url",
        })
        payload = self._request(f"{self.SEMANTIC_SCHOLAR_URL}?{params}")
        data = __import__("json").loads(payload)
        records = []
        for item in data.get("data", []):
            identifiers = item.get("externalIds") or {}
            records.append({
                "title": self._clean(item.get("title") or ""),
                "authors": [
                    author.get("name", "") for author in item.get("authors", [])
                    if author.get("name")
                ],
                "year": item.get("year"),
                "abstract": self._clean(item.get("abstract") or ""),
                "doi": identifiers.get("DOI"),
                "arxiv_id": identifiers.get("ArXiv"),
                "url": item.get("url"),
                "source": "Semantic Scholar",
            })
        return [record for record in records if record["title"]]

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"\s+", " ", html.unescape(text)).strip()

    @staticmethod
    def _year(value: str):
        match = re.match(r"\d{4}", value)
        return int(match.group()) if match else None

    @staticmethod
    def _deduplicate(records):
        seen, unique = set(), []
        for record in records:
            arxiv_id = re.sub(r"v\d+$", "", (record.get("arxiv_id") or "").lower())
            identifiers = set()
            if record.get("doi"):
                identifiers.add(f"doi:{record['doi'].lower()}")
            if arxiv_id:
                identifiers.add(f"arxiv:{arxiv_id}")
            title = re.sub(r"\W+", "", record.get("title", "").lower())
            if title:
                identifiers.add(f"title:{title}")
            if not identifiers.intersection(seen):
                unique.append(record)
                seen.update(identifiers)
        return unique

    @staticmethod
    def _citation_key(record):
        first_author = record.get("authors") or ["unknown"]
        surname = re.sub(r"[^a-z0-9]", "", first_author[0].lower()) or "paper"
        year = record.get("year") or "nd"
        identity = record.get("doi") or record.get("arxiv_id") or record["title"]
        digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:6]
        return f"{surname}{year}{digest}"

    @staticmethod
    def _bib_escape(value):
        value = str(value or "").strip()
        for character in ("\\", "{", "}", "%", "&", "_", "#", "$"):
            value = value.replace(character, "\\" + character)
        return value.replace("\n", " ")

    def write_artifacts(self, results: dict[str, Any], output_dir) -> dict[str, Any]:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        entries, bibliography = [], []
        for record in results["records"]:
            key = self._citation_key(record)
            record["citation_key"] = key
            fields = {
                "title": record["title"],
                "author": " and ".join(record.get("authors") or []),
                "year": record.get("year"),
                "doi": record.get("doi"),
                "eprint": record.get("arxiv_id"),
                "archivePrefix": "arXiv" if record.get("arxiv_id") else None,
                "url": record.get("url"),
            }
            values = [
                f"  {field} = {{{self._bib_escape(value)}}}"
                for field, value in fields.items() if value is not None
            ]
            entries.append(f"@article{{{key},\n" + ",\n".join(values) + "\n}")
            authors = ", ".join(record.get("authors") or ["Auteur non renseigné"])
            year = record.get("year") or "année non renseignée"
            abstract = record.get("abstract") or "Résumé indisponible dans la source."
            bibliography.append(
                f"- **{record['title']}** ({authors}, {year}; {record['source']}; "
                f"`{key}`). {abstract}"
            )

        bib_path = directory / "references.bib"
        bib_path.write_text("\n\n".join(entries) + ("\n" if entries else ""),
                            encoding="utf-8")
        if bibliography:
            summary = (
                "# État de l'art — notices récupérées\n\n"
                "Synthèse descriptive fondée uniquement sur les métadonnées et résumés "
                "retournés par les sources citées; aucune conclusion non vérifiée "
                "n'est extrapolée.\n\n" + "\n".join(bibliography) + "\n"
            )
        else:
            summary = (
                "# État de l'art\n\n"
                "Aucune référence authentifiée n'a été récupérée. Ce document ne "
                "contient donc aucune affirmation bibliographique.\n"
            )
        (directory / "etat_de_lart.md").write_text(summary, encoding="utf-8")
        results["bib_path"] = "references.bib"
        results["state_of_art_path"] = "etat_de_lart.md"
        return results
