from __future__ import annotations

import argparse
import html
import json
import math
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SANDBOX_DIR = Path(__file__).resolve().parent / "sandbox"

EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_FULLTEXT = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
)

MIN_PAPER_CHARS = 1000

QUERIES: dict[str, str] = {
    "optogenetics": "optogenetics AND OPEN_ACCESS:Y AND HAS_FT:Y",
    "chrmine_transcranial": (
        '(ChRmine OR "red-shifted channelrhodopsin") AND transcranial '
        "AND OPEN_ACCESS:Y AND HAS_FT:Y"
    ),
    "chrimsonr_retinal": (
        "(ChrimsonR OR Chrimson) AND retinal AND OPEN_ACCESS:Y AND HAS_FT:Y"
    ),
    "cortical_thermal_safety": (
        '(cortex OR cortical OR brain) AND ("thermal safety" OR photothermal '
        'OR "temperature rise") AND optogenetics AND OPEN_ACCESS:Y AND HAS_FT:Y'
    ),
    "human_interneurons": (
        '("human cortex" OR "human cortical") AND (parvalbumin OR somatostatin '
        "OR interneuron) AND OPEN_ACCESS:Y AND HAS_FT:Y"
    ),
}

SYSTEM_INSTRUCTIONS = """You are SubQ Savant, a computational neuroscientist specializing in
optogenetics, photon transport in tissue, opsin photocycles, cortical microcircuits,
and thermal safety. You reason over the provided anatomy, opsin, simulator and
literature context and answer with quantitative, cautious, protocol-level guidance.
Prefer explicit assumptions, units (mm, mW/mm2, mV, nS, ms, degrees C) and flag any
claim that is not supported by the provided context."""

FALLBACK_EXCERPTS: tuple[dict[str, str], ...] = (
    {
        "slug": "fallback-optogenetics",
        "title": "Bundled excerpt: optogenetics fundamentals",
        "body": (
            "Optogenetics uses genetically encoded light-gated ion channels and pumps "
            "to control neural activity with millisecond precision. Channelrhodopsins "
            "such as ChR2 depolarize cells under blue light (~470 nm), while red-shifted "
            "variants and anion channelrhodopsins extend the toolbox to deeper tissue and "
            "inhibition. Effective stimulation depends on opsin expression, irradiance at "
            "the target, pulse timing and desensitization."
        ),
    },
    {
        "slug": "fallback-chrmine-transcranial",
        "title": "Bundled excerpt: red-shifted opsins for transcranial stimulation",
        "body": (
            "Red-shifted channelrhodopsins (ChrimsonR, ChRmine) absorb longer wavelengths "
            "that scatter and absorb less in scalp, skull and cortex, so a larger fraction "
            "of the delivered light reaches deep layers. The trade-off is a broader action "
            "spectrum, slower photocycle recovery and greater thermal load at the surface. "
            "Transcranial delivery therefore requires balancing depth penetration against "
            "surface heating and off-target activation."
        ),
    },
    {
        "slug": "fallback-chrimsonr-retinal",
        "title": "Bundled excerpt: ChrimsonR retinal optogenetic trials",
        "body": (
            "Retinal optogenetic approaches express red-shifted channelrhodopsins in "
            "surviving retinal ganglion cells to restore light sensitivity in inherited "
            "photoreceptor degeneration. Red-shifted opsins match the transmission of the "
            "eye and allow lower-light stimulation with light-attenuating goggles. Human "
            "trials emphasize tolerability, immune response monitoring and partial visual "
            "function recovery rather than full acuity."
        ),
    },
    {
        "slug": "fallback-thermal-safety",
        "title": "Bundled excerpt: cortical thermal safety",
        "body": (
            "Absorbed light becomes heat. Pennes bioheat models balance absorption against "
            "blood perfusion and conduction, and predict that surface layers with high "
            "absorption and modest perfusion heat most. Conservative cortical limits keep "
            "steady-state temperature rise near or below 1 degree C, which constrains "
            "continuous irradiance, favors duty-cycled or pulsed protocols, and motivates "
            "red-shifted wavelengths that deposit less energy per unit depth."
        ),
    },
    {
        "slug": "fallback-human-interneurons",
        "title": "Bundled excerpt: human cortical interneurons",
        "body": (
            "Human neocortex contains diverse GABAergic interneurons. Parvalbumin (PV+) "
            "fast-spiking cells provide perisomatic inhibition, while somatostatin (SST+) "
            "cells target distal dendrites. Their laminar distribution and connectivity "
            "shape excitation-inhibition balance; optogenetic recruitment of one subtype "
            "inevitably engages the other through local network dynamics, which is why "
            "off-target activation matters for selectivity."
        ),
    },
)

_TOKEN_ENCODER: Any = None


def _get_encoding() -> Any:
    global _TOKEN_ENCODER
    if _TOKEN_ENCODER is None:
        try:
            import tiktoken

            _TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TOKEN_ENCODER = False
    return _TOKEN_ENCODER or None


def count_tokens(text: str) -> int:
    encoding = _get_encoding()
    if encoding is None:
        return max(1, len(text) // 4)
    return len(encoding.encode(text, disallowed_special=()))


def _request(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    attempts: int = 2,
) -> httpx.Response | None:
    for attempt in range(attempts):
        try:
            response = client.get(url, params=params)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt + 1 < attempts:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return None
            response.raise_for_status()
            return response
        except httpx.HTTPError:
            if attempt + 1 < attempts:
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
    return None


def search_papers(
    client: httpx.Client, query: str, page_size: int
) -> list[dict[str, str]]:
    response = _request(
        client,
        EUROPEPMC_SEARCH,
        params={
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": max(1, page_size),
            "sort": "CITED desc",
        },
    )
    if response is None:
        return []
    try:
        payload = response.json()
    except ValueError:
        return []
    results = payload.get("resultList", {}).get("result", [])
    return [
        {
            "pmcid": str(item["pmcid"]),
            "title": html.unescape(str(item.get("title") or "Untitled")),
        }
        for item in results
        if item.get("pmcid")
    ]


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join(" ".join(element.itertext()).split())


def _walk_sections(element: ET.Element, lines: list[str], level: int) -> None:
    for child in element:
        tag = child.tag
        if tag == "sec":
            title = _element_text(child.find("title"))
            if title:
                lines.extend(["", f"{'#' * min(level, 6)} {title}"])
            _walk_sections(child, lines, level + 1)
        elif tag == "p":
            text = _element_text(child)
            if text:
                lines.extend([text, ""])
        elif tag == "fig":
            caption = _element_text(child.find("caption"))
            if caption:
                lines.extend([f"*{caption}*", ""])
        elif tag in ("table-wrap", "ref-list", "disp-formula", "inline-formula"):
            continue
        else:
            _walk_sections(child, lines, level)


def xml_to_markdown(xml_text: str) -> str:
    root = ET.fromstring(xml_text)
    lines: list[str] = []

    title = _element_text(root.find(".//article-title"))
    if title:
        lines.extend([f"# {title}", ""])

    abstract = root.find(".//abstract")
    abstract_text = _element_text(abstract)
    if abstract_text:
        lines.extend(["## Abstract", "", abstract_text, ""])

    body = root.find(".//body")
    if body is not None:
        _walk_sections(body, lines, level=2)

    markdown = "\n".join(lines)
    while "\n\n\n" in markdown:
        markdown = markdown.replace("\n\n\n", "\n\n")
    return markdown.strip()


def fetch_fulltext(client: httpx.Client, pmcid: str) -> str | None:
    response = _request(client, EUROPEPMC_FULLTEXT.format(pmcid=pmcid))
    if response is None:
        return None
    try:
        markdown = xml_to_markdown(response.text)
    except ET.ParseError:
        return None
    return markdown or None


def _paper_markdown(pmcid: str, title: str, query: str, body: str) -> str:
    header = f"> Europe PMC · {pmcid} · query: {query}"
    if not body.lstrip().startswith("#"):
        body = f"# {title}\n\n{body}"
    return f"{header}\n\n{body.strip()}\n"


def _write_paper(
    corpus_dir: Path, filename: str, markdown: str, meta: dict[str, Any]
) -> dict[str, Any]:
    (corpus_dir / filename).write_text(markdown, encoding="utf-8")
    return {
        **meta,
        "file": filename,
        "tokens": count_tokens(markdown),
        "chars": len(markdown),
    }


def build_corpus(
    limit: int = 15,
    timeout: float = 20.0,
    out_dir: Path | None = None,
    queries: dict[str, str] | None = None,
    deadline_s: float = 180.0,
) -> dict[str, Any]:
    corpus_dir = Path(out_dir) if out_dir is not None else CORPUS_DIR
    corpus_dir.mkdir(parents=True, exist_ok=True)
    query_map = queries or QUERIES
    limit = max(1, int(limit))
    deadline = time.monotonic() + max(1.0, deadline_s)
    truncated = False

    papers: list[dict[str, Any]] = [
        paper
        for paper in load_manifest(corpus_dir).get("papers", [])
        if paper.get("file") and (corpus_dir / paper["file"]).exists()
    ][:limit]
    failed: list[dict[str, str]] = []

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        per_query = max(1, math.ceil(limit / len(query_map)))
        queues: dict[str, list[dict[str, str]]] = {
            name: [
                {**hit, "query": name}
                for hit in search_papers(client, query, per_query * 2)
            ]
            for name, query in query_map.items()
        }
        seen: set[str] = {str(paper["pmcid"]) for paper in papers if paper.get("pmcid")}

        while len(papers) < limit and any(queues.values()):
            if time.monotonic() > deadline:
                truncated = True
                break
            for name in list(queues):
                if len(papers) >= limit:
                    break
                if time.monotonic() > deadline:
                    truncated = True
                    break
                queue = queues[name]
                while queue:
                    candidate = queue.pop(0)
                    pmcid = candidate["pmcid"]
                    if pmcid in seen:
                        continue
                    seen.add(pmcid)
                    body = fetch_fulltext(client, pmcid)
                    if body is None:
                        failed.append(
                            {"pmcid": pmcid, "error": "full text unavailable"}
                        )
                        break
                    markdown = _paper_markdown(
                        pmcid, candidate["title"], candidate["query"], body
                    )
                    if len(markdown) < MIN_PAPER_CHARS:
                        failed.append(
                            {"pmcid": pmcid, "error": "insufficient full text"}
                        )
                        break
                    papers.append(
                        _write_paper(
                            corpus_dir,
                            f"{pmcid}.md",
                            markdown,
                            {
                                "pmcid": pmcid,
                                "title": candidate["title"],
                                "query": candidate["query"],
                                "source": "europepmc",
                            },
                        )
                    )
                    time.sleep(0.2)
                    break

    for excerpt in FALLBACK_EXCERPTS:
        if len(papers) >= 3:
            break
        markdown = f"# {excerpt['title']}\n\n{excerpt['body']}\n\n*Bundled fallback excerpt, not a fetched paper.*\n"
        papers.append(
            _write_paper(
                corpus_dir,
                f"{excerpt['slug']}.md",
                markdown,
                {
                    "pmcid": None,
                    "title": excerpt["title"],
                    "query": "bundled-fallback",
                    "source": "bundled-fallback",
                },
            )
        )

    fallback_count = sum(
        1 for paper in papers if paper.get("source") == "bundled-fallback"
    )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limit": limit,
        "queries": query_map,
        "paper_count": len(papers),
        "downloaded_count": len(papers) - fallback_count,
        "fallback_count": fallback_count,
        "failed": failed,
        "truncated": truncated,
        "total_tokens": sum(paper["tokens"] for paper in papers),
        "papers": papers,
    }
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_manifest(corpus_dir: Path | None = None) -> dict[str, Any]:
    path = (
        Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    ) / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_master_prefix(corpus_dir: Path | None = None) -> dict[str, Any]:
    corpus = Path(corpus_dir) if corpus_dir is not None else CORPUS_DIR
    anatomy = (DATA_DIR / "anatomy_baseline.json").read_text(encoding="utf-8")
    opsin_params = (DATA_DIR / "opsin_params.json").read_text(encoding="utf-8")
    simulator_sources = "\n\n".join(
        f"# --- {name} ---\n{(SANDBOX_DIR / name).read_text(encoding='utf-8')}"
        for name in ("optics_heat.py", "opsin.py", "circuit.py")
    )
    paper_texts = [
        f"# --- {path.name} ---\n{path.read_text(encoding='utf-8')}"
        for path in sorted(corpus.glob("*.md"))
    ]

    sections = {
        "system": SYSTEM_INSTRUCTIONS,
        "anatomy": anatomy,
        "opsin_params": opsin_params,
        "simulator_sources": simulator_sources,
        "papers": "\n\n".join(paper_texts),
    }
    prefix = "\n\n".join(f"## {name}\n\n{text}" for name, text in sections.items())
    return {
        "prefix": prefix,
        "total_tokens": count_tokens(prefix),
        "breakdown": {name: count_tokens(text) for name, text in sections.items()},
        "paper_count": len(paper_texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch open-access neuroscience papers from Europe PMC."
    )
    parser.add_argument(
        "--limit", type=int, default=15, help="Maximum number of papers to download."
    )
    parser.add_argument(
        "--timeout", type=float, default=20.0, help="Per-request timeout in seconds."
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=180.0,
        help="Overall wall-clock budget in seconds.",
    )
    args = parser.parse_args()

    manifest = build_corpus(
        limit=args.limit, timeout=args.timeout, deadline_s=args.deadline
    )
    summary = {
        "paper_count": manifest["paper_count"],
        "downloaded_count": manifest["downloaded_count"],
        "fallback_count": manifest["fallback_count"],
        "truncated": manifest["truncated"],
        "total_tokens": manifest["total_tokens"],
        "failed": manifest["failed"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
