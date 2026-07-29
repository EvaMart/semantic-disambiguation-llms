"""
Downloads and caches web evidence for all conflict pairs.

Reads:   data/raw/enriched_pairs.14052026.json  (or --conflicts PATH)
Writes:  data/evidence/{case_id}/record_a.json
         data/evidence/{case_id}/record_b.json
         data/evidence/evidence_manifest.jsonl  (append; one line per URL fetch)

Idempotency: a case is skipped if data/evidence/{case_id}/record_b.json already
exists. Delete the directory to re-fetch.

Run (test 20 cases):  python -m src.evidence_download --sample 20
Run (full):           python -m src.evidence_download
"""

from __future__ import annotations

# TODO(one-hop expansion): extend the snapshot to cover one hop of outbound links
# from each primary URL. Follow documentation pages, project homepages,
# publication landing pages, and package registry pages; skip social media,
# issue trackers, and raw file downloads. Record depth: 0 for primary URLs and
# depth: 1 for secondary URLs, plus fetched_from: <parent_url> for secondary
# items in evidence_manifest.jsonl. This is a prerequisite for the autonomous
# agent strategy following secondary links. See DESIGN.md section 14.

import argparse
import asyncio
import json
import logging
import os
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import requests
import requests.exceptions

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
GITHUB_API_BASE = "https://api.github.com"
GITHUB_API_HEADERS = (
    {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN
    else {"Accept": "application/vnd.github+json"}
)

GITLAB_TOKEN = os.environ.get("GITLAB_TOKEN")

REQUEST_TIMEOUT = 15   # seconds per HTTP request
FETCH_DELAY = 0.3      # seconds between URL fetches to avoid rate limits

# Extensions whose URLs are binary downloads, not documentation pages.
_BINARY_EXTENSIONS = (
    ".tar.gz", ".tar.bz2", ".tgz", ".zip", ".gz", ".bz2",
    ".whl", ".exe", ".dmg", ".deb", ".rpm",
)


# ── Utilities ──────────────────────────────────────────────────────────────────

def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def case_id_from_key(key: str) -> str:
    """Sanitize a conflict-pair key into a filesystem-safe case_id.

    Examples:
      'lca1/*'           -> 'lca1__all'
      'piranha/*__pair_1'-> 'piranha__all__pair_1'
      'irma/cmd'         -> 'irma__cmd'
    """
    return key.replace("/", "__").replace("*", "all").replace(" ", "_")


def _is_binary_url(url: str) -> bool:
    path = urllib.parse.urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in _BINARY_EXTENSIONS)


def collect_urls(record_data: dict) -> list[str]:
    """Extract unique non-null fetchable URLs from a metadata record."""
    raw: list[str] = []

    for url in record_data.get("webpage", []):
        if url:
            raw.append(url)

    for item in record_data.get("repository", []):
        if isinstance(item, dict):
            if item.get("url"):
                raw.append(item["url"])
        elif isinstance(item, str) and item:
            raw.append(item)

    # source_code entries are often release archives — skip binary extensions
    for url in record_data.get("source_code", []):
        if url and not _is_binary_url(url):
            raw.append(url)

    for item in record_data.get("documentation", []):
        if isinstance(item, dict) and item.get("url"):
            raw.append(item["url"])

    for url in record_data.get("download", []):
        if url and not _is_binary_url(url):
            raw.append(url)

    # Deduplicate preserving order
    seen: set[str] = set()
    result: list[str] = []
    for url in raw:
        if url not in seen:
            seen.add(url)
            result.append(url)
    return result


# ── GitHub ─────────────────────────────────────────────────────────────────────

def _github_get_metadata(owner: str, repo: str) -> dict | None:
    try:
        resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}",
            headers=GITHUB_API_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as exc:
        logger.warning("GitHub metadata HTTP error %s/%s: %s", owner, repo, exc)
        return None
    except requests.exceptions.RequestException as exc:
        logger.warning("GitHub metadata request failed %s/%s: %s", owner, repo, exc)
        return None
    except json.JSONDecodeError as exc:
        logger.warning("GitHub metadata JSON error %s/%s: %s", owner, repo, exc)
        return None


def _github_get_readme(owner: str, repo: str) -> str | None:
    try:
        resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/readme",
            headers={**GITHUB_API_HEADERS, "Accept": "application/vnd.github.raw"},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 404:
            logger.info("No README for GitHub %s/%s", owner, repo)
            return None
        resp.raise_for_status()
        return resp.text
    except requests.exceptions.HTTPError as exc:
        logger.warning("GitHub README HTTP error %s/%s: %s", owner, repo, exc)
        return None
    except requests.exceptions.RequestException as exc:
        logger.warning("GitHub README request failed %s/%s: %s", owner, repo, exc)
        return None


def enrich_github(original_url: str, owner: str, repo: str) -> dict:
    return {
        "url": original_url,
        "url_type": "github",
        "retrieved_at": _now_utc(),
        "repo_metadata": _github_get_metadata(owner, repo),
        "readme_content": _github_get_readme(owner, repo),
    }


# ── GitLab ─────────────────────────────────────────────────────────────────────

def _gitlab_headers() -> dict:
    return {"PRIVATE-TOKEN": GITLAB_TOKEN} if GITLAB_TOKEN else {}


def _gitlab_encode_project(url: str) -> str | None:
    match = re.search(r"https?://gitlab\.com/([^/]+/[^/]+)", url)
    if not match:
        return None
    return urllib.parse.quote(match.group(1), safe="")


def enrich_gitlab(original_url: str) -> dict:
    result: dict = {
        "url": original_url, "url_type": "gitlab", "retrieved_at": _now_utc()
    }
    encoded = _gitlab_encode_project(original_url)
    if not encoded:
        result["error"] = f"could not parse GitLab project path from {original_url}"
        return result

    try:
        resp = requests.get(
            f"https://gitlab.com/api/v4/projects/{encoded}",
            headers=_gitlab_headers(),
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        metadata = resp.json()
        result["repo_metadata"] = metadata

        readme_url = metadata.get("readme_url")
        if readme_url:
            fields = readme_url.rstrip("/").split("/")
            branch = fields[-2]
            filename = fields[-1]
            raw_resp = requests.get(
                f"https://gitlab.com/api/v4/projects/{encoded}/repository/files/{filename}/raw",
                headers=_gitlab_headers(),
                params={"ref": branch},
                timeout=REQUEST_TIMEOUT,
            )
            if raw_resp.status_code == 200:
                result["readme_content"] = raw_resp.text
            else:
                logger.warning(
                    "GitLab README not found for %s (HTTP %s)",
                    original_url,
                    raw_resp.status_code,
                )

    except requests.exceptions.HTTPError as exc:
        logger.warning("GitLab metadata HTTP error %s: %s", original_url, exc)
        result["error"] = str(exc)
    except requests.exceptions.RequestException as exc:
        logger.warning("GitLab request failed %s: %s", original_url, exc)
        result["error"] = str(exc)
    except json.JSONDecodeError as exc:
        logger.warning("GitLab JSON decode error %s: %s", original_url, exc)
        result["error"] = str(exc)

    return result


# ── PyPI ───────────────────────────────────────────────────────────────────────

def enrich_pypi(original_url: str, package_name: str) -> dict:
    result: dict = {"url": original_url, "url_type": "pypi", "retrieved_at": _now_utc()}
    try:
        resp = requests.get(
            f"https://pypi.org/pypi/{package_name}/json", timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json()
        info = {k: v for k, v in data.get("info", {}).items() if v is not None}
        info["releases"] = list(data.get("releases", {}).keys())
        result["project_metadata"] = info
    except requests.exceptions.HTTPError as exc:
        logger.warning("PyPI HTTP error %s: %s", package_name, exc)
        result["error"] = str(exc)
    except requests.exceptions.RequestException as exc:
        logger.warning("PyPI request failed %s: %s", package_name, exc)
        result["error"] = str(exc)
    except json.JSONDecodeError as exc:
        logger.warning("PyPI JSON decode error %s: %s", package_name, exc)
        result["error"] = str(exc)
    return result


# ── Bitbucket ──────────────────────────────────────────────────────────────────

def enrich_bitbucket(original_url: str, user: str, repo: str) -> dict:
    result: dict = {
        "url": original_url, "url_type": "bitbucket", "retrieved_at": _now_utc()
    }
    try:
        resp = requests.get(
            f"https://api.bitbucket.org/2.0/repositories/{user}/{repo}",
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        metadata = resp.json()
        result["repo_metadata"] = metadata

        # Bitbucket API v2 uses mainbranch.name, not main_branch
        main_branch = (metadata.get("mainbranch") or {}).get("name") or "master"
        for filename in ("README.md", "README.rst", "README.txt", "readme.md"):
            raw_resp = requests.get(
                f"https://bitbucket.org/{user}/{repo}/raw/{main_branch}/{filename}",
                timeout=REQUEST_TIMEOUT,
            )
            if raw_resp.status_code == 200 and raw_resp.text.strip():
                result["readme_content"] = raw_resp.text
                break
        else:
            logger.info("No README found for Bitbucket %s/%s", user, repo)

    except requests.exceptions.HTTPError as exc:
        logger.warning("Bitbucket HTTP error %s/%s: %s", user, repo, exc)
        result["error"] = str(exc)
    except requests.exceptions.RequestException as exc:
        logger.warning("Bitbucket request failed %s/%s: %s", user, repo, exc)
        result["error"] = str(exc)
    except json.JSONDecodeError as exc:
        logger.warning("Bitbucket JSON decode error %s/%s: %s", user, repo, exc)
        result["error"] = str(exc)

    return result


# ── Generic web scraping (Playwright) ─────────────────────────────────────────

def _normalize_linebreaks(text: str) -> str:
    text = text.replace("\\n", "\n").replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _html_to_text(html: str) -> str:
    """Extract readable text from HTML using readability + BeautifulSoup."""
    try:
        from bs4 import BeautifulSoup
        from readability import Document
    except ImportError:
        logger.warning(
            "readability-lxml or beautifulsoup4 not installed; "
            "returning truncated raw HTML"
        )
        return html[:5000]

    doc = Document(html)
    soup = BeautifulSoup(doc.summary(), "html.parser")

    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        href = a["href"]
        a.replace_with(f"[{text}]({href})" if text else f"<{href}>")
    for tag in soup.find_all(["strong", "b"]):
        tag.replace_with(f"**{tag.get_text(strip=True)}**")
    for tag in soup.find_all(["em", "i"]):
        tag.replace_with(f"_{tag.get_text(strip=True)}_")
    for level in range(1, 7):
        for header in soup.find_all(f"h{level}"):
            header.replace_with(f"\n{'#' * level} {header.get_text(strip=True)}\n")
    for li in soup.find_all("li"):
        li.replace_with(f"* {li.get_text(strip=True)}")
    for tag in soup(["script", "style", "footer", "nav"]):
        tag.decompose()

    return _normalize_linebreaks(soup.get_text(separator="\n", strip=True))


def _extract_sourceforge(html: str) -> dict:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return {"error": "beautifulsoup4 not installed"}

    soup = BeautifulSoup(html, "html.parser")
    result: dict = {"description": None, "sections": []}

    desc_tag = soup.find("p", class_="description")
    if desc_tag:
        result["description"] = desc_tag.get_text(separator="\n", strip=True)

    for section in soup.find_all(["div", "section"], class_="psp-section"):
        text = section.get_text(separator="\n", strip=True)
        links = list({a["href"] for a in section.find_all("a", href=True)})
        result["sections"].append({"text": text, "hrefs": links})

    return result


async def _fetch_with_playwright(url: str) -> str | None:
    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError:
        logger.warning("playwright not installed; skipping %s", url)
        return None

    decoded = urllib.parse.unquote(url)
    if "galaxy.bi.uni-freiburg.de/tool_runner" in decoded:
        decoded = decoded.replace(
            "galaxy.bi.uni-freiburg.de/tool_runner", "usegalaxy.eu/root"
        )

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=False)
            context = await browser.new_context()
            page = await context.new_page()
            await page.set_extra_http_headers({
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/118.0.5993.90 Safari/537.36"
                )
            })
            response = await page.goto(
                decoded, wait_until="domcontentloaded", timeout=30_000
            )
            if response and response.status != 200:
                logger.warning(
                    "Playwright non-200 (%s) for %s", response.status, decoded
                )
                await browser.close()
                return None
            content = await page.content()
            await browser.close()
            return content
    except PlaywrightError as exc:
        logger.warning("Playwright error for %s: %s", decoded, exc)
        return None


async def enrich_sourceforge(original_url: str) -> dict:
    result: dict = {
        "url": original_url,
        "url_type": "sourceforge",
        "retrieved_at": _now_utc(),
    }
    html = await _fetch_with_playwright(original_url)
    if html:
        result["project_metadata"] = _extract_sourceforge(html)
    else:
        result["error"] = "fetch failed"
    return result


async def enrich_generic(original_url: str) -> dict:
    result: dict = {
        "url": original_url, "url_type": "generic", "retrieved_at": _now_utc()
    }
    html = await _fetch_with_playwright(original_url)
    if html:
        result["content"] = _html_to_text(html)
    else:
        result["error"] = "fetch failed"
    return result


# ── URL router ─────────────────────────────────────────────────────────────────

def _follow_redirect(url: str) -> str:
    """Return the final URL after redirects; return original on failure."""
    try:
        resp = requests.head(url, allow_redirects=True, timeout=REQUEST_TIMEOUT)
        return resp.url
    except requests.exceptions.RequestException as exc:
        logger.debug("Redirect check failed for %s: %s", url, exc)
        return url


async def enrich_url(url: str) -> dict:
    """Route a URL to the appropriate enrichment function."""
    resolved = _follow_redirect(url)

    if "github.com" in resolved:
        match = re.match(r"https?://github\.com/([^/?#]+)/([^/?#]+)", resolved)
        if match:
            return enrich_github(url, match.group(1), match.group(2))

    if "gitlab.com" in resolved:
        return enrich_gitlab(url)

    if "pypi.org/project/" in resolved:
        package_name = resolved.split("pypi.org/project/")[1].split("/")[0]
        return enrich_pypi(url, package_name)

    sourceforge_patterns = (
        "sourceforge.net/projects/", "sf.net/p/", "sourceforge.net/p/"
    )
    if any(pat in resolved for pat in sourceforge_patterns):
        return await enrich_sourceforge(url)

    if "bitbucket.org" in resolved:
        match = re.match(r"https?://bitbucket\.org/([^/?#]+)/([^/?#]+)", resolved)
        if match:
            return enrich_bitbucket(url, match.group(1), match.group(2))

    if "git.bioconductor" in resolved:
        return {"url": url, "url_type": "bioconductor_git", "retrieved_at": _now_utc()}

    return await enrich_generic(url)


# ── Per-case download ──────────────────────────────────────────────────────────

async def download_case(
    case_id: str,
    pair: list[dict],
    evidence_dir: Path,
    manifest_path: Path,
) -> None:
    case_dir = evidence_dir / case_id
    done_marker = case_dir / "record_b.json"

    if done_marker.exists():
        logger.info("SKIP  %s (already complete)", case_id)
        return

    if len(pair) != 2:
        logger.warning("SKIP  %s: expected 2 records, got %d", case_id, len(pair))
        return

    case_dir.mkdir(parents=True, exist_ok=True)
    logger.info("START %s", case_id)

    for label, record in zip(("a", "b"), pair):
        urls = collect_urls(record.get("data", {}))
        evidence_items: list[dict] = []

        for url in urls:
            await asyncio.sleep(FETCH_DELAY)
            logger.info("  %s  [%s]  %s", case_id, label, url)

            try:
                enriched = await enrich_url(url)
            except Exception as exc:
                # Last-resort catch: log and continue so one bad URL doesn't
                # abort the whole case. enrich_* functions handle their own
                # specific exceptions; this catches unexpected failures only.
                logger.error(
                    "  %s  unexpected error fetching %s: %s", case_id, url, exc
                )
                enriched = {
                    "url": url,
                    "url_type": "unknown",
                    "retrieved_at": _now_utc(),
                    "error": f"unexpected: {exc}",
                }

            evidence_items.append(enriched)

            manifest_entry = {
                "case_id": case_id,
                "record": label,
                "url": url,
                "url_type": enriched.get("url_type", "unknown"),
                "retrieved_at": enriched.get("retrieved_at"),
                "status": "error" if "error" in enriched else "ok",
                "error": enriched.get("error"),
            }
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(manifest_entry, ensure_ascii=False) + "\n")

        out = {
            "case_id": case_id,
            "record": label,
            "original_metadata": record,
            "evidence": evidence_items,
        }
        (case_dir / f"record_{label}.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False)
        )

    logger.info("DONE  %s", case_id)


# ── Entry point ────────────────────────────────────────────────────────────────

async def _run(conflicts_path: Path, evidence_dir: Path, sample: int | None) -> None:
    with conflicts_path.open(encoding="utf-8") as fh:
        raw: dict[str, list[dict]] = json.load(fh)

    keys = list(raw.keys())
    if sample is not None:
        keys = keys[:sample]

    evidence_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = evidence_dir / "evidence_manifest.jsonl"

    logger.info(
        "Processing %d cases from %s (sample=%s)",
        len(keys),
        conflicts_path,
        sample,
    )

    for key in keys:
        case_id = case_id_from_key(key)
        await download_case(case_id, raw[key], evidence_dir, manifest_path)

    logger.info("Finished. Manifest: %s", manifest_path)


def _load_dotenv() -> None:
    """Walk up from this file looking for a .env and load it into os.environ."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / ".env"
        if candidate.exists():
            with candidate.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("'\"")
                    os.environ.setdefault(key, value)
            logger.info("Loaded .env from %s", candidate)
            return


if __name__ == "__main__":
    # Load .env before anything else so tokens are available for module-level reads.
    _load_dotenv()

    # Re-initialise token headers after .env is loaded.
    GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
    GITLAB_TOKEN = os.environ.get("GITLAB_TOKEN")
    GITHUB_API_HEADERS.clear()
    GITHUB_API_HEADERS.update(
        {
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
        }
        if GITHUB_TOKEN
        else {"Accept": "application/vnd.github+json"}
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Download web evidence for all conflict pairs."
    )
    parser.add_argument(
        "--conflicts",
        type=Path,
        default=Path("data/raw/enriched_pairs.14052026.json"),
        help="Path to the conflict-pairs JSON file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/evidence"),
        help="Directory to write per-case evidence",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N cases (for testing)",
    )
    args = parser.parse_args()
    asyncio.run(_run(args.conflicts, args.output_dir, args.sample))
