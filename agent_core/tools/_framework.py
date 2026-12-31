"""Framework-manager-backed builtin tools.

Each tool only touches state already wired onto the Agent by run_daemon
(retrieval, websearch, allowlist, channels, learning, config) plus
agent.fetcher which agents must expose in setup() if they want FetchUrl.

Deviations from the original plan (method names verified against real modules):
  - RetrievalClient: .search(query, limit=N) not .query()
    Result dicts use keys: id, name, collection, summary, tags, score
  - LearningManager: .add(title, body, source) not .add_candidate()
    Returns a slug string.
  - FetchUrl: uses ctx.agent.fetcher.fetch(url) (URLFetcher instance the agent
    must wire in setup()) + ctx.agent.allowlist.is_allowed(url) check.
    There is no module-level fetch_and_extract() entry point.
  - UpdateScratch: ChannelStore has no .scratchpad() method; Scratchpad is
    constructed directly from ctx.agent.config attrs.
  - WebSearchClient: .search(query) -> list[SearchResult] — matches plan.
"""
from __future__ import annotations

import json

from agent_core.scratchpad import Scratchpad, ScratchpadTooLarge
from agent_core.tools.base import Tool


_MAX_SECTIONS = 200


def _truncate(s: str | None, n: int) -> str:
    """Normalize and truncate a string to n chars, with '…' suffix when cut.

    Newlines collapse to spaces; outer whitespace strips. If `s` exceeds
    `n` chars, cut at `n - 1` and append `…`. Any trailing whitespace at
    the cut point is trimmed before the ellipsis, so cuts that land right
    after a word produce a clean "word…" rather than "word …".

    Does NOT back up to the prior word boundary when the cut lands inside
    a word. Callers needing strict word-boundary truncation should use a
    different helper.
    """
    s = (s or "").replace("\n", " ").strip()
    if len(s) <= n:
        return s
    # Reserve one char for the ellipsis; rstrip removes trailing space if the
    # cut landed right after a word.
    return s[: n - 1].rstrip() + "…"


class FetchUrl(Tool):
    """Fetch a URL through the agent's allowlist and return extracted text."""

    name = "fetch_url"
    description = (
        "Fetch a URL through the agent's allowlist and return extracted text content. "
        "Only URLs whose domain is on the allowlist are fetched."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch."},
        },
        "required": ["url"],
    }
    requires = ("allowlist", "fetcher")

    async def run(self, args, ctx):
        url = (args.get("url") or "").strip()
        if not url:
            return "Error: 'url' parameter is required."
        if not ctx.agent.allowlist.is_allowed(url):
            return (
                f"Error: URL not allowed by allowlist: {url}\n"
                "Add its domain to the allowlist file in the vault, then retry."
            )
        try:
            doc = await ctx.agent.fetcher.fetch(url)
        except Exception as exc:
            return f"Fetch error: {exc}"
        title = getattr(doc, "title", "") or ""
        body = getattr(doc, "text", "") or ""
        if title:
            return f"# {title}\n\n{body}"
        return body or "(empty page)"


class SearchVault(Tool):
    """Semantic search over the vault via the retrieval service."""

    name = "search_vault"
    description = (
        "Search the vault by meaning and exact words, optionally filtered by `tags`. Returns JSON: "
        "{status, query, count, results: [{path, name, summary, score}]}, best "
        "first. A result may also have the matching `passage`, its `heading`, and "
        "its `lines` [first, last] in the file; one file can match more than once. "
        "Use the `path` field directly for cat/edit/grep. "
        "Pass `doc_id` instead of `query` to fetch a known document directly "
        "(skips search, returns its full content)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {
                "type": "integer",
                "description": "Cap on results (default 5, max 20).",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tag filter (AND-ed with the query).",
            },
            "doc_id": {
                "type": "string",
                "description": "Fetch this document by id directly (skips search).",
            },
        },
        "required": [],
    }
    requires = ("retrieval",)

    async def run(self, args, ctx):
        doc_id = (args.get("doc_id") or "").strip()
        if doc_id:
            try:
                doc = await ctx.agent.retrieval.get_document(doc_id)
            except Exception as exc:
                return json.dumps({
                    "status": "error",
                    "doc_id": doc_id,
                    "reason": f"Fetch error: {type(exc).__name__}: {exc}",
                })
            return json.dumps({
                "status": "ok",
                "doc_id": doc_id,
                "name": doc.get("name", ""),
                "content": doc.get("content", ""),
            })
        query = (args.get("query") or "").strip()
        if not query:
            return json.dumps({
                "status": "error",
                "reason": "'query' or 'doc_id' is required.",
            })
        max_results = max(1, min(int(args.get("max_results", 5)), 20))
        tags = args.get("tags") or None
        try:
            results = await ctx.agent.retrieval.search(query, limit=max_results, tags=tags)
        except Exception as exc:
            return json.dumps({
                "status": "error",
                "query": query,
                "reason": f"Search error: {type(exc).__name__}: {exc}",
            })
        structured = []
        for r in results:
            if isinstance(r, dict):
                id_val = r.get("id", "")
                name = r.get("name") or id_val
                summary = r.get("summary", "")
                score = r.get("score", 0.0)
            else:
                id_val = getattr(r, "id", "")
                name = getattr(r, "name", None) or id_val
                summary = getattr(r, "summary", "")
                score = getattr(r, "score", 0.0)
            entry = {
                "path": f"{id_val}.md" if id_val else "",
                "name": name,
                "summary": _truncate(summary, 200),
                "score": round(float(score), 3),
            }
            # Older retrieval servers match whole documents and send no passage.
            # The text is passed on as it is: its line breaks matter in code.
            if isinstance(r, dict) and r.get("passage"):
                entry["passage"] = r["passage"]
                entry["heading"] = r.get("heading", "")
                entry["lines"] = r.get("lines")
            structured.append(entry)
        return json.dumps({
            "status": "ok",
            "query": query,
            "count": len(structured),
            "results": structured,
        })



class LookupName(Tool):
    """Every place an exact name appears in the vault, sorted by what it says."""

    name = "lookup_name"
    description = (
        "Find an exact name in the vault: an API call, class, command, file name or "
        "version, e.g. `Module.findExportByName` or `17.0.0`. Unlike search_vault it "
        "finds every place, in four groups: `changed` (says it was removed, replaced, "
        "deprecated or introduced), `documented` (a reference entry), `used` (in "
        "code) and `mentioned`. Check `changed` before you recommend a call or "
        "command: an older page may still use one that is gone. Open a place with "
        "its `path` and `line`."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "The exact name, not a question."},
            "max_results": {
                "type": "integer",
                "description": "Cap on places in each group (default 5, max 20).",
            },
        },
        "required": ["name"],
    }
    requires = ("retrieval",)

    async def run(self, args, ctx):
        name = str(args.get("name") or "").strip()
        if not name:
            return json.dumps({"status": "error", "reason": "'name' is required."})
        try:
            limit = max(1, min(int(args.get("max_results") or 5), 20))
            found = await ctx.agent.retrieval.lookup(name, limit=limit)
        except Exception as exc:
            return json.dumps({
                "status": "error",
                "name": name,
                "reason": f"Lookup error: {type(exc).__name__}: {exc}",
            })
        result = {"status": "ok", "name": found.get("name", name), "counts": found.get("counts", {})}
        for group in ("changed", "documented", "used", "mentioned"):
            places = []
            for place in found.get(group) or []:
                entry = {
                    "path": f"{place['id']}.md", "line": place["line"],
                    "heading": place.get("heading", ""), "text": place["text"],
                }
                if place.get("more_lines"):
                    entry["more_lines"] = place["more_lines"][:20]
                places.append(entry)
            if places:
                result[group] = places
        return json.dumps(result)


class Outline(Tool):
    """The headings of a vault file with the lines of each section."""

    name = "outline"
    description = (
        "List the headings of a vault file with the lines each section covers. Use it "
        "on a long file, then read only the section you need instead of the whole file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The `path` from a search_vault or lookup_name result.",
            },
        },
        "required": ["path"],
    }
    requires = ("retrieval",)

    async def run(self, args, ctx):
        path = str(args.get("path") or "").strip()
        if not path:
            return json.dumps({"status": "error", "reason": "'path' is required."})
        try:
            found = await ctx.agent.retrieval.get_outline(path.removesuffix(".md"))
        except Exception as exc:
            return json.dumps({
                "status": "error",
                "path": path,
                "reason": f"Outline error: {type(exc).__name__}: {exc}",
            })
        sections = [
            f"{s['lines'][0]}-{s['lines'][1]} {'#' * s['level']} {s['heading']}"
            for s in found.get("sections", [])
        ]
        result = {"status": "ok", "path": path, "total_lines": found.get("total_lines")}
        if len(sections) > _MAX_SECTIONS:
            result["not_shown"] = len(sections) - _MAX_SECTIONS
        result["sections"] = sections[:_MAX_SECTIONS]
        return json.dumps(result)


class SearchWeb(Tool):
    """Search the web via the agent's SearxNG instance."""

    name = "search_web"
    description = (
        "Search the web via the agent's SearxNG instance. "
        "Returns title, URL, and snippet for each result (no page content fetched)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {
                "type": "integer",
                "description": "Cap on results (default 5, max 10).",
            },
        },
        "required": ["query"],
    }
    requires = ("websearch",)

    async def run(self, args, ctx):
        query = (args.get("query") or "").strip()
        if not query:
            return "Error: 'query' parameter is required."
        max_results = max(1, min(int(args.get("max_results", 5)), 10))
        try:
            results = await ctx.agent.websearch.search(query)
        except Exception as exc:
            return f"Search error: {exc}"
        results = results[:max_results]
        if not results:
            return f"No web results for: {query}"
        lines = [f"Found {len(results)} result(s) for '{query}':"]
        for r in results:
            lines.append(f"  {r.title}")
            lines.append(f"    {r.url}")
            snippet = (r.snippet or "").strip().replace("\n", " ")[:200]
            if snippet:
                lines.append(f"    {snippet}")
        return "\n".join(lines)


class UpdateScratch(Tool):
    """Replace the scratchpad for the current channel."""

    name = "update_scratch"
    description = (
        "Replace the scratchpad for the current channel. "
        "Persisted across turns; size-capped per config. "
        "REPLACES the scratchpad wholesale — prior content is discarded."
    )
    parameters = {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Replacement scratchpad content (markdown ok).",
            },
        },
        "required": ["text"],
    }
    requires = ("config",)

    async def run(self, args, ctx):
        text = args.get("text", "")
        cfg = ctx.agent.config
        try:
            sp = Scratchpad(
                vault_path=cfg.vault_path,
                agent_name=ctx.agent.name,
                channel_id=ctx.channel_id,
                max_bytes=cfg.scratchpad_max_bytes,
            )
            sp.write(text)
        except ScratchpadTooLarge as exc:
            return (
                f"Error: scratchpad too large. "
                f"Proposed {exc.proposed_bytes} bytes, cap is {exc.max_bytes}. "
                "Shorten the content and retry."
            )
        except Exception as exc:
            return f"Scratchpad error: {exc}"
        return f"Scratchpad updated ({len(text.encode())} bytes)."


class AddLearning(Tool):
    """Capture a durable lesson as a learning candidate."""

    name = "add_learning"
    description = (
        "Capture a durable lesson as a learning candidate. "
        "Requires a short title and a 1-3 sentence body."
    )
    parameters = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Short title for the lesson."},
            "body": {"type": "string", "description": "1-3 sentence body."},
        },
        "required": ["title", "body"],
    }
    requires = ("learning",)

    async def run(self, args, ctx):
        title = (args.get("title") or "").strip()
        body = (args.get("body") or "").strip()
        if not title or not body:
            return "Error: 'title' and 'body' are both required."
        try:
            # LearningManager.add(title, body, source) -> slug string
            slug = ctx.agent.learning.add(title=title, body=body, source="agent_tool")
        except Exception as exc:
            return f"Learning error: {exc}"
        return f"Added learning: {slug}"
