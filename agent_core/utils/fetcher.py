"""URLFetcher — fetch URLs, extract main content, enforce limits.

Performs:
  1. Streamed download with byte cap (rejects oversized responses mid-stream)
  2. Content-Type validation (only text/html, text/plain, application/xhtml+xml)
  3. Content-Length header check where available
  4. trafilatura extraction (strips nav/footer/ads, keeps article body and code samples)
  5. SHA-256 hashing for provenance
  6. Private IP / reserved address blocklist (SSRF defense-in-depth)
  7. Redirects within the same site only, with every address checked
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import ipaddress
import re
import socket as _socket
from urllib.parse import urlparse

import httpx
import trafilatura


_TITLE_RE = re.compile(r"<title[^>]*>([^<]+)</title>", re.IGNORECASE)

# React's call that moves a streamed block into its place: $RC("B:3","S:3").
_STREAMED_RE = re.compile(r"""\$RC\(["']([^"']+)["'],\s*["']([^"']+)["']""")

# A list item with the opening fence of its sample at the end of the line.
_FENCE_IN_ITEM_RE = re.compile(r"^(\s*(?:[-*]|\d+\.) .*?\S) (```\w*)$", re.MULTILINE)


class FetchError(Exception):
    """Raised when a URL can't be fetched for safety/correctness reasons."""


_PRIVATE_NETWORKS = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]

_ALLOWED_SCHEMES = ("http", "https")


def _is_private_ip(ip_str: str) -> bool:
    """Return True if ip_str falls in a private/reserved range."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return addr.is_private or addr.is_reserved or any(addr in net for net in _PRIVATE_NETWORKS)


def check_url_safety(url: str) -> None:
    """Raise FetchError if URL targets a private/reserved address or bad scheme.

    Resolves hostname via DNS to catch rebinding attacks.
    Note: TOCTOU gap exists between this DNS check and httpx's connection.
    A short-TTL record could return a public IP here and private IP at
    connect time. This is defense-in-depth, not a complete solution.
    """
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise FetchError(f"blocked: scheme '{parsed.scheme}' not allowed")

    hostname = parsed.hostname
    if not hostname:
        raise FetchError("blocked: no hostname in URL")

    # Check if hostname is already a literal IP
    try:
        addr = ipaddress.ip_address(hostname)
        if _is_private_ip(hostname):
            raise FetchError(f"blocked: {hostname} is a private/reserved address")
        return
    except ValueError:
        pass  # Not a literal IP, resolve via DNS

    # DNS resolution check
    try:
        results = _socket.getaddrinfo(hostname, None, _socket.AF_UNSPEC, _socket.SOCK_STREAM)
        for family, _, _, _, sockaddr in results:
            ip_str = sockaddr[0]
            if _is_private_ip(ip_str):
                raise FetchError(f"blocked: {hostname} resolves to private address {ip_str}")
    except _socket.gaierror:
        pass  # DNS failure — let httpx handle it with a proper timeout error


ALLOWED_CONTENT_TYPES = (
    "text/html",
    "text/plain",
    "application/xhtml+xml",
)


@dataclass
class FetchResult:
    url: str
    title: str
    text: str
    content_hash: str
    byte_size: int


def extract_markdown(html: str) -> str:
    """The main content of a page as markdown, with its code samples.

    trafilatura loses the samples of several common site builders. Each step
    below takes away one reason, without touching the rest of the page.
    """
    tree = trafilatura.load_html(html)
    if tree is None:
        return ""
    _place_streamed_blocks(tree, html)
    # It drops every <figure> as an image. Jekyll puts code samples in them.
    for figure in list(tree.iter("figure")):
        if figure.find(".//pre") is not None:
            figure.drop_tag()
    # It takes a sample with a link on every line, as MkDocs numbers them, for a
    # list of links.
    for link in tree.xpath("//pre//a"):
        link.drop_tag()
    # It drops blocks by words in the class. In Tailwind's styling rules, such as
    # `wide:no-sidebar:w-full`, those words say nothing about the content.
    for element in tree.xpath("//*[contains(@class, ':')]"):
        names = [n for n in element.get("class").split() if ":" not in n]
        element.set("class", " ".join(names))
    text = trafilatura.extract(tree, output_format="markdown") or ""
    # A fence counts only at the start of a line. Left in the item, it would turn
    # the rest of the file inside out: code read as text and text as code.
    return _FENCE_IN_ITEM_RE.sub(r"\1\n\2", text)


def _place_streamed_blocks(tree, html: str) -> None:
    """Do what React's inline script does in a browser.

    A streamed page leaves <template id="B:3"> where a block belongs and sends
    the block later, in <div hidden id="S:3"> at the end of the body.
    """
    pairs = _STREAMED_RE.findall(html)
    if not pairs:
        return
    by_id = {e.get("id"): e for e in tree.iter("template", "div") if e.get("id")}
    for place_id, block_id in pairs:
        place, block = by_id.pop(place_id, None), by_id.pop(block_id, None)
        if place is None or block is None or place.tag != "template":
            continue
        if place is block or block in place.iterancestors():
            continue
        block.drop_tree()
        block.attrib.pop("hidden", None)
        place.addprevious(block)
        place.drop_tree()


_REDIRECTS = (301, 302, 303, 307, 308)
_MAX_REDIRECTS = 5
_SIGN_IN_RE = re.compile(r"/(?:wp-)?(?:log[-_]?in|sign[-_]?in|sso)(?:\.\w+)?(?:/|$)", re.IGNORECASE)


def _redirect_target(url: httpx.URL, location: str) -> httpx.URL:
    """Where a redirect leads. Raises FetchError if that is another site, or
    not the page that was asked for."""
    # httpx parses both sides here and also connects, so the host compared is
    # the host asked. It has already refused a malformed location.
    target = url.join(location)

    def refuse(why: str) -> FetchError:
        return FetchError(f"redirect not followed ({why}: {target})")

    if target.host.removeprefix("www.") != url.host.removeprefix("www."):
        raise refuse("to another site")
    if target.scheme not in (url.scheme, "https"):
        raise refuse("to a less secure address")
    # httpx gives None for the scheme's own port.
    if target.port != url.port:
        raise refuse("to another port")
    # Sites send visitors here instead of a page that is gone or private.
    if target.path == "/" and url.path != "/":
        raise refuse("to the home page")
    if _SIGN_IN_RE.search(target.path) and not _SIGN_IN_RE.search(url.path):
        raise refuse("to a sign-in page")
    return target


class URLFetcher:
    def __init__(self, max_bytes: int, timeout: int) -> None:
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.headers = {"User-Agent": "PAL/1.0 (+personal knowledge base)"}

    @asynccontextmanager
    async def open(self, url: str) -> AsyncIterator[httpx.Response]:
        """GET a URL and yield the response, its body not read yet.

        Redirects are followed within the same site, such as from /docs to
        /docs/, http to https, or to or from www. Every address is checked
        first. A redirect anywhere else raises FetchError: the caller, and any
        allowlist, approved this site only.
        """
        async with httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=False,
            headers=self.headers,
        ) as client:
            try:
                target = httpx.URL(url)
            except httpx.InvalidURL as exc:
                raise FetchError(f"bad address: {exc}") from exc
            for _ in range(_MAX_REDIRECTS + 1):
                check_url_safety(str(target))
                async with client.stream("GET", target) as resp:
                    if resp.status_code not in _REDIRECTS:
                        yield resp
                        return
                    target = _redirect_target(target, resp.headers.get("location", ""))
            raise FetchError(f"redirect not followed (more than {_MAX_REDIRECTS} in a row)")

    async def fetch(self, url: str) -> FetchResult:
        """Fetch a URL and return extracted main content."""
        async with self.open(url) as resp:
            if resp.status_code >= 400:
                raise FetchError(f"HTTP {resp.status_code} for {url}")

            ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if not ct:
                raise FetchError("missing Content-Type header")
            if not any(ct.startswith(t) for t in ALLOWED_CONTENT_TYPES):
                raise FetchError(f"rejected content type: {ct}")

            cl = resp.headers.get("content-length")
            if cl:
                try:
                    cl_int = int(cl)
                except ValueError:
                    raise FetchError(f"invalid Content-Length header: {cl}")
                if cl_int > self.max_bytes:
                    raise FetchError(f"response too large (Content-Length: {cl})")

            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > self.max_bytes:
                    raise FetchError(f"response too large (exceeded {self.max_bytes} bytes)")
                chunks.append(chunk)
            raw = b"".join(chunks)

        try:
            html = raw.decode("utf-8", errors="replace")
        except Exception as exc:
            raise FetchError(f"decode error: {exc}")

        text = extract_markdown(html)

        # Prefer the HTML <title> tag; fall back to trafilatura metadata (h1, og:title, etc.)
        m = _TITLE_RE.search(html)
        if m:
            title = m.group(1).strip()
        else:
            metadata = trafilatura.extract_metadata(html)
            title = metadata.title if metadata and metadata.title else ""

        content_hash = hashlib.sha256(raw).hexdigest()

        return FetchResult(
            url=url,
            title=title,
            text=text,
            content_hash=content_hash,
            byte_size=len(raw),
        )
