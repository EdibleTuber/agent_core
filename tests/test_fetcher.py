"""Tests for URLFetcher — fetch + extract + validate."""
import httpx
import pytest

from agent_core.utils.fetcher import URLFetcher, FetchResult, FetchError, extract_markdown


@pytest.fixture(autouse=True)
def _disable_blocklist_for_mock(monkeypatch, request):
    """Disable blocklist for tests that use the mock server on 127.0.0.1."""
    if "mock_inference_server" in request.fixturenames:
        monkeypatch.setattr("agent_core.utils.fetcher.check_url_safety", lambda url: None)


# ---- Blocklist tests ----


@pytest.mark.asyncio
async def test_fetch_rejects_private_ip_127():
    """Fetcher must reject localhost URLs."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://127.0.0.1:8080/secret")


@pytest.mark.asyncio
async def test_fetch_rejects_private_ip_10():
    """Fetcher must reject 10.x.x.x range."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://10.0.0.1/internal")


@pytest.mark.asyncio
async def test_fetch_rejects_private_ip_172():
    """Fetcher must reject 172.16-31.x.x range."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://172.16.0.1/internal")


@pytest.mark.asyncio
async def test_fetch_rejects_private_ip_192_168():
    """Fetcher must reject 192.168.x.x range."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://192.168.1.1/admin")


@pytest.mark.asyncio
async def test_fetch_rejects_ipv6_localhost():
    """Fetcher must reject ::1."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://[::1]:8080/secret")


@pytest.mark.asyncio
async def test_fetch_rejects_file_scheme():
    """Fetcher must reject file:// URLs."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("file:///etc/passwd")


@pytest.mark.asyncio
async def test_fetch_rejects_ftp_scheme():
    """Fetcher must reject ftp:// URLs."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("ftp://internal-server/files")


@pytest.mark.asyncio
async def test_fetch_rejects_zero_ip():
    """Fetcher must reject 0.0.0.0 (commonly used SSRF bypass)."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://0.0.0.0:8080/secret")


@pytest.mark.asyncio
async def test_fetch_rejects_dns_rebinding():
    """Fetcher must reject hostnames that resolve to private IPs."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="blocked"):
        await fetcher.fetch("http://localhost:9999/page")


# ---- Existing tests ----


def test_fetcher_has_user_agent():
    """URLFetcher should configure a User-Agent header."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    assert fetcher.headers.get("User-Agent")
    assert "PAL" in fetcher.headers["User-Agent"]


@pytest.mark.asyncio
async def test_fetch_extracts_main_content(mock_inference_server):
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    result = await fetcher.fetch(f"{mock_inference_server}/page.html")
    assert isinstance(result, FetchResult)
    assert "main content" in result.text.lower() or "extract me" in result.text.lower()
    assert "nav junk" not in result.text.lower()
    assert result.url == f"{mock_inference_server}/page.html"
    assert result.title == "Test Page"


@pytest.mark.asyncio
async def test_fetch_rejects_too_large(mock_inference_server):
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="too large"):
        await fetcher.fetch(f"{mock_inference_server}/too-large")


@pytest.mark.asyncio
async def test_fetch_rejects_binary(mock_inference_server):
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="content type"):
        await fetcher.fetch(f"{mock_inference_server}/binary")


@pytest.mark.asyncio
async def test_fetch_404_raises(mock_inference_server):
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="404"):
        await fetcher.fetch(f"{mock_inference_server}/missing")


@pytest.mark.asyncio
async def test_fetch_result_has_hash(mock_inference_server):
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    result = await fetcher.fetch(f"{mock_inference_server}/page.html")
    assert result.content_hash
    assert len(result.content_hash) == 64  # sha256 hex


@pytest.mark.asyncio
async def test_fetch_respects_max_bytes_during_download(mock_inference_server):
    """If response streams more than max_bytes, fetch should abort."""
    fetcher = URLFetcher(max_bytes=1, timeout=10)
    with pytest.raises(FetchError, match="too large"):
        await fetcher.fetch(f"{mock_inference_server}/page.html")


@pytest.mark.asyncio
async def test_fetch_rejects_redirects(mock_inference_server):
    """A redirect to another site must be rejected (SSRF protection)."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="redirect"):
        await fetcher.fetch(f"{mock_inference_server}/redirect")


@pytest.mark.asyncio
async def test_fetch_rejects_missing_content_type(mock_inference_server):
    """Missing Content-Type header must be rejected."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    with pytest.raises(FetchError, match="Content-Type"):
        await fetcher.fetch(f"{mock_inference_server}/no-content-type")


@pytest.mark.asyncio
async def test_fetch_preserves_code_blocks(mock_inference_server):
    """Trafilatura markdown output should preserve code fences."""
    fetcher = URLFetcher(max_bytes=2_000_000, timeout=10)
    result = await fetcher.fetch(f"{mock_inference_server}/page-with-code.html")
    assert "```" in result.text


# ---- Code samples ----

_PROSE = "<p>" + "This paragraph explains the call in enough words to count as content. " * 4 + "</p>"
_SAMPLE = "<pre><code>const libc = load();\nlibc.open();\n</code></pre>"
_FENCED = "```\nconst libc = load();\nlibc.open();\n```"


def _page(body: str, end: str = "") -> str:
    return f"<html><body><article><h1>Title</h1>{_PROSE}{body}{_PROSE}</article>{end}</body></html>"


@pytest.mark.parametrize("body", [
    pytest.param(_SAMPLE, id="plain"),
    pytest.param(f'<figure class="highlight">{_SAMPLE}</figure>', id="in a figure"),
    pytest.param(
        '<div class="highlight"><pre><span></span><code>'
        '<a id="l1" name="l1" href="#l1"></a>const libc = load();\n'
        '<a id="l2" name="l2" href="#l2"></a>libc.open();\n</code></pre></div>',
        id="a link on every line",
    ),
    pytest.param(f'<div class="box wide:no-sidebar:w-full">{_SAMPLE}</div>', id="styling rule in the class"),
])
def test_code_samples_are_kept(body):
    assert _FENCED in extract_markdown(_page(body))


def test_a_sample_in_a_list_starts_on_its_own_line():
    text = extract_markdown(_page(f"<ol><li><p>Clean up the data:</p>{_SAMPLE}</li><li>Then restart it.</li></ol>"))
    assert f"1. Clean up the data:\n{_FENCED}\n" in text


def test_a_streamed_sample_lands_where_the_browser_would_put_it():
    html = _page(
        '<div><template id="B:1"></template></div><p>After the sample comes this closing remark.</p>',
        f'<div hidden id="S:1">{_SAMPLE}</div><script>$RC("B:1","S:1")</script>',
    )
    text = extract_markdown(html)
    assert text.index("explains the call") < text.index(_FENCED) < text.index("closing remark")


@pytest.mark.parametrize("ids", [("B:9", "S:1"), ("B:1", "S:9"), ("S:1", "S:1"), ("B:1", "B:1")])
def test_a_streamed_pair_that_does_not_fit_changes_nothing(ids):
    html = _page('<template id="B:1"></template>', f'<div hidden id="S:1">{_SAMPLE}</div>')
    script = f'<script>$RC("{ids[0]}","{ids[1]}")</script>'
    assert extract_markdown(html.replace("</body>", script + "</body>")) == extract_markdown(html)


def test_a_repeated_streamed_pair_is_placed_once():
    call = '$RC("B:1","S:1");'
    html = _page('<template id="B:1"></template>', f'<div hidden id="S:1">{_SAMPLE}</div><script>{call * 2}</script>')
    assert extract_markdown(html).count(_FENCED) == 1


def test_a_streamed_block_is_not_moved_into_itself():
    html = _page("", '<div hidden id="S:1"><template id="B:1"></template>x</div><script>$RC("B:1","S:1")</script>')
    assert "explains the call" in extract_markdown(html)


def test_images_and_sidebars_are_still_left_out():
    text = extract_markdown(_page(
        "<figure><img src='x.png'><p>A photo caption, long enough to pass for a paragraph of the text.</p></figure>"
        '<div class="sidebar wide:w-full">Subscribe to our newsletter</div>'
    ))
    assert "photo caption" not in text
    assert "Subscribe" not in text


@pytest.mark.parametrize("html", ["", "   ", "<html></html>"])
def test_a_page_without_content_gives_empty_text(html):
    assert extract_markdown(html) == ""


@pytest.mark.asyncio
async def test_fetch_uses_the_extraction_that_keeps_samples(mock_inference_server, monkeypatch):
    monkeypatch.setattr("agent_core.utils.fetcher.extract_markdown", lambda html: html.upper())
    result = await URLFetcher(max_bytes=2_000_000, timeout=10).fetch(f"{mock_inference_server}/page.html")
    assert "EXTRACT ME" in result.text


# ---- Redirects ----


@pytest.fixture
def site(monkeypatch):
    """Fake web: address -> where it redirects to, or None for a page.
    Returns that dict, and the addresses asked, in order."""
    web, asked = {}, []

    def handle(request):
        asked.append(str(request.url))
        to = web[str(request.url)]
        if to is None:
            return httpx.Response(200, html=_page("<p>Found it.</p>"))
        return httpx.Response(web.get("status", 302), headers={"location": to})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handle), **kw))
    # No DNS in tests: every name is a public address, except one.
    monkeypatch.setattr(
        "agent_core.utils.fetcher._socket.getaddrinfo",
        lambda host, *a: [(2, 1, 6, "", ("10.0.0.5" if host == "www.inside.example" else "93.184.216.34", 0))])
    return web, asked


@pytest.mark.asyncio
@pytest.mark.parametrize("start, to, end", [
    ("https://a.example/docs", "/docs/", "https://a.example/docs/"),
    ("https://a.example/docs", "https://a.example/docs/", "https://a.example/docs/"),
    ("http://a.example/docs", "https://a.example/docs", "https://a.example/docs"),
    ("https://a.example/docs", "https://www.a.example/docs", "https://www.a.example/docs"),
    ("https://www.a.example/docs", "https://a.example/docs", "https://a.example/docs"),
    ("https://www.a.example/", "https://a.example/", "https://a.example/"),
])
async def test_a_redirect_within_the_site_is_followed(site, start, to, end):
    web, asked = site
    web.update({start: to, end: None})
    result = await URLFetcher(max_bytes=2_000_000, timeout=10).fetch(start)
    assert "Found it." in result.text
    assert result.url == start
    assert asked == [start, end]


@pytest.mark.asyncio
@pytest.mark.parametrize("to, why", [
    ("https://b.example/docs/", "another site"),
    ("//b.example/docs/", "another site"),
    ("https://docs.a.example/", "another site"),
    ("https://a.example.b.example/docs/", "another site"),
    ("https://a.example@b.example/docs/", "another site"),
    ("https://a.example\\@b.example/docs/", "another site"),
    ("https://127.0.0.1/docs/", "another site"),
    ("file:///etc/passwd", "another site"),
    ("http://a.example/docs/", "less secure"),
    ("https://a.example:8443/docs/", "another port"),
    ("/", "home page"),
    ("/login?next=/docs", "sign-in page"),
    ("/users/sign_in/", "sign-in page"),
    ("/wp-login.php", "sign-in page"),
    ("", "in a row"),
])
async def test_other_redirects_are_refused_without_asking(site, to, why):
    web, asked = site
    web["https://a.example/docs"] = to
    with pytest.raises(FetchError, match=f"redirect not followed.*{why}"):
        await URLFetcher(max_bytes=2_000_000, timeout=10).fetch("https://a.example/docs")
    assert set(asked) == {"https://a.example/docs"}
    assert len(asked) <= 6


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_every_kind_of_redirect_is_followed(site, status):
    web, _ = site
    web.update({"status": status, "https://a.example/docs": "/docs/", "https://a.example/docs/": None})
    result = await URLFetcher(max_bytes=2_000_000, timeout=10).fetch("https://a.example/docs")
    assert "Found it." in result.text


@pytest.mark.asyncio
async def test_a_malformed_redirect_is_an_error(site):
    web, asked = site
    web["https://a.example/docs"] = "https://a.example:bad/docs/"
    with pytest.raises(httpx.RemoteProtocolError):
        await URLFetcher(max_bytes=2_000_000, timeout=10).fetch("https://a.example/docs")
    assert asked == ["https://a.example/docs"]


@pytest.mark.asyncio
async def test_the_address_after_a_redirect_is_checked_too(site):
    web, asked = site
    web["https://inside.example/docs"] = "https://www.inside.example/docs"
    with pytest.raises(FetchError, match="private address"):
        await URLFetcher(max_bytes=2_000_000, timeout=10).fetch("https://inside.example/docs")
    assert asked == ["https://inside.example/docs"]


@pytest.mark.asyncio
async def test_every_redirect_is_checked_not_only_the_first(site):
    web, asked = site
    web.update({"https://a.example/docs": "/docs/", "https://a.example/docs/": "https://b.example/"})
    with pytest.raises(FetchError, match="another site"):
        await URLFetcher(max_bytes=2_000_000, timeout=10).fetch("https://a.example/docs")
    assert asked == ["https://a.example/docs", "https://a.example/docs/"]
