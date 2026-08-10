from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def is_civitai_url(url: str) -> bool:
    hostname = urlsplit(url).hostname or ""
    return (
        hostname == "civitai.com"
        or hostname.endswith(".civitai.com")
        or hostname == "civitai.red"
    )


def authenticated_civitai_url(url: str, token: str) -> str:
    if not token or not is_civitai_url(url):
        return url
    parsed = urlsplit(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.pop("fileId", None)
    query["token"] = token
    return urlunsplit(
        (
            parsed.scheme,
            "civitai.com",
            parsed.path,
            urlencode(query),
            parsed.fragment,
        ),
    )
