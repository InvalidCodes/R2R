"""Sanitize world-model-generated HTML before rendering.

World-model HTML is untrusted code (doc 7.6: 安全). Defense in depth:
  1. this module strips <script>/event handlers and neutralizes external URLs;
  2. render.py aborts all http(s) requests at the browser route layer;
  3. the renderer container runs with --network none and a read-only fs.

Also injects a determinism stylesheet (kill animations/transitions/caret/scrollbars).
Only attribute/CSS URL contexts are rewritten -- visible text content is never
touched, so layout-relevant text stays faithful to the world model's output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SCRIPT_BLOCK = re.compile(r"<script\b[^>]*>.*?</script\s*>", re.I | re.S)
_SCRIPT_LONE = re.compile(r"<script\b[^>]*/?>", re.I)
_EVENT_ATTR = re.compile(r"""\son\w+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""", re.I)
_BASE_TAG = re.compile(r"<base\b[^>]*>", re.I)
_META_REFRESH = re.compile(r"<meta\b[^>]*http-equiv\s*=\s*['\"]?refresh[^>]*>", re.I)
_ATTR_URL = re.compile(
    r"""((?:src|href|srcset|poster|data-src|xlink:href)\s*=\s*["'])(?:https?:)?//[^"']*(["'])""",
    re.I,
)
_CSS_URL = re.compile(r"""url\(\s*["']?(?:https?:)?//[^)"']*["']?\s*\)""", re.I)
_CSS_IMPORT = re.compile(r"@import\s+[^;]+;", re.I)

DETERMINISM_STYLE = (
    "<style data-r2r=\"determinism\">"
    "*,*::before,*::after{animation:none!important;transition:none!important;"
    "caret-color:transparent!important}"
    "html{scrollbar-width:none}::-webkit-scrollbar{display:none}"
    "</style>"
)


@dataclass
class SanitizeReport:
    scripts_removed: int = 0
    event_attrs_removed: int = 0
    urls_neutralized: int = 0
    tags_removed: int = 0
    notes: list[str] = field(default_factory=list)


def sanitize_html(html: str) -> tuple[str, SanitizeReport]:
    rep = SanitizeReport()

    html, n = _SCRIPT_BLOCK.subn("", html)
    rep.scripts_removed += n
    html, n = _SCRIPT_LONE.subn("", html)
    rep.scripts_removed += n

    html, n = _EVENT_ATTR.subn("", html)
    rep.event_attrs_removed += n

    html, n = _BASE_TAG.subn("", html)
    rep.tags_removed += n
    html, n = _META_REFRESH.subn("", html)
    rep.tags_removed += n

    html, n = _ATTR_URL.subn(r"\1about:blank\2", html)
    rep.urls_neutralized += n
    html, n = _CSS_URL.subn("url(about:blank)", html)
    rep.urls_neutralized += n
    html, n = _CSS_IMPORT.subn("", html)
    rep.urls_neutralized += n

    # determinism stylesheet, once
    if 'data-r2r="determinism"' not in html:
        if re.search(r"</head\s*>", html, re.I):
            html = re.sub(r"</head\s*>", DETERMINISM_STYLE + "</head>", html, count=1, flags=re.I)
        else:
            html = DETERMINISM_STYLE + html
            rep.notes.append("no <head>; determinism style prepended")

    return html, rep
