"""HTML/SVG building blocks for the StudyMate AI UI.

Everything is plain HTML + inline SVG: no JavaScript, no CDN, no image files, so the UI works offline.
All user-provided or dataset text must pass through `esc()` before it is embedded.
"""

from __future__ import annotations

from html import escape
from urllib.parse import quote

# Stroke icons (24x24 viewBox).
ICONS = {
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "folder": '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/>',
    "notes": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
             '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
    "list": '<line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/>'
            '<line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/>',
    "clip": '<path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"/>',
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
}

# (foreground, soft background) - tuned for the dark theme
TONES = {
    "violet": ("#b9a6ff", "rgba(139,108,255,.16)"),
    "green": ("#6ee7a0", "rgba(34,197,94,.14)"),
    "amber": ("#fcd34d", "rgba(245,158,11,.15)"),
    "blue": ("#93c5fd", "rgba(59,130,246,.16)"),
    "rose": ("#fda4af", "rgba(244,63,94,.15)"),
    "slate": ("#aab0c4", "rgba(148,163,184,.14)"),
}


def esc(text) -> str:
    return escape(str(text), quote=True)


def icon(name: str, size: int = 22, color: str = "currentColor", stroke: float = 2.0) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{ICONS[name]}</svg>')


def icon_uri(name: str, color: str) -> str:
    """CSS url() for an icon, used by buttons (Gradio buttons cannot hold HTML)."""
    return 'url("data:image/svg+xml,' + quote(icon(name, 24, color)) + '")'


def pill(text: str, tone: str = "violet", icon_name: str | None = None) -> str:
    fg, bg = TONES[tone]
    ico = icon(icon_name, 13) if icon_name else ""
    return f'<span class="pill" style="color:{fg};background:{bg}">{ico}{esc(text)}</span>'


def not_connected_pill(text: str = "Model not connected") -> str:
    return pill(text, "slate", "cpu")


def section_head(title: str, icon_name: str | None = None, tone: str = "violet", right: str = "") -> str:
    fg, _ = TONES[tone]
    ico = f'<span class="sec-ico" style="color:{fg}">{icon(icon_name, 22)}</span>' if icon_name else ""
    return f'<div class="sec-head"><h3>{ico}{esc(title)}</h3><div>{right}</div></div>'


def notice(kind: str, title: str, body: str) -> str:
    """kind: info | warn | error | success | soon. `body` may contain trusted HTML."""
    ico = {"info": "info", "warn": "alert", "error": "x", "success": "check", "soon": "clock"}[kind]
    return (f'<div class="notice notice-{kind}"><span class="notice-ico">{icon(ico, 20)}</span>'
            f'<div><strong>{esc(title)}</strong><div class="notice-body">{body}</div></div></div>')


def table(headers: list[str], rows: list[list[str]], empty: str = "Nothing to show.") -> str:
    """Cells are escaped unless wrapped as ('html', value)."""
    def cell(v):
        return v[1] if isinstance(v, tuple) and v and v[0] == "html" else esc(v)
    if not rows:
        return f'<div class="empty">{esc(empty)}</div>'
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
