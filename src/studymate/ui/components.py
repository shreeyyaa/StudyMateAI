"""HTML/SVG building blocks for the StudyMate AI UI.

Everything is plain HTML + inline SVG: no JavaScript, no CDN, no image files, so the UI works offline.
All user-provided or dataset text must pass through `esc()` before it is embedded.
"""

from __future__ import annotations

from html import escape
from urllib.parse import quote

# Stroke icons (24x24 viewBox).
ICONS = {
    "home": '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>',
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "trophy": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/>'
              '<path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/>'
              '<path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
    "folder": '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>',
    "chart": '<line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="16"/>',
    "settings": '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38'
                'a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73'
                'l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25'
                'a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74'
                'l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
                '<circle cx="12" cy="12" r="3"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 10h.01"/><path d="M12 10h.01"/><path d="M16 10h.01"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/>'
            '<path d="M9 18h6"/><path d="M10 22h4"/>',
    "notes": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
             '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "minus": '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/>',
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "cap": '<path d="M22 10v6"/><path d="M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" x2="4" y1="22" y2="15"/>',
    "alert": '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "chevron": '<path d="m9 18 6-6-6-6"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
    "bookmark": '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/>',
    "list": '<line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/>'
            '<line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/>',
}

# (foreground, soft background)
TONES = {
    "violet": ("#6d4aff", "#efeaff"),
    "green": ("#16a34a", "#e3f7ea"),
    "amber": ("#f59e0b", "#fff3d6"),
    "blue": ("#2563eb", "#e3edff"),
    "rose": ("#e11d48", "#ffe4ea"),
    "slate": ("#64748b", "#eef1f6"),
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


def icon_badge(name: str, tone: str = "violet", size: int = 52) -> str:
    fg, bg = TONES[tone]
    return (f'<span class="icon-badge" style="width:{size}px;height:{size}px;background:{bg};color:{fg}">'
            f'{icon(name, int(size * 0.46))}</span>')


def pill(text: str, tone: str = "violet", icon_name: str | None = None) -> str:
    fg, bg = TONES[tone]
    ico = icon(icon_name, 13) if icon_name else ""
    return f'<span class="pill" style="color:{fg};background:{bg}">{ico}{esc(text)}</span>'


def sample_pill() -> str:
    return pill("Sample data · preview", "amber", "info")


def draft_pill() -> str:
    return pill("Draft · unreviewed", "rose", "alert")


def not_connected_pill(text: str = "Model not connected") -> str:
    return pill(text, "slate", "cpu")


def page_header(title: str, subtitle: str, right: str = "") -> str:
    return (f'<div class="page-head"><div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'
            f'<div class="page-head-right">{right}</div></div>')


def section_head(title: str, icon_name: str | None = None, tone: str = "violet", right: str = "") -> str:
    fg, _ = TONES[tone]
    ico = f'<span class="sec-ico" style="color:{fg}">{icon(icon_name, 22)}</span>' if icon_name else ""
    return f'<div class="sec-head"><h3>{ico}{esc(title)}</h3><div>{right}</div></div>'


def notice(kind: str, title: str, body: str) -> str:
    """kind: info | warn | error | success | soon. `body` may contain trusted HTML."""
    ico = {"info": "info", "warn": "alert", "error": "x", "success": "check", "soon": "clock"}[kind]
    return (f'<div class="notice notice-{kind}"><span class="notice-ico">{icon(ico, 20)}</span>'
            f'<div><strong>{esc(title)}</strong><div class="notice-body">{body}</div></div></div>')


# ---------------------------------------------------------------- dashboard pieces

def hero_art() -> str:
    return """
<svg class="hero-art" viewBox="0 0 420 190" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="hg1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#8b6cff"/><stop offset="1" stop-color="#4f46e5"/></linearGradient>
    <linearGradient id="hg2" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff" stop-opacity=".95"/><stop offset="1" stop-color="#e9e4ff" stop-opacity=".9"/></linearGradient>
    <linearGradient id="hg3" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#3b82f6"/><stop offset="1" stop-color="#8b5cf6"/></linearGradient>
  </defs>
  <circle cx="215" cy="98" r="84" fill="#ffffff" opacity=".18"/>
  <circle cx="215" cy="98" r="62" fill="#ffffff" opacity=".16"/>
  <rect x="150" y="70" width="132" height="84" rx="10" fill="url(#hg1)"/>
  <rect x="158" y="78" width="116" height="66" rx="6" fill="url(#hg2)"/>
  <rect x="170" y="90" width="56" height="7" rx="3.5" fill="#6d4aff" opacity=".85"/>
  <rect x="170" y="104" width="88" height="6" rx="3" fill="#c7bdfb"/>
  <rect x="170" y="116" width="74" height="6" rx="3" fill="#c7bdfb"/>
  <rect x="170" y="128" width="40" height="6" rx="3" fill="url(#hg3)"/>
  <circle cx="252" cy="96" r="11" fill="#22c55e"/><path d="m246.5 96 4 4 7-8" stroke="#fff" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M132 154h168l-10 12H142z" fill="#3730a3" opacity=".9"/>
  <g transform="translate(66 52)"><circle r="30" fill="#ffffff" opacity=".9"/><g transform="translate(-14 -14)" stroke="#6d4aff" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" transform="scale(1.15)"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" transform="scale(1.15)"/></g></g>
  <g transform="translate(330 46)"><circle r="26" fill="#ffffff" opacity=".9"/><circle r="15" stroke="#6d4aff" stroke-width="2.4" fill="none"/><circle r="8" stroke="#6d4aff" stroke-width="2.4" fill="none"/><circle r="2.6" fill="#6d4aff"/></g>
  <g transform="translate(372 120)"><circle r="20" fill="#fff7db" opacity=".95"/><g transform="translate(-11 -12)" stroke="#f59e0b" stroke-width="2.2" fill="none" stroke-linecap="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></g></g>
  <g fill="#ffffff" opacity=".85"><path d="M110 120l3 7 7 3-7 3-3 7-3-7-7-3 7-3z"/><path d="M300 150l2 4.5 4.5 2-4.5 2-2 4.5-2-4.5-4.5-2 4.5-2z"/><circle cx="120" cy="30" r="3"/><circle cx="292" cy="22" r="2.5"/><circle cx="398" cy="70" r="2.5"/></g>
</svg>"""


def banner(title: str, subtitle: str, extra: str = "") -> str:
    return (f'<div class="hero"><div class="hero-text"><h2>{esc(title)} <span class="wave">👋</span></h2>'
            f'<p>{esc(subtitle)}</p>{extra}</div><div class="hero-visual">{hero_art()}'
            f'<div class="hero-script">Study Smart…<br>Achieve More…</div></div></div>')


def stat_cards(stats: list[dict]) -> str:
    cards = []
    for s in stats:
        cards.append(
            f'<div class="stat">{icon_badge(s["icon"], s["tone"], 60)}<div class="stat-body">'
            f'<div class="stat-label">{esc(s["label"])}</div><div class="stat-value">{esc(s["value"])}</div>'
            f'<div class="stat-delta">{esc(s.get("delta", ""))}</div></div></div>')
    return f'<div class="stat-grid">{"".join(cards)}</div>'


def ring(pct: float, size: int = 132, stroke: int = 12, caption: str = "") -> str:
    r = (size - stroke) / 2
    c = 2 * 3.14159265 * r
    off = c * (1 - max(0.0, min(100.0, pct)) / 100)
    gid = f"rg{int(pct * 10)}{size}"
    return (f'<div class="ring" style="width:{size}px"><svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#22c55e"/>'
            f'<stop offset="1" stop-color="#3b82f6"/></linearGradient></defs>'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" stroke="#eef0f7" stroke-width="{stroke}" fill="none"/>'
            f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" stroke="url(#{gid})" stroke-width="{stroke}" fill="none" '
            f'stroke-linecap="round" stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}" '
            f'transform="rotate(-90 {size / 2} {size / 2})"/></svg>'
            f'<div class="ring-label" style="height:{size}px">{pct:.0f}%</div>'
            f'{f"<div class=ring-cap>{esc(caption)}</div>" if caption else ""}</div>')


def bar_chart(labels: list[str], values: list[float], height: int = 150, max_value: float = 100) -> str:
    n = len(values)
    w, gap = 300, 300 / max(n, 1)
    bars = []
    for i, (lab, v) in enumerate(zip(labels, values)):
        h = (height - 34) * v / max_value
        x = i * gap + gap * 0.25
        y = height - 22 - h
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{gap * 0.5:.1f}" height="{h:.1f}" rx="7" fill="url(#bcg)"/>'
            f'<text x="{x + gap * 0.25:.1f}" y="{y - 6:.1f}" text-anchor="middle" class="svg-val">{v:.0f}%</text>'
            f'<text x="{x + gap * 0.25:.1f}" y="{height - 4}" text-anchor="middle" class="svg-lab">{esc(lab)}</text>')
    return (f'<svg class="bar-chart" viewBox="0 0 {w} {height}" preserveAspectRatio="xMidYMid meet">'
            '<defs><linearGradient id="bcg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6d4aff"/>'
            '<stop offset="1" stop-color="#93a5ff"/></linearGradient></defs>'
            f'<line x1="0" x2="{w}" y1="{height - 22}" y2="{height - 22}" stroke="#eceef6"/>{"".join(bars)}</svg>')


def progress_panel(p: dict) -> str:
    rows = "".join(
        f'<div class="legend-row"><span class="dot" style="background:{color}"></span>'
        f'<span class="legend-name">{esc(name)}</span><span class="legend-val">{esc(val)}</span></div>'
        for name, val, color in p["rows"])
    return (f'<div class="progress-panel"><div class="pp-ring">{ring(p["overall"], caption="Overall Progress")}</div>'
            f'<div class="pp-legend">{rows}</div><div class="pp-bars">{bar_chart(p["weeks"], p["weekly"])}</div></div>')


def activity(items: list[tuple]) -> str:
    rows = "".join(
        f'<div class="act-row">{icon_badge(ico, tone, 34)}<span class="act-text">{esc(text)}</span>'
        f'<span class="act-time">{esc(when)}</span></div>' for ico, tone, text, when in items)
    return f'<div class="activity">{rows}</div>'


def line_chart(labels: list[str], values: list[float], height: int = 210, lo: float = 40, hi: float = 100) -> str:
    w, pad = 560, 46
    n = len(values)
    xs = [pad + i * (w - 2 * pad) / max(n - 1, 1) for i in range(n)]
    ys = [height - 28 - (v - lo) / (hi - lo) * (height - 50) for v in values]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"{xs[0]:.1f},{height - 28} {pts} {xs[-1]:.1f},{height - 28}"
    grid = "".join(
        f'<line x1="{pad}" x2="{w - pad}" y1="{height - 28 - (g - lo) / (hi - lo) * (height - 50):.1f}" '
        f'y2="{height - 28 - (g - lo) / (hi - lo) * (height - 50):.1f}" stroke="#eef0f7"/>'
        f'<text x="{pad - 8}" y="{height - 24 - (g - lo) / (hi - lo) * (height - 50):.1f}" text-anchor="end" '
        f'class="svg-lab">{g}%</text>' for g in range(int(lo), int(hi) + 1, 20))
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#fff" stroke="#6d4aff" stroke-width="2.5"/>'
        f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" class="svg-lab">{esc(lab)}</text>'
        for x, y, lab in zip(xs, ys, labels))
    return (f'<svg class="line-chart" viewBox="0 0 {w} {height}" preserveAspectRatio="xMidYMid meet">'
            '<defs><linearGradient id="lcg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#6d4aff" '
            'stop-opacity=".28"/><stop offset="1" stop-color="#6d4aff" stop-opacity="0"/></linearGradient></defs>'
            f'{grid}<polygon points="{area}" fill="url(#lcg)"/>'
            f'<polyline points="{pts}" fill="none" stroke="#6d4aff" stroke-width="3" stroke-linejoin="round" '
            f'stroke-linecap="round"/>{dots}</svg>')


def hbars(rows: list[tuple[str, float]]) -> str:
    def color(v):
        return "#16a34a" if v >= 80 else "#6d4aff" if v >= 70 else "#f59e0b" if v >= 60 else "#e11d48"
    return '<div class="hbars">' + "".join(
        f'<div class="hbar"><div class="hbar-top"><span>{esc(name)}</span><strong>{v:.0f}%</strong></div>'
        f'<div class="hbar-track"><div class="hbar-fill" style="width:{v}%;background:{color(v)}"></div></div></div>'
        for name, v in rows) + "</div>"


def table(headers: list[str], rows: list[list[str]], empty: str = "Nothing to show.") -> str:
    """Cells are escaped unless wrapped as ('html', value)."""
    def cell(v):
        return v[1] if isinstance(v, tuple) and v and v[0] == "html" else esc(v)
    if not rows:
        return f'<div class="empty">{esc(empty)}</div>'
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
