"""Terminal Markdown renderer producing prompt_toolkit FormattedText on top of safe()."""

import re
import unicodedata

from prompt_toolkit.formatted_text import FormattedText

from .observability import safe

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_TABLE_SEP_RE = re.compile(
    r"^\s*\|(?:\s*:?-{1,}:?\s*\|)+\s*$|^\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\s*$"
)
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_CHECKBOX_RE = re.compile(r"^\[([ xX])\]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_BQ_RE = re.compile(r"^\s*>\s?(.*)$")
_SOURCE_ITEM_RE = re.compile(r"^(\[\d+\])\s+(.*)$")
_INLINE_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\*\*(?!\s)(?:[^*\n]|\*(?!\*))+?(?<!\s)\*\*)"
    r"|((?<!\*)\*(?!\s|\*)[^*\n]+?(?<!\s)\*(?!\*))"
    r"|(\[[^\]\n]+\]\(https?://[^)\s]+\))"
    r"|((?<!\w)\[\d+\])"
)
_LINK_RE = re.compile(r"^\[([^\]]+)\]\((https?://[^)\s]+)\)$")

_STYLE_H1 = "bold #58cfc0"
_STYLE_H3 = "bold #8cd8d0"
_STYLE_CODE_INLINE = "#e5c07b"
_STYLE_CODE_BLOCK = "#a8d4c8"
_STYLE_CODE_HEADER = "italic #6f8b99"
_STYLE_RULE = "#3b5563"
_STYLE_BULLET = "bold #58cfc0"
_STYLE_CITE = "bold #e0af68"
_STYLE_URL = "#6bb6c9"
_STYLE_QUOTE = "italic #9bb4bf"
_STYLE_TABLE_HEAD = "bold #d8f3ef"
_STYLE_TABLE_GRID = "#3b5563"


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in stripped:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if escaped:
        buf.append("\\")
    cells.append("".join(buf).strip())
    return cells


def _alignments(sep_line: str) -> list[str]:
    out: list[str] = []
    for cell in _split_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            out.append("center")
        elif c.endswith(":"):
            out.append("right")
        else:
            out.append("left")
    return out


def _spans_width(spans: list[tuple[str, str]]) -> int:
    return sum(_display_width(text) for _, text in spans)


def _pad_spans(
    spans: list[tuple[str, str]], width: int, align: str, base_style: str = ""
) -> list[tuple[str, str]]:
    cur = _spans_width(spans)
    if cur > width:
        if width <= 1:
            return [(base_style, "…")]
        clipped: list[tuple[str, str]] = []
        used = 0
        limit = width - 1
        for style, text in spans:
            if used >= limit:
                break
            kept: list[str] = []
            for ch in text:
                w = (
                    0
                    if unicodedata.combining(ch)
                    else (2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1)
                )
                if used + w > limit:
                    used = limit + 1
                    break
                kept.append(ch)
                used += w
            if kept:
                clipped.append((style, "".join(kept)))
            if used > limit:
                break
        clipped.append((base_style, "…"))
        spans = clipped
        cur = _spans_width(spans)
    pad = max(0, width - cur)
    if not pad:
        return list(spans)
    if align == "right":
        return [(base_style, " " * pad), *spans]
    if align == "center":
        left = pad // 2
        right = pad - left
        return (
            ([(base_style, " " * left)] if left else [])
            + list(spans)
            + ([(base_style, " " * right)] if right else [])
        )
    return [*spans, (base_style, " " * pad)]


def _parse_inline(text: str, base_style: str = "") -> list[tuple[str, str]]:
    spans: list[tuple[str, str]] = []
    pos = 0
    for match in _INLINE_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            spans.append((base_style, text[pos:start]))
        token = match.group(0)
        if match.group(1):
            spans.append((_STYLE_CODE_INLINE, token[1:-1]))
        elif match.group(2):
            style = f"{base_style} bold".strip() if base_style else "bold"
            spans.extend(_parse_inline(token[2:-2], style))
        elif match.group(3):
            style = f"{base_style} italic".strip() if base_style else "italic"
            spans.append((style, token[1:-1]))
        elif match.group(4):
            if link := _LINK_RE.match(token):
                spans.append((f"underline {_STYLE_URL}", link.group(1)))
                spans.append((_STYLE_CODE_HEADER, f" ({link.group(2)})"))
            else:
                spans.append((base_style, token))
        elif match.group(5):
            spans.append((_STYLE_CITE, token))
        pos = end
    if pos < len(text):
        spans.append((base_style, text[pos:]))
    return spans


def _wrap_spans(
    spans: list[tuple[str, str]],
    width: int,
    *,
    first_prefix: list[tuple[str, str]] | None = None,
    next_prefix: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    first_pref = first_prefix or []
    cont_pref = next_prefix if next_prefix is not None else first_pref
    first_w = sum(_display_width(t) for _, t in first_pref)
    cont_w = sum(_display_width(t) for _, t in cont_pref)
    limit = max(24, width)

    tokens: list[tuple[str, str]] = []
    for style, chunk in spans:
        for piece in re.findall(r"\S+|\s+", chunk):
            tokens.append((style, piece))

    out: list[tuple[str, str]] = list(first_pref)
    col = first_w
    at_line_start = True
    for style, piece in tokens:
        if piece.isspace():
            if at_line_start:
                continue
            w = _display_width(piece)
            if col + w <= limit:
                out.append((style, piece))
                col += w
            continue
        w = _display_width(piece)
        if not at_line_start and col + w > limit:
            # Remove trailing single space before line break.
            if out and out[-1][1].isspace():
                out.pop()
            out.append(("", "\n"))
            out.extend(cont_pref)
            col = cont_w
        out.append((style, piece))
        col += w
        at_line_start = False
    return out


def _render_table(
    headers: list[str], sep_line: str, rows: list[list[str]], max_width: int
) -> list[tuple[str, str]]:
    ncols = len(headers)
    aligns = _alignments(sep_line)
    if len(aligns) < ncols:
        aligns.extend("left" for _ in range(ncols - len(aligns)))
    parsed_headers = [_parse_inline(h, _STYLE_TABLE_HEAD) for h in headers]
    parsed_rows = [
        [_parse_inline(cell) for cell in (r[:ncols] + [""] * max(0, ncols - len(r)))] for r in rows
    ]
    widths = [max(3, _spans_width(h)) for h in parsed_headers]
    for row in parsed_rows:
        for i, spans in enumerate(row):
            widths[i] = max(widths[i], _spans_width(spans))

    # Reserve 2 leading spaces + 3 chars per internal separator (" │ ").
    overhead = 2 + 3 * max(0, ncols - 1)
    avail = max(ncols * 4, max_width - overhead)
    total = sum(widths)
    if total > avail:
        while sum(widths) > avail:
            widest = max(range(ncols), key=lambda i: widths[i])
            if widths[widest] <= 4:
                break
            widths[widest] -= 1

    out: list[tuple[str, str]] = [("", "  ")]
    for i, h_spans in enumerate(parsed_headers):
        if i:
            out.append((_STYLE_TABLE_GRID, " │ "))
        out.extend(_pad_spans(h_spans, widths[i], aligns[i], _STYLE_TABLE_HEAD))
    out.append(("", "\n"))
    out.append((_STYLE_TABLE_GRID, "  " + "─┼─".join("─" * w for w in widths)))
    for row in parsed_rows:
        out.append(("", "\n  "))
        for i, cell_spans in enumerate(row):
            if i:
                out.append((_STYLE_TABLE_GRID, " │ "))
            out.extend(_pad_spans(cell_spans, widths[i], aligns[i]))
    return out


def render_markdown(text: str, *, width: int = 100) -> FormattedText:
    """Convert safe text with Markdown syntax into styled FormattedText for terminals."""
    cleaned = safe(text)
    wrap_width = min(max(40, width - 2), 104)
    table_width = max(44, width - 2)
    lines = cleaned.splitlines()
    fragments: list[tuple[str, str]] = []
    in_sources = False
    i = 0

    def emit_line(items: list[tuple[str, str]]) -> None:
        if fragments:
            fragments.append(("", "\n"))
        fragments.extend(items)

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Fenced code blocks
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            lang = stripped[3:].strip()
            in_sources = False
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith(fence):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            header_label = f"  ── {lang} " if lang else "  ── "
            rule_tail = "─" * max(4, min(48, wrap_width - len(header_label)))
            emit_line([(_STYLE_CODE_HEADER, header_label + rule_tail)])
            for cl in code_lines:
                emit_line([(_STYLE_CODE_BLOCK, "    " + cl)])
            emit_line([(_STYLE_CODE_HEADER, "  " + "─" * min(52, wrap_width))])
            continue

        # Blank line
        if not stripped:
            if fragments and fragments[-1] != ("", "\n"):
                fragments.append(("", "\n"))
            i += 1
            continue

        # "Источники" block appended by Web.answer()
        if stripped == "Источники":
            in_sources = True
            emit_line([(_STYLE_H1, "Источники")])
            i += 1
            continue

        if in_sources:
            if m_src := _SOURCE_ITEM_RE.match(stripped):
                emit_line([(_STYLE_CITE, m_src.group(1)), ("", " " + m_src.group(2))])
                i += 1
                continue
            if line.startswith("    ") and stripped.startswith(("http://", "https://")):
                emit_line([(_STYLE_URL, "    " + stripped)])
                i += 1
                continue
            in_sources = False

        # Markdown pipe table
        if i + 1 < len(lines) and "|" in line and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_table_row(line)
            sep_cells = _split_table_row(lines[i + 1])
            if headers and len(headers) == len(sep_cells):
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    rows.append(_split_table_row(lines[j]))
                    j += 1
                emit_line(_render_table(headers, lines[i + 1], rows, table_width))
                i = j
                continue

        # Horizontal rule
        if _HR_RE.match(line):
            emit_line([(_STYLE_RULE, "─" * min(60, wrap_width))])
            i += 1
            continue

        # Headings
        if m_head := _HEADING_RE.match(line):
            level = len(m_head.group(1))
            style = _STYLE_H1 if level <= 2 else _STYLE_H3
            emit_line(_wrap_spans(_parse_inline(m_head.group(2), style), wrap_width))
            i += 1
            continue

        # Blockquote
        if m_bq := _BQ_RE.match(line):
            emit_line(
                _wrap_spans(
                    _parse_inline(m_bq.group(1), _STYLE_QUOTE),
                    wrap_width,
                    first_prefix=[(_STYLE_RULE, "  │ ")],
                    next_prefix=[(_STYLE_RULE, "  │ ")],
                )
            )
            i += 1
            continue

        # Unordered list / checklist
        if m_ul := _UL_RE.match(line):
            indent_spaces = " " * min(len(m_ul.group(1)), 8)
            content = m_ul.group(2)
            bullet = "• "
            if m_cb := _CHECKBOX_RE.match(content):
                bullet = "☑ " if m_cb.group(1).lower() == "x" else "☐ "
                content = m_cb.group(2)
            pref_first = [("", "  " + indent_spaces), (_STYLE_BULLET, bullet)]
            pref_next = [("", "  " + indent_spaces + "  ")]
            emit_line(
                _wrap_spans(
                    _parse_inline(content),
                    wrap_width,
                    first_prefix=pref_first,
                    next_prefix=pref_next,
                )
            )
            i += 1
            continue

        # Ordered list
        if m_ol := _OL_RE.match(line):
            indent_spaces = " " * min(len(m_ol.group(1)), 8)
            num_token = m_ol.group(2) + " "
            pref_first = [("", "  " + indent_spaces), (_STYLE_BULLET, num_token)]
            pref_next = [("", "  " + indent_spaces + " " * len(num_token))]
            emit_line(
                _wrap_spans(
                    _parse_inline(m_ol.group(3)),
                    wrap_width,
                    first_prefix=pref_first,
                    next_prefix=pref_next,
                )
            )
            i += 1
            continue

        # Regular paragraph line
        emit_line(_wrap_spans(_parse_inline(line), wrap_width))
        i += 1

    while fragments and fragments[-1] == ("", "\n"):
        fragments.pop()
    return FormattedText(fragments)
