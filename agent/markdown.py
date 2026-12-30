"""Terminal Markdown renderer producing prompt_toolkit FormattedText on top of safe()."""

import re
import unicodedata
from collections.abc import Callable

from prompt_toolkit.formatted_text import FormattedText

from .charts import render_chart
from .observability import safe
from .ui.theme import ACCENT, AMBER

ImageRenderFn = Callable[[str, str, int], list[list[tuple[str, str]]] | None]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\((?:<([^<>]+)>|([^)\s]+))\)$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_TABLE_SEP_RE = re.compile(
    r"^\s*\|(?:\s*:?-{1,}:?\s*\|)+\s*$|^\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\s*$"
)
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_CHECKBOX_RE = re.compile(r"^\[([ xX])\]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_BQ_RE = re.compile(r"^\s*>\s?(.*)$")
_SOURCE_ITEM_RE = re.compile(r"^(\[\d+\])\s+(.*)$")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_INLINE_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\*\*\*(?!\s)(?:[^*\n]|\*(?!\*\*))+?(?<!\s)\*\*\*)"
    r"|(\*\*(?!\s)(?:[^*\n]|\*(?!\*))+?(?<!\s)\*\*)"
    r"|((?<!\w)__(?!\s)(?:[^_\n]|_(?!_))+?(?<!\s)__(?!\w))"
    r"|((?<!\*)\*(?!\s|\*)[^*\n]+?(?<!\s)\*(?!\*))"
    r"|((?<!\w)_(?!\s|_)(?:[^_\n]|(?<=\w)_(?=\w))+?(?<!\s)_(?!\w))"
    r"|(~~(?!\s)[^~\n]+?(?<!\s)~~)"
    r"|(\[[^\]\n]+\]\(https?://[^)\s]+\))"
    r"|((?<!\w)\[\d+\])"
)
_LINK_RE = re.compile(r"^\[([^\]]+)\]\((https?://[^)\s]+)\)$")

_MIN_MEDIUM_COL = 14
_MIN_LONG_COL = 22

_STYLE_H1 = "bold " + ACCENT
_STYLE_H1_RULE = "#4a7c82"
_STYLE_H2 = "bold " + ACCENT
_STYLE_H3 = "bold"
_STYLE_CODE_INLINE = "#e5c07b"
_STYLE_CODE_BLOCK = "#a8d4c8"
_STYLE_CODE_HEADER = "italic #6f8b99"
_STYLE_RULE = "#5c7a89"
_STYLE_BULLET = "bold " + ACCENT
_STYLE_CITE = "bold " + AMBER
_STYLE_URL = "#6bb6c9"
_STYLE_QUOTE = "italic #8faab8"
_STYLE_STRIKE = "strike #7f9aa6"
_STYLE_TABLE_HEAD = "bold"
_STYLE_TABLE_GRID = "#5c7a89"
_STYLE_TABLE_ROW_SEP = "#3f5866"
_STYLE_CARD_TITLE = "bold " + ACCENT
_STYLE_CARD_KEY = "bold"


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _spans_width(spans: list[tuple[str, str]]) -> int:
    return sum(_display_width(text) for _, text in spans)


def _merge_style(base: str, extra: str) -> str:
    parts = base.split()
    for token in extra.split():
        if token not in parts:
            parts.append(token)
    return " ".join(parts)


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


def _align_spans(
    spans: list[tuple[str, str]], width: int, align: str, base_style: str = ""
) -> list[tuple[str, str]]:
    """Pad pre-wrapped spans to column width without ever truncating text."""
    pad = max(0, width - _spans_width(spans))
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
            spans.extend(_parse_inline(token[3:-3], _merge_style(base_style, "bold italic")))
        elif match.group(3):
            spans.extend(_parse_inline(token[2:-2], _merge_style(base_style, "bold")))
        elif match.group(4):
            inner = token[2:-2]
            if inner.isascii() and inner.isalnum():
                spans.append((base_style, token))
            else:
                spans.extend(_parse_inline(inner, _merge_style(base_style, "bold")))
        elif match.group(5):
            spans.extend(_parse_inline(token[1:-1], _merge_style(base_style, "italic")))
        elif match.group(6):
            spans.extend(_parse_inline(token[1:-1], _merge_style(base_style, "italic")))
        elif match.group(7):
            spans.append((_merge_style(base_style, _STYLE_STRIKE), token[2:-2]))
        elif match.group(8):
            if link := _LINK_RE.match(token):
                spans.append((f"underline {_STYLE_URL}", link.group(1)))
                spans.append((_STYLE_CODE_HEADER, f" ({link.group(2)})"))
            else:
                spans.append((base_style, token))
        elif match.group(9):
            spans.append((_STYLE_CITE, token))
        pos = end
    if pos < len(text):
        spans.append((base_style, text[pos:]))
    return spans


def _split_into_words(spans: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Group adjacent non-whitespace spans into atomic words so punctuation never orphans."""
    words: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    for style, chunk in spans:
        for piece in re.findall(r"\S+|\s+", chunk):
            if piece.isspace():
                if current:
                    words.append(current)
                    current = []
            else:
                current.append((style, piece))
    if current:
        words.append(current)
    return words


def _break_word_spans(
    word: list[tuple[str, str]], first_limit: int, cont_limit: int
) -> list[list[tuple[str, str]]]:
    """Split an overlong single token across lines without dropping any characters."""
    lines: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    used = 0
    limit = max(1, first_limit)
    next_limit = max(1, cont_limit)

    def push_char(style: str, ch: str) -> None:
        if cur and cur[-1][0] == style:
            cur[-1] = (style, cur[-1][1] + ch)
        else:
            cur.append((style, ch))

    for style, text in word:
        for ch in text:
            w = _char_width(ch)
            if used > 0 and used + w > limit:
                lines.append(cur)
                cur = []
                used = 0
                limit = next_limit
            push_char(style, ch)
            used += w
    if cur:
        lines.append(cur)
    return lines or [[]]


def _wrap_spans_lines(
    spans: list[tuple[str, str]],
    first_width: int,
    cont_width: int | None = None,
    *,
    allow_hard_break: bool = False,
) -> list[list[tuple[str, str]]]:
    first_lim = max(1, first_width)
    next_lim = max(1, first_width if cont_width is None else cont_width)
    words = _split_into_words(spans)
    if not words:
        return [[]]

    lines: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    col = 0
    limit = first_lim

    for word in words:
        w = _spans_width(word)
        if cur and col + 1 + w <= limit:
            space_style = cur[-1][0] if cur[-1][0] == word[0][0] else ""
            cur.append((space_style, " "))
            cur.extend(word)
            col += 1 + w
            continue
        if cur:
            lines.append(cur)
            cur = []
            col = 0
            limit = next_lim
        if w <= limit or not allow_hard_break:
            cur.extend(word)
            col = w
        else:
            broken = _break_word_spans(word, limit, next_lim)
            lines.extend(broken[:-1])
            cur = broken[-1]
            col = _spans_width(cur)
            limit = next_lim
    if cur or not lines:
        lines.append(cur)
    return lines


def _wrap_spans(
    spans: list[tuple[str, str]],
    width: int,
    *,
    first_prefix: list[tuple[str, str]] | None = None,
    next_prefix: list[tuple[str, str]] | None = None,
    allow_hard_break: bool = False,
) -> list[tuple[str, str]]:
    first_pref = first_prefix or []
    cont_pref = next_prefix if next_prefix is not None else first_pref
    limit = max(12, width)
    first_avail = max(6, limit - _spans_width(first_pref))
    cont_avail = max(6, limit - _spans_width(cont_pref))
    wrapped = _wrap_spans_lines(spans, first_avail, cont_avail, allow_hard_break=allow_hard_break)

    out: list[tuple[str, str]] = []
    for idx, line_spans in enumerate(wrapped):
        if idx > 0:
            out.append(("", "\n"))
        out.extend(first_pref if idx == 0 else cont_pref)
        out.extend(line_spans)
    return out


def _wrap_text_with_breaks(
    text: str,
    width: int,
    *,
    base_style: str = "",
    first_prefix: list[tuple[str, str]] | None = None,
    next_prefix: list[tuple[str, str]] | None = None,
    allow_hard_break: bool = False,
) -> list[tuple[str, str]]:
    parts = _BR_RE.split(text)
    first_pref = first_prefix or []
    cont_pref = next_prefix if next_prefix is not None else first_pref
    out: list[tuple[str, str]] = []
    for idx, part in enumerate(parts):
        if idx > 0:
            out.append(("", "\n"))
        chunk = part.strip() if len(parts) > 1 else part
        out.extend(
            _wrap_spans(
                _parse_inline(chunk, base_style),
                width,
                first_prefix=first_pref if idx == 0 else cont_pref,
                next_prefix=cont_pref,
                allow_hard_break=allow_hard_break,
            )
        )
    return out


def _cell_natural_width(raw: str, base_style: str = "") -> int:
    best = 0
    for part in _BR_RE.split(raw):
        best = max(best, _spans_width(_parse_inline(part.strip(), base_style)))
    return best


def _wrap_cell(raw: str, col_width: int, base_style: str = "") -> list[list[tuple[str, str]]]:
    lines: list[list[tuple[str, str]]] = []
    for part in _BR_RE.split(raw):
        spans = _parse_inline(part.strip(), base_style)
        lines.extend(_wrap_spans_lines(spans, col_width, allow_hard_break=True))
    return lines or [[]]


def _floor_width(natural_w: int) -> int:
    if natural_w <= 12:
        return natural_w
    if natural_w <= 24:
        return min(natural_w, _MIN_MEDIUM_COL)
    return _MIN_LONG_COL


def _allocate_column_widths(natural: list[int], floor: list[int], avail: int) -> list[int]:
    """Keep short columns intact and share remaining width proportionally among wide ones."""
    ncols = len(natural)
    if sum(natural) <= avail:
        return list(natural)
    widths = list(floor)
    remaining = avail - sum(widths)
    while remaining > 0:
        hungry = [i for i in range(ncols) if widths[i] < natural[i]]
        if not hungry:
            break
        total_need = sum(natural[i] - widths[i] for i in hungry)
        if total_need <= remaining:
            for i in hungry:
                widths[i] = natural[i]
            break
        added = 0
        for i in hungry:
            share = remaining * (natural[i] - widths[i]) // total_need
            if share > 0:
                give = min(share, natural[i] - widths[i])
                widths[i] += give
                added += give
        remaining -= added
        if added == 0:
            for i in sorted(hungry, key=lambda idx: natural[idx] - widths[idx], reverse=True):
                if remaining <= 0:
                    break
                widths[i] += 1
                remaining -= 1
    return widths


def _render_table_cards(
    headers: list[str], rows: list[list[str]], max_width: int
) -> list[tuple[str, str]]:
    """Fallback vertical card layout for wide tables so zero text is ever truncated."""
    ncols = len(headers)
    card_width = max(16, max_width)
    if not rows:
        return _wrap_spans(
            _parse_inline(" · ".join(h.strip() for h in headers if h.strip()), _STYLE_TABLE_HEAD),
            card_width,
            first_prefix=[("", "  ")],
            next_prefix=[("", "  ")],
            allow_hard_break=True,
        )
    out: list[tuple[str, str]] = []
    for idx, raw_row in enumerate(rows, start=1):
        if idx > 1:
            out.append(("", "\n\n"))
        padded = raw_row[:ncols] + [""] * max(0, ncols - len(raw_row))
        first_val = padded[0].strip() if padded else ""
        first_spans = _parse_inline(first_val, _STYLE_CARD_TITLE) if first_val else []
        use_first_as_title = bool(
            first_val
            and not _BR_RE.search(first_val)
            and _spans_width(first_spans) <= max(8, card_width - 12)
        )
        if use_first_as_title:
            prefix = f"  ── {idx}. "
            title_spans: list[tuple[str, str]] = [(_STYLE_TABLE_GRID, prefix), *first_spans]
            tail_len = max(2, card_width - _display_width(prefix) - _spans_width(first_spans) - 1)
            title_spans.append((_STYLE_TABLE_GRID, " " + "─" * tail_len))
            start_col = 1
        else:
            label = f"  ── #{idx} " if card_width < 28 else f"  ── Запись {idx} "
            tail_len = max(2, card_width - _display_width(label))
            title_spans = [(_STYLE_CARD_TITLE, label), (_STYLE_TABLE_GRID, "─" * tail_len)]
            start_col = 0
        out.extend(title_spans)
        for col_i in range(start_col, ncols):
            key = headers[col_i].strip() or f"Колонка {col_i + 1}"
            val = padded[col_i].strip() or "—"
            out.append(("", "\n"))
            out.extend(
                _wrap_text_with_breaks(
                    val,
                    card_width,
                    first_prefix=[("", "    "), (_STYLE_CARD_KEY, key + ": ")],
                    next_prefix=[("", "      ")],
                    allow_hard_break=(card_width < 40),
                )
            )
    return out


def _render_table(
    headers: list[str], sep_line: str, rows: list[list[str]], max_width: int
) -> list[tuple[str, str]]:
    ncols = len(headers)
    aligns = _alignments(sep_line)
    if len(aligns) < ncols:
        aligns.extend("left" for _ in range(ncols - len(aligns)))
    norm_rows = [r[:ncols] + [""] * max(0, ncols - len(r)) for r in rows]

    natural = [max(3, _cell_natural_width(h, _STYLE_TABLE_HEAD)) for h in headers]
    for row in norm_rows:
        for i, cell in enumerate(row):
            natural[i] = max(natural[i], _cell_natural_width(cell))

    # Reserve 2 leading spaces + 3 chars per internal separator (" │ ").
    overhead = 2 + 3 * max(0, ncols - 1)
    avail = max_width - overhead

    if ncols == 1:
        widths = [min(natural[0], max(8, avail))]
    else:
        floor = [_floor_width(w) for w in natural]
        if avail < 12 or sum(floor) > avail:
            return _render_table_cards(headers, norm_rows, max_width)
        widths = _allocate_column_widths(natural, floor, avail)

    wrapped_headers = [_wrap_cell(h, widths[i], _STYLE_TABLE_HEAD) for i, h in enumerate(headers)]
    wrapped_rows = [
        [_wrap_cell(cell, widths[i]) for i, cell in enumerate(row)] for row in norm_rows
    ]
    is_multiline = any(len(cell_lines) > 1 for row in wrapped_rows for cell_lines in row)

    out: list[tuple[str, str]] = []
    head_height = max(len(h_lines) for h_lines in wrapped_headers)
    for line_idx in range(head_height):
        if line_idx > 0:
            out.append(("", "\n"))
        out.append(("", "  "))
        for i, h_lines in enumerate(wrapped_headers):
            if i:
                out.append((_STYLE_TABLE_GRID, " │ "))
            cell_line = h_lines[line_idx] if line_idx < len(h_lines) else []
            out.extend(_align_spans(cell_line, widths[i], aligns[i], _STYLE_TABLE_HEAD))

    out.append(("", "\n"))
    out.append((_STYLE_TABLE_GRID, "  " + "─┼─".join("─" * w for w in widths)))

    row_sep = "  " + "┄┼┄".join("┄" * w for w in widths)
    for r_idx, w_row in enumerate(wrapped_rows):
        if r_idx > 0 and is_multiline:
            out.append(("", "\n"))
            out.append((_STYLE_TABLE_ROW_SEP, row_sep))
        row_height = max(len(cell_lines) for cell_lines in w_row)
        for line_idx in range(row_height):
            out.append(("", "\n  "))
            for i, cell_lines in enumerate(w_row):
                if i:
                    out.append((_STYLE_TABLE_GRID, " │ "))
                cell_line = cell_lines[line_idx] if line_idx < len(cell_lines) else []
                out.extend(_align_spans(cell_line, widths[i], aligns[i]))
    return out


def attach_images(answer: str, paths: list[str]) -> str:
    """Only deliver files confirmed by the workspace, independently of model wording."""
    if not paths:
        return answer
    seen = set()
    fence = ""
    for line in answer.splitlines():
        line = line.strip()
        if fence:
            if line.startswith(fence):
                fence = ""
        elif line.startswith(("```", "~~~")):
            fence = line[:3]
        elif match := _IMAGE_RE.fullmatch(line):
            seen.add((match.group(2) or match.group(3)).removeprefix("./"))
    missing = [f"![PNG](<{path}>)" for path in dict.fromkeys(paths) if path not in seen]
    if not missing:
        return answer
    if fence:
        answer += "\n" + fence
    return "\n\n".join(part for part in [answer, *missing] if part)


def render_markdown(
    text: str, *, width: int = 100, image_renderer: ImageRenderFn | None = None
) -> FormattedText:
    """Convert safe text with Markdown syntax into styled FormattedText for terminals."""
    cleaned = safe(text)
    usable = max(12, width - 2)
    wrap_width = min(usable, 120)
    table_width = usable
    narrow = wrap_width < 40
    lines = cleaned.splitlines()
    fragments: list[tuple[str, str]] = []
    in_sources = False
    last_block = ""
    i = 0

    def ensure_gap() -> None:
        nonlocal last_block
        if fragments and last_block != "blank":
            fragments.append(("", "\n"))
            last_block = "blank"

    def emit_line(items: list[tuple[str, str]], block: str) -> None:
        nonlocal last_block
        if fragments:
            fragments.append(("", "\n"))
        fragments.extend(items)
        last_block = block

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
            ensure_gap()
            if lang.casefold() == "chart":
                chart_lines = render_chart("\n".join(code_lines), wrap_width)
                if chart_lines is not None:
                    for chart_row in chart_lines:
                        emit_line(chart_row, "chart")
                    continue
            header_label = f"  ── {lang} " if lang else "  ── "
            rail_width = min(wrap_width, 76)
            rule_tail = "─" * max(2, rail_width - _display_width(header_label))
            emit_line([(_STYLE_CODE_HEADER, header_label + rule_tail)], "code")
            for cl in code_lines:
                emit_line([(_STYLE_CODE_BLOCK, "    " + cl)], "code")
            emit_line([(_STYLE_CODE_HEADER, "  " + "─" * max(4, rail_width - 2))], "code")
            continue

        # Blank line
        if not stripped:
            ensure_gap()
            i += 1
            continue

        # "Источники" block appended by Web.answer()
        if stripped == "Источники":
            in_sources = True
            ensure_gap()
            emit_line([(_STYLE_H2, "Источники")], "sources")
            i += 1
            continue

        if in_sources:
            if m_src := _SOURCE_ITEM_RE.match(stripped):
                src_line = _wrap_text_with_breaks(
                    m_src.group(2),
                    wrap_width,
                    first_prefix=[("", "  "), (_STYLE_CITE, m_src.group(1) + " ")],
                    next_prefix=[("", "  " + " " * (_display_width(m_src.group(1)) + 1))],
                    allow_hard_break=narrow,
                )
                emit_line(src_line, "sources")
                i += 1
                continue
            if line.startswith("    ") and stripped.startswith(("http://", "https://")):
                emit_line([(_STYLE_URL, "      " + stripped)], "sources")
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
                ensure_gap()
                emit_line(_render_table(headers, lines[i + 1], rows, table_width), "table")
                i = j
                continue

        # Standalone Markdown image ![alt](path)
        if m_img := _IMAGE_RE.match(stripped):
            ensure_gap()
            alt, path = m_img.group(1), m_img.group(2) or m_img.group(3)
            rendered_img = image_renderer(alt, path, wrap_width) if image_renderer else None
            if rendered_img:
                for img_row in rendered_img:
                    emit_line(img_row, "image")
            else:
                label = f"🖼 {alt}" if alt else "🖼 Изображение"
                emit_line(
                    [(_STYLE_CARD_TITLE, f"  [{label}] "), (_STYLE_URL, f"({path})")],
                    "image",
                )
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(line):
            ensure_gap()
            emit_line([(_STYLE_RULE, "─" * min(60, wrap_width))], "hr")
            i += 1
            continue

        # Headings
        if m_head := _HEADING_RE.match(line):
            level = len(m_head.group(1))
            ensure_gap()
            if level == 1:
                title_spans = _parse_inline(m_head.group(2), _STYLE_H1)
                emit_line(_wrap_spans(title_spans, wrap_width, allow_hard_break=narrow), "h1")
                underline_len = min(wrap_width, max(6, _spans_width(title_spans)))
                emit_line([(_STYLE_H1_RULE, "─" * underline_len)], "h1")
            elif level == 2:
                emit_line(
                    _wrap_spans(
                        _parse_inline(m_head.group(2), _STYLE_H2),
                        wrap_width,
                        allow_hard_break=narrow,
                    ),
                    "h2",
                )
            else:
                emit_line(
                    _wrap_spans(
                        _parse_inline(m_head.group(2), _STYLE_H3),
                        wrap_width,
                        allow_hard_break=narrow,
                    ),
                    "h3",
                )
            i += 1
            continue

        # Blockquote
        if m_bq := _BQ_RE.match(line):
            if last_block in {"table", "code", "hr", "h1", "sources"}:
                ensure_gap()
            emit_line(
                _wrap_text_with_breaks(
                    m_bq.group(1),
                    wrap_width,
                    base_style=_STYLE_QUOTE,
                    first_prefix=[(_STYLE_RULE, "  │ ")],
                    next_prefix=[(_STYLE_RULE, "  │ ")],
                ),
                "quote",
            )
            i += 1
            continue

        # Unordered list / checklist
        if m_ul := _UL_RE.match(line):
            if last_block in {"table", "code", "hr", "h1", "sources"}:
                ensure_gap()
            indent_spaces = " " * min(len(m_ul.group(1)), 8)
            content = m_ul.group(2)
            bullet = "• "
            if m_cb := _CHECKBOX_RE.match(content):
                bullet = "☑ " if m_cb.group(1).lower() == "x" else "☐ "
                content = m_cb.group(2)
            pref_first = [("", "  " + indent_spaces), (_STYLE_BULLET, bullet)]
            pref_next = [("", "  " + indent_spaces + " " * _display_width(bullet))]
            emit_line(
                _wrap_text_with_breaks(
                    content,
                    wrap_width,
                    first_prefix=pref_first,
                    next_prefix=pref_next,
                ),
                "list",
            )
            i += 1
            continue

        # Ordered list
        if m_ol := _OL_RE.match(line):
            if last_block in {"table", "code", "hr", "h1", "sources"}:
                ensure_gap()
            indent_spaces = " " * min(len(m_ol.group(1)), 8)
            num_token = m_ol.group(2) + " "
            pref_first = [("", "  " + indent_spaces), (_STYLE_BULLET, num_token)]
            pref_next = [("", "  " + indent_spaces + " " * _display_width(num_token))]
            emit_line(
                _wrap_text_with_breaks(
                    m_ol.group(3),
                    wrap_width,
                    first_prefix=pref_first,
                    next_prefix=pref_next,
                ),
                "list",
            )
            i += 1
            continue

        # Regular paragraph line
        if last_block in {"table", "code", "hr", "h1", "sources"}:
            ensure_gap()
        emit_line(_wrap_text_with_breaks(line, wrap_width, allow_hard_break=narrow), "para")
        i += 1

    while fragments and fragments[-1] == ("", "\n"):
        fragments.pop()
    return FormattedText(fragments)
