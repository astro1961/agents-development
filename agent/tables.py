"""Table reading, exact Decimal aggregation, and safe writing for CSV, TSV, Markdown, and XLSX."""

import csv
import io
import json
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from .files import Workspace
from .observability import LOG
from .tools import (
    ActionError,
    Arguments,
    InvalidArguments,
    Parameter,
    RejectedArguments,
    Tool,
    ToolSpec,
    text_arg,
)

MAX_CSV_BYTES = 512 * 1024
MAX_XLSX_BYTES = 5 * 1024 * 1024
MAX_XML_ENTRY_BYTES = 10 * 1024 * 1024
MAX_XLSX_TOTAL_DECOMPRESSED = 20 * 1024 * 1024
MAX_XLSX_ENTRIES = 200
MAX_SHARED_STRINGS = 100_000
MAX_TABLE_ROWS = 10_000
MAX_TABLE_COLS = 100

_MD_SEP = re.compile(r"^\s*\|(?:\s*:?-{1,}:?\s*\|)+\s*$|^\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+\s*$")
_PLAIN_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")
_AMBIGUOUS_COMMA = re.compile(r"^[+-]?[1-9]\d{0,2},\d{3}$")
_SINGLE_COMMA_NUM = re.compile(r"^[+-]?\d+,\d+$")
_SINGLE_DOT_NUM = re.compile(r"^[+-]?\d+\.\d+$")
_THOUSANDS_COMMA = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_THOUSANDS_DOT = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")
_THOUSANDS_COMMA_UNITS = frozenset({"USD", "GBP", "JPY"})
_DECIMAL_COMMA_UNITS = frozenset({"RUB"})
CommaMode = Literal["auto", "decimal", "thousands"]
_CURRENCY_RE = re.compile(
    r"^(?:[₽$€£¥]\s*)+|(?:\s*(?:[₽$€£¥]|руб\.?|р\.|rub|usd|eur|gbp|jpy))+$", re.IGNORECASE
)
_UNIT_TOKEN_RE = re.compile(r"([₽$€£¥]|руб\.?|р\.|rub|usd|eur|gbp|jpy)", re.IGNORECASE)
_UNIT_MAP = {
    "₽": "RUB",
    "руб": "RUB",
    "руб.": "RUB",
    "р.": "RUB",
    "rub": "RUB",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
}
_CELL_REF = re.compile(r"^([A-Za-z]{1,4})\d+$")
_DOCTYPE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_REL_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"


@dataclass(frozen=True)
class TableData:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    meta: str
    raw_headers: tuple[str, ...] = ()
    delimiter: str = ","
    rows_truncated: bool = False
    cols_truncated: bool = False
    wide_rows: int = 0
    formula_cols: tuple[int, ...] = ()
    missing_formula_cols: tuple[int, ...] = ()


def _int_arg(
    args: Arguments, name: str, default: int, *, minimum: int = 0, maximum: int = 10_000
) -> int:
    if name not in args:
        return default
    value = args[name]
    if type(value) is not int or not minimum <= value <= maximum:
        raise InvalidArguments
    return value


def _bool_arg(args: Arguments, name: str, default: bool = False) -> bool:
    if name not in args:
        return default
    value = args[name]
    if type(value) is not bool:
        raise InvalidArguments
    return value


def _infer_comma_mode(cells: Sequence[str], col_name: str) -> tuple[CommaMode, str | None]:
    has_ambiguous = False
    thousands_cue = False
    decimal_cue = False
    for raw in cells:
        text = raw.strip().replace("\u00a0", "").replace("\u202f", "")
        if not text:
            continue
        units: set[str] = set()
        for match in _CURRENCY_RE.finditer(text):
            for tok in _UNIT_TOKEN_RE.findall(match.group(0)):
                units.add(_UNIT_MAP[tok.casefold()])
        if len(units) > 1:
            continue
        unit = next(iter(units), "")
        if unit in _THOUSANDS_COMMA_UNITS:
            thousands_cue = True
        elif unit in _DECIMAL_COMMA_UNITS:
            decimal_cue = True
        compact = _CURRENCY_RE.sub("", text).strip().replace(" ", "")
        if not compact:
            continue
        if "," in compact and "." in compact:
            if compact.rfind(",") > compact.rfind("."):
                decimal_cue = True
            else:
                thousands_cue = True
        elif "," in compact:
            if compact.count(",") == 1:
                if _AMBIGUOUS_COMMA.fullmatch(compact):
                    if unit not in _THOUSANDS_COMMA_UNITS and unit not in _DECIMAL_COMMA_UNITS:
                        has_ambiguous = True
                elif _SINGLE_COMMA_NUM.fullmatch(compact):
                    decimal_cue = True
            elif _THOUSANDS_COMMA.fullmatch(compact):
                thousands_cue = True
        elif "." in compact:
            if compact.count(".") == 1 and _SINGLE_DOT_NUM.fullmatch(compact):
                thousands_cue = True
            elif _THOUSANDS_DOT.fullmatch(compact):
                decimal_cue = True
    if not has_ambiguous:
        return "auto", None
    if thousands_cue and decimal_cue:
        return (
            "auto",
            f"Смешанный формат чисел с запятой в колонке «{col_name}» "
            "(одновременно десятичная запятая и разделитель тысяч). "
            "Приведите числа к единому формату.",
        )
    if thousands_cue:
        return "thousands", None
    if decimal_cue:
        return "decimal", None
    return (
        "auto",
        f"Неоднозначный формат чисел с запятой в колонке «{col_name}» "
        "(например, 1,234 — это тысячи 1234 или дробь 1.234?). "
        "Уточните формат или приведите числа к формату без запятой в тысячах.",
    )


def parse_numeric(raw: str, *, comma_mode: CommaMode = "auto") -> tuple[Decimal | None, str]:
    text = raw.strip().replace("\u00a0", "").replace("\u202f", "")
    units: set[str] = set()
    for match in _CURRENCY_RE.finditer(text):
        for tok in _UNIT_TOKEN_RE.findall(match.group(0)):
            units.add(_UNIT_MAP[tok.casefold()])
    if len(units) > 1:
        return None, ""
    unit = next(iter(units), "")
    text = _CURRENCY_RE.sub("", text).strip().replace(" ", "")
    if not text:
        return None, ""
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        if text.count(",") == 1:
            if _AMBIGUOUS_COMMA.fullmatch(text) and (
                comma_mode == "thousands"
                or (comma_mode == "auto" and unit in _THOUSANDS_COMMA_UNITS)
            ):
                text = text.replace(",", "")
            else:
                text = text.replace(",", ".")
        elif _THOUSANDS_COMMA.fullmatch(text):
            text = text.replace(",", "")
        else:
            return None, ""
    elif text.count(".") > 1:
        if _THOUSANDS_DOT.fullmatch(text):
            text = text.replace(".", "")
        else:
            return None, ""
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None, ""
    return (value, unit) if value.is_finite() else (None, "")


def parse_decimal(raw: str, *, comma_mode: CommaMode = "auto") -> Decimal | None:
    return parse_numeric(raw, comma_mode=comma_mode)[0]


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(value.to_integral_value())
    normalized = format(value.normalize(), "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


@dataclass(frozen=True)
class _Aggregate:
    value: Decimal | int | None
    valid: int
    blanks: int = 0
    invalid: int = 0
    total: Decimal | None = None

    @property
    def text(self) -> str:
        if self.value is None:
            return "—"
        return _format_decimal(self.value) if isinstance(self.value, Decimal) else str(self.value)


def sanitize_csv_cell(value: str) -> str:
    """Neutralize spreadsheet formula injection while preserving plain negative numbers."""
    if not value:
        return ""
    first = value[0]
    if first in ("=", "+", "@", "\t", "\r"):
        return "'" + value
    if first == "-" and not _PLAIN_NUMBER.fullmatch(value.strip()):
        return "'" + value
    return value


def _split_md_row(line: str) -> list[str]:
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


def _normalize_table(
    raw_headers: list[str],
    raw_rows: list[list[str]],
    meta: str,
    *,
    delimiter: str = ",",
    rows_truncated: bool = False,
    cols_truncated: bool = False,
    wide_rows: int = 0,
    formula_cols: tuple[int, ...] = (),
    missing_formula_cols: tuple[int, ...] = (),
) -> TableData:
    if not raw_headers:
        raise ValueError("empty_table")
    orig_col_count = len(raw_headers)
    cols_truncated = cols_truncated or (orig_col_count > MAX_TABLE_COLS)
    rows_truncated = rows_truncated or (len(raw_rows) > MAX_TABLE_ROWS)
    width = min(orig_col_count, MAX_TABLE_COLS)
    seen: dict[str, int] = {}
    headers: list[str] = []
    orig_headers: list[str] = []
    for idx, col in enumerate(raw_headers[:width], start=1):
        stripped = col.strip()
        orig_headers.append(stripped)
        name = stripped or f"col_{idx}"
        key = name.casefold()
        if key in seen:
            seen[key] += 1
            name = f"{name}_{seen[key]}"
        else:
            seen[key] = 1
        headers.append(name)
    rows: list[tuple[str, ...]] = []
    extra_wide = wide_rows
    for raw_row in raw_rows[:MAX_TABLE_ROWS]:
        if len(raw_row) > orig_col_count and any(c.strip() for c in raw_row[orig_col_count:]):
            extra_wide += 1
        padded = [cell.strip() for cell in raw_row[:width]]
        if len(padded) < width:
            padded.extend("" for _ in range(width - len(padded)))
        rows.append(tuple(padded))
    f_cols = formula_cols[:width] + (0,) * max(0, width - len(formula_cols))
    mf_cols = missing_formula_cols[:width] + (0,) * max(0, width - len(missing_formula_cols))
    return TableData(
        tuple(headers),
        tuple(rows),
        meta,
        raw_headers=tuple(orig_headers),
        delimiter=delimiter,
        rows_truncated=rows_truncated,
        cols_truncated=cols_truncated,
        wide_rows=extra_wide,
        formula_cols=f_cols,
        missing_formula_cols=mf_cols,
    )


def _parse_csv(text: str, *, delimiter: str | None = None) -> TableData:
    sample = "\n".join(text.splitlines()[:10])
    chosen = delimiter
    if chosen is None:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            chosen = dialect.delimiter
        except csv.Error:
            chosen = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=chosen)
    all_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not all_rows:
        raise ValueError("empty_table")
    return _normalize_table(
        all_rows[0],
        all_rows[1:],
        f"формат: CSV (разделитель {chosen!r})",
        delimiter=chosen,
    )


def _parse_markdown_tables(text: str, table_index: int) -> TableData:
    lines = text.splitlines()
    tables: list[tuple[list[str], list[list[str]]]] = []
    in_fence = False
    i = 0
    while i < len(lines) - 1:
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            i += 1
            continue
        if "|" in line and _MD_SEP.match(lines[i + 1]):
            headers = _split_md_row(line)
            sep_cells = _split_md_row(lines[i + 1])
            if len(headers) >= 1 and len(headers) == len(sep_cells):
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    rows.append(_split_md_row(lines[j]))
                    j += 1
                tables.append((headers, rows))
                i = j
                continue
        i += 1
    if not tables:
        raise ValueError("no_md_table")
    if table_index < 1 or table_index > len(tables):
        raise ValueError(f"table_index:{len(tables)}")
    headers, rows = tables[table_index - 1]
    return _normalize_table(
        headers, rows, f"формат: Markdown (таблица {table_index} из {len(tables)})"
    )


def _col_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_zip_xml(zf: zipfile.ZipFile, name: str, budget: list[int]) -> ET.Element:
    info = zf.getinfo(name)
    if info.file_size > MAX_XML_ENTRY_BYTES:
        raise RejectedArguments
    with zf.open(info, "r") as handle:
        data = handle.read(MAX_XML_ENTRY_BYTES + 1)
    if len(data) > MAX_XML_ENTRY_BYTES:
        raise RejectedArguments
    budget[0] += len(data)
    if budget[0] > MAX_XLSX_TOTAL_DECOMPRESSED:
        raise RejectedArguments
    if _DOCTYPE.search(data):
        raise RejectedArguments
    return ET.fromstring(data)


def _parse_xlsx(raw: bytes, sheet_name: str = "") -> TableData:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile:
        raise ValueError("invalid_xlsx") from None
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_XLSX_ENTRIES:
            raise RejectedArguments
        budget = [0]
        try:
            wb = _read_zip_xml(zf, "xl/workbook.xml", budget)
            rels_xml = _read_zip_xml(zf, "xl/_rels/workbook.xml.rels", budget)
        except (KeyError, ET.ParseError):
            raise ValueError("invalid_xlsx") from None
        rels: dict[str, str] = {}
        for rel in rels_xml.findall(f"{{{_NS_REL_PKG}}}Relationship"):
            rid = rel.attrib.get("Id", "")
            raw_target = rel.attrib.get("Target", "").replace("\\", "/").lstrip("/")
            if ".." in raw_target.split("/"):
                raise RejectedArguments
            target = raw_target if raw_target.startswith("xl/") else "xl/" + raw_target
            rels[rid] = target
        sheets: list[tuple[str, str]] = []
        for elem in wb.findall(f".//{{{_NS_MAIN}}}sheet"):
            name = elem.attrib.get("name", "")
            rid = elem.attrib.get(f"{{{_NS_REL_DOC}}}id", "")
            target = rels.get(rid, "")
            if name and target:
                sheets.append((name, target))
        if not sheets:
            raise ValueError("empty_table")
        chosen_name, chosen_target = sheets[0]
        if sheet_name:
            found = next((s for s in sheets if s[0].casefold() == sheet_name.casefold()), None)
            if found is None:
                available = ", ".join(s[0] for s in sheets)
                raise ValueError(f"unknown_sheet:{available}")
            chosen_name, chosen_target = found
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            try:
                ss_root = _read_zip_xml(zf, "xl/sharedStrings.xml", budget)
            except ET.ParseError:
                raise ValueError("invalid_xlsx") from None
            for si in ss_root.findall(f"{{{_NS_MAIN}}}si"):
                if len(shared) >= MAX_SHARED_STRINGS:
                    break
                parts = [t.text or "" for t in si.iter(f"{{{_NS_MAIN}}}t")]
                shared.append("".join(parts))
        try:
            sheet_root = _read_zip_xml(zf, chosen_target, budget)
        except (KeyError, ET.ParseError):
            raise ValueError("invalid_xlsx") from None
        grid: list[list[str]] = []
        formula_rows: list[dict[int, bool]] = []
        max_col = 0
        rows_truncated = False
        cols_truncated = False
        for row_el in sheet_root.findall(f".//{{{_NS_MAIN}}}sheetData/{{{_NS_MAIN}}}row"):
            row_map: dict[int, str] = {}
            row_formulas: dict[int, bool] = {}
            row_has_overflow = False
            seq_col = 0
            for cell in row_el.findall(f"{{{_NS_MAIN}}}c"):
                ref = cell.attrib.get("r", "")
                if match := _CELL_REF.match(ref):
                    col_idx = _col_to_index(match.group(1))
                else:
                    col_idx = seq_col
                seq_col = col_idx + 1
                ctype = cell.attrib.get("t", "")
                has_formula = cell.find(f"{{{_NS_MAIN}}}f") is not None
                val = ""
                if ctype == "s":
                    v_el = cell.find(f"{{{_NS_MAIN}}}v")
                    if v_el is not None and v_el.text and v_el.text.isdigit():
                        s_idx = int(v_el.text)
                        if 0 <= s_idx < len(shared):
                            val = shared[s_idx]
                elif ctype == "inlineStr":
                    val = "".join(t.text or "" for t in cell.iter(f"{{{_NS_MAIN}}}t"))
                elif ctype == "b":
                    v_el = cell.find(f"{{{_NS_MAIN}}}v")
                    val = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                else:
                    v_el = cell.find(f"{{{_NS_MAIN}}}v")
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                if col_idx >= MAX_TABLE_COLS:
                    if val or has_formula:
                        row_has_overflow = True
                    continue
                if has_formula:
                    row_formulas[col_idx] = not bool(val.strip())
                if val:
                    row_map[col_idx] = val
                if val or has_formula:
                    if col_idx + 1 > max_col:
                        max_col = col_idx + 1
            if row_map or row_formulas or row_has_overflow:
                if len(grid) > MAX_TABLE_ROWS:
                    rows_truncated = True
                    break
                if row_has_overflow:
                    cols_truncated = True
                row = [row_map.get(i, "") for i in range(max_col)]
                grid.append(row)
                formula_rows.append(row_formulas)
        if not grid:
            raise ValueError("empty_table")
        header_len = len(grid[0])
        wide_rows = 0
        for row in grid[1:]:
            if len(row) > header_len and any(c.strip() for c in row[header_len:]):
                wide_rows += 1
        for row in grid:
            if len(row) < max_col:
                row.extend("" for _ in range(max_col - len(row)))
        f_counts = [0] * max_col
        mf_counts = [0] * max_col
        for fmap in formula_rows[1:]:
            for c_idx, missing_val in fmap.items():
                if c_idx < max_col:
                    f_counts[c_idx] += 1
                    if missing_val:
                        mf_counts[c_idx] += 1
        sheet_list = ", ".join(s[0] for s in sheets)
        return _normalize_table(
            grid[0],
            grid[1:],
            f"формат: XLSX · лист: {chosen_name} (листы: {sheet_list})",
            rows_truncated=rows_truncated,
            cols_truncated=cols_truncated,
            wide_rows=wide_rows,
            formula_cols=tuple(f_counts),
            missing_formula_cols=tuple(mf_counts),
        )


def _render_md_table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    def esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>").replace("\r", "")

    head = "| " + " | ".join(esc(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def _resolve_column(table: TableData, name: str) -> tuple[int | None, str]:
    target = name.strip().casefold()
    raw = table.raw_headers or table.headers
    raw_matches = [idx for idx, col in enumerate(raw) if col.casefold() == target]
    if len(raw_matches) > 1:
        names = ", ".join(raw[i] for i in raw_matches)
        return None, (
            f"Неоднозначное имя колонки «{name.strip()}»: совпадает с несколькими заголовками "
            f"({names}). Устраните дубли заголовков."
        )
    if len(raw_matches) == 1:
        return raw_matches[0], ""
    for idx, col in enumerate(table.headers):
        if col.casefold() == target:
            return idx, ""
    return None, f"Колонка «{name.strip()}» не найдена. Доступны: {', '.join(table.headers)}"


def _table_warnings(table: TableData) -> list[str]:
    notes: list[str] = []
    if table.rows_truncated:
        notes.append(f"таблица превышает лимит {MAX_TABLE_ROWS} строк (загружена часть строк)")
    if table.cols_truncated:
        notes.append(f"таблица превышает лимит {MAX_TABLE_COLS} колонок (загружена часть колонок)")
    if table.wide_rows:
        notes.append(f"обнаружены строки шире заголовка: {table.wide_rows}")
    total_f = sum(table.formula_cols)
    missing_f = sum(table.missing_formula_cols)
    if total_f:
        msg = f"формул XLSX: {total_f} (использованы кэшированные значения <v>)"
        if missing_f:
            msg += f", без сохранённого значения: {missing_f}"
        notes.append(msg)
    return notes


def _check_formula_columns(table: TableData, indices: Sequence[int]) -> tuple[str | None, str]:
    seen: list[int] = []
    for idx in indices:
        if idx not in seen:
            seen.append(idx)
    missing_parts: list[str] = []
    cached_parts: list[str] = []
    for idx in seen:
        name = table.headers[idx]
        if idx < len(table.missing_formula_cols) and table.missing_formula_cols[idx]:
            missing_parts.append(f"«{name}» ({table.missing_formula_cols[idx]})")
        elif idx < len(table.formula_cols) and table.formula_cols[idx]:
            cached_parts.append(f"«{name}» ({table.formula_cols[idx]})")
    if missing_parts:
        return (
            f"В задействованных колонках есть формулы XLSX без сохранённого результата (<v>): "
            f"{', '.join(missing_parts)}. Пересчитайте и сохраните файл перед точным расчётом.",
            "",
        )
    if cached_parts:
        return (
            None,
            f"\nВнимание: формулы XLSX в колонках {', '.join(cached_parts)} "
            "(использованы кэшированные значения <v>).",
        )
    return None, ""


def _json_row(pairs: list[tuple[str, object]]) -> dict[str, object]:
    row = dict(pairs)
    if len(row) != len(pairs) or not row or any(isinstance(v, (dict, list)) for v in row.values()):
        raise ValueError("invalid_row")
    return row


def _reject_constant(_: str) -> None:
    raise ValueError("invalid_number")


def _parse_write_payload(raw_data: str) -> tuple[list[str], list[list[str]], bool]:
    stripped = raw_data.strip()
    if stripped.startswith(("[", "{")):
        try:
            # Cells are written as text. Keep all decimal digits, including trailing zeros.
            parsed = json.loads(
                stripped,
                parse_float=str,
                parse_constant=_reject_constant,
                object_pairs_hook=_json_row,
            )
        except RecursionError:
            raise ValueError("invalid_payload") from None
        if isinstance(parsed, list) and parsed:
            if all(isinstance(item, dict) for item in parsed):
                headers: list[str] = []
                for item in parsed:
                    for key in item:
                        skey = str(key)
                        if skey not in headers:
                            headers.append(skey)
                if len(headers) > MAX_TABLE_COLS:
                    raise ValueError("payload_cols_limit")
                if len(parsed) > MAX_TABLE_ROWS:
                    raise ValueError("payload_rows_limit")
                rows = [[str(item.get(h, "")) for h in headers] for item in parsed]
                return headers, rows, True
            if all(isinstance(item, list) for item in parsed):
                if not parsed[0] or any(isinstance(c, (dict, list)) for row in parsed for c in row):
                    raise ValueError("invalid_row")
                headers = [str(c) for c in parsed[0]]
                body = parsed[1:]
                if len(headers) > MAX_TABLE_COLS:
                    raise ValueError("payload_cols_limit")
                if len(body) > MAX_TABLE_ROWS:
                    raise ValueError("payload_rows_limit")
                if any(len(row) > len(headers) for row in body):
                    raise ValueError("payload_wide_rows")
                rows = [[str(c) for c in row] for row in body]
                return headers, rows, False
        raise ValueError("invalid_payload")
    table = _parse_csv(stripped)
    if table.rows_truncated:
        raise ValueError("payload_rows_limit")
    if table.cols_truncated:
        raise ValueError("payload_cols_limit")
    if table.wide_rows:
        raise ValueError("payload_wide_rows")
    return list(table.headers), [list(r) for r in table.rows], False


class _SchemaError(ValueError):
    """A user-facing conflict with the current table header."""


def _render_delimited(
    headers: list[str], rows: list[list[str]], named: bool, fmt: str, existing_text: str = ""
) -> str:
    delimiter = "\t" if fmt == "tsv" else ","
    write_header = True
    existing_text = existing_text.removeprefix("\ufeff")
    if existing_text.strip():
        try:
            existing = _parse_csv(existing_text, delimiter="\t" if fmt == "tsv" else None)
        except ValueError:
            raise _SchemaError("Не удалось разобрать схему существующего файла.") from None
        existing_raw = existing.raw_headers or existing.headers
        if len({h.casefold() for h in existing_raw}) != len(existing_raw):
            raise _SchemaError(
                "В существующей таблице есть дублирующиеся заголовки; append отклонён."
            )
        existing_map = {h.casefold(): i for i, h in enumerate(existing.headers)}
        incoming_keys = [h.strip().casefold() for h in headers]
        if len(set(incoming_keys)) != len(incoming_keys):
            raise _SchemaError("В добавляемых данных есть дублирующиеся колонки.")
        unknown = [h for h in headers if h.strip().casefold() not in existing_map]
        if unknown:
            raise _SchemaError(
                f"Несовместимая схема для append (лишние колонки: "
                f"{', '.join(unknown)}; ожидаются: {', '.join(existing.headers)})."
            )
        if not named and len(incoming_keys) != len(existing.headers):
            raise _SchemaError(
                f"Число колонок для append ({len(incoming_keys)}) не совпадает "
                f"с файлом ({', '.join(existing.headers)})."
            )
        col_order = [existing_map[k] for k in incoming_keys]
        aligned_rows: list[list[str]] = []
        for row in rows:
            aligned = [""] * len(existing.headers)
            for src_i, dst_i in enumerate(col_order):
                if src_i < len(row):
                    aligned[dst_i] = row[src_i]
            aligned_rows.append(aligned)
        headers = list(existing.headers)
        rows = aligned_rows
        delimiter = existing.delimiter
        write_header = False
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    if write_header:
        writer.writerow([sanitize_csv_cell(h) for h in headers])
    for row in rows:
        padded = list(row[: len(headers)])
        if len(padded) < len(headers):
            padded.extend("" for _ in range(len(headers) - len(padded)))
        writer.writerow([sanitize_csv_cell(c) for c in padded])
    return buf.getvalue()


class Tables:
    """Table inspection, exact Decimal aggregation, and safe writing on top of Workspace."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def _load(self, raw_path: str, sheet: str = "", table_index: int = 1) -> tuple[str, TableData]:
        suffix = Path(raw_path.strip().casefold()).suffix
        if suffix == ".xlsx":
            rel, raw = self.workspace.open_read_bytes(raw_path, max_bytes=MAX_XLSX_BYTES)
            return rel, _parse_xlsx(raw, sheet_name=sheet)
        fallbacks = ("cp1251",) if suffix in {".csv", ".tsv"} else ()
        rel, text = self.workspace.read_text(
            raw_path, max_bytes=MAX_CSV_BYTES, fallback_encodings=fallbacks
        )
        if suffix == ".tsv":
            return rel, _parse_csv(text, delimiter="\t")
        if suffix == ".csv":
            return rel, _parse_csv(text)
        if suffix == ".md":
            return rel, _parse_markdown_tables(text, table_index)
        raise ValueError("unsupported_format")

    def _format_load_error(self, exc: Exception) -> str:
        if isinstance(exc, FileNotFoundError):
            return "Файл таблицы не найден. Проверьте список через file_list."
        msg = str(exc)
        if msg == "file_too_large":
            return "Файл таблицы превышает допустимый размер."
        if msg == "unsupported_format":
            return "Поддерживаются форматы .csv, .tsv, .md (таблицы) и .xlsx."
        if msg == "empty_table":
            return "Таблица пуста."
        if msg == "no_md_table":
            return "В этом Markdown-файле не найдено таблиц."
        if msg.startswith("table_index:"):
            return f"Неверный table_index; в файле таблиц: {msg.split(':', 1)[1]}."
        if msg.startswith("unknown_sheet:"):
            return f"Лист не найден. Доступные листы: {msg.split(':', 1)[1]}."
        if msg == "invalid_xlsx":
            return "Не удалось прочитать файл .xlsx (повреждён или неподдерживаемая структура)."
        return "Не удалось прочитать таблицу."

    def table_read(self, args: Arguments, timeout: float) -> str:
        raw_path = text_arg(args, "path")
        sheet = text_arg(args, "sheet", "").strip()
        table_index = _int_arg(args, "table_index", 1, minimum=1, maximum=100)
        offset = _int_arg(args, "offset", 0, minimum=0, maximum=MAX_TABLE_ROWS)
        limit = _int_arg(args, "limit", 30, minimum=1, maximum=100)
        cols_arg = text_arg(args, "columns", "").strip()
        try:
            rel, table = self._load(raw_path, sheet=sheet, table_index=table_index)
        except InvalidArguments:
            raise
        except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
            return ActionError(self._format_load_error(exc))
        col_indices = list(range(len(table.headers)))
        if cols_arg:
            col_indices = []
            for name in cols_arg.split(","):
                if not name.strip():
                    continue
                idx, err = _resolve_column(table, name)
                if idx is None:
                    return ActionError(err)
                col_indices.append(idx)
        chosen_headers = tuple(table.headers[i] for i in col_indices)
        sliced = [tuple(row[i] for i in col_indices) for row in table.rows[offset : offset + limit]]
        rendered = _render_md_table(chosen_headers, sliced)
        shown = f"показаны {offset + 1}–{offset + len(sliced)}" if sliced else "показано 0"
        row_count_label = f">{MAX_TABLE_ROWS}" if table.rows_truncated else str(len(table.rows))
        header = (
            f"Таблица: {rel} · {table.meta} · строк: {row_count_label} ({shown})\n"
            f"Колонки: {', '.join(table.headers)}"
        )
        if warnings := _table_warnings(table):
            header += "\nВнимание: " + "; ".join(warnings) + "."
        LOG.info("table_read", extra={"rows": len(sliced)})
        return self.workspace.wrap_data(header, rendered)

    def table_aggregate(self, args: Arguments, timeout: float) -> str:
        raw_path = text_arg(args, "path")
        sheet = text_arg(args, "sheet", "").strip()
        table_index = _int_arg(args, "table_index", 1, minimum=1, maximum=100)
        filter_col = text_arg(args, "filter_col", "").strip()
        filter_op = text_arg(args, "filter_op", "").strip()
        filter_value = text_arg(args, "filter_value", "").strip()
        filter_col2 = text_arg(args, "filter_col2", "").strip()
        filter_op2 = text_arg(args, "filter_op2", "").strip()
        filter_value2 = text_arg(args, "filter_value2", "").strip()
        group_by = text_arg(args, "group_by", "").strip()
        agg_col = text_arg(args, "agg_col", "").strip()
        agg_op = text_arg(args, "agg_op", "").strip()
        sort_by = text_arg(args, "sort_by", "").strip()
        descending = _bool_arg(args, "descending", False)
        limit = _int_arg(args, "limit", 50, minimum=1, maximum=200)
        try:
            rel, table = self._load(raw_path, sheet=sheet, table_index=table_index)
        except InvalidArguments:
            raise
        except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
            return ActionError(self._format_load_error(exc))

        if table.rows_truncated or table.cols_truncated or table.wide_rows:
            reasons: list[str] = []
            if table.rows_truncated:
                reasons.append(f"превышен лимит {MAX_TABLE_ROWS} строк")
            if table.cols_truncated:
                reasons.append(f"превышен лимит {MAX_TABLE_COLS} колонок")
            if table.wide_rows:
                reasons.append(f"строк шире заголовка: {table.wide_rows}")
            return ActionError(
                f"Полная агрегация {rel} остановлена ({'; '.join(reasons)}). "
                "Уменьшите файл или исправьте структуру таблицы, чтобы не получить частичный итог."
            )

        rows = list(table.rows)
        involved_cols: list[int] = []
        active_filters: list[tuple[int, str, str]] = []
        for suffix, f_col, f_op, f_val in (
            ("", filter_col, filter_op, filter_value),
            ("2", filter_col2, filter_op2, filter_value2),
        ):
            if (f_op or f_val) and not f_col:
                return ActionError(
                    f"Укажите filter_col{suffix} для фильтрации. "
                    f"Доступны: {', '.join(table.headers)}"
                )
            if f_col:
                f_idx, err = _resolve_column(table, f_col)
                if f_idx is None:
                    return ActionError(err)
                if not f_val:
                    return ActionError(
                        f"Укажите filter_value{suffix} для фильтрации по колонке "
                        f"«{table.headers[f_idx]}»."
                    )
                involved_cols.append(f_idx)
                active_filters.append((f_idx, f_op or "eq", f_val))

        a_idx: int | None = None
        g_idx: int | None = None
        s_idx: int | None = None
        if group_by or agg_op:
            op = agg_op or "count"
            if op != "count":
                if not agg_col:
                    return ActionError(
                        f"Для операции {op} укажите agg_col. Доступны: {', '.join(table.headers)}"
                    )
                a_idx, err = _resolve_column(table, agg_col)
                if a_idx is None:
                    return ActionError(err)
                involved_cols.append(a_idx)
            if group_by:
                g_idx, err = _resolve_column(table, group_by)
                if g_idx is None:
                    return ActionError(err)
                involved_cols.append(g_idx)
        elif sort_by:
            s_idx, err = _resolve_column(table, sort_by)
            if s_idx is None:
                return ActionError(err)
            involved_cols.append(s_idx)

        formula_err, formula_note = _check_formula_columns(table, involved_cols)
        if formula_err is not None:
            return ActionError(formula_err)

        for f_idx, op, f_val in active_filters:
            filter_mode: CommaMode = "auto"
            if op in {"eq", "ne", "gt", "gte", "lt", "lte"}:
                filter_mode, comma_err = _infer_comma_mode(
                    [r[f_idx] for r in rows], table.headers[f_idx]
                )
                if comma_err is not None and (
                    op in {"gt", "gte", "lt", "lte"}
                    or parse_decimal(f_val, comma_mode=filter_mode) is not None
                ):
                    return ActionError(comma_err)
            target_dec = parse_decimal(f_val, comma_mode=filter_mode)
            filtered: list[tuple[str, ...]] = []
            for row in rows:
                cell = row[f_idx]
                if op == "contains":
                    if f_val.casefold() in cell.casefold():
                        filtered.append(row)
                elif op in {"eq", "ne"}:
                    cell_dec = parse_decimal(cell, comma_mode=filter_mode)
                    equal = (
                        cell_dec == target_dec
                        if (cell_dec is not None and target_dec is not None)
                        else cell.casefold() == f_val.casefold()
                    )
                    if (op == "eq" and equal) or (op == "ne" and not equal):
                        filtered.append(row)
                elif op in {"gt", "gte", "lt", "lte"}:
                    cell_dec = parse_decimal(cell, comma_mode=filter_mode)
                    if cell_dec is None or target_dec is None:
                        continue
                    if (
                        (op == "gt" and cell_dec > target_dec)
                        or (op == "gte" and cell_dec >= target_dec)
                        or (op == "lt" and cell_dec < target_dec)
                        or (op == "lte" and cell_dec <= target_dec)
                    ):
                        filtered.append(row)
            rows = filtered

        if group_by or agg_op:
            op = agg_op or "count"
            agg_mode: CommaMode = "auto"
            if a_idx is not None and op in {"sum", "avg", "min", "max"}:
                agg_mode, comma_err = _infer_comma_mode(
                    [r[a_idx] for r in rows], table.headers[a_idx]
                )
                if comma_err is not None:
                    return ActionError(comma_err)
                # Validate unit compatibility across the entire aggregated column before summing.
                all_units: set[str] = set()
                for row in rows:
                    raw_cell = row[a_idx].strip()
                    if not raw_cell:
                        continue
                    dec_val, unit = parse_numeric(raw_cell, comma_mode=agg_mode)
                    if dec_val is not None:
                        all_units.add(unit)
                if len(all_units) > 1:
                    labels = ", ".join(u or "без валюты" for u in sorted(all_units))
                    return ActionError(
                        f"Несовместимые валюты/единицы в колонке «{table.headers[a_idx]}»: "
                        f"{labels}. Приведите значения к одной единице перед расчётом."
                    )

            def compute(bucket: list[tuple[str, ...]]) -> _Aggregate:
                if op == "count":
                    return _Aggregate(len(bucket), len(bucket))
                assert a_idx is not None
                if op == "distinct":
                    non_empty = [r[a_idx] for r in bucket if r[a_idx] != ""]
                    cnt = len(set(non_empty))
                    return _Aggregate(cnt, len(non_empty), len(bucket) - len(non_empty))
                nums: list[Decimal] = []
                blanks = 0
                invalids = 0
                for row in bucket:
                    raw_cell = row[a_idx].strip()
                    if not raw_cell:
                        blanks += 1
                        continue
                    dec_val, _ = parse_numeric(raw_cell, comma_mode=agg_mode)
                    if dec_val is None:
                        invalids += 1
                    else:
                        nums.append(dec_val)
                if not nums:
                    return _Aggregate(None, 0, blanks, invalids)
                if op == "sum":
                    val = sum(nums, Decimal(0))
                elif op == "avg":
                    total = sum(nums, Decimal(0))
                    return _Aggregate(
                        total / Decimal(len(nums)), len(nums), blanks, invalids, total
                    )
                elif op == "min":
                    val = min(nums)
                else:
                    val = max(nums)
                return _Aggregate(val, len(nums), blanks, invalids)

            if g_idx is not None:
                groups: dict[str, list[tuple[str, ...]]] = {}
                for row in rows:
                    key = row[g_idx] or "(пусто)"
                    groups.setdefault(key, []).append(row)
                val_col = f"{op}({table.headers[a_idx]})" if a_idx is not None else "count"
                computed: list[tuple[str, Decimal | int | None, str, int, int]] = []
                tot_valid = tot_blank = tot_invalid = 0
                for key, bucket in groups.items():
                    group = compute(bucket)
                    tot_valid += group.valid
                    tot_blank += group.blanks
                    tot_invalid += group.invalid
                    computed.append((key, group.value, group.text, group.valid, len(bucket)))
                sort_by_key = sort_by.casefold() == table.headers[g_idx].casefold()
                if sort_by_key:
                    computed.sort(key=lambda item: item[0].casefold(), reverse=descending)
                else:
                    valid_items = [item for item in computed if item[1] is not None]
                    missing_items = [item for item in computed if item[1] is None]
                    valid_items.sort(
                        key=lambda item: Decimal(item[1]) if item[1] is not None else Decimal(0),
                        reverse=descending,
                    )
                    computed = valid_items + missing_items
                out_rows = [
                    (k, s, str(cnt) if v_cnt == cnt else f"{v_cnt}/{cnt}")
                    for k, _, s, v_cnt, cnt in computed[:limit]
                ]
                rendered = _render_md_table((table.headers[g_idx], val_col, "строк"), out_rows)
                LOG.info("table_aggregated", extra={"rows": len(out_rows)})
                quality_note = ""
                if op in {"sum", "avg", "min", "max"} and (tot_blank or tot_invalid):
                    quality_note = (
                        f"\nРаспознано чисел: {tot_valid} · пустых: {tot_blank} · "
                        f"нечисловых (пропущено): {tot_invalid}"
                    )
                return self.workspace.wrap_data(
                    f"Агрегация: {rel} · строк после фильтра: {len(rows)} · групп: {len(groups)}"
                    + quality_note
                    + formula_note,
                    rendered,
                )

            result = compute(rows)
            v_cnt, b_cnt, inv_cnt = result.valid, result.blanks, result.invalid
            label = f"{op}({table.headers[a_idx]})" if a_idx is not None else "count"
            count_cell = (
                str(len(rows))
                if (op not in {"sum", "avg", "min", "max"} or v_cnt == len(rows))
                else f"{v_cnt} из {len(rows)}"
            )
            metrics = [(label, result.text, count_cell)]
            if result.total is not None and a_idx is not None:
                metrics.append(
                    (f"sum({table.headers[a_idx]})", _format_decimal(result.total), count_cell)
                )
            rendered = _render_md_table(("показатель", "значение", "строк"), metrics)
            quality_note = ""
            if op in {"sum", "avg", "min", "max"} and (b_cnt or inv_cnt):
                quality_note = (
                    f"\nРаспознано чисел: {v_cnt} · пустых: {b_cnt} · "
                    f"нечисловых (пропущено): {inv_cnt}"
                )
            LOG.info("table_aggregated", extra={"rows": len(metrics)})
            return self.workspace.wrap_data(
                f"Итог по таблице {rel} (отфильтровано строк: {len(rows)} из {len(table.rows)})"
                + quality_note
                + formula_note,
                rendered,
            )

        if s_idx is not None:
            sort_mode, comma_err = _infer_comma_mode([r[s_idx] for r in rows], table.headers[s_idx])
            if comma_err is not None:
                return ActionError(comma_err)
            numeric = [r for r in rows if parse_decimal(r[s_idx], comma_mode=sort_mode) is not None]
            textual = [r for r in rows if parse_decimal(r[s_idx], comma_mode=sort_mode) is None]
            numeric.sort(
                key=lambda r: parse_decimal(r[s_idx], comma_mode=sort_mode) or Decimal(0),
                reverse=descending,
            )
            textual.sort(key=lambda r: r[s_idx].casefold(), reverse=descending)
            rows = numeric + textual

        out = rows[:limit]
        rendered = _render_md_table(table.headers, out)
        LOG.info("table_aggregated", extra={"rows": len(out)})
        return self.workspace.wrap_data(
            f"Выборка из {rel} (подходит строк: {len(rows)}, показано: {len(out)})" + formula_note,
            rendered,
        )

    def table_write(self, args: Arguments, timeout: float) -> str:
        raw_path = text_arg(args, "path")
        raw_data = text_arg(args, "data")
        mode = text_arg(args, "mode", "create")
        fmt = text_arg(args, "format", "").strip().casefold()
        suffix = Path(raw_path.strip().casefold()).suffix
        if not fmt:
            fmt = {".csv": "csv", ".tsv": "tsv", ".md": "md"}.get(suffix, "")
        if fmt not in {"csv", "tsv", "md"}:
            return ActionError("Поддерживается запись таблиц только в форматах csv, tsv и md.")
        if suffix not in {".csv", ".tsv", ".md"}:
            return ActionError("Расширение файла должно быть .csv, .tsv или .md.")
        if suffix != f".{fmt}":
            return ActionError("Формат таблицы должен совпадать с расширением файла.")
        try:
            headers, rows, named = _parse_write_payload(raw_data)
        except ValueError as exc:
            code = str(exc)
            if code == "payload_rows_limit":
                return ActionError(
                    f"Данные превышают лимит {MAX_TABLE_ROWS} строк; запись отклонена, "
                    "чтобы избежать потери данных."
                )
            if code == "payload_cols_limit":
                return ActionError(
                    f"Данные превышают лимит {MAX_TABLE_COLS} колонок; запись отклонена, "
                    "чтобы избежать потери данных."
                )
            if code == "payload_wide_rows":
                return ActionError(
                    "В переданных данных есть строки шире заголовка; запись отклонена, "
                    "чтобы не потерять лишние значения."
                )
            return ActionError(
                "Не удалось разобрать data (передайте JSON-массив строк/объектов или CSV)."
            )
        if not headers or len(headers) > MAX_TABLE_COLS or len(rows) > MAX_TABLE_ROWS:
            raise InvalidArguments
        if fmt == "md":
            norm = _normalize_table(headers, rows, "")
            content = _render_md_table(norm.headers, list(norm.rows)) + "\n"
        else:
            content = "" if mode == "append" else _render_delimited(headers, rows, named, fmt)

        def render_append(snapshot: str) -> str:
            return _render_delimited(headers, rows, named, fmt, snapshot)

        append_sep = "\n\n" if fmt == "md" else "\n"
        try:
            parts = self.workspace.normalize_path(raw_path)
            if dup_err := self.workspace.duplicate_root_error(parts):
                return ActionError(dup_err)
            rel, size = self.workspace.write_text(
                raw_path,
                content,
                mode=mode,
                append_sep=append_sep,
                prepare_append=render_append if fmt != "md" and mode == "append" else None,
            )
        except _SchemaError as exc:
            return ActionError(str(exc))
        except InvalidArguments:
            raise
        except FileExistsError:
            return ActionError("Файл уже существует. Укажите mode='overwrite' или mode='append'.")
        except ValueError as exc:
            if str(exc) == "binary_file":
                return ActionError(
                    "Для append требуется текст в UTF-8. Файл оставлен без изменений."
                )
            return ActionError("Размер таблицы превышает допустимый лимит записи.")
        LOG.info("table_written", extra={"rows": len(rows)})
        return (
            f"Записана таблица {rel} (строк: {len(rows)}, полей: {len(headers)}, {size} B). "
            "Операция завершена, не повторяй этот вызов."
        )

    def tools(self) -> tuple[Tool, ...]:
        return (
            Tool(
                ToolSpec(
                    "table_read",
                    "Прочитать таблицу (.csv, .tsv, .md или .xlsx): колонки, строки и фрагмент.",
                    {
                        "path": Parameter(description="Относительный путь к файлу таблицы"),
                        "sheet": Parameter(description="Имя листа для .xlsx", required=False),
                        "table_index": Parameter(
                            "int", "Номер таблицы в .md (с 1)", required=False
                        ),
                        "offset": Parameter("int", "Смещение строк (с 0)", required=False),
                        "limit": Parameter("int", "Число строк (1–100)", required=False),
                        "columns": Parameter(description="Колонки через запятую", required=False),
                    },
                    reads_private=True,
                    untrusted_output=True,
                    domain="files",
                ),
                self.table_read,
            ),
            Tool(
                ToolSpec(
                    "table_aggregate",
                    "Фильтрация, сортировка, группировка и точные расчёты (Decimal) по таблице "
                    "(.csv, .tsv, .md, .xlsx).",
                    {
                        "path": Parameter(description="Относительный путь к таблице"),
                        "sheet": Parameter(description="Имя листа для .xlsx", required=False),
                        "table_index": Parameter(
                            "int", "Номер таблицы в .md (с 1)", required=False
                        ),
                        "filter_col": Parameter(description="Колонка фильтра", required=False),
                        "filter_op": Parameter(
                            "enum",
                            "Оператор фильтра",
                            required=False,
                            choices=("eq", "ne", "contains", "gt", "gte", "lt", "lte"),
                        ),
                        "filter_value": Parameter(description="Значение фильтра", required=False),
                        "filter_col2": Parameter(
                            description="Вторая колонка фильтра (И)", required=False
                        ),
                        "filter_op2": Parameter(
                            "enum",
                            "Оператор второго фильтра",
                            required=False,
                            choices=("eq", "ne", "contains", "gt", "gte", "lt", "lte"),
                        ),
                        "filter_value2": Parameter(
                            description="Значение второго фильтра", required=False
                        ),
                        "group_by": Parameter(description="Колонка группировки", required=False),
                        "agg_col": Parameter(description="Колонка для агрегации", required=False),
                        "agg_op": Parameter(
                            "enum",
                            "avg без group_by возвращает среднее и сумму вместе",
                            required=False,
                            choices=("count", "sum", "avg", "min", "max", "distinct"),
                        ),
                        "sort_by": Parameter(description="Колонка сортировки", required=False),
                        "descending": Parameter("bool", "Сортировка по убыванию", required=False),
                        "limit": Parameter("int", "Максимум строк в ответе", required=False),
                    },
                    reads_private=True,
                    untrusted_output=True,
                    domain="files",
                ),
                self.table_aggregate,
            ),
            Tool(
                ToolSpec(
                    "table_write",
                    "Сохранить таблицу в .csv, .tsv или .md (с защитой от формульных инъекций). "
                    "data — JSON-массив массивов/объектов или CSV-текст.",
                    {
                        "path": Parameter(description="Относительный путь (.csv, .tsv или .md)"),
                        "data": Parameter(description="Данные таблицы в JSON или CSV"),
                        "format": Parameter(
                            "enum",
                            "Формат вывода (по расширению, если не указан)",
                            required=False,
                            choices=("csv", "tsv", "md"),
                        ),
                        "mode": Parameter(
                            "enum",
                            "Режим записи: create, overwrite или append",
                            required=False,
                            choices=("create", "overwrite", "append"),
                        ),
                    },
                    mutating=True,
                    reads_private=True,
                    domain="files",
                ),
                self.table_write,
            ),
        )
