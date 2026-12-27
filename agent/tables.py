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
from xml.etree import ElementTree as ET

from .files import Workspace
from .observability import LOG
from .storage import has_secret
from .tools import (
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
_THOUSANDS_COMMA = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_THOUSANDS_DOT = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+$")
_CURRENCY_RE = re.compile(
    r"^(?:[₽$€£¥]\s*)+|(?:\s*(?:[₽$€£¥]|руб\.?|р\.|rub|usd|eur))+$", re.IGNORECASE
)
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


def parse_decimal(raw: str) -> Decimal | None:
    text = raw.strip().replace("\u00a0", "").replace("\u202f", "")
    text = _CURRENCY_RE.sub("", text).strip().replace(" ", "")
    if not text:
        return None
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        if text.count(",") == 1:
            text = text.replace(",", ".")
        elif _THOUSANDS_COMMA.fullmatch(text):
            text = text.replace(",", "")
        else:
            return None
    elif text.count(".") > 1:
        if _THOUSANDS_DOT.fullmatch(text):
            text = text.replace(".", "")
        else:
            return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(value.to_integral_value())
    normalized = format(value.normalize(), "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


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


def _normalize_table(raw_headers: list[str], raw_rows: list[list[str]], meta: str) -> TableData:
    if not raw_headers:
        raise ValueError("empty_table")
    width = min(len(raw_headers), MAX_TABLE_COLS)
    seen: dict[str, int] = {}
    headers: list[str] = []
    for idx, col in enumerate(raw_headers[:width], start=1):
        name = col.strip() or f"col_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        headers.append(name)
    rows: list[tuple[str, ...]] = []
    for raw_row in raw_rows[:MAX_TABLE_ROWS]:
        padded = [cell.strip() for cell in raw_row[:width]]
        if len(padded) < width:
            padded.extend("" for _ in range(width - len(padded)))
        rows.append(tuple(padded))
    return TableData(tuple(headers), tuple(rows), meta)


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
    return _normalize_table(all_rows[0], all_rows[1:], f"формат: CSV (разделитель {chosen!r})")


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
        max_col = 0
        for row_el in sheet_root.findall(f".//{{{_NS_MAIN}}}sheetData/{{{_NS_MAIN}}}row"):
            if len(grid) > MAX_TABLE_ROWS:
                break
            row_map: dict[int, str] = {}
            seq_col = 0
            for cell in row_el.findall(f"{{{_NS_MAIN}}}c"):
                ref = cell.attrib.get("r", "")
                if match := _CELL_REF.match(ref):
                    col_idx = _col_to_index(match.group(1))
                else:
                    col_idx = seq_col
                seq_col = col_idx + 1
                if col_idx >= MAX_TABLE_COLS:
                    continue
                ctype = cell.attrib.get("t", "")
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
                if val:
                    row_map[col_idx] = val
                    if col_idx + 1 > max_col:
                        max_col = col_idx + 1
            if row_map:
                row = [row_map.get(i, "") for i in range(max_col)]
                grid.append(row)
        if not grid:
            raise ValueError("empty_table")
        for row in grid:
            if len(row) < max_col:
                row.extend("" for _ in range(max_col - len(row)))
        # Scan extracted text for secrets before returning to the model.
        joined = "\n".join("\t".join(r) for r in grid)
        if has_secret(joined):
            raise RejectedArguments
        sheet_list = ", ".join(s[0] for s in sheets)
        return _normalize_table(
            grid[0], grid[1:], f"формат: XLSX · лист: {chosen_name} (листы: {sheet_list})"
        )


def _render_md_table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    def esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>").replace("\r", "")

    head = "| " + " | ".join(esc(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body])


def _resolve_column(headers: tuple[str, ...], name: str) -> int | None:
    target = name.strip().casefold()
    for idx, col in enumerate(headers):
        if col.casefold() == target:
            return idx
    return None


def _parse_write_payload(raw_data: str) -> tuple[list[str], list[list[str]]]:
    stripped = raw_data.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and parsed:
            if all(isinstance(item, dict) for item in parsed):
                headers: list[str] = []
                for item in parsed:
                    for key in item:
                        skey = str(key)
                        if skey not in headers:
                            headers.append(skey)
                rows = [[str(item.get(h, "")) for h in headers] for item in parsed]
                return headers, rows
            if all(isinstance(item, list) for item in parsed):
                headers = [str(c) for c in parsed[0]]
                rows = [[str(c) for c in row] for row in parsed[1:]]
                return headers, rows
    table = _parse_csv(stripped)
    return list(table.headers), [list(r) for r in table.rows]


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
            return self._format_load_error(exc)
        col_indices = list(range(len(table.headers)))
        if cols_arg:
            col_indices = []
            for name in cols_arg.split(","):
                if not name.strip():
                    continue
                idx = _resolve_column(table.headers, name)
                if idx is None:
                    return (
                        f"Колонка «{name.strip()}» не найдена. Доступны: {', '.join(table.headers)}"
                    )
                col_indices.append(idx)
        chosen_headers = tuple(table.headers[i] for i in col_indices)
        sliced = [tuple(row[i] for i in col_indices) for row in table.rows[offset : offset + limit]]
        rendered = _render_md_table(chosen_headers, sliced)
        shown = f"показаны {offset + 1}–{offset + len(sliced)}" if sliced else "показано 0"
        header = (
            f"Таблица: {rel} · {table.meta} · строк: {len(table.rows)} ({shown})\n"
            f"Колонки: {', '.join(table.headers)}"
        )
        LOG.info("table_read", extra={"rows": len(sliced)})
        return self.workspace.wrap_data(header, rendered)

    def table_aggregate(self, args: Arguments, timeout: float) -> str:
        raw_path = text_arg(args, "path")
        sheet = text_arg(args, "sheet", "").strip()
        table_index = _int_arg(args, "table_index", 1, minimum=1, maximum=100)
        filter_col = text_arg(args, "filter_col", "").strip()
        filter_op = text_arg(args, "filter_op", "").strip()
        filter_value = text_arg(args, "filter_value", "").strip()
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
            return self._format_load_error(exc)

        rows = list(table.rows)
        if (filter_op or filter_value) and not filter_col:
            return f"Укажите filter_col для фильтрации. Доступны: {', '.join(table.headers)}"
        if filter_col:
            f_idx = _resolve_column(table.headers, filter_col)
            if f_idx is None:
                return f"Колонка «{filter_col}» не найдена. Доступны: {', '.join(table.headers)}"
            if not filter_value:
                return f"Укажите filter_value для фильтрации по колонке «{table.headers[f_idx]}»."
            op = filter_op or "eq"
            target_dec = parse_decimal(filter_value)
            filtered: list[tuple[str, ...]] = []
            for row in rows:
                cell = row[f_idx]
                if op == "contains":
                    if filter_value.casefold() in cell.casefold():
                        filtered.append(row)
                elif op in {"eq", "ne"}:
                    cell_dec = parse_decimal(cell)
                    equal = (
                        cell_dec == target_dec
                        if (cell_dec is not None and target_dec is not None)
                        else cell.casefold() == filter_value.casefold()
                    )
                    if (op == "eq" and equal) or (op == "ne" and not equal):
                        filtered.append(row)
                elif op in {"gt", "gte", "lt", "lte"}:
                    cell_dec = parse_decimal(cell)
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
            a_idx: int | None = None
            if op != "count":
                if not agg_col:
                    return (
                        f"Для операции {op} укажите agg_col. Доступны: {', '.join(table.headers)}"
                    )
                a_idx = _resolve_column(table.headers, agg_col)
                if a_idx is None:
                    return f"Колонка «{agg_col}» не найдена. Доступны: {', '.join(table.headers)}"

            def compute(bucket: list[tuple[str, ...]]) -> tuple[Decimal | int | None, str]:
                if op == "count":
                    return len(bucket), str(len(bucket))
                assert a_idx is not None
                if op == "distinct":
                    cnt = len({r[a_idx] for r in bucket if r[a_idx] != ""})
                    return cnt, str(cnt)
                nums = [d for r in bucket if (d := parse_decimal(r[a_idx])) is not None]
                if not nums:
                    return None, "—"
                if op == "sum":
                    val = sum(nums, Decimal(0))
                elif op == "avg":
                    val = sum(nums, Decimal(0)) / Decimal(len(nums))
                elif op == "min":
                    val = min(nums)
                else:
                    val = max(nums)
                return val, _format_decimal(val)

            if group_by:
                g_idx = _resolve_column(table.headers, group_by)
                if g_idx is None:
                    return f"Колонка «{group_by}» не найдена. Доступны: {', '.join(table.headers)}"
                groups: dict[str, list[tuple[str, ...]]] = {}
                for row in rows:
                    key = row[g_idx] or "(пусто)"
                    groups.setdefault(key, []).append(row)
                val_col = f"{op}({table.headers[a_idx]})" if a_idx is not None else "count"
                computed: list[tuple[str, Decimal | int | None, str, int]] = []
                for key, bucket in groups.items():
                    num_val, str_val = compute(bucket)
                    computed.append((key, num_val, str_val, len(bucket)))
                sort_by_key = sort_by.casefold() == table.headers[g_idx].casefold()
                if sort_by_key:
                    computed.sort(key=lambda item: item[0].casefold(), reverse=descending)
                else:
                    valid = [item for item in computed if item[1] is not None]
                    missing = [item for item in computed if item[1] is None]
                    valid.sort(
                        key=lambda item: Decimal(item[1]) if item[1] is not None else Decimal(0),
                        reverse=descending,
                    )
                    computed = valid + missing
                out_rows = [(k, s, str(cnt)) for k, _, s, cnt in computed[:limit]]
                rendered = _render_md_table((table.headers[g_idx], val_col, "строк"), out_rows)
                LOG.info("table_aggregated", extra={"rows": len(out_rows)})
                return self.workspace.wrap_data(
                    f"Агрегация: {rel} · строк после фильтра: {len(rows)} · групп: {len(groups)}",
                    rendered,
                )

            _, str_val = compute(rows)
            label = f"{op}({table.headers[a_idx]})" if a_idx is not None else "count"
            rendered = _render_md_table(
                ("показатель", "значение", "строк"), [(label, str_val, str(len(rows)))]
            )
            LOG.info("table_aggregated", extra={"rows": 1})
            return self.workspace.wrap_data(
                f"Итог по таблице {rel} (отфильтровано строк: {len(rows)} из {len(table.rows)})",
                rendered,
            )

        if sort_by:
            s_idx = _resolve_column(table.headers, sort_by)
            if s_idx is None:
                return f"Колонка «{sort_by}» не найдена. Доступны: {', '.join(table.headers)}"

            numeric = [r for r in rows if parse_decimal(r[s_idx]) is not None]
            textual = [r for r in rows if parse_decimal(r[s_idx]) is None]
            numeric.sort(
                key=lambda r: parse_decimal(r[s_idx]) or Decimal(0),
                reverse=descending,
            )
            textual.sort(key=lambda r: r[s_idx].casefold(), reverse=descending)
            rows = numeric + textual

        out = rows[:limit]
        rendered = _render_md_table(table.headers, out)
        LOG.info("table_aggregated", extra={"rows": len(out)})
        return self.workspace.wrap_data(
            f"Выборка из {rel} (подходит строк: {len(rows)}, показано: {len(out)})", rendered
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
            return "Поддерживается запись таблиц только в форматах csv, tsv и md."
        if suffix not in {".csv", ".tsv", ".md"}:
            return "Расширение файла должно быть .csv, .tsv или .md."
        try:
            headers, rows = _parse_write_payload(raw_data)
        except ValueError:
            return "Не удалось разобрать data (передайте JSON-массив строк/объектов или CSV)."
        if not headers or len(headers) > MAX_TABLE_COLS or len(rows) > MAX_TABLE_ROWS:
            raise InvalidArguments
        if fmt == "md":
            norm = _normalize_table(headers, rows, "")
            content = _render_md_table(norm.headers, list(norm.rows)) + "\n"
        else:
            delimiter = "\t" if fmt == "tsv" else ","
            buf = io.StringIO()
            writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
            if mode != "append":
                writer.writerow([sanitize_csv_cell(h) for h in headers])
            for row in rows:
                padded = list(row[: len(headers)])
                if len(padded) < len(headers):
                    padded.extend("" for _ in range(len(headers) - len(padded)))
                writer.writerow([sanitize_csv_cell(c) for c in padded])
            content = buf.getvalue()
        append_sep = "\n\n" if fmt == "md" else "\n"
        try:
            rel, size = self.workspace.write_text(
                raw_path, content, mode=mode, append_sep=append_sep
            )
        except InvalidArguments:
            raise
        except FileExistsError:
            return "Файл уже существует. Укажите mode='overwrite' или mode='append'."
        except ValueError:
            return "Размер таблицы превышает допустимый лимит записи."
        LOG.info("table_written", extra={"rows": len(rows)})
        return (
            f"Записана таблица {rel} (строк: {len(rows)}, колонок: {len(headers)}, {size} B). "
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
                        "group_by": Parameter(description="Колонка группировки", required=False),
                        "agg_col": Parameter(description="Колонка для агрегации", required=False),
                        "agg_op": Parameter(
                            "enum",
                            "Операция агрегации",
                            required=False,
                            choices=("count", "sum", "avg", "min", "max", "distinct"),
                        ),
                        "sort_by": Parameter(description="Колонка сортировки", required=False),
                        "descending": Parameter("bool", "Сортировка по убыванию", required=False),
                        "limit": Parameter("int", "Максимум строк в ответе", required=False),
                    },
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
                ),
                self.table_write,
            ),
        )
