"""Profile-local full-text search over bounded Markdown inputs."""

import re
import sqlite3
import time
import unicodedata
from contextlib import closing
from pathlib import Path

from .observability import LOG
from .storage import MemoryErrorLocal, read_md
from .tools import InvalidArguments


def _fold(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)
    )


def search_files(
    files: list[Path], query: str, limit: int, *, archive: bool = False, timeout: float = 10
) -> str:
    if len(query) > 100 or not (raw_words := re.findall(r"[^\W_]+", query)):
        raise InvalidArguments
    words = list(dict.fromkeys(w.casefold() for w in raw_words))
    # Treat input as literal word prefixes, never as an FTS expression.
    expression = " AND ".join(f'"{word}"*' for word in words)
    deadline = time.monotonic() + timeout
    results: list[str] = []
    try:
        # shortcut: rebuild per query, cache only if measurements show slow searches.
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE VIRTUAL TABLE lines USING fts5(body, source UNINDEXED)")
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
            for path in files:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if path.is_symlink():
                    raise MemoryErrorLocal("Ссылки в каталоге профиля запрещены.")
                if path.is_dir():
                    continue
                try:
                    lines = read_md(path, limit).splitlines()
                except (MemoryErrorLocal, OSError, UnicodeError):
                    LOG.warning("search_file_skipped")
                    continue
                if archive:
                    lines = [line[4:] for line in lines if line.startswith("    ")]
                db.executemany(
                    "INSERT INTO lines VALUES (?, ?)", ((line, path.name) for line in lines)
                )
            hits = db.execute(
                "SELECT rowid, source, snippet(lines, 0, '', '', '…', 32) FROM lines "
                "WHERE lines MATCH ? ORDER BY rank, rowid LIMIT 25",
                (expression,),
            ).fetchall()
            if not hits:
                significant = list(dict.fromkeys(_fold(w) for w in words if len(w) >= 3))
                if len(significant) >= 2:
                    relaxed = " OR ".join(f'"{word}"*' for word in significant)
                    candidates = db.execute(
                        "SELECT rowid, source, body, snippet(lines, 0, '', '', '…', 32) FROM lines "
                        "WHERE lines MATCH ? ORDER BY rank, rowid LIMIT 1000",
                        (relaxed,),
                    ).fetchall()
                    scored: list[tuple[int, int, tuple[int, str, str]]] = []
                    for pos, (row, source, body, match) in enumerate(candidates):
                        tokens = re.findall(r"[^\W_]+", _fold(body))
                        matched = sum(
                            any(tok.startswith(word) for tok in tokens) for word in significant
                        )
                        if matched >= 2:
                            scored.append((-matched, pos, (row, source, match)))
                    scored.sort()
                    hits = [item for _, _, item in scored[:25]]
            shown: list[tuple[str, int]] = []
            for row, source, match in hits:
                if any(source == file and abs(row - prev) <= 2 for file, prev in shown):
                    continue
                context = db.execute(
                    "SELECT rowid, body FROM lines WHERE rowid BETWEEN ? AND ? "
                    "AND source = ? ORDER BY rowid",
                    (row - 2, row + 2, source),
                )
                block = "\n".join(match[:350] if i == row else line[:100] for i, line in context)
                results.append(f"{source} · {block}")
                shown.append((source, row))
                if len(results) == 5:
                    break
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError from None
        LOG.error("fts_failed")
        raise MemoryErrorLocal("Ошибка поиска SQLite FTS5.") from None
    LOG.info("archive_searched" if archive else "notes_searched", extra={"rows": len(results)})
    return "\n\n".join(results)
