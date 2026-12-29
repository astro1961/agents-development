"""Profile-local full-text search over bounded Markdown inputs."""

import re
import sqlite3
import stat
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from .observability import LOG
from .storage import MemoryErrorLocal, read_md
from .tools import InvalidArguments

_CACHE_LIMIT = 4
_Signature = tuple[int, bool, tuple[tuple[str, int, int, int, int, int, int], ...]]


@dataclass
class _CachedIndex:
    db: sqlite3.Connection
    lock: Lock


_CACHE_LOCK = Lock()
_CACHE: OrderedDict[_Signature, _CachedIndex] = OrderedDict()

_RU_ENDINGS = (
    "иями",
    "ями",
    "ами",
    "его",
    "ого",
    "ему",
    "ому",
    "ими",
    "ыми",
    "ее",
    "ие",
    "ые",
    "ое",
    "ей",
    "ий",
    "ый",
    "ой",
    "ем",
    "им",
    "ым",
    "ом",
    "их",
    "ых",
    "ую",
    "юю",
    "ая",
    "яя",
    "ов",
    "ев",
    "ам",
    "ям",
    "ах",
    "ях",
    "ия",
    "ья",
    "ье",
    "ии",
    "ию",
    "ью",
    "а",
    "е",
    "и",
    "о",
    "у",
    "ы",
    "ь",
    "ю",
    "я",
)


def _fold(text: str) -> str:
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text.casefold()):
        decomposed = unicodedata.normalize("NFKD", ch)
        if len(decomposed) > 1 and "a" <= decomposed[0] <= "z":
            out.append("".join(c for c in decomposed if not unicodedata.combining(c)))
        elif not unicodedata.combining(ch):
            out.append(ch)
    return "".join(out)


def _stem(word: str) -> str:
    if len(word) < 5 or not all("а" <= c <= "я" or c == "ё" for c in word):
        return word
    for end in _RU_ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 4:
            return word[: -len(end)]
    return word


def _relaxed_hits(db: sqlite3.Connection, terms: list[str]) -> list[tuple[int, str, str]]:
    if len(terms) < 2:
        return []
    relaxed = " OR ".join(f'"{term}"*' for term in terms)
    candidates = db.execute(
        "SELECT rowid, source, body, snippet(lines, 0, '', '', '…', 32) "
        "FROM lines WHERE lines MATCH ? ORDER BY rank, rowid LIMIT 1000",
        (relaxed,),
    ).fetchall()
    scored: list[tuple[int, int, tuple[int, str, str]]] = []
    for pos, (row, source, body, match) in enumerate(candidates):
        tokens = re.findall(r"[^\W_]+", _fold(body))
        matched = sum(any(tok.startswith(term) for tok in tokens) for term in terms)
        if matched >= 2:
            scored.append((-matched, pos, (row, source, match)))
    scored.sort()
    return [item for _, _, item in scored[:25]]


def _snapshot(files: list[Path], limit: int, archive: bool) -> tuple[_Signature, list[Path]]:
    valid: list[Path] = []
    entries: list[tuple[str, int, int, int, int, int, int]] = []
    for path in files:
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            LOG.warning("search_file_skipped")
            continue
        if stat.S_ISLNK(info.st_mode):
            raise MemoryErrorLocal("Ссылки в каталоге профиля запрещены.")
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            LOG.warning("search_file_skipped")
            continue
        valid.append(path)
        entries.append(
            (
                str(path),
                info.st_dev,
                info.st_ino,
                info.st_mtime_ns,
                info.st_ctime_ns,
                info.st_size,
                stat.S_IMODE(info.st_mode),
            )
        )
    return (limit, archive, tuple(entries)), valid


def _build_index(
    files: list[Path], limit: int, archive: bool, deadline: float
) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE VIRTUAL TABLE lines USING fts5(body, source UNINDEXED)")
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
        for path in files:
            if time.monotonic() >= deadline:
                raise TimeoutError
            try:
                lines = read_md(path, limit).splitlines()
            except (MemoryErrorLocal, OSError, UnicodeError):
                LOG.warning("search_file_skipped")
                continue
            if archive:
                lines = [line[4:] for line in lines if line.startswith("    ")]
            db.executemany("INSERT INTO lines VALUES (?, ?)", ((line, path.name) for line in lines))
        db.set_progress_handler(None, 0)
        return db
    except BaseException:
        db.close()
        raise


def invalidate_indexes(path: Path) -> None:
    """Drop every in-process snapshot containing a rewritten or removed source."""
    with _CACHE_LOCK:
        stale = [sig for sig in _CACHE if any(row[0] == str(path) for row in sig[2])]
        for sig in stale:
            entry = _CACHE.pop(sig)
            with entry.lock:
                entry.db.close()
    if stale:
        LOG.info("search_invalidated", extra={"rows": len(stale)})


@contextmanager
def _index(
    files: list[Path], limit: int, archive: bool, deadline: float
) -> Iterator[sqlite3.Connection]:
    # Publish a snapshot and lease its connection under the same lock. Otherwise
    # a concurrent forget could close it before use or miss an in-flight build.
    with _CACHE_LOCK:
        sig, valid = _snapshot(files, limit, archive)
        entry = _CACHE.get(sig)
        if entry is None:
            entry = _CachedIndex(_build_index(valid, limit, archive, deadline), Lock())
            _CACHE[sig] = entry
            if len(_CACHE) > _CACHE_LIMIT:
                _, old = _CACHE.popitem(last=False)
                with old.lock:
                    old.db.close()
        else:
            _CACHE.move_to_end(sig)
        entry.lock.acquire()
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError
        yield entry.db
    finally:
        entry.lock.release()


def search_files(
    files: list[Path], query: str, limit: int, *, archive: bool = False, timeout: float = 10
) -> str:
    if len(query) > 100 or not (raw_words := re.findall(r"[^\W_]+", query)):
        raise InvalidArguments
    words = list(dict.fromkeys(w.casefold() for w in raw_words))
    # Treat input as literal word prefixes, never as an FTS expression.
    expression = " AND ".join(f'"{word}"*' for word in words)
    deadline = time.monotonic() + timeout
    if time.monotonic() >= deadline:
        raise TimeoutError
    results: list[str] = []
    try:
        with _index(files, limit, archive, deadline) as db:
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
            try:
                hits = db.execute(
                    "SELECT rowid, source, snippet(lines, 0, '', '', '…', 32) FROM lines "
                    "WHERE lines MATCH ? ORDER BY rank, rowid LIMIT 25",
                    (expression,),
                ).fetchall()
                if not hits:
                    significant = list(dict.fromkeys(_fold(w) for w in words if len(w) >= 3))
                    hits = _relaxed_hits(db, significant)
                    if not hits:
                        stems = list(dict.fromkeys(_stem(w) for w in significant))
                        if stems != significant:
                            if len(words) == 1 and len(stems) == 1:
                                hits = db.execute(
                                    "SELECT rowid, source, snippet(lines, 0, '', '', '…', 32) "
                                    "FROM lines WHERE lines MATCH ? ORDER BY rank, rowid LIMIT 25",
                                    (f'"{stems[0]}"*',),
                                ).fetchall()
                            else:
                                hits = _relaxed_hits(db, stems)
                shown: list[tuple[str, int]] = []
                for row, source, match in hits:
                    if any(source == file and abs(row - prev) <= 2 for file, prev in shown):
                        continue
                    context = db.execute(
                        "SELECT rowid, body FROM lines WHERE rowid BETWEEN ? AND ? "
                        "AND source = ? ORDER BY rowid",
                        (row - 2, row + 2, source),
                    )
                    block = "\n".join(
                        match[:350] if i == row else line[:100] for i, line in context
                    )
                    results.append(f"{source} · {block}")
                    shown.append((source, row))
                    if len(results) == 5:
                        break
            finally:
                db.set_progress_handler(None, 0)
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError from None
        LOG.error("fts_failed")
        raise MemoryErrorLocal("Ошибка поиска SQLite FTS5.") from None
    LOG.info("archive_searched" if archive else "notes_searched", extra={"rows": len(results)})
    return "\n\n".join(results)
