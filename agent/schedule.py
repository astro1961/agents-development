"""Local checklist schedules. No service, provider requests or background tool calls."""

import calendar
import re
import secrets
from dataclasses import dataclass, replace
from datetime import date, timedelta

from .storage import MemoryErrorLocal

CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
PREFIX = "<!-- smith-schedule "
_PERIODS = {"daily": "ежедневно", "weekly": "еженедельно", "monthly": "ежемесячно"}
TICKET = re.compile(r"[a-f0-9]{16}")


@dataclass(frozen=True)
class Schedule:
    period: str = ""
    anchor: int = 0
    clock: str = ""
    ticket: str = ""

    def label(self) -> str:
        parts = [_PERIODS[self.period]] if self.period else []
        if self.clock:
            parts.append(f"напомнить {self.clock}")
        return ", ".join(parts)

    def comment(self, ident: str) -> str:
        if not self.period and not self.clock:
            return ""
        return (
            f"\n{PREFIX}{ident} {self.period or '-'} {self.anchor} "
            f"{self.clock or '-'} {self.ticket or '-'} -->"
        )

    @classmethod
    def parse(cls, line: str) -> tuple[str, "Schedule"]:
        invalid = MemoryErrorLocal("Проверьте строку smith-schedule в tasks.md.")
        fields = line.removeprefix(PREFIX).split()
        if len(fields) != 6 or fields[-1] != "-->":
            raise invalid
        ident, period, anchor, clock, ticket, _ = fields
        if period not in _PERIODS and period != "-":
            raise invalid
        if not re.fullmatch(r"[0-9]{1,2}", anchor):
            raise invalid
        if not (1 <= int(anchor) <= 31 if period == "monthly" else anchor == "0"):
            raise invalid
        if clock == "-":
            if ticket != "-" or period == "-":
                raise invalid
        elif not CLOCK.fullmatch(clock) or not TICKET.fullmatch(ticket):
            raise invalid
        return ident, cls(period.strip("-"), int(anchor), clock.strip("-"), ticket.strip("-"))

    def configure(
        self, due: date, *, period: str = "", clock: str = "", moved: bool = False
    ) -> "Schedule":
        if period and period not in _PERIODS and period != "off":
            raise MemoryErrorLocal("Повторение — daily, weekly, monthly или off.")
        if clock and clock != "off" and not CLOCK.fullmatch(clock):
            raise MemoryErrorLocal("Укажите время ЧЧ:ММ или off.")
        repeat = "" if period == "off" else period or self.period
        time = "" if clock == "off" else clock or self.clock
        anchor = self.anchor
        if moved or repeat != self.period:
            anchor = due.day if repeat == "monthly" else 0
        ticket = self.ticket
        if moved or time != self.clock:
            ticket = secrets.token_hex(8) if time else ""
        return Schedule(repeat, anchor, time, ticket)

    def next(self, due: date, today: date) -> tuple[str, "Schedule"]:
        """Advance from the scheduled date, skipping missed occurrences in constant time."""
        base = max(today, due)
        try:
            if self.period == "monthly":
                year, month = base.year, base.month
                day = min(self.anchor, calendar.monthrange(year, month)[1])
                if day <= base.day or (year, month) == (due.year, due.month):
                    year, month = year + month // 12, month % 12 + 1
                    day = min(self.anchor, calendar.monthrange(year, month)[1])
                following = date(year, month, day)
            else:
                interval = 7 if self.period == "weekly" else 1
                following = base + timedelta(days=interval - (base - due).days % interval)
        except (OverflowError, ValueError):
            raise MemoryErrorLocal("Следующий срок вне календаря. Отключите повторение.") from None
        return following.isoformat(), replace(
            self, ticket=secrets.token_hex(8) if self.clock else ""
        )
