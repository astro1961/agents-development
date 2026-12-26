"""Synthetic seller with matching SKUs on two platforms and 28 closed days."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta

from .store import Daily

# SKU, title, price in kopecks, prior/current daily sales, final available units.
_CATALOG = {
    "wb": (
        ("L01", "Настольная лампа", 249900, 6, 10, 15),
        ("B02", "Подсветка монитора", 359000, 5, 4, 42),
        ("T03", "Ночник", 119950, 7, 7, 60),
        ("C04", "Светодиодная лента", 69000, 4, 0, 0),
    ),
    "ozon": (
        ("L01", "Настольная лампа", 239900, 8, 5, 40),
        ("B02", "Подсветка монитора", 369000, 6, 2, 25),
        ("T03", "Ночник", 119950, 8, 10, 20),
        ("C04", "Светодиодная лента", 69000, 0, 0, 35),
    ),
}


@dataclass(frozen=True)
class DemoShop:
    platform: str
    store_id: str

    def snapshot(self, through: date) -> Iterator[Daily]:
        for sku, title, price, prior, current, available in _CATALOG[self.platform]:
            remaining = available
            for age in range(28):
                base = current if age < 7 else prior
                swing = {0: 1, 1: -1}.get(age % 7, 0)
                sold = base + (swing if self.platform == "wb" else -swing) if base else 0
                returned = int(sku == "B02" and age % 7 == 0)
                yield Daily(
                    through - timedelta(days=age),
                    sku,
                    title,
                    sold + int(sold > 0),
                    sold,
                    returned,
                    price * sold,
                    price * returned,
                    remaining,
                )
                remaining += sold


SHOPS = (DemoShop("wb", "wb-demo"), DemoShop("ozon", "ozon-demo"))
