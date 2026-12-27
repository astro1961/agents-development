import os
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.marketplace.brief import queue, weekly
from agent.marketplace.store import items
from agent.marketplace.tools import sample_reports


class BriefTests(unittest.TestCase):
    def test_actual_totals_and_idempotent_handoff(self) -> None:
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AGENT_HOME=root))
        with sample_reports() as reports:
            brief = weekly(reports)
        self.assertEqual((brief.revenue_kopecks, brief.margin_kopecks), (54653550, 9390015))
        self.assertEqual(len(brief.reviews), 6)
        self.assertEqual(brief.api_cost_usd, 0)
        self.assertEqual(queue(), [])
        pending = queue(brief.reviews)
        self.assertEqual(len(pending), 6)
        self.assertEqual(queue(brief.reviews), pending)
        remaining = queue(review=pending[0].id)
        self.assertEqual(len(remaining), 5)
        self.assertEqual(queue(brief.reviews), remaining)
        with self.assertRaises(ValueError):
            queue(review="../outside")

    def test_missing_values_are_escalated(self) -> None:
        with sample_reports() as reports:
            row = items(reports.db, reports.company, "all", reports.end, 7)[0]
            with patch(
                "agent.marketplace.brief.items",
                return_value=[replace(row, expenses=None, available=None)],
            ):
                brief = weekly(reports)
        self.assertIsNone(brief.margin_kopecks)
        self.assertEqual({r.reason for r in brief.reviews}, {"missing_stock", "missing_costs"})
