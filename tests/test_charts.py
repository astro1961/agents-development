"""Tests for Cartesian Braille line charts and horizontal bar charts."""

import json
import unittest

from agent.charts import render_chart
from agent.markdown import render_markdown


class ChartTests(unittest.TestCase):
    def test_three_series_braille_cartesian_chart_via_markdown(self) -> None:
        spec = {
            "type": "line",
            "title": "Этнический состав (%)",
            "unit": "%",
            "x": ["1989", "2000", "2010"],
            "series": [
                {"name": "Tajik", "values": [62.3, 79.9, 84.3]},
                {"name": "Uzbek", "values": [23.5, 15.3, 12.2]},
                {"name": "Russian", "values": [7.6, 1.1, 0.5]},
            ],
        }
        md = f"Динамика:\n\n```chart\n{json.dumps(spec, ensure_ascii=False)}\n```\n"
        rendered = "".join(text for _, text, *_ in render_markdown(md, width=80))
        self.assertIn("Этнический состав (%)", rendered)
        self.assertIn("┤", rendered)
        self.assertIn("└─", rendered)
        self.assertIn("1989", rendered)
        self.assertIn("2010", rendered)
        self.assertIn("Tajik", rendered)
        self.assertIn("62.3% → 84.3%", rendered)
        self.assertIn("Uzbek", rendered)
        self.assertIn("Russian", rendered)
        self.assertTrue(any(0x2800 <= ord(ch) <= 0x28FF for ch in rendered))
        # Ensure we produced distinct colors for all 3 series.
        styles = {style for style, _, *_ in render_markdown(md, width=80)}
        self.assertIn("#58cfc0", styles)
        self.assertIn("#e0af68", styles)
        self.assertIn("#f7768e", styles)

    def test_bar_chart_and_invalid_json_fallback(self) -> None:
        bar_spec = {
            "type": "bar",
            "title": "Срез 2010",
            "unit": "%",
            "x": ["Tajik", "Uzbek", "Russian"],
            "series": [{"name": "2010", "values": [84.3, 12.2, 0.5]}],
        }
        bar = render_chart(json.dumps(bar_spec), width=70)
        assert bar is not None
        text = "".join(v for row in bar for _, v in row)
        self.assertIn("█", text)
        self.assertIn("84.3%", text)
        self.assertIsNone(render_chart("{not json", width=70))
        self.assertIsNone(
            render_chart(json.dumps({"x": ["a"], "series": [{"name": "s", "values": [1, 2]}]}), 70)
        )
        # Invalid ```chart falls back gracefully to a regular code block.
        fallback = "".join(v for _, v, *_ in render_markdown("```chart\nbad\n```", width=60))
        self.assertIn("── chart", fallback)
        self.assertIn("bad", fallback)
