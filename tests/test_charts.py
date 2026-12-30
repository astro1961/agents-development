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

    def test_extreme_and_unsupported_series_preserve_raw_data(self) -> None:
        for vals in ([10**500], [1e18], [1e308, 1.4e308], [-1e308, 1e308]):
            raw = json.dumps({"x": ["a"] * len(vals), "series": [{"name": "s", "values": vals}]})
            self.assertIsNone(render_chart(raw, 80))
            result = render_markdown(f"```chart\n{raw}\n```")
            self.assertIn("── chart", "".join(v for _, v, *_ in result))
        series = {"name": "s", "values": [0.00001, 0.00002]}
        for options in (
            {"y_max": 0},
            {"y_min": "oops"},
            {"type": "bar", "series": [series, series]},
        ):
            raw = json.dumps({"x": ["a", "b"], "series": [series], **options})
            self.assertIsNone(render_chart(raw, 80))
        rows = render_chart(json.dumps({"x": ["a", "b"], "series": [series]}), 80)
        assert rows
        self.assertIn("1e-05", "".join(v for row in rows for _, v in row))

    def test_wide_unicode_labels_and_narrow_legend_wrapping(self) -> None:
        from prompt_toolkit.utils import get_cwidth

        spec = {
            "type": "line",
            "title": "Сравнение 5 серий",
            "unit": "%",
            "x": ["東京", "大阪", "京都"],
            "series": [
                {"name": "Alpha", "values": [10, 20, 30]},
                {"name": "Beta", "values": [15, 25, 35]},
                {"name": "Gamma", "values": [20, 30, 40]},
                {"name": "Delta", "values": [25, 35, 45]},
                {"name": "Epsilon", "values": [30, 40, 50]},
            ],
        }
        rows = render_chart(json.dumps(spec, ensure_ascii=False), width=48)
        assert rows is not None
        plain_rows = ["".join(v for _, v in row) for row in rows]
        legend_rows = [line for line in plain_rows if "━ " in line]
        self.assertGreaterEqual(len(legend_rows), 2)
        for line in legend_rows:
            self.assertLessEqual(get_cwidth(line), 48)
        axis_label_row = plain_rows[plain_rows.index(next(r for r in plain_rows if "└─" in r)) + 1]
        self.assertIn("東京", axis_label_row)
        self.assertIn("京都", axis_label_row)

        # Wide CJK labels in bar chart must align vertical axis column cleanly by display cells.
        bar_spec = {
            "type": "bar",
            "title": "Города",
            "x": ["東京", "Rome"],
            "series": [{"name": "score", "values": [80, 40]}],
        }
        bar_rows = render_chart(json.dumps(bar_spec, ensure_ascii=False), width=50)
        assert bar_rows is not None
        bar_lines = [
            "".join(v for _, v in row) for row in bar_rows if "│ " in "".join(v for _, v in row)
        ]
        self.assertEqual(len(bar_lines), 2)
        axis_cols = [get_cwidth(line.split("│", 1)[0]) for line in bar_lines]
        self.assertEqual(axis_cols[0], axis_cols[1])

        # Word units get a separating space ("15 литры"), symbolic units stay attached ("84.3%").
        word_unit_spec = {
            "type": "line",
            "title": "Алкоголь",
            "unit": "литры",
            "x": ["1905", "2024"],
            "series": [{"name": "РФ", "values": [3.5, 15.0]}],
        }
        wu_rows = render_chart(json.dumps(word_unit_spec, ensure_ascii=False), width=64)
        assert wu_rows is not None
        wu_text = "\n".join("".join(v for _, v in row) for row in wu_rows)
        self.assertIn("15 литры", wu_text)
        self.assertNotIn("15литры", wu_text)
