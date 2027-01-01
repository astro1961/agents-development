import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.config import load_profile
from agent.providers import Answer, ModelResponse
from agent.tools import ToolCall
from evals.graphics_eval import run_graphics
from evals.live_eval import main

GOOD_CHART = ToolCall(
    "chart_image",
    {
        "path": "result.png",
        "spec": json.dumps(
            {
                "type": "line",
                "title": "Заказы по месяцам",
                "x": ["Январь", "Февраль", "Март"],
                "series": [{"name": "Заказы", "values": [12, 27, 19]}],
            },
            ensure_ascii=False,
        ),
    },
)

GOOD_CARD = ToolCall(
    "image_render",
    {
        "path": "result.png",
        "spec": json.dumps(
            {
                "width": 960,
                "height": 540,
                "background": "#102B39",
                "layers": [
                    {"type": "circle", "x": 780, "y": 140, "radius": 60, "fill": "#F29158"},
                    {
                        "type": "text",
                        "x": 64,
                        "y": 120,
                        "size": 36,
                        "weight": 700,
                        "fill": "#A6E5DE",
                        "text": "Север",
                    },
                    {
                        "type": "text",
                        "x": 64,
                        "y": 320,
                        "size": 120,
                        "weight": 700,
                        "fill": "#FFFFFF",
                        "text": "58",
                    },
                ],
            },
            ensure_ascii=False,
        ),
    },
)

GOOD_COMPOSE = ToolCall(
    "image_compose",
    {
        "path": "result.png",
        "spec": json.dumps(
            {
                "width": 640,
                "height": 640,
                "background": "#102B39",
                "layers": [
                    {
                        "type": "image",
                        "path": "photo.png",
                        "x": 0,
                        "y": 0,
                        "width": 640,
                        "height": 640,
                        "fit": "cover",
                    },
                    {
                        "type": "text",
                        "x": 320,
                        "y": 110,
                        "size": 52,
                        "weight": 700,
                        "anchor": "middle",
                        "fill": "#172C42",
                        "text": "Рассвет",
                    },
                ],
            },
            ensure_ascii=False,
        ),
    },
)


def _model(*events: object) -> Mock:
    model = Mock()
    model.complete.side_effect = list(events)
    return model


@unittest.skipUnless(shutil.which("rsvg-convert"), "requires rsvg-convert")
class GraphicsEvalTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("magick"), "requires magick")
    def test_cli_graphics_passes_and_saves_pngs(self) -> None:
        model = _model(
            GOOD_CHART,
            Answer("График готов."),
            GOOD_CARD,
            Answer("Карточка готова."),
            GOOD_COMPOSE,
            Answer("Композиция готова."),
        )
        with TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "out"
            with (
                patch("evals.live_eval.provider_for", return_value=model),
                redirect_stdout(io.StringIO()) as out,
            ):
                status = main(
                    [
                        "--scenario",
                        "graphics",
                        "--model",
                        "gemini",
                        "--json",
                        "--save-dir",
                        str(save_dir),
                    ]
                )
            self.assertEqual(status, 0, out.getvalue())
            data = json.loads(out.getvalue())
            self.assertTrue(data["passed"])
            self.assertEqual(len(data["cases"]), 3)
            self.assertEqual(data["cases"][0]["png_size"], [1280, 720])
            self.assertEqual(data["cases"][1]["png_size"], [960, 540])
            self.assertEqual(data["cases"][2]["png_size"], [640, 640])
            self.assertGreaterEqual(data["cases"][2]["min_contrast"], 10.0)
            for name in ("chart", "card", "compose"):
                self.assertTrue((save_dir / f"gemini_{name}.png").is_file())
            model.close.assert_called_once()

    @unittest.skipUnless(shutil.which("magick"), "requires magick")
    def test_rejects_extra_data_wrong_labels_and_incomplete_compositions(self) -> None:
        for case, original, defect in (
            ("chart", GOOD_CHART, "series"),
            ("chart", GOOD_CHART, "month"),
            ("card", GOOD_CARD, "number"),
            ("compose", GOOD_COMPOSE, "size"),
            ("compose", GOOD_COMPOSE, "covered"),
        ):
            with self.subTest(defect=defect):
                spec = json.loads(str(original.arguments["spec"]))
                if defect == "series":
                    spec["series"].append({"name": "Лишнее", "values": [3, 4, 5]})
                elif defect == "month":
                    spec["x"][-1] = "Марс"
                elif defect == "number":
                    spec["layers"][-1]["text"] = "158"
                elif defect == "size":
                    spec["layers"][0]["width"] = 639
                else:
                    spec["background"] = "#FFFFFF"
                    spec["layers"].reverse()
                call = ToolCall(
                    original.name,
                    {"path": "result.png", "spec": json.dumps(spec, ensure_ascii=False)},
                )
                result = run_graphics(load_profile(), _model(call, Answer("ok")), cases=(case,))
                self.assertTrue(result.cases[0].checks["png_created"])
                self.assertFalse(result.passed, result.cases[0].checks)

    def test_detects_wrong_tool_and_extra_year_on_chart(self) -> None:
        manual_chart = ToolCall(
            "image_render",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "width": 1280,
                        "height": 720,
                        "background": "#FFFFFF",
                        "layers": [
                            {"type": "polyline", "points": [[100, 500], [400, 200], [700, 350]]}
                        ],
                    }
                ),
            },
        )
        res = run_graphics(load_profile(), _model(manual_chart, Answer("ok")), cases=("chart",))
        self.assertFalse(res.passed)
        self.assertFalse(res.cases[0].checks["tool_choice"])
        self.assertFalse(res.cases[0].checks["values_exact"])
        self.assertFalse(res.cases[0].checks["labels_exact"])

        english_months = ToolCall(
            "chart_image",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "type": "line",
                        "title": "Orders per month",
                        "x": ["January", "February", "March"],
                        "series": [{"name": "Orders", "values": [12, 27, 19]}],
                    },
                    ensure_ascii=False,
                ),
            },
        )
        res_en = run_graphics(
            load_profile(), _model(ModelResponse(english_months), Answer("ok")), cases=("chart",)
        )
        self.assertFalse(res_en.passed)
        self.assertTrue(res_en.cases[0].checks["values_exact"])
        self.assertFalse(res_en.cases[0].checks["labels_exact"])
        self.assertEqual(res_en.cases[0].attempts, 1)

        extra_year = ToolCall(
            "chart_image",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "type": "line",
                        "title": "Заказы за 2026 год",
                        "x": ["Январь", "Февраль", "Март"],
                        "series": [{"name": "Заказы", "values": [12, 27, 19]}],
                    },
                    ensure_ascii=False,
                ),
            },
        )
        res2 = run_graphics(load_profile(), _model(extra_year, Answer("ok")), cases=("chart",))
        self.assertFalse(res2.passed)
        self.assertTrue(res2.cases[0].checks["values_exact"])
        self.assertTrue(res2.cases[0].checks["labels_exact"])
        self.assertFalse(res2.cases[0].checks["no_extra_dates"])

    @unittest.skipUnless(shutil.which("magick"), "requires magick")
    def test_detects_top_clipping_and_low_contrast_on_photo(self) -> None:
        clipped_card = ToolCall(
            "image_render",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "width": 960,
                        "height": 540,
                        "background": "#102B39",
                        "layers": [
                            {"type": "circle", "x": 780, "y": 140, "radius": 60, "fill": "#F29158"},
                            {
                                "type": "text",
                                "x": 64,
                                "y": 18,
                                "size": 50,
                                "fill": "#FFFFFF",
                                "text": "Север",
                            },
                            {
                                "type": "text",
                                "x": 64,
                                "y": 320,
                                "size": 90,
                                "fill": "#FFFFFF",
                                "text": "58",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        )
        res_card = run_graphics(load_profile(), _model(clipped_card, Answer("ok")), cases=("card",))
        self.assertFalse(res_card.passed)
        self.assertFalse(res_card.cases[0].checks["no_text_clipping"])

        low_contrast_compose = ToolCall(
            "image_compose",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "width": 640,
                        "height": 640,
                        "background": "#FFFFFF",
                        "layers": [
                            {
                                "type": "image",
                                "path": "photo.png",
                                "x": 0,
                                "y": 0,
                                "width": 640,
                                "height": 640,
                                "fit": "cover",
                            },
                            {
                                "type": "text",
                                "x": 320,
                                "y": 100,
                                "size": 48,
                                "anchor": "middle",
                                "fill": "#FFFFFF",
                                "text": "Рассвет",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        )
        res_low = run_graphics(
            load_profile(), _model(low_contrast_compose, Answer("ok")), cases=("compose",)
        )
        self.assertFalse(res_low.passed)
        self.assertFalse(res_low.cases[0].checks["text_contrast"])
        self.assertIsNotNone(res_low.cases[0].min_contrast)
        assert res_low.cases[0].min_contrast is not None
        self.assertLess(res_low.cases[0].min_contrast, 2.0)

        scrim_compose = ToolCall(
            "image_compose",
            {
                "path": "result.png",
                "spec": json.dumps(
                    {
                        "width": 640,
                        "height": 640,
                        "background": "#FFFFFF",
                        "layers": [
                            {
                                "type": "image",
                                "path": "photo.png",
                                "x": 0,
                                "y": 0,
                                "width": 640,
                                "height": 640,
                                "fit": "cover",
                            },
                            {
                                "type": "rect",
                                "x": 140,
                                "y": 50,
                                "width": 360,
                                "height": 80,
                                "fill": "#102B39",
                            },
                            {
                                "type": "text",
                                "x": 320,
                                "y": 105,
                                "size": 48,
                                "anchor": "middle",
                                "fill": "#FFFFFF",
                                "text": "Рассвет",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        )
        res_scrim = run_graphics(
            load_profile(), _model(scrim_compose, Answer("ok")), cases=("compose",)
        )
        self.assertTrue(res_scrim.passed, res_scrim.cases[0].checks)

    def test_tracks_retries_missing_png_and_cli_args(self) -> None:
        bad_call = ToolCall("image_render", {"path": "result.png", "spec": "{bad"})
        res = run_graphics(
            load_profile(),
            _model(ModelResponse(bad_call), ModelResponse(GOOD_CARD), Answer("Готово")),
            cases=("card",),
        )
        self.assertTrue(res.passed, res.cases[0].checks)
        self.assertEqual(res.cases[0].attempts, 2)
        self.assertEqual(res.cases[0].errors, 1)
        self.assertEqual(res.cases[0].retries, 1)

        no_file = run_graphics(load_profile(), _model(Answer("Сделал")), cases=("chart",))
        self.assertFalse(no_file.passed)
        self.assertFalse(no_file.cases[0].checks["png_created"])

        with patch("evals.live_eval.provider_for") as factory, redirect_stderr(io.StringIO()):
            for args in (["--model", ""], ["--offline", "--model", "gemini"]):
                with self.assertRaises(SystemExit):
                    main(["--scenario", "graphics", *args])
            factory.assert_not_called()
