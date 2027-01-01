import io
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent import __version__
from agent.config import Limits, Profile, load_profile, model_preset
from agent.core import run_task
from agent.demo import calculate
from agent.llm import OpenAICompatibleProvider, decode, payload, read_stream
from agent.observability import EventFormatter
from agent.providers import Answer, Message, ModelResponse, ProviderFailure, Request
from agent.runtime import open_session
from agent.tools import InvalidArguments, ToolCall


def function(index: int, expression: str) -> dict[str, object]:
    return {
        "type": "function",
        "id": f"id{index}",
        "index": index,
        "function": {"name": "calculate", "arguments": json.dumps({"expression": expression})},
    }


def response(reason: str, **message: object) -> bytes:
    return json.dumps(
        {
            "choices": [{"finish_reason": reason, "message": message}],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        }
    ).encode()


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = Profile(
            instructions="test",
            tools=frozenset({"calculate", "search_demo_jobs"}),
            limits=Limits(argument_retries=1, timeout_seconds=60),
            provider="openai_chat",
            model=model_preset("nvidia").model,
            model_key="nvidia",
        )
        self.session = self.enterContext(open_session(self.profile))

    def test_timeout_diagnostics_identify_stage_without_request_text(self) -> None:
        for phase in ("send", "headers", "body", "first_event", "stream"):
            with (
                self.subTest(phase=phase),
                patch("agent.llm.HTTPSConnection") as http,
                self.assertLogs("agent", level="INFO") as logs,
            ):
                connection = http.return_value
                reply = connection.getresponse.return_value
                reply.status = 200
                timeout = TimeoutError("private_marker")
                if phase == "send":
                    connection.request.side_effect = timeout
                elif phase == "headers":
                    connection.getresponse.side_effect = timeout
                elif phase == "body":
                    reply.read.side_effect = timeout
                elif phase == "first_event":
                    reply.readline.side_effect = [b": heartbeat\n", timeout]
                else:
                    reply.readline.side_effect = [
                        b'data: {"choices":[{"delta":{"content":"private_marker"}}]}\n',
                        timeout,
                    ]
                provider = OpenAICompatibleProvider(
                    "https://api.example.test/v1",
                    "synthetic",
                    emit=Mock() if phase in {"first_event", "stream"} else None,
                )
                result = run_task("private_marker", self.session, provider)
                self.assertEqual((result.status, result.steps), ("timeout", 1))
                event = next(
                    json.loads(EventFormatter().format(r))
                    for r in logs.records
                    if r.msg == "model_finished"
                )
                self.assertEqual(event["reason_code"], "timeout_" + phase)
                self.assertNotIn("private_marker", str(event))

    def test_empty_retry_respects_budget_and_ignores_malformed_responses(self) -> None:
        for steps, last in [
            (2, response("stop", content=None)),
            (4, response("stop", content=[], tool_calls=None)),
            (4, b"bad-json"),
            (4, response("stop", content="", tool_calls={})),
        ]:
            with (
                self.subTest(steps=steps, last=last),
                patch("agent.llm.HTTPSConnection") as http,
                open_session(
                    replace(self.profile, limits=replace(self.profile.limits, max_steps=steps))
                ) as session,
            ):
                reply = http.return_value.getresponse.return_value
                reply.status = 200
                reply.read.side_effect = [
                    response("tool_calls", tool_calls=[function(1, "6*7")]),
                    last,
                ]
                result = run_task(
                    "посчитай",
                    session,
                    OpenAICompatibleProvider("https://api.example.test/v1", "synthetic"),
                )
                self.assertEqual(
                    (result.status, result.steps, result.tool_calls), ("invalid_response", 2, 1)
                )
                self.assertEqual(reply.read.call_count, 2)

    def test_empty_after_tool_retries_once_without_tools_and_counts_usage(self) -> None:
        empty = response("stop", content="")
        for last, expected in (
            (response("stop", content="42"), "ok"),
            (empty, "invalid_response"),
            (response("tool_calls", tool_calls=[function(2, "1+1")]), "forbidden_tool"),
        ):
            with (
                self.subTest(expected=expected),
                patch("agent.llm.HTTPSConnection") as http,
                open_session(self.profile) as session,
            ):
                reply = http.return_value.getresponse.return_value
                reply.status = 200
                reply.read.side_effect = [
                    response("tool_calls", tool_calls=[function(1, "6*7")]),
                    empty,
                    last,
                ]
                result = run_task(
                    "посчитай",
                    session,
                    OpenAICompatibleProvider("https://api.example.test/v1", "synthetic"),
                )
                self.assertEqual((result.status, result.steps, result.tool_calls), (expected, 3, 1))
                self.assertEqual(result.usage["completion_tokens"], 15)
                payloads = [json.loads(c.args[2]) for c in http.return_value.request.call_args_list]
                self.assertEqual(len(payloads), 3)
                self.assertIn("tools", payloads[1])
                self.assertNotIn("tools", payloads[2])
                self.assertEqual(payloads[1]["messages"][1:], payloads[2]["messages"][1:])
                self.assertEqual(
                    [m.content for m in session.transcript.messages if m.role == "tool"], ["42"]
                )

    def test_instructions_use_current_routed_model_and_package(self) -> None:
        for name in ("gemini", "nvidia", "alibaba"):
            preset = model_preset(name)
            self.session.set_model(preset.provider, preset.model, name)
            for final in (True, False):
                req = self.session.request("кто ты", final_only=final)
                self.assertIn(payload(req)["model"], req.instructions)
                self.assertRegex(__version__, r"^\d+\.\d+")
                self.assertIn(f"Smith {__version__}", req.instructions)
                self.assertIn("неизвестна", req.instructions)

    def test_http_200_diagnostics_are_fixed_and_private(self) -> None:
        for raw, code, finish, has_text, calls, stream in (
            (response("stop", content=" "), "empty_content", "stop", False, 0, False),
            (
                response("private_marker", content="private_marker"),
                "unknown_finish",
                "other",
                True,
                0,
                False,
            ),
            (
                response("tool_calls", tool_calls=[{"function": {"name": "private_marker"}}]),
                "invalid_tool_call",
                "tool_calls",
                False,
                1,
                False,
            ),
            (b"private_marker", "invalid_json", "missing", False, 0, False),
            (b"data: private_marker\n", "invalid_sse", "missing", False, 0, True),
            (
                b'data: {"choices":[{"delta":{"content":"private_marker"}}]}\n',
                "incomplete_sse",
                "missing",
                True,
                0,
                True,
            ),
            (response("stop", content="private_marker"), "ok", "stop", True, 0, False),
        ):
            with (
                self.subTest(code=code),
                patch("agent.llm.HTTPSConnection") as http,
                self.assertLogs("agent", level="INFO") as log,
            ):
                reply = http.return_value.getresponse.return_value
                reply.status = 200
                reply.read.return_value = raw
                reply.readline.side_effect = io.BytesIO(raw).readline
                result = run_task(
                    "q",
                    self.session,
                    OpenAICompatibleProvider(
                        "https://api.example.test/v1",
                        "placeholder",
                        emit=Mock() if stream else None,
                    ),
                )
            self.assertEqual(result.status, "ok" if code == "ok" else "invalid_response")
            formatter = EventFormatter()
            events = [json.loads(formatter.format(record)) for record in log.records]
            self.assertNotIn("private_marker", str(events))
            for event in events:
                if event["event"] in {"model_finished", "invalid_response"}:
                    self.assertEqual(
                        (
                            event["reason_code"],
                            event["finish_reason"],
                            event["has_content"],
                            event["proposed_calls"],
                        ),
                        (code, finish, has_text, calls),
                    )
            self.assertEqual(
                sum(ev["event"] == "invalid_response" for ev in events), int(code != "ok")
            )
            self.assertEqual(sum(ev["event"] == "model_finished" for ev in events), 1)

    def test_model_settings_and_validation(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "model.toml"
        base = 'provider="openai_chat"\ninstructions="text"\ntools=[]\n[model]\nbase_url="https://api.example.test/v1"\nthinking_style="chat_template"\n'
        path.write_text(base + 'name="demo/name"\nmax_tokens=4096\ntemperature=0.25\nthinking=true')
        with open_session(load_profile(path)) as session:
            body = payload(session.request("q"))
            self.assertEqual(body["model"], "demo/name")
            self.assertEqual(body["max_tokens"], 4096)
            self.assertEqual(body["temperature"], 0.25)
            self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        for setting in (
            'name=""',
            "max_tokens=true",
            "max_tokens=0",
            "thinking=1",
            "temperature=nan",
            "temperature=-1",
            "unknown=1",
        ):
            path.write_text(base + setting)
            with self.assertRaises(ValueError):
                load_profile(path)

    def test_local_ids_are_nonempty_distinct_and_match(self) -> None:
        calls = tuple(
            ToolCall("calculate", {"expression": "1+1"}, key) for key in ("c1", "c2", "local_1")
        )
        msgs = (
            Message("user", "test"),
            *(
                m
                for c in calls
                for m in (
                    Message("assistant", "", tool_calls=(c,)),
                    Message("tool", "2", tool_call_id=c.call_id or "", tool_name="calculate"),
                )
            ),
        )
        req = Request("", msgs)
        messages = payload(req)["messages"][2:]
        ids = [m["tool_calls"][0]["id"] for m in messages[::2]]
        self.assertTrue(all(ids))
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(ids, [m["tool_call_id"] for m in messages[1::2]])

    def test_supplied_and_missing_call_ids_are_unique_and_match_results(self) -> None:
        for supplied, other in (("call_2", None), (None, "call_1")):
            calls = [function(0, "1+2"), function(1, "3+4")]
            calls[0]["id"] = supplied
            calls[1]["id"] = other
            model = Mock()
            model.complete.side_effect = [
                decode(response("tool_calls", tool_calls=calls)),
                Answer("ok"),
            ]
            with open_session(self.profile) as session:
                run_task("q", session, model)
            msgs = payload(model.complete.call_args.args[0])["messages"]
            ids = [c["id"] for c in msgs[-3]["tool_calls"]]
            self.assertIn(supplied or other, ids)
            self.assertEqual(len(set(ids)), 2)
            self.assertEqual(ids, [msg["tool_call_id"] for msg in msgs[-2:]])

    def test_batch_roundtrip_and_budgets(self) -> None:
        batch = decode(response("tool_calls", tool_calls=[function(0, "1+2"), function(1, "3+4")]))
        model = Mock()
        model.complete.side_effect = [batch, Answer("Итог")]
        result = run_task("q", self.session, model)
        self.assertEqual((result.status, result.steps, result.tool_calls), ("ok", 2, 2))
        messages = payload(model.complete.call_args.args[0])["messages"]
        self.assertEqual(len(messages[-3]["tool_calls"]), 2)
        self.assertEqual([m["content"] for m in messages[-2:]], ["3", "7"])
        model.complete.side_effect = [
            decode(response("tool_calls", tool_calls=[function(i, f"{i}+2") for i in range(3)])),
            Answer("Итог по доступным"),
        ]
        result = run_task("q", self.session, model)
        self.assertEqual((result.status, result.tool_calls), ("ok", 2))

    def test_stream_interleaved_calls_and_reasoning(self) -> None:
        events = [
            {"delta": {"reasoning_content": "hidden"}},
            {
                "delta": {
                    "tool_calls": [
                        function(1, "1+2"),
                        {
                            "index": 0,
                            "id": "id0",
                            "function": {"name": "calculate", "arguments": '{"expression":'},
                        },
                    ]
                }
            },
            {
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"2+3"}'}}]},
                "finish_reason": "tool_calls",
            },
        ]
        raw = (
            "".join("data: " + json.dumps({"choices": [e]}) + "\n" for e in events)
            + "data: [DONE]\n"
        )
        stream = Mock()
        stream.readline = io.BytesIO(raw.encode()).readline
        emit = Mock()
        batch = read_stream(stream, emit, float("inf"))
        self.assertEqual(
            batch.decision,
            decode(
                response("tool_calls", tool_calls=[function(0, "2+3"), function(1, "1+2")])
            ).decision,
        )
        self.assertEqual(batch.reasoning_chars, 6)
        emit.assert_not_called()
        self.assertNotIn("hidden", repr(batch))

    @patch("agent.llm.HTTPSConnection")
    def test_truncated_output_counted_and_not_archived(self, http: Mock) -> None:
        reply = http.return_value.getresponse.return_value
        reply.status = 200
        reply.read.return_value = response("length", content="partial", reasoning_content="hidden")
        provider = OpenAICompatibleProvider("https://api.example.test/v1", "placeholder")
        with self.assertLogs("agent", level="INFO") as log:
            result = run_task("q", self.session, provider)
        self.assertEqual(result.status, "output_limit")
        self.assertIsNone(self.session.archive)
        meta = result
        self.assertEqual(result.reasoning_chars, 12)
        self.assertEqual(meta.finish_reason, "length")
        self.assertEqual(meta.usage["reasoning_tokens"], 6)
        self.assertNotIn("hidden", repr(meta) + repr(log.output))

    def test_gemini_separate_unindexed_calls_and_followup(self) -> None:
        from agent.providers import ToolBatch

        events: list[dict[str, object]] = []
        for cid, path in (("a", "code"), ("b", "docs")):
            call: dict[str, object] = {
                "id": cid,
                "type": "function",
                "function": {"name": "file_list", "arguments": json.dumps({"path": path})},
            }
            if cid == "a":
                call["extra_content"] = {"google": {"thought_signature": "signature"}}
            events.append({"delta": {"tool_calls": [call]}})
        events.append({"delta": {}, "finish_reason": "stop"})
        raw = (
            "".join("data: " + json.dumps({"choices": [event]}) + "\n\n" for event in events)
            + "data: [DONE]\n"
        )
        stream = Mock()
        stream.readline = io.BytesIO(raw.encode()).readline
        batch = read_stream(stream, None, float("inf")).decision
        assert isinstance(batch, ToolBatch)
        self.assertEqual(
            [
                (c.name, c.arguments["path"], c.call_id, c.google_thought_signature)
                for c in batch.calls
            ],
            [("file_list", "code", "a", "signature"), ("file_list", "docs", "b", None)],
        )

    def test_gemini_tool_signature_round_trip_json_and_stream_only_for_google(self) -> None:
        model = load_profile(model="gemini").model
        signed = function(0, "27*8")
        signed["extra_content"] = {"google": {"thought_signature": "opaque-test"}}
        raw = response("stop", tool_calls=[signed])
        event = {"choices": [{"delta": {"tool_calls": [signed]}, "finish_reason": "stop"}]}
        stream = Mock()
        stream.readline = io.BytesIO(
            ("data: " + json.dumps(event) + "\ndata: [DONE]\n").encode()
        ).readline
        for response_obj in (decode(raw), read_stream(stream, None, float("inf"))):
            call = response_obj.decision
            assert isinstance(call, ToolCall)
            messages = (
                Message("user", "test"),
                Message("assistant", tool_calls=(call,)),
                Message("tool", "216", tool_call_id="id0"),
            )
            req = Request("test", messages, model=model, final_only=True)
            body = payload(req)
            self.assertNotIn("reasoning_effort", body)
            self.assertEqual(
                body["messages"][2]["tool_calls"][0]["extra_content"], signed["extra_content"]
            )
            self.assertNotIn("opaque-test", repr(call))
            other = replace(req, model=load_profile(model="alibaba").model)
            self.assertNotIn("opaque-test", json.dumps(payload(other)))

    def test_malformed_batch(self) -> None:
        call = function(0, "1+2")
        for group in ([], [call, call], [call, {}]):
            with self.assertRaises(ProviderFailure):
                decode(response("tool_calls", tool_calls=group))

    def test_retry_bad_calculation_and_no_automatic_repeat(self) -> None:
        bad = ToolCall("calculate", {"expression": "1/0"})
        model = Mock()
        model.complete.side_effect = [
            bad,
            ToolCall("calculate", {"expression": "(1+2)*3"}),
            Answer("9"),
        ]
        result = run_task("q", self.session, model)
        self.assertEqual((result.answer, result.steps, result.tool_calls), ("9", 3, 2))
        sent = model.complete.call_args_list[1].args[0].messages[-1]
        self.assertIn("Ошибка аргументов", sent.content)
        self.assertNotIn("1/0", sent.content)
        model.complete.side_effect = [ToolCall("calculate", {}), Answer("corrected")]
        self.assertEqual(run_task("q", self.session, model).answer, "corrected")

    def test_safe_decimal_ast_calculator(self) -> None:
        cases = {
            "(1 + 2) * 3": "9",
            "0.1 + 0.2": "0.3",
            "15,5 * 2": "31",
            "1000 - 15%": "850",
            "1000 + 20%": "1200",
            "200 * 15%": "30",
            "50% + 25%": "0.75",
            "2 ** 10": "1024",
            "2 ^ 8": "256",
            "-15 - -8": "-7",
            "-(10 + 5) * 2": "-30",
        }
        for expr, expected in cases.items():
            with self.subTest(expr=expr):
                self.assertEqual(calculate({"expression": expr}, 1), expected)
        for bad in ("1/0", "9 ** 101", "__import__('os')", "1 + ()", "100%%", "a + b"):
            with self.subTest(bad=bad), self.assertRaises(InvalidArguments):
                calculate({"expression": bad}, 1)

    def test_usage_totals_across_decisions(self) -> None:
        llm = Mock()
        llm.complete.side_effect = [
            ModelResponse(
                ToolCall("calculate", {"expression": "2*4"}),
                {"prompt_tokens": 4, "completion_tokens": 6},
                "tool_calls",
                24,
            ),
            ModelResponse(Answer("8"), {"prompt_tokens": 10, "completion_tokens": 1}, "stop", 2),
        ]
        result = run_task("q", self.session, llm)
        self.assertEqual(result.usage, {"prompt_tokens": 14, "completion_tokens": 7})
        self.assertEqual((result.finish_reason, result.reasoning_chars), ("stop", 26))

    def test_cloud_headers_timeout_is_capped_and_retries_once_on_fresh_connection(self) -> None:
        from agent.llm import _CLOUD_HEADERS_TIMEOUT

        with patch("agent.llm.HTTPSConnection") as http:
            first_conn = Mock()
            first_conn.getresponse.side_effect = TimeoutError("stalled edge")
            second_conn = Mock()
            ok_reply = second_conn.getresponse.return_value
            ok_reply.status = 200
            ok_reply.read.return_value = response("stop", content="Готово")
            http.side_effect = [first_conn, second_conn]

            profile = replace(
                self.profile, limits=replace(self.profile.limits, timeout_seconds=240)
            )
            with open_session(profile) as session:
                res = run_task(
                    "привет",
                    session,
                    OpenAICompatibleProvider("https://api.example.test/v1", "synthetic"),
                )

        self.assertEqual((res.status, res.answer), ("ok", "Готово"))
        self.assertEqual(http.call_count, 2)
        for call in http.call_args_list:
            self.assertLessEqual(call.kwargs["timeout"], _CLOUD_HEADERS_TIMEOUT)
        first_conn.close.assert_called()
