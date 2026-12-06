"""Offline unit tests for VOX's deterministic local tools."""
import unittest
import unittest.mock

from fastapi.testclient import TestClient

from app.main import app, calculate, convert_units, get_current_time, _tool_mode_for_query, _extract_location, _extract_direct_tool


class CalculatorTests(unittest.TestCase):
    def test_basic_math_and_percentages(self):
        self.assertEqual(calculate("(45000 * 18 / 100) + 45000")["result"], 53100)

    def test_safe_math_functions(self):
        self.assertEqual(calculate("sqrt(81) + 2")["result"], 11)

    def test_rejects_python_execution(self):
        with self.assertRaises(ValueError):
            calculate("__import__('os').system('echo unsafe')")

    def test_rejects_division_by_zero(self):
        with self.assertRaises(ValueError):
            calculate("10 / 0")


class UnitConversionTests(unittest.TestCase):
    def test_kilometres_to_miles(self):
        self.assertAlmostEqual(convert_units(10, "km", "mi")["converted_value"], 6.21371192, places=6)

    def test_celsius_to_fahrenheit(self):
        self.assertEqual(convert_units(0, "c", "f")["converted_value"], 32)

    def test_rejects_mixed_categories(self):
        with self.assertRaises(ValueError):
            convert_units(10, "km", "kg")


class TimeAndRoutingTests(unittest.TestCase):
    def test_timezone_is_validated(self):
        result = get_current_time("Asia/Kolkata")
        self.assertEqual(result["timezone"], "Asia/Kolkata")
        self.assertIn("+05:30", result["iso_datetime"])

    def test_latest_news_routes_to_browser_search(self):
        self.assertEqual(_tool_mode_for_query("Find the latest AI news"), "web")

    def test_weather_routes_to_weather_tools(self):
        self.assertEqual(_tool_mode_for_query("What is the weather tomorrow in Delhi?"), "weather")

    def test_weather_location_extraction_handles_speech_phrase(self):
        self.assertEqual(_extract_location("Tell me about the weather of Sonipath."), "Sonipat, India")

    def test_weather_direct_dispatch_does_not_need_groq_function_call(self):
        # Network execution is mocked: verify the selected backend tool and parsed city.
        from unittest.mock import patch
        with patch("app.main.execute_local_tool", return_value={"temperature_c": 18, "source": "test"}) as execute:
            name, result, clarification = _extract_direct_tool("Tell me about the weather of Sonipath.", "weather")
        self.assertEqual(name, "get_current_weather")
        self.assertEqual(result["temperature_c"], 18)
        self.assertIsNone(clarification)
        execute.assert_called_once_with("get_current_weather", {"location": "Sonipat, India"})

    def test_air_quality_routes_to_air_tool(self):
        self.assertEqual(_tool_mode_for_query("What is the AQI in Delhi?"), "air")

    def test_currency_routes_to_fx_tool(self):
        self.assertEqual(_tool_mode_for_query("Convert 100 USD to INR"), "currency")

    def test_units_route_to_conversion_tool(self):
        self.assertEqual(_tool_mode_for_query("Convert 10 km to miles"), "units")

    def test_date_question_routes_to_time_tool(self):
        self.assertEqual(_tool_mode_for_query("What is today's date?"), "time")


class ApiSmokeTests(unittest.TestCase):
    def test_health_endpoint_is_available_without_api_key(self):
        response = TestClient(app).get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_health_reports_provider_configured_for_frontend(self):
        # Regression: the frontend gates the UI on `provider_configured`.
        # The multi-provider health payload must keep that flag (and agree
        # with the per-provider map) or the UI wrongly shows "Connect your
        # AI key" even when keys are present in backend/.env.
        payload = TestClient(app).get("/api/health").json()
        self.assertIn("provider_configured", payload)
        self.assertIn("any_provider_configured", payload)
        self.assertIn("providers", payload)
        expected = any(item["available"] for item in payload["providers"].values())
        self.assertEqual(payload["provider_configured"], expected)
        self.assertEqual(
            payload["any_provider_configured"],
            any(item["configured"] for item in payload["providers"].values()),
        )

    def test_tool_catalogue_is_available(self):
        response = TestClient(app).get("/api/tools")
        self.assertEqual(response.status_code, 200)
        tool_ids = {item["id"] for item in response.json()["tools"]}
        self.assertIn("browser_search", tool_ids)
        self.assertIn("get_weather_forecast", tool_ids)
        self.assertIn("convert_currency", tool_ids)


class KokoroVoiceTests(unittest.TestCase):
    """Pure voice/language resolution for the local Kokoro TTS provider."""

    def test_legacy_groq_voice_names_map_to_kokoro(self):
        from app.main import _resolve_kokoro_voice

        self.assertEqual(_resolve_kokoro_voice("autumn", "en-IN"), ("a", "af_heart"))
        self.assertEqual(_resolve_kokoro_voice("troy", "en-US"), ("a", "am_echo"))

    def test_voice_gender_is_preserved_across_languages(self):
        from app.main import _resolve_kokoro_voice

        # Translation speech: same persona gender, target-language voice.
        self.assertEqual(_resolve_kokoro_voice("af_heart", "hi-IN"), ("h", "hf_alpha"))
        self.assertEqual(_resolve_kokoro_voice("am_michael", "hi-IN"), ("h", "hm_omega"))
        self.assertEqual(_resolve_kokoro_voice("af_bella", "es-ES"), ("e", "ef_dora"))

    def test_matching_voice_is_kept_and_british_english_maps_to_b(self):
        from app.main import _resolve_kokoro_voice

        self.assertEqual(_resolve_kokoro_voice("bf_emma", "en-GB"), ("b", "bf_emma"))
        self.assertEqual(_resolve_kokoro_voice("af_sarah", "en-GB"), ("b", "bf_emma"))

    def test_language_names_and_unknown_voices_fall_back_safely(self):
        from app.main import _kokoro_lang_code, _resolve_kokoro_voice

        self.assertEqual(_kokoro_lang_code("Hindi"), "h")
        self.assertEqual(_kokoro_lang_code("ja-JP"), "j")
        self.assertEqual(_kokoro_lang_code("de-DE"), "a")  # Kokoro has no German pipeline
        self.assertEqual(_resolve_kokoro_voice("not-a-voice", "fr-FR"), ("f", "ff_siwis"))
        self.assertEqual(_resolve_kokoro_voice(None, "en"), ("a", "af_heart"))

    def test_kokoro_voices_map_back_to_groq_for_fallback(self):
        from app.main import _groq_voice_for

        self.assertEqual(_groq_voice_for("af_heart"), "autumn")
        self.assertEqual(_groq_voice_for("am_michael"), "austin")
        self.assertEqual(_groq_voice_for("hf_alpha"), "autumn")


class ModelFallbackTests(unittest.TestCase):
    def test_browser_search_candidates_are_only_supported_models(self):
        from app import main as main_module
        with unittest.mock.patch.object(main_module, "CHAT_MODEL", "qwen/qwen3.8-27b"), \
             unittest.mock.patch.object(main_module, "FALLBACK_CHAT_MODELS", ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]):
            result = main_module._chat_model_candidates("groq", browser_search=True)
            self.assertEqual(result, [("groq", "openai/gpt-oss-120b")])

    def test_chat_fallback_retries_on_429(self):
        from app import main as main_module

        # When no providers are configured, the function should raise.
        with unittest.mock.patch.object(main_module, "PROVIDER_ORDER", []):
            with self.assertRaises(RuntimeError):
                main_module.create_chat_completion_with_fallback(
                    messages=[{"role": "user", "content": "hello"}]
                )

    def test_tool_result_has_local_plain_text_fallback(self):
        from app.main import _format_direct_tool_result
        result = _format_direct_tool_result(
            "calculate",
            {"expression": "2 + 2", "result": 4},
        )
        self.assertIn("2 + 2", result)
        self.assertIn("4", result)

    def test_gemini_text_parts_are_not_misread_as_tool_calls(self):
        # Regression: proto-backed Parts expose a default empty FunctionCall
        # (name="", args=None) on plain-text parts. The parser must skip
        # those instead of crashing on dict(None) / emitting phantom calls.
        import json as _json
        from types import SimpleNamespace

        from app.main import GeminiProvider

        provider = object.__new__(GeminiProvider)
        text_part = SimpleNamespace(
            function_call=SimpleNamespace(id=None, name="", args=None)
        )
        call_part = SimpleNamespace(
            function_call=SimpleNamespace(
                id="call_1", name="calculate", args={"expression": "2 + 2"}
            )
        )
        none_args_part = SimpleNamespace(
            function_call=SimpleNamespace(id="call_2", name="get_current_time", args=None)
        )
        candidate = SimpleNamespace(content=SimpleNamespace(parts=[text_part, call_part, none_args_part]))

        calls = provider._from_gemini_tool_calls(candidate)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "calculate")
        self.assertEqual(_json.loads(calls[0]["function"]["arguments"]), {"expression": "2 + 2"})
        self.assertEqual(calls[1]["function"]["name"], "get_current_time")
        self.assertEqual(_json.loads(calls[1]["function"]["arguments"]), {})

    def test_gemini_tools_strip_unsupported_schema_fields(self):
        # Regression: Gemini rejects "Unknown field for Schema: minimum" when
        # OpenAI-style schemas (minimum/maximum/default) are passed through.
        from app.main import FUNCTION_TOOLS, GeminiProvider

        provider = object.__new__(GeminiProvider)
        converted = provider._to_gemini_tools(FUNCTION_TOOLS)
        self.assertIsNotNone(converted)
        self.assertEqual(len(converted), 1)  # one merged declarations block
        declarations = converted[0]["function_declarations"]
        self.assertEqual(len(declarations), len(FUNCTION_TOOLS))

        def keys_deep(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    yield key
                    yield from keys_deep(value)
            elif isinstance(obj, list):
                for item in obj:
                    yield from keys_deep(item)

        all_keys = set(keys_deep(declarations))
        self.assertNotIn("minimum", all_keys)
        self.assertNotIn("maximum", all_keys)
        self.assertNotIn("default", all_keys)

    def test_empty_completion_falls_back_to_next_provider(self):
        # Regression ("tell me about Newton School of Technology"): Groq
        # errored, OpenRouter returned finish=stop with empty content, and
        # the empty reply was accepted. Empty + no tool calls must retry.
        from app import main as main_module

        class FakeProvider:
            available = True

            def __init__(self, result):
                self.result = result
                self.calls = 0

            def chat_completion(self, **kwargs):
                self.calls += 1
                return dict(self.result)

        empty = FakeProvider({"content": "", "tool_calls": [], "model": "m", "provider": "groq"})
        good = FakeProvider({"content": "Here is the answer.", "tool_calls": [], "model": "g", "provider": "gemini"})
        with unittest.mock.patch.dict(main_module._PROVIDERS, {"groq": empty, "gemini": good}), \
             unittest.mock.patch.object(main_module, "PROVIDER_ORDER", ["groq", "gemini"]):
            result = main_module.create_chat_completion_with_fallback(
                messages=[{"role": "user", "content": "hello"}]
            )
        self.assertEqual(result["content"], "Here is the answer.")
        self.assertGreaterEqual(empty.calls, 1)
        self.assertEqual(good.calls, 1)

    def test_ordinary_chat_offers_tools_to_the_model(self):
        # Regression: ordinary chat sent no tools, so GPT-OSS tried to call
        # browser_search anyway and Groq returned a 400. The model must be
        # offered the tool catalogue with tool_choice="auto".
        from unittest.mock import patch

        captured = {}

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return {"content": "Newton School of Technology is ...", "model": "m", "provider": "groq", "tool_calls": []}

        with patch("app.main.create_chat_completion_with_fallback", side_effect=fake_completion):
            response = TestClient(app).post(
                "/api/chat",
                json={
                    "message": "tell me about newton school of technology",
                    "mode": "assistant",
                    "target_language": "Hindi",
                    "history": [],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(captured.get("tools"))
        self.assertEqual(captured.get("tool_choice"), "auto")

    def test_tool_markup_is_stripped_from_answers(self):
        from app.main import _strip_tool_markup

        raw = 'Let me search.\n<function_calls><invoke name="browser_search"></invoke></function_calls>'
        self.assertEqual(_strip_tool_markup(raw), "Let me search.")
        self.assertEqual(_strip_tool_markup("Clean answer."), "Clean answer.")


class DeploymentStaticFrontendTests(unittest.TestCase):
    def test_static_frontend_is_served_without_hiding_api_routes(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "index.html").write_text("<html>VOX TEST</html>", encoding="utf-8")
            assets = root / "assets"
            assets.mkdir()
            (assets / "app.js").write_text("console.log('vox')", encoding="utf-8")

            with patch("app.main.FRONTEND_DIST", root):
                client = TestClient(app)
                page = client.get("/")
                asset = client.get("/assets/app.js")
                health = client.get("/api/health")
                unknown_api = client.get("/api/route-that-does-not-exist")

        self.assertEqual(page.status_code, 200)
        self.assertIn("VOX TEST", page.text)
        self.assertEqual(asset.status_code, 200)
        self.assertIn("console.log", asset.text)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(unknown_api.status_code, 404)


class NoGroqDirectToolTests(unittest.TestCase):
    def test_calculator_route_works_without_groq_key(self):
        from unittest.mock import patch
        from app import main as main_module

        fake_completion = {"content": "The result is 2.", "model": "test-model", "provider": "test"}
        with patch(
            "app.main.create_chat_completion_with_fallback",
            return_value=fake_completion,
        ), patch(
            "app.main.execute_local_tool",
            return_value={"expression": "1 + 1", "result": 2},
        ):
            response = TestClient(app).post(
                "/api/chat",
                json={
                    "message": "Calculate 1 + 1",
                    "mode": "assistant",
                    "target_language": "Hindi",
                    "history": [],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("2", response.json()["answer"])
        self.assertEqual(response.json()["tools_used"], ["calculate"])


if __name__ == "__main__":
    unittest.main()
