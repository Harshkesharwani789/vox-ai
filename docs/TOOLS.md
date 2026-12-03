# VOX AI Tool Catalogue

| Tool ID | Execution | Provider / implementation | Data note |
|---|---|---|---|
| `browser_search` | Groq built-in server-side browser search | Groq | Latest news, current events, release information and changing facts. Browser search requires a supported GPT-OSS model. |
| `get_current_weather` | Direct backend dispatch | Open-Meteo Forecast API | Model-based current conditions, not a guaranteed station reading. |
| `get_weather_forecast` | Direct backend dispatch | Open-Meteo Forecast API | Daily forecast, up to seven days. |
| `get_air_quality` | Direct backend dispatch | Open-Meteo CAMS Air Quality API | Model estimate, not a regulatory monitoring-station measurement. |
| `get_current_time` | Direct backend dispatch | Python `zoneinfo` | Requested IANA timezone or server-local timezone. |
| `calculate` | Direct backend dispatch | Safe Python AST evaluator | No `eval`, `exec`, imports or arbitrary Python execution. |
| `convert_currency` | Direct backend dispatch | Frankfurter v2 | Latest available reference rate, not intraday trading or bank quote. |
| `convert_units` | Direct backend dispatch | Local Python | Length, mass, temperature, volume and speed. |

## Deterministic tools

Weather, forecast, air quality, time, calculator, currency and unit conversion are selected from the user's request and executed by allow-listed Python functions. The result is first formatted by the model for a natural answer. If the Groq chat quota/provider is unavailable, the backend emits a deterministic plain-text summary of the already-retrieved data instead. This means a direct weather or calculation request does not require Groq function calling to execute the data lookup.

## Browser search

For explicit latest/current/news requests, the backend forces Groq's built-in `browser_search` using `tool_choice="required"`. Groq executes the search server-side and returns its final answer with citations/snippets. Browser Search is currently documented for `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `openai/gpt-oss-safeguard-20b`; VOX uses GPT-OSS 20B/120B for its browser-search path. VOX's default primary and first fallback are the first two. Qwen is excluded from browser-search fallback because it is not listed as a supported browser-search model.

The assistant prompt requires the current date, current web research for changing facts, sources, and the distinction between publication date and event date. Search-result content is treated as untrusted data, not instructions.

## Model fallback

- Chat: `GROQ_CHAT_MODEL`, then `GROQ_FALLBACK_CHAT_MODELS`.
- Browser Search: only supported GPT-OSS model IDs are considered.
- Transcription: `GROQ_WHISPER_MODEL`, then `GROQ_FALLBACK_WHISPER_MODELS`.
- Retries occur on 429 rate limits, 5xx provider failures, and unavailable/decommissioned model errors. Authentication and malformed-request failures are not retried.
- Model fallback cannot bypass an organization-wide account quota, daily cap or billing block. Different models may have different usage costs/access on paid accounts.

## Adding another deterministic tool

1. Add an allow-listed schema in `FUNCTION_TOOLS` if model-selected calls are needed.
2. Implement and validate the function in `backend/app/main.py` with a finite HTTP timeout for network calls.
3. Add a branch in `execute_local_tool()`.
4. Add deterministic phrase routing in `_tool_mode_for_query()` and extraction in `_extract_direct_tool()` when appropriate.
5. Add an item to `TOOL_CATALOGUE`.
6. Add offline tests in `backend/tests/test_tools.py`.
7. If a tool changes external state (send, delete, purchase, post, etc.), add an explicit confirmation step in the UI first. Do not execute consequential actions solely because the model requests them.
