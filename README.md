# VOX AI 3.2

A personal voice assistant with a minimal graphite React interface, a FastAPI backend, multi-provider AI chat (Groq → OpenRouter → Gemini), transcription, optional expressive English TTS, browser search, and deterministic live-data tools.

## Features

- React + Vite interface with microphone capture and audio waveform.
- Assistant, translation, and transcription modes.
- **Kokoro TTS by default**: free, natural, local voices (assistant replies *and* translations) in English, Hindi, Spanish, French, Italian, Portuguese, Japanese and Chinese. Runs entirely on your machine — no API key or per-character billing. Groq Orpheus (English) and browser device voices remain as fallbacks.
- Markdown cleanup before speech playback.
- **Multi-provider LLM with automatic fallback:** Groq → OpenRouter → Gemini. If one provider hits rate limits, quota exhaustion, or model unavailability, the request transparently falls back to the next.
- Groq Whisper transcription with model fallback.
- Groq GPT-OSS chat fallback to configured models.
- Groq built-in Browser Search for latest web/news requests (only supported GPT-OSS models).
- Current weather, multi-day forecast, air quality, timezone-aware time, reference currency conversion, calculator, and unit conversion.
- Deterministic tools run in the backend directly. If the LLM quota is unavailable, weather/calculator/etc. can still return a factual locally formatted result.
- Conversation history stored in browser localStorage.
- Health endpoint, tool catalogue, and Swagger API docs.
- Docker deployment that serves the frontend and API from one HTTPS origin.

## Requirements for local development

- Python 3.10+ (3.12 recommended: Kokoro TTS requires 3.10–3.12; `start.sh` picks it automatically)
- Node.js 20+ and npm
- At least one LLM provider API key: **Groq** (recommended), **OpenRouter**, or **Gemini**.
  - Groq: <https://console.groq.com/keys>
  - OpenRouter: <https://openrouter.ai/keys>
  - Gemini: <https://aistudio.google.com/apikey>

Set `LLM_PROVIDER_ORDER` in `backend/.env` to control fallback order (default: `groq,openrouter,gemini`).

## Run locally on macOS

1. Extract the ZIP and open the project root (`vox-ai`) in VS Code or Antigravity.
2. Create the local environment file:

   ```bash
   cp backend/.env.example backend/.env
   ```

3. Add your real key to `backend/.env`:

   ```env
   GROQ_API_KEY=gsk_your_actual_key
   ```

4. From the project root, run:

   ```bash
   chmod +x start.sh
   ./start.sh
   ```

5. Open <http://127.0.0.1:5173>.
6. Keep the terminal open. Press `Ctrl+C` to stop both services.

The launcher creates `backend/.venv`, installs Python dependencies, installs npm dependencies, and starts FastAPI and Vite.

## Manual local start

Backend terminal:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env  # only if backend/.env does not exist
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>.

## Configuration

See `backend/.env.example`. Important values:

```env
# LLM provider fallback order: groq, openrouter, gemini
LLM_PROVIDER_ORDER=groq,openrouter,gemini

# Groq
GROQ_API_KEY=
GROQ_CHAT_MODEL=openai/gpt-oss-20b
GROQ_FALLBACK_CHAT_MODELS=openai/gpt-oss-120b,qwen/qwen3.8-27b

# OpenRouter
OPENROUTER_API_KEY=
OPENROUTER_CHAT_MODEL=openai/gpt-oss-20b
OPENROUTER_FALLBACK_MODELS=anthropic/claude-haiku-4.5,meta-llama/llama-3.3-70b-instruct

# Gemini
GEMINI_API_KEY=
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODELS=gemini-flash-latest

# Transcription (Groq only)
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_FALLBACK_WHISPER_MODELS=whisper-large-v3

# Speech (Kokoro local TTS first, Groq Orpheus English fallback)
KOKORO_TTS_ENABLED=true
TTS_PROVIDER_ORDER=kokoro,groq
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
MAX_AUDIO_BYTES=26214400
```

Provider fallback is attempted on rate-limit (429), authentication (401/403), server errors (5xx), model-not-found, or unavailable-model failures. Browser Search fallback is restricted to Groq's supported GPT-OSS models because only Groq offers built-in browser search. Model switching cannot bypass an organization-wide quota or account-level daily cap. Alternative models may have different account access and pricing.

## Available tools

| Tool | Purpose | Data provider |
|---|---|---|
| `browser_search` | Current news, live web information, latest releases | Groq built-in Browser Search |
| `get_current_weather` | Current model-based weather | Open-Meteo |
| `get_weather_forecast` | Up to seven days | Open-Meteo |
| `get_air_quality` | AQI and pollutant estimates | Open-Meteo CAMS |
| `get_current_time` | Current time in timezone | Python `zoneinfo` |
| `convert_currency` | Latest available reference FX rate | Frankfurter |
| `calculate` | Safe arithmetic and common math functions | Local Python |
| `convert_units` | Length, mass, temperature, volume, speed | Local Python |

Example prompts:

- "Search the web for the latest AI news. Distinguish the publication date and the date the event happened."
- "What's the current weather in Sonipat, India?"
- "Give me a five-day forecast for Delhi."
- "What's the AQI in Delhi? Explain PM2.5."
- "What time is it in London?"
- "Convert 100 USD to INR using the latest reference rate."
- "Calculate 18 percent GST on 45000, including the total."
- "Convert 10 kilometres to miles."

## API endpoints

- `GET /api/health` — service and provider health.
- `GET /api/tools` — available tool catalogue.
- `GET /api/models` — configured model IDs (never returns secrets).
- `POST /api/chat` — assistant, translation, and summarization.
- `POST /api/transcribe` — audio transcription.
- `POST /api/speech` — Kokoro local TTS (Groq Orpheus English fallback).
- `/docs` — interactive FastAPI documentation.

## Deploy free

The simplest free demo deployment is a **single Render Docker web service**. The Dockerfile builds React and packages it with FastAPI, so the app and API share one HTTPS URL and no separate CORS setup is necessary.

Follow **`DEPLOY_FREE.md`** step by step. The guide uses GitHub + Render Blueprint so Render reads the included `render.yaml` and Dockerfile. `render.yaml` configures a Free Render web service and asks for `GROQ_API_KEY` as a secret.

Render free web services sleep after 15 minutes without traffic, take about one minute to wake, and use ephemeral storage. This is suitable for a personal demo, not an always-on production assistant. The current chat history is stored locally in each browser.

## Cost notes

- Hosting is free only within Render's published free-plan limits; it is not an uptime guarantee.
- Groq Free tier has model/account-specific rate limits. Usage is not unlimited. Check your Groq Console usage and model access.
- Kokoro TTS is free and local (model downloads once, ~300 MB). Groq lists Orpheus English TTS at $22 per million characters; it is only used if Kokoro is unavailable.
- Groq lists Whisper Large V3 Turbo at $0.04 per audio hour. Transcription may incur usage charges depending on account tier and included quota.
- Groq chat models have published per-token prices on paid usage. Free-tier use remains subject to the free account's limits.
- Open-Meteo public endpoints are used for weather and air-quality data. Review its terms and attribution requirements for your use case.
- Frankfurter provides reference FX rates, not bank, remittance, or real-time trading quotes.

## Tests

From project root:

```bash
cd backend
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Tests cover tool routing, calculator safety, unit conversion, timezone handling, fallback model selection/retry, local tool result fallback, and API smoke tests. Network calls to Groq/Open-Meteo/Frankfurter are not made by the automated test suite.

## Architecture

```text
Browser (React + Vite locally; static Vite build when deployed)
  ├── microphone + waveform
  ├── /api/chat       -> FastAPI -> Multi-provider LLM (Groq → OpenRouter → Gemini) / Browser Search
  ├── /api/transcribe -> FastAPI -> Groq Whisper (with model fallback)
  ├── /api/speech     -> FastAPI -> Kokoro local TTS (Groq Orpheus fallback)
  └── device voice    -> Web Speech API (free)

FastAPI local tools:
  ├── weather / forecast / air quality -> Open-Meteo
  ├── currency                       -> Frankfurter
  ├── current time                    -> Python zoneinfo
  └── calculator / unit conversion    -> Local Python
```

## Current limitations

- Push-to-talk is implemented; an always-listening Hey VOX wake word is not yet included.
- No desktop control, file operations, messaging, purchasing, or other consequential actions are included.
- Kokoro needs Python 3.10–3.12 (`start.sh` prefers 3.12 and installs it automatically); on newer Pythons or the free Render deployment it is skipped and Groq/device voices are used. Kokoro has no German/Arabic pipeline, so those translations use device voices.
- Device voice gender matching is best-effort because browser voice metadata varies by operating system.
- Weather and air quality are model-based estimates, not guaranteed readings from the nearest regulatory station.
- Conversations are not synchronized across devices or backed by a server database.
