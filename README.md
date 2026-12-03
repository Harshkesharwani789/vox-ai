# VOX AI 3.1

A personal voice assistant with a minimal graphite React interface, a FastAPI backend, Groq-powered chat and transcription, optional expressive English TTS, browser search, and deterministic live-data tools.

## Features

- React + Vite interface with microphone capture and audio waveform.
- Assistant, translation, and transcription modes.
- Device speech synthesis by default (free; depends on voices available in the browser/macOS).
- Optional Orpheus English neural speech with six named voice personas. The UI defaults to Device voice to avoid TTS billing.
- Markdown cleanup before speech playback.
- Groq Whisper transcription with model fallback.
- Groq GPT-OSS chat fallback to configured models.
- Groq built-in Browser Search for latest web/news requests (only supported GPT-OSS models).
- Current weather, multi-day forecast, air quality, timezone-aware time, reference currency conversion, calculator, and unit conversion.
- Deterministic tools run in the backend directly. If the LLM quota is unavailable, weather/calculator/etc. can still return a factual locally formatted result.
- Conversation history stored in browser localStorage.
- Health endpoint, tool catalogue, and Swagger API docs.
- Docker deployment that serves the frontend and API from one HTTPS origin.

## Requirements for local development

- Python 3.10+
- Node.js 20+ and npm
- A Groq API key for AI chat, Whisper transcription, Browser Search, and optional Orpheus voice.

Create a Groq key at <https://console.groq.com/keys>.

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
GROQ_API_KEY=
GROQ_CHAT_MODEL=openai/gpt-oss-20b
GROQ_FALLBACK_CHAT_MODELS=openai/gpt-oss-120b,qwen/qwen3.8-27b
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_FALLBACK_WHISPER_MODELS=whisper-large-v3
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
MAX_AUDIO_BYTES=26214400
```

Fallback models are attempted only after rate-limit, transient server, or unavailable-model failures. Browser Search fallback is restricted to Groq's supported GPT-OSS models. Model switching cannot bypass an organization-wide quota or account-level daily cap. Alternative models may have different account access and pricing.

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
- `POST /api/speech` — optional Orpheus English text-to-speech.
- `/docs` — interactive FastAPI documentation.

## Deploy free

The simplest free demo deployment is a **single Render Docker web service**. The Dockerfile builds React and packages it with FastAPI, so the app and API share one HTTPS URL and no separate CORS setup is necessary.

Follow **`DEPLOY_FREE.md`** step by step. The guide uses GitHub + Render Blueprint so Render reads the included `render.yaml` and Dockerfile. `render.yaml` configures a Free Render web service and asks for `GROQ_API_KEY` as a secret.

Render free web services sleep after 15 minutes without traffic, take about one minute to wake, and use ephemeral storage. This is suitable for a personal demo, not an always-on production assistant. The current chat history is stored locally in each browser.

## Cost notes

- Hosting is free only within Render's published free-plan limits; it is not an uptime guarantee.
- Groq Free tier has model/account-specific rate limits. Usage is not unlimited. Check your Groq Console usage and model access.
- Groq lists Orpheus English TTS at $22 per million characters. Leave Device voice selected for free device-based speech.
- Groq lists Whisper Large V3 Turbo at $0.04 per audio hour. Transcription may incur usage charges depending on account tier and included quota.
- Groq chat models have published per-token prices on paid usage. Free-tier use remains subject to the free account's limits.
- Open-Meteo public endpoints are used for weather and air-quality data. Review its terms and attribution requirements for your use case.
- Frankfurter provides reference FX rates, not bank, remittance, or real-time trading quotes.

## Tests

From project root:

```bash
cd backend
python -m pip install -r requirements.txt
PYTHONPATH=. python -m unittest discover -s tests -v
```

Tests cover tool routing, calculator safety, unit conversion, timezone handling, fallback model selection/retry, local tool result fallback, and API smoke tests. Network calls to Groq/Open-Meteo/Frankfurter are not made by the automated test suite.

## Architecture

```text
Browser (React + Vite locally; static Vite build when deployed)
  ├── microphone + waveform
  ├── /api/chat       -> FastAPI -> Groq chat / Browser Search
  ├── /api/transcribe -> FastAPI -> Groq Whisper (with model fallback)
  ├── /api/speech     -> FastAPI -> optional Orpheus English TTS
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
- Orpheus is English-only in this app. Other languages use installed device voices.
- Device voice gender matching is best-effort because browser voice metadata varies by operating system.
- Weather and air quality are model-based estimates, not guaranteed readings from the nearest regulatory station.
- Conversations are not synchronized across devices or backed by a server database.
