# VOX AI

### A personal AI voice assistant with multi-model fallback, local neural text-to-speech, and real-time tools.

VOX is a voice assistant I built using React and FastAPI. It brings AI conversations, speech recognition, voice generation, translation, and live information into a single application.

One of the main goals was to avoid depending on a single AI model or an external voice API. VOX can switch between configured AI models and providers when requests fail, while its default Kokoro speech engine generates voices locally on the machine.

It also includes backend tools for tasks such as weather, currency conversion, calculations, time, and unit conversion. These tools don't need an LLM to execute, so they can continue working even when AI provider quotas are exhausted.

---

## Features

### 1. Multi-provider AI with automatic fallback

VOX supports three AI providers:

- Groq
- OpenRouter
- Google Gemini

It doesn't rely on just one configured model. There are two levels of fallback:

**Model-level fallback**

When a model becomes unavailable or encounters a supported failure, VOX can try another configured model from the same provider.

**Provider-level fallback**

When the configured models for a provider cannot handle the request, VOX moves to the next provider in the configured priority order.

For example:

```text
User request
     |
     v
  Groq
     |
     v
 Primary model
     |
   Failed?
     |
     v
 Try Groq fallback models
     |
   Failed?
     |
     v
 OpenRouter
     |
     v
 Try configured models
     |
   Failed?
     |
     v
  Gemini
     |
     v
 Try configured models
     |
     v
  Response
```

The fallback sequence can be changed through environment variables.

VOX attempts fallback for supported failures, including rate limits, authentication errors, server errors, and unavailable models.

This doesn't bypass account-level quotas, provider restrictions, or billing limits.

### 2. Kokoro TTS — local voice generation

<text>This is one of the main parts of VOX.</text>

Instead of relying on a paid text-to-speech API for every response, VOX uses **Kokoro as its default TTS engine**.

Kokoro generates speech locally, so assistant responses and translations can be converted into audio without sending the text to a separate TTS service.

What it supports:

- Natural-sounding neural speech.
- Multiple available voice styles.
- English, Hindi, Spanish, French, Italian, Portuguese, Japanese, and Chinese.
- Speech generation for both assistant replies and translations.
- No separate TTS API key or per-character billing.

The model is downloaded once and runs locally. Its model files require approximately 300 MB of storage.

**Voice fallback system**

```text
       Text response
             |
             v
        Kokoro TTS
             |
       Available?
          /   \
        Yes    No
         |      |
         v      v
      Audio   Groq Orpheus
                   |
               Available?
                /     \
              Yes      No
               |        |
               v        v
            Audio   Browser Device
                      Voice
```

Groq Orpheus provides an English speech fallback, while browser device voices provide another option when the preferred engines are unavailable.

Kokoro is preferred for local development. On unsupported Python versions and the free Render deployment, it is skipped and the fallback voice is used.

### 3. Speech recognition

VOX supports microphone-based speech input through the browser.

- Record audio directly from the interface.
- Send audio to the FastAPI backend.
- Convert speech into text using Groq Whisper.
- Automatically try configured Whisper fallback models when needed.
- Use the resulting transcription in the assistant or translation workflow.

Configured Whisper models:

```env
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_FALLBACK_WHISPER_MODELS=whisper-large-v3
```

### 4. Assistant, translation and transcription modes

The interface provides three working modes:

| Mode | Purpose |
|---|---|
| Assistant | Have conversations and ask questions using AI |
| Translation | Translate text and listen to the translated response |
| Transcription | Convert spoken audio into text |

Assistant and translation responses can be played through the configured speech engine.

### 5. Backend tools that don't depend on an LLM

Another design decision was to keep predictable operations outside the AI conversation pipeline.

VOX implements dedicated backend functions for these tasks.

| Tool | Functionality | Provider |
|---|---|---|
| Browser Search | Search current web information and news | Groq Browser Search |
| Current Weather | Retrieve current weather | Open-Meteo |
| Weather Forecast | Forecast up to seven days | Open-Meteo |
| Air Quality | AQI and pollutant estimates | Open-Meteo CAMS |
| Currency Conversion | Convert currencies using reference rates | Frankfurter |
| Current Time | Timezone-aware time | Python zoneinfo |
| Calculator | Safe mathematical calculations | Local Python |
| Unit Conversion | Length, mass, temperature, volume and speed | Local Python |

These tools execute in the backend rather than relying on the LLM to calculate or invent an answer.

For example, a calculator request can still return a result even when Groq, OpenRouter, and Gemini are unavailable.

Browser Search is a special case: it uses Groq's built-in search functionality and is restricted to supported GPT-OSS models.

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| AI providers | Groq, OpenRouter, Gemini |
| Speech recognition | Groq Whisper |
| Local TTS | Kokoro |
| TTS fallback | Groq Orpheus, Web Speech API |
| Audio capture | Browser Media APIs |
| Weather and AQI | Open-Meteo |
| Currency rates | Frankfurter |
| Calculations | Python |
| Deployment | Docker, Render |

---

## Architecture

```text
                       USER
                         |
                         v
                 React + Vite UI
                         |
              +----------+----------+
              |          |          |
              v          v          v
            Chat      Microphone  Audio Output
              |          |          ^
              v          v          |
         FastAPI      Whisper       |
              |          |          |
     +--------+--------+ |          |
     |        |        | |          |
     v        v        v |          |
   Groq   OpenRouter Gemini         |
     |        |        |             |
     +--------+--------+             |
              |                      |
       Model Fallback                |
       Provider Fallback             |
              |                      |
              v                      |
        Generated Response           |
              |                      |
              +----------------------+
                         |
                         v
                    Kokoro TTS
                         |
                  Speech Fallback
                         |
                         v
                    Audio Output


             INDEPENDENT BACKEND TOOLS
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       Weather        Currency      Calculator
          |              |              |
      Open-Meteo     Frankfurter    Local Python
```

---

## Project Setup

### Requirements

- Python 3.10–3.12 (Python 3.12 recommended)
- Node.js 20+
- npm
- At least one AI provider API key

API keys:

- [Groq Console](https://console.groq.com/keys)
- [OpenRouter](https://openrouter.ai/keys)
- [Google AI Studio](https://aistudio.google.com/apikey)

### Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd vox-ai
```

### Configure the backend

```bash
cp backend/.env.example backend/.env
```

Add your API keys and configuration to `backend/.env`.

```env
# Provider priority
LLM_PROVIDER_ORDER=groq,openrouter,gemini

# Groq
GROQ_API_KEY=your_groq_api_key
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

# Speech recognition
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_FALLBACK_WHISPER_MODELS=whisper-large-v3

# Speech generation
KOKORO_TTS_ENABLED=true
TTS_PROVIDER_ORDER=kokoro,groq
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
```

Only add the API keys for providers you intend to use.

### Start the application

From the project root:

```bash
chmod +x start.sh
./start.sh
```

The launcher handles:

- Python virtual environment creation.
- Backend dependency installation.
- Frontend npm dependency installation.
- Starting the FastAPI server.
- Starting the Vite development server.

Open:

```text
http://127.0.0.1:5173
```

Keep the terminal running while using the application. Press `Ctrl+C` to stop both services.

---

## API Endpoints

The FastAPI backend exposes:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Health and provider status |
| GET | `/api/tools` | Available tool catalogue |
| GET | `/api/models` | Configured model IDs |
| POST | `/api/chat` | Assistant, translation and summarization |
| POST | `/api/transcribe` | Audio transcription |
| POST | `/api/speech` | Text-to-speech |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Running Tests

Run the backend test suite:

```bash
cd backend

python -m pip install -r requirements.txt

python -m unittest discover -s tests -v
```

Tests cover tool routing, calculator safety, unit conversions, timezone handling, model fallback, retry logic, local tool execution, and API smoke tests.

The automated test suite does not make external requests to Groq, Open-Meteo, or Frankfurter.

---

## Deployment

VOX includes Docker deployment support.

The included Dockerfile builds the React frontend and serves it with FastAPI from a single service.

For the free demo deployment, the project includes:

- `Dockerfile`
- `render.yaml`
- `DEPLOY_FREE.md`

Deployment instructions are available in `DEPLOY_FREE.md`.

**Free hosting limitations**

Render free services can sleep after 15 minutes of inactivity, and their local storage is ephemeral. Services can take around a minute to wake. Kokoro is skipped in this deployment configuration, so speech falls back to an available alternative.

This setup is suitable for a personal demo, not an always-on production assistant.

---

## Current Limitations

There are a few things VOX does not support yet:

- It currently uses push-to-talk instead of an always-listening wake word.
- No desktop application control or operating-system command execution.
- Conversation history is stored in browser localStorage.
- Conversations are not synchronized between devices.
- Kokoro requires a compatible Python environment and local model dependencies.
- Browser speech voices vary by operating system and browser.
- Model fallback cannot bypass provider-wide quotas or account restrictions.
- Weather and air-quality values are model-based estimates, not guaranteed measurements from the nearest regulatory station.

---

## Future Improvements

Some areas I would like to work on next:

- Wake-word detection for hands-free interaction.
- Better voice interruption and playback controls.
- Persistent conversation storage.
- More voice customization.
- Desktop integration.
- Additional tools and assistant capabilities.

---

## License

Add the license you choose for this project.

---

**VOX AI  — Built to explore multi-provider AI orchestration, local neural speech generation, and practical voice-driven applications.**
