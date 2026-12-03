# Deploy VOX AI for free (single URL)

This project uses one Render Docker web service for both the React frontend and FastAPI backend. This avoids separate frontend/backend URLs and CORS configuration. Render provides HTTPS, which browsers need for microphone access on a hosted site.

## What is free, and what is not

- Render currently offers a free Docker-backed web service. Its free web services sleep after 15 minutes without incoming traffic; the first request after sleeping can take around a minute to wake the service. Free workspaces receive 750 instance-hours per calendar month. The service has an ephemeral filesystem, but VOX stores chat history in the user's browser localStorage rather than on the server.
- Hosting is free within Render's published free limits. This does **not** make third-party AI API use unlimited or automatically free.
- Groq has a Free tier with account/model-specific rate limits. The model fallback list can help when an individual model is unavailable or rate-limited, but it cannot bypass organization-wide or daily account limits. A fallback model can have different access or pricing on a paid Developer account.
- Keep VOX's **Device voice** selected to avoid Orpheus neural TTS charges. Groq currently lists Orpheus English TTS at $22 per million characters and Whisper Large V3 Turbo at $0.04 per audio hour. Chat models also have published token prices on paid usage. Check your Groq Console before enabling billable usage.

## Part A — Prepare GitHub

1. Extract the ZIP on your Mac.
2. Open the extracted `vox-ai` folder in VS Code or Antigravity. It should contain `Dockerfile`, `render.yaml`, `backend/`, and `frontend/`.
3. Create a new repository on GitHub, for example `vox-ai`. You can keep it private. Do not add a second README or `.gitignore` on GitHub because this project already includes them.
4. Open Terminal in the project root and run the commands below. Replace `YOUR_GITHUB_USERNAME` with your GitHub username:

   ```bash
   git init
   git add .
   git status
   ```

5. Before committing, verify that `backend/.env` is **not** listed in `git status`. If it is listed, stop and remove it from Git tracking; never upload your API key.
6. Commit and push:

   ```bash
   git commit -m "Initial VOX AI release"
   git branch -M main
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/vox-ai.git
   git push -u origin main
   ```

   If you already initialized Git or configured `origin`, do not repeat those commands blindly. Check `git status` and `git remote -v` first.

## Part B — Deploy with Render Blueprint

1. Sign in at <https://render.com/> and connect your GitHub account.
2. In Render, choose **New + → Blueprint**.
3. Select your `vox-ai` GitHub repository and its `main` branch.
4. Render detects `render.yaml`. Confirm that the service runtime is Docker and the plan is **Free**.
5. Render will ask for the secret `GROQ_API_KEY` because it is marked `sync: false`. Paste your Groq API key into the Render dashboard's secret field. Do not put it in `render.yaml`, source code, or GitHub.
6. Review the environment variables in the Blueprint:

   - `GROQ_CHAT_MODEL = openai/gpt-oss-20b`
   - `GROQ_FALLBACK_CHAT_MODELS = openai/gpt-oss-120b,qwen/qwen3.8-27b`
   - `GROQ_WHISPER_MODEL = whisper-large-v3-turbo`
   - `GROQ_FALLBACK_WHISPER_MODELS = whisper-large-v3`
   - `GROQ_TTS_MODEL = canopylabs/orpheus-v1-english`

7. Click **Apply** / **Deploy**. Wait for Render's build and deploy to finish. It uses the Dockerfile to install frontend packages, build Vite, install backend packages, and copy the built frontend into the FastAPI image.
8. Open the Render URL shown on the service page, for example `https://vox-ai-xxxx.onrender.com`. The VOX UI and API are served from the same URL.

## Part C — Verify the deployment

Open these URLs, replacing the host with the one Render assigned:

- Main app: `https://YOUR-SERVICE.onrender.com/`
- Backend health: `https://YOUR-SERVICE.onrender.com/api/health`
- API docs: `https://YOUR-SERVICE.onrender.com/docs`
- Tool list: `https://YOUR-SERVICE.onrender.com/api/tools`

Health JSON should include:

```json
{
  "status": "ok",
  "provider_configured": true,
  "sdk_installed": true
}
```

The first page open may be slow if the free service has been sleeping. Refresh after the service wakes.

Then test these features:

1. Text chat: "Introduce yourself."
2. Weather: "What's the current weather in Sonipat, India?"
3. Web search: "Search the web for the latest AI news. Include publication dates and event dates."
4. Calculator: "Calculate 18 percent GST on 45000, including the total."
5. Voice: allow microphone access in the browser and use push-to-talk.
6. Device voice: choose **Device voice · multilingual** to keep speech output free.

## Part D — Updating the live app

After editing the project:

```bash
git add .
git commit -m "Update VOX AI"
git push
```

Render automatically rebuilds and deploys when a new commit reaches the connected branch (unless auto-deploy has been disabled).

## Important limits

- Free Render web services sleep after 15 idle minutes and can take about a minute to wake on the next request. They are suitable for demos and personal projects, not always-on production assistants.
- Free Render services have ephemeral filesystems. Do not store permanent conversations or uploaded audio on the server. VOX's current chat history is browser-local and will not sync between devices.
- The browser must be allowed to use the microphone. The Render HTTPS URL supports the browser's secure-context requirement.
- Browser search uses Groq's built-in `browser_search` and only runs on Groq's supported GPT-OSS models. The configured Qwen fallback is intentionally excluded from browser-search requests.
- If all fallback models hit a shared account quota, switching models cannot restore the quota. Wait for the reset or review your Groq account plan and usage.
- Do not commit `.env` files or share the Groq key in screenshots, chat, client-side code, or public repositories.


## Official references

- Render free service limits: <https://render.com/docs/free>
- Render first deployment: <https://render.com/docs/your-first-deploy>
- Render Blueprint YAML: <https://render.com/docs/blueprint-spec>
- Render Docker deployments: <https://render.com/docs/docker>
- Groq supported models: <https://console.groq.com/docs/models>
- Groq Browser Search compatibility: <https://console.groq.com/docs/tool-use/built-in-tools/browser-search>
- Groq rate limits: <https://console.groq.com/docs/rate-limits>
