/** Frontend API client. Secrets remain in the Python backend. */
const configuredBase = String(import.meta.env.VITE_API_URL || '/api')
  .trim()
  .replace(/\/+$/, '');
const API_BASE = configuredBase.endsWith('/api')
  ? configuredBase
  : `${configuredBase}/api`;
const LOCAL_API_FALLBACK = 'http://127.0.0.1:8000/api';

function backendOfflineError() {
  return new Error(
    'VOX cannot reach the Python backend. Run ./start.sh from the project folder and refresh the page.',
  );
}

async function fetchApi(path, options = {}) {
  const isLocalHost = typeof window !== 'undefined'
    && ['localhost', '127.0.0.1'].includes(window.location.hostname);

  try {
    const response = await fetch(`${API_BASE}${path}`, options);

    // A Vite proxy 404/502 may indicate an old frontend config or stopped API.
    if ((response.status === 404 || response.status >= 500)
      && API_BASE.startsWith('/') && isLocalHost) {
      try {
        return await fetch(`${LOCAL_API_FALLBACK}${path}`, options);
      } catch {
        throw backendOfflineError();
      }
    }

    return response;
  } catch (error) {
    if (API_BASE.startsWith('/') && isLocalHost) {
      try {
        return await fetch(`${LOCAL_API_FALLBACK}${path}`, options);
      } catch {
        throw backendOfflineError();
      }
    }

    if (error instanceof TypeError) throw backendOfflineError();
    throw error;
  }
}

async function readError(response) {
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    const payload = await response.json().catch(() => ({}));
    return payload.detail || `VOX request failed (${response.status}).`;
  }
  return (await response.text().catch(() => ''))
    || `VOX request failed (${response.status}).`;
}

async function requestJson(path, options = {}) {
  const response = await fetchApi(path, options);
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export function getHealth() {
  return requestJson('/health');
}

export function getTools() {
  return requestJson('/tools');
}

export function sendChat({ message, history, mode, targetLanguage }) {
  return requestJson('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      history,
      mode,
      target_language: targetLanguage,
    }),
  });
}

export async function synthesizeSpeech(text, voice = 'af_heart', language = 'en') {
  const response = await fetchApi('/speech', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, voice, language }),
  });
  if (!response.ok) throw new Error(await readError(response));
  const blob = await response.blob();
  // Expose which engine synthesized the audio (kokoro/groq) for diagnostics.
  try { blob.ttsProvider = response.headers.get('x-vox-tts-provider'); } catch { /* Blob may be non-extensible. */ }
  return blob;
}

export function transcribeAudio(blob, filename = 'recording.webm') {
  const formData = new FormData();
  formData.append('audio', blob, filename);
  return requestJson('/transcribe', { method: 'POST', body: formData });
}
