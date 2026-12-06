import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioWaveform,
  ArrowUp,
  ChevronDown,
  FileAudio,
  Languages,
  Mic,
  MicOff,
  Plus,
  ShieldCheck,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  Waves,
  X,
} from 'lucide-react';
import AudioVisualizer from './AudioVisualizer.jsx';
import { getHealth, sendChat, synthesizeSpeech, transcribeAudio } from './api.js';

const STORAGE_KEY = 'vox-ai-conversation-v3';
// v2 keys intentionally supersede the pre-Kokoro settings. The old
// 'vox-ai-voice-engine' value ('system') would otherwise keep existing
// browsers on the device voice forever, ignoring the new Kokoro default.
const VOICE_ENGINE_STORAGE_KEY = 'vox-ai-voice-engine-v2';
const NEURAL_VOICE_STORAGE_KEY = 'vox-ai-neural-voice-v2';

// Kokoro (local, free) voices. The backend maps the selected gender to the
// spoken language's Kokoro voice, so these ids are also used for Hindi,
// Spanish, French, Japanese, etc. translations.
const NEURAL_VOICES = {
  female: [
    { id: 'af_heart', label: 'Heart — warm' },
    { id: 'af_bella', label: 'Bella — bright' },
    { id: 'af_sarah', label: 'Sarah — clear' },
  ],
  male: [
    { id: 'am_michael', label: 'Michael — friendly' },
    { id: 'am_adam', label: 'Adam — calm' },
    { id: 'am_echo', label: 'Echo — conversational' },
  ],
};

// Languages Kokoro can speak. Anything else uses device voices.
const KOKORO_LANGUAGES = new Set(['en', 'hi', 'es', 'fr', 'it', 'pt', 'ja', 'zh']);

const MODES = [
  { id: 'assistant', label: 'Assistant', description: 'Ask anything and get a spoken answer.' },
  { id: 'translate', label: 'Translate', description: 'Translate your voice or text into another language.' },
  { id: 'transcribe', label: 'Transcribe', description: 'Turn a recording into clean text.' },
];

const LANGUAGES = [
  { label: 'Hindi', locale: 'hi-IN' },
  { label: 'English', locale: 'en-IN' },
  { label: 'Spanish', locale: 'es-ES' },
  { label: 'French', locale: 'fr-FR' },
  { label: 'German', locale: 'de-DE' },
  { label: 'Japanese', locale: 'ja-JP' },
  { label: 'Arabic', locale: 'ar-SA' },
  { label: 'Portuguese', locale: 'pt-BR' },
];

function readSavedMessages() {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
    return Array.isArray(value) ? value.slice(-60) : [];
  } catch {
    return [];
  }
}

function createId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function timeLabel(value) {
  return new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' }).format(new Date(value));
}

// Remove Markdown decoration before speech so the voice never says "asterisk asterisk".
function cleanTextForSpeech(value) {
  return String(value || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/〖[^〗]*〗/g, ' ')
    .replace(/【[^】]*】/g, ' ')
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/\[([^\]]+)\]\(https?:\/\/[^)]+\)/g, '$1')
    .replace(/https?:\/\/\S+/g, ' ')
    .replace(/^\s{0,3}#{1,6}\s*/gm, '')
    .replace(/^\s*>\s?/gm, '')
    .replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/gm, '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/~~(.*?)~~/g, '$1')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/[\*_#|]/g, ' ')
    .replace(/<[^>]*>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

// The speech endpoint accepts at most 200 characters per request. Keep each chunk below 185.
function splitSpeechText(value, maxLength = 185) {
  const clean = cleanTextForSpeech(value);
  if (!clean) return [];
  const sentences = clean.split(/(?<=[.!?।])\s+/u).filter(Boolean);
  const chunks = [];
  let current = '';
  for (const sentence of sentences) {
    if ((current + ' ' + sentence).trim().length <= maxLength) {
      current = (current + ' ' + sentence).trim();
      continue;
    }
    if (current) chunks.push(current);
    current = '';
    let remaining = sentence;
    while (remaining.length > maxLength) {
      let cut = remaining.lastIndexOf(' ', maxLength);
      if (cut < 1) cut = maxLength;
      chunks.push(remaining.slice(0, cut).trim());
      remaining = remaining.slice(cut).trim();
    }
    current = remaining;
  }
  if (current) chunks.push(current);
  return chunks;
}

function detectSpeechLocale(text, fallback = 'en-IN') {
  if (/[\u0900-\u097F]/.test(text)) return 'hi-IN';
  if (/[\u0600-\u06FF]/.test(text)) return 'ar-SA';
  if (/[\u3040-\u30FF\u4E00-\u9FFF]/.test(text)) return 'ja-JP';
  if (/[\uAC00-\uD7AF]/.test(text)) return 'ko-KR';
  if (/[\u0E00-\u0E7F]/.test(text)) return 'th-TH';
  return fallback;
}

function cleanTextForDisplay(value) {
  return String(value || '')
    .replace(/```[a-zA-Z0-9_-]*\s*([\s\S]*?)```/g, '$1')
    .replace(/〖([^〗]*)〗/g, '[$1]')
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/\[([^\]]+)\]\(https?:\/\/[^)]+\)/g, '$1')
    .replace(/^\s{0,3}#{1,6}\s*/gm, '')
    .replace(/^\s*>\s?/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '• ')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/~~(.*?)~~/g, '$1')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/[\*_#]/g, '')
    .trim();
}

function Message({ message, onSpeak }) {
  const assistant = message.role === 'assistant';
  return (
    <article className={`message ${assistant ? 'message-assistant' : 'message-user'}`}>
      <div className={`message-mark ${assistant ? 'message-mark-vox' : ''}`}>
        {assistant ? <AudioWaveform size={16} /> : 'Y'}
      </div>
      <div className="message-main">
        <div className="message-meta">
          <strong>{assistant ? 'VOX' : 'YOU'}</strong>
          <time>{timeLabel(message.createdAt)}</time>
        </div>
        <p>{cleanTextForDisplay(message.content)}</p>
        {assistant && message.toolsUsed?.length > 0 && (
          <div className="tool-used-list">
            {message.toolsUsed.map((tool) => <span key={tool}>LIVE TOOL · {tool.replaceAll('_', ' ')}</span>)}
          </div>
        )}
        {assistant && (
          <button type="button" className="listen-button" onClick={() => onSpeak(message.content)}>
            <Volume2 size={14} /> Listen
          </button>
        )}
      </div>
    </article>
  );
}

export default function App() {
  const [mode, setMode] = useState('assistant');
  const [targetLanguage, setTargetLanguage] = useState('Hindi');
  const [messages, setMessages] = useState(readSavedMessages);
  const [input, setInput] = useState('');
  const [status, setStatus] = useState('idle');
  const [error, setError] = useState('');
  const [apiState, setApiState] = useState('checking');
  const [providerReady, setProviderReady] = useState(false);
  const [sdkReady, setSdkReady] = useState(true);
  const [voiceReplies, setVoiceReplies] = useState(true);
  const [voiceGender, setVoiceGender] = useState(() => localStorage.getItem('vox-ai-voice-gender') === 'male' ? 'male' : 'female');
  const [neuralVoice, setNeuralVoice] = useState(() => localStorage.getItem(NEURAL_VOICE_STORAGE_KEY) || 'af_heart');
  const [voiceEngine, setVoiceEngine] = useState(() => {
    const saved = localStorage.getItem(VOICE_ENGINE_STORAGE_KEY);
    return saved === 'system' || saved === 'neural' ? saved : 'neural';
  });
  const [browserVoices, setBrowserVoices] = useState([]);
  const [analyser, setAnalyser] = useState(null);
  const [recordingSeconds, setRecordingSeconds] = useState(0);

  const messagesEndRef = useRef(null);
  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const audioContextRef = useRef(null);
  const chunksRef = useRef([]);
  const busyRef = useRef(false);
  const fileInputRef = useRef(null);
  const timerRef = useRef(null);
  const discardRecordingRef = useRef(false);
  const audioPlaybackRef = useRef(null);
  const audioUrlRef = useRef(null);
  const playbackTokenRef = useRef(0);
  const playbackResolveRef = useRef(null);

  const activeMode = useMemo(() => MODES.find((item) => item.id === mode) || MODES[0], [mode]);
  const currentLanguage = useMemo(
    () => LANGUAGES.find((item) => item.label === targetLanguage) || LANGUAGES[0],
    [targetLanguage],
  );
  const isBusy = ['listening', 'transcribing', 'thinking'].includes(status);
  const apiReachable = apiState === 'online';

  const checkConnection = useCallback(async () => {
    setApiState('checking');
    try {
      const health = await getHealth();
      setApiState('online');
      // Multi-provider health: ready if any provider is usable. Fall back to
      // the per-provider map for older/newer backends without the flat flag.
      const providerEntries = Object.values(health.providers || {});
      setProviderReady(Boolean(
        health.provider_configured
        ?? providerEntries.some((provider) => provider?.available || provider?.configured),
      ));
      // sdk_installed may be a boolean (old schema) or a per-SDK map (new).
      setSdkReady(typeof health.sdk_installed === 'object' && health.sdk_installed !== null
        ? Object.values(health.sdk_installed).some(Boolean)
        : health.sdk_installed !== false);
    } catch {
      setApiState('offline');
      setProviderReady(false);
      setSdkReady(false);
    }
  }, []);

  useEffect(() => {
    checkConnection();
  }, [checkConnection]);

  useEffect(() => {
    localStorage.setItem('vox-ai-voice-gender', voiceGender);
  }, [voiceGender]);

  useEffect(() => {
    localStorage.setItem(VOICE_ENGINE_STORAGE_KEY, voiceEngine);
  }, [voiceEngine]);

  useEffect(() => {
    localStorage.setItem(NEURAL_VOICE_STORAGE_KEY, neuralVoice);
  }, [neuralVoice]);

  useEffect(() => {
    const allowed = NEURAL_VOICES[voiceGender].some((voice) => voice.id === neuralVoice);
    if (!allowed) setNeuralVoice(voiceGender === 'female' ? 'af_heart' : 'am_michael');
  }, [voiceGender, neuralVoice]);

  useEffect(() => {
    if (!('speechSynthesis' in window)) return undefined;
    const refreshVoices = () => setBrowserVoices(window.speechSynthesis.getVoices());
    refreshVoices();
    window.speechSynthesis.addEventListener?.('voiceschanged', refreshVoices);
    return () => window.speechSynthesis.removeEventListener?.('voiceschanged', refreshVoices);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-60)));
    } catch {
      setError('Conversation storage is full. Clear some older messages to continue.');
    }
  }, [messages]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, status]);

  const releaseMicrophone = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
      audioContextRef.current.close().catch(() => {});
    }
    audioContextRef.current = null;
    setAnalyser(null);
    if (timerRef.current) window.clearInterval(timerRef.current);
    timerRef.current = null;
  }, []);

  useEffect(() => () => {
    playbackTokenRef.current += 1;
    window.speechSynthesis?.cancel();
    audioPlaybackRef.current?.pause();
    if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
    if (timerRef.current) window.clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
      audioContextRef.current.close().catch(() => {});
    }
  }, []);

  const appendMessage = useCallback((role, content, metadata = {}) => {
    const message = { id: createId(), role, content, createdAt: new Date().toISOString(), ...metadata };
    setMessages((previous) => [...previous, message].slice(-60));
    return message;
  }, []);

  const stopSpeaking = useCallback(() => {
    playbackTokenRef.current += 1;
    window.speechSynthesis?.cancel();
    audioPlaybackRef.current?.pause();
    audioPlaybackRef.current = null;
    playbackResolveRef.current?.();
    playbackResolveRef.current = null;
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setStatus('idle');
  }, []);

  const speak = useCallback(async (rawText, language = 'en-IN') => {
    const cleanText = cleanTextForSpeech(rawText);
    if (!cleanText) return;

    stopSpeaking();
    const token = playbackTokenRef.current;
    setStatus('speaking');

    const languageCode = language.split('-')[0].toLowerCase();
    const useKokoro = voiceEngine === 'neural' && KOKORO_LANGUAGES.has(languageCode);
    if (useKokoro) {
      try {
        const chunks = splitSpeechText(cleanText);
        let fallbackNoticeShown = false;
        for (const chunk of chunks) {
          if (token !== playbackTokenRef.current) return;
          const audioBlob = await synthesizeSpeech(chunk, neuralVoice, language);
          if (audioBlob.ttsProvider && audioBlob.ttsProvider !== 'kokoro' && !fallbackNoticeShown) {
            fallbackNoticeShown = true;
            setError(`Kokoro was unavailable, so the ${audioBlob.ttsProvider} voice was used for this reply.`);
          }
          if (token !== playbackTokenRef.current) return;

          const objectUrl = URL.createObjectURL(audioBlob);
          audioUrlRef.current = objectUrl;
          const audio = new Audio(objectUrl);
          audioPlaybackRef.current = audio;

          await new Promise((resolve, reject) => {
            playbackResolveRef.current = resolve;
            audio.onended = resolve;
            audio.onerror = () => reject(new Error('The neural audio could not be played.'));
            audio.play().catch(reject);
          });
          if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
          audioUrlRef.current = null;
          audioPlaybackRef.current = null;
          playbackResolveRef.current = null;
        }
        if (token === playbackTokenRef.current) setStatus('idle');
        return;
      } catch (speechError) {
        if (token !== playbackTokenRef.current) return;
        audioPlaybackRef.current?.pause();
        audioPlaybackRef.current = null;
        if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
        playbackResolveRef.current = null;
        setError(`${speechError.message || 'Kokoro voice failed.'} Switching to your device voice.`);
      }
    }

    if (!('speechSynthesis' in window)) {
      setStatus('idle');
      setError('This browser does not support speech output. Try Chrome or Edge.');
      return;
    }

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = language;
    utterance.rate = 0.94;
    utterance.pitch = voiceGender === 'female' ? 1.04 : 0.92;

    const candidates = browserVoices.filter((voice) => voice.lang?.toLowerCase().startsWith(languageCode));
    const genderHints = voiceGender === 'female'
      ? ['female', 'woman', 'samantha', 'victoria', 'karen', 'moira', 'tessa', 'zira', 'ava', 'susan', 'allison']
      : ['male', 'man', 'daniel', 'alex', 'fred', 'tom', 'david', 'mark', 'lee'];
    const selectedBrowserVoice = candidates.find((voice) => genderHints.some((hint) => voice.name.toLowerCase().includes(hint)));
    if (selectedBrowserVoice || candidates[0]) utterance.voice = selectedBrowserVoice || candidates[0];
    utterance.onstart = () => setStatus('speaking');
    utterance.onend = () => setStatus('idle');
    utterance.onerror = () => setStatus('idle');
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }, [browserVoices, neuralVoice, stopSpeaking, voiceEngine, voiceGender]);

  const sendText = useCallback(async (rawText, fromVoice = false) => {
    const text = rawText.trim();
    if (!text || busyRef.current) return;

    busyRef.current = true;
    setError('');
    setInput('');
    appendMessage('user', text);

    if (mode === 'transcribe') {
      appendMessage('assistant', text);
      setStatus('idle');
      busyRef.current = false;
      return;
    }

    setStatus('thinking');
    try {
      const history = messages.slice(-8).map(({ role, content }) => ({ role, content }));
      const response = await sendChat({
        message: text,
        history,
        mode,
        targetLanguage,
      });
      appendMessage('assistant', response.answer, { toolsUsed: response.tools_used || [] });
      setStatus('idle');
      if (fromVoice || voiceReplies) {
        const preferredLocale = mode === 'translate' ? currentLanguage.locale : 'en-IN';
        speak(response.answer, detectSpeechLocale(response.answer, preferredLocale));
      }
    } catch (requestError) {
      setStatus('idle');
      setError(requestError.message || 'VOX could not complete that request. Please try again.');
      if (String(requestError.message || '').includes('cannot reach')) checkConnection();
    } finally {
      busyRef.current = false;
    }
  }, [appendMessage, checkConnection, currentLanguage.locale, messages, mode, speak, targetLanguage, voiceReplies]);

  const handleTranscript = useCallback(async (transcript) => {
    if (!transcript.trim()) {
      setStatus('idle');
      setError('No speech was detected. Try speaking a little closer to the microphone.');
      return;
    }
    if (mode === 'transcribe') {
      appendMessage('assistant', transcript.trim());
      setStatus('idle');
      return;
    }
    await sendText(transcript, true);
  }, [appendMessage, mode, sendText]);

  const transcribeBlob = useCallback(async (blob, filename) => {
    setStatus('transcribing');
    setError('');
    try {
      const response = await transcribeAudio(blob, filename);
      await handleTranscript(response.transcript);
    } catch (requestError) {
      setStatus('idle');
      setError(requestError.message || 'Could not transcribe this audio.');
      if (String(requestError.message || '').includes('cannot reach')) checkConnection();
    }
  }, [checkConnection, handleTranscript]);

  const startRecording = useCallback(async () => {
    if (isBusy || status === 'listening') return;
    if (!apiReachable) {
      setError('The Python backend is offline. Start VOX with ./start.sh, then retry the connection.');
      return;
    }
    if (!sdkReady) {
      setError('The Groq Python package is missing. Run ./start.sh from the project folder to install it.');
      return;
    }
    if (!providerReady) {
      setError('Add your Groq API key to backend/.env and restart VOX before recording.');
      return;
    }
    setError('');
    stopSpeaking();

    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Microphone recording is unavailable. Open VOX in a recent version of Chrome or Edge.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      streamRef.current = stream;

      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (AudioContextClass) {
        const audioContext = new AudioContextClass();
        audioContextRef.current = audioContext;
        const source = audioContext.createMediaStreamSource(stream);
        const analyserNode = audioContext.createAnalyser();
        analyserNode.fftSize = 128;
        analyserNode.smoothingTimeConstant = 0.82;
        source.connect(analyserNode);
        setAnalyser(analyserNode);
      }

      const mimeCandidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4'];
      const mimeType = mimeCandidates.find((candidate) => MediaRecorder.isTypeSupported(candidate));
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      recorderRef.current = recorder;
      chunksRef.current = [];
      discardRecordingRef.current = false;

      recorder.ondataavailable = (event) => {
        if (event.data?.size) chunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        releaseMicrophone();
        setStatus('idle');
        setError('The browser could not record audio. Please try again.');
      };
      recorder.onstop = async () => {
        const shouldDiscard = discardRecordingRef.current;
        const audioBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        const extension = (recorder.mimeType || '').includes('mp4') ? 'm4a' : 'webm';
        chunksRef.current = [];
        releaseMicrophone();
        if (shouldDiscard) return;
        if (audioBlob.size < 1000) {
          setStatus('idle');
          setError('That recording was too short. Speak for at least a second or two.');
          return;
        }
        await transcribeBlob(audioBlob, `vox-recording.${extension}`);
      };

      recorder.start(250);
      setRecordingSeconds(0);
      setStatus('listening');
      timerRef.current = window.setInterval(() => setRecordingSeconds((seconds) => seconds + 1), 1000);
    } catch (permissionError) {
      releaseMicrophone();
      setStatus('idle');
      if (permissionError.name === 'NotAllowedError') {
        setError('Microphone permission was denied. Allow microphone access for 127.0.0.1 in your browser settings.');
      } else {
        setError('Could not access the microphone. Check that it is connected and not in use by another app.');
      }
    }
  }, [apiReachable, isBusy, providerReady, releaseMicrophone, sdkReady, status, stopSpeaking, transcribeBlob]);

  const stopRecording = useCallback(() => {
    if (recorderRef.current?.state === 'recording') {
      setStatus('transcribing');
      recorderRef.current.stop();
    }
  }, []);

  const handleAudioFile = useCallback(async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    if (file.size > 25 * 1024 * 1024) {
      setError('Choose an audio file smaller than 25 MB.');
      return;
    }
    if (!file.type.startsWith('audio/') && !/\.(wav|mp3|m4a|ogg|webm|flac)$/i.test(file.name)) {
      setError('Choose an audio file such as WAV, MP3, M4A, OGG or WEBM.');
      return;
    }
    if (!apiReachable || !providerReady) {
      setError(!apiReachable ? 'The Python backend is offline. Start VOX first.' : !sdkReady ? 'The Groq Python package is missing. Run ./start.sh to install it.' : 'Add your Groq API key to backend/.env first.');
      return;
    }
    await transcribeBlob(file, file.name);
  }, [apiReachable, providerReady, sdkReady, transcribeBlob]);

  const handleSubmit = (event) => {
    event.preventDefault();
    sendText(input);
  };

  const clearConversation = useCallback(() => {
    if (recorderRef.current?.state === 'recording') {
      discardRecordingRef.current = true;
      recorderRef.current.stop();
    }
    releaseMicrophone();
    chunksRef.current = [];
    setMessages([]);
    setInput('');
    setError('');
    stopSpeaking();
  }, [releaseMicrophone, stopSpeaking]);

  useEffect(() => {
    const onShortcut = (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        clearConversation();
      }
    };
    window.addEventListener('keydown', onShortcut);
    return () => window.removeEventListener('keydown', onShortcut);
  }, [clearConversation]);

  const statusLabel = {
    idle: 'READY WHEN YOU ARE',
    listening: 'LISTENING',
    transcribing: 'TRANSCRIBING AUDIO',
    thinking: 'THINKING',
    speaking: 'SPEAKING',
  }[status] || 'READY WHEN YOU ARE';

  const visualTitle = {
    idle: 'VOX is ready',
    listening: 'I’m listening',
    transcribing: 'Understanding your voice',
    thinking: 'Give me a moment',
    speaking: 'Speaking to you',
  }[status] || 'VOX is ready';

  const visualDescription = {
    idle: mode === 'transcribe' ? 'Record or upload an audio file to begin' : 'Press the microphone and start talking',
    listening: `Recording · 00:${String(recordingSeconds).padStart(2, '0')}`,
    transcribing: 'Converting speech into text',
    thinking: 'Preparing your response',
    speaking: 'You can stop playback at any time',
  }[status] || '';

  const connectionLabel = apiState === 'checking'
    ? 'CHECKING'
    : !apiReachable
      ? 'BACKEND OFFLINE'
      : !sdkReady
        ? 'INSTALL SDK'
        : providerReady
          ? 'CONNECTED'
          : 'ADD API KEY';

  return (
    <div className="app-shell">
      <header className="app-header">
        <a className="brand" href="#home" aria-label="VOX AI home">
          <span className="brand-icon"><AudioWaveform size={20} strokeWidth={2} /></span>
          <span className="brand-name">VOX<span>AI</span></span>
        </a>

        <nav className="mode-switch" aria-label="Assistant mode">
          {MODES.map((item) => (
            <button
              type="button"
              key={item.id}
              className={`mode-tab ${mode === item.id ? 'mode-tab-active' : ''}`}
              onClick={() => { setMode(item.id); setError(''); }}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="header-tools">
          <button
            type="button"
            className={`connection-status connection-${apiState}${apiReachable && !providerReady ? ' connection-key' : ''}`}
            onClick={checkConnection}
            title="Click to check the backend connection again"
          >
            <span className="status-dot" />
            <span>{connectionLabel}</span>
          </button>
          <button
            type="button"
            className={`voice-toggle ${voiceReplies ? 'voice-toggle-on' : ''}`}
            onClick={() => setVoiceReplies((value) => !value)}
            title={voiceReplies ? 'Turn spoken replies off' : 'Turn spoken replies on'}
            aria-label={voiceReplies ? 'Turn spoken replies off' : 'Turn spoken replies on'}
          >
            {voiceReplies ? <Volume2 size={17} /> : <VolumeX size={17} />}
          </button>
        </div>
      </header>

      <main className="workspace" id="home">
        <section className="intro">
          <div className="eyebrow"><span /> YOUR PERSONAL AI ASSISTANT</div>
          <h1>{messages.length ? 'Let’s keep talking.' : 'A little more human.'}</h1>
          <p>{activeMode.description}</p>
        </section>

        <div className="voice-preferences" aria-label="Voice preferences">
          <label>
            <span>VOICE</span>
            <select value={voiceGender} onChange={(event) => {
              const nextGender = event.target.value;
              setVoiceGender(nextGender);
              setNeuralVoice(nextGender === 'female' ? 'af_heart' : 'am_michael');
            }}>
              <option value="female">Female</option>
              <option value="male">Male</option>
            </select>
          </label>
          <label>
            <span>VOICE STYLE</span>
            <select value={neuralVoice} onChange={(event) => setNeuralVoice(event.target.value)}>
              {NEURAL_VOICES[voiceGender].map((voice) => (
                <option key={voice.id} value={voice.id}>{voice.label}</option>
              ))}
            </select>
          </label>
          <label>
            <span>VOICE ENGINE</span>
            <select value={voiceEngine} onChange={(event) => setVoiceEngine(event.target.value)}>
              <option value="neural">Kokoro studio voice · free</option>
              <option value="system">Device voice · multilingual</option>
            </select>
          </label>
          <small>{voiceEngine === 'neural' ? 'Free local Kokoro voices — natural and multilingual (also speaks translations). First use downloads the voice model once.' : 'Free multilingual voices installed on your Mac. Gender matching depends on available system voices.'}</small>
          <button type="button" className="test-voice-button" onClick={() => speak('Hello, I am VOX. How can I help you today?', 'en-IN')}>Test voice</button>
        </div>

        <section className={`voice-card voice-card-${status}`} aria-label="Voice assistant">
          <div className="voice-card-top">
            <div className="voice-state"><span className={`voice-state-dot dot-${status}`} />{statusLabel}</div>
            {mode === 'translate' ? (
              <label className="language-select">
                <Languages size={15} />
                <span>Translate to</span>
                <select value={targetLanguage} onChange={(event) => setTargetLanguage(event.target.value)}>
                  {LANGUAGES.map((language) => <option key={language.label} value={language.label}>{language.label}</option>)}
                </select>
                <ChevronDown size={13} />
              </label>
            ) : (
              <span className="card-caption">VOICE WORKSPACE</span>
            )}
          </div>

          <div className="voice-center">
            <div className={`voice-orbit orbit-outer ${status === 'listening' ? 'orbit-listening' : ''}`} />
            <div className={`voice-orbit orbit-inner ${status === 'listening' ? 'orbit-listening' : ''}`} />
            <div className={`voice-orb orb-${status}`}>
              {status === 'listening' ? <Mic size={30} />
                : status === 'thinking' || status === 'transcribing' ? <Waves size={31} />
                  : status === 'speaking' ? <Volume2 size={31} />
                    : <AudioWaveform size={34} />}
            </div>
            <h2>{visualTitle}</h2>
            <p>{visualDescription}</p>
          </div>

          <div className="waveform-container">
            <AudioVisualizer analyser={analyser} status={status} />
          </div>

          <div className="voice-controls">
            {status === 'listening' ? (
              <button type="button" className="primary-control stop-control" onClick={stopRecording}>
                <Square size={16} fill="currentColor" /> Stop recording
              </button>
            ) : status === 'speaking' ? (
              <button type="button" className="primary-control" onClick={stopSpeaking}>
                <Square size={15} fill="currentColor" /> Stop speaking
              </button>
            ) : (
              <button type="button" className="primary-control" onClick={startRecording} disabled={isBusy || !apiReachable || !providerReady}>
                {isBusy ? <Waves size={18} /> : !apiReachable || !providerReady ? <MicOff size={18} /> : <Mic size={18} />}
                {isBusy ? 'Please wait' : 'Start talking'}
              </button>
            )}
            <button
              type="button"
              className="secondary-control"
              onClick={() => fileInputRef.current?.click()}
              disabled={isBusy || status === 'listening' || !apiReachable || !providerReady}
            >
              <FileAudio size={16} /> Upload audio
            </button>
            <input
              ref={fileInputRef}
              className="visually-hidden"
              type="file"
              accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac"
              onChange={handleAudioFile}
            />
          </div>
        </section>

        {mode === 'assistant' && (
          <div className="tools-strip" aria-label="Available live tools">
            <span>TRY A LIVE TOOL</span>
            <button type="button" onClick={() => sendText('Search the web for the latest AI news and explain the top developments. Separate the publication date from the date each event happened.')} disabled={!apiReachable || !providerReady || isBusy}>Latest AI news</button>
            <button type="button" onClick={() => sendText('What is the current weather in New Delhi, India?')} disabled={!apiReachable || !providerReady || isBusy}>Weather</button>
            <button type="button" onClick={() => sendText('Convert 100 USD to INR using the latest reference rate.')} disabled={!apiReachable || !providerReady || isBusy}>Currency</button>
            <button type="button" onClick={() => sendText('Calculate 18 percent GST on 45000 and give me the total.')} disabled={!apiReachable || !providerReady || isBusy}>Calculator</button>
          </div>
        )}

        {error && (
          <div className="error-message" role="alert">
            <span>{error}</span>
            <button type="button" onClick={() => setError('')} aria-label="Dismiss error"><X size={16} /></button>
          </div>
        )}

        {apiState === 'offline' && (
          <div className="connection-help">
            <div className="connection-help-icon"><ShieldCheck size={17} /></div>
            <div>
              <strong>VOX backend is not running</strong>
              <p>Start the project with <code>./start.sh</code> from the <code>vox-ai</code> folder, then press Recheck.</p>
            </div>
            <button
              type="button"
              className="recheck-button"
              onClick={checkConnection}
            >
              Recheck
            </button>
          </div>
        )}

        {apiReachable && !providerReady && (
          <div className="connection-help connection-help-key">
            <div className="connection-help-icon"><ShieldCheck size={17} /></div>
            <div>
              {!sdkReady ? (
                <>
                  <strong>Install the backend Python packages</strong>
                  <p>Run <code>./start.sh</code> from the project folder, then press Recheck.</p>
                </>
              ) : (
                <>
                  <strong>Connect your AI key</strong>
                  <p>Add <code>GROQ_API_KEY</code>, <code>OPENROUTER_API_KEY</code>, or <code>GEMINI_API_KEY</code> (any one) to <code>backend/.env</code>, restart VOX, then press Recheck.</p>
                </>
              )}
            </div>
            <button
              type="button"
              className="recheck-button"
              onClick={checkConnection}
            >
              Recheck
            </button>
          </div>
        )}

        <section className="conversation-section">
          <div className="section-heading">
            <div>
              <span className="section-eyebrow">YOUR SESSION</span>
              <h2>{messages.length ? 'Conversation' : 'Start with a thought'}</h2>
            </div>
            <button type="button" className="clear-button" onClick={clearConversation} disabled={!messages.length}>
              <Plus size={14} /> New chat
            </button>
          </div>

          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-icon"><Sparkles size={18} /></div>
              <div>
                <strong>Your space, your voice.</strong>
                <p>Ask something, translate a sentence, or record a quick note.</p>
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((message) => (
                <Message
                  key={message.id}
                  message={message}
                  onSpeak={(text) => speak(text, mode === 'translate' ? currentLanguage.locale : 'en-IN')}
                />
              ))}
              {status === 'thinking' && (
                <div className="thinking-state">
                  <span><i /><i /><i /></span>
                  VOX is thinking
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}

          <form className="message-composer" onSubmit={handleSubmit}>
            <Sparkles size={17} className="composer-sparkle" />
            <input
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder={mode === 'transcribe' ? 'Use the microphone or upload an audio file above…' : 'Message VOX…'}
              maxLength={12000}
              disabled={isBusy || mode === 'transcribe' || !apiReachable || !providerReady}
            />
            {status === 'speaking' && (
              <button type="button" className="composer-quiet-button" onClick={stopSpeaking} title="Stop voice output">
                <VolumeX size={17} />
              </button>
            )}
            <button
              type="submit"
              className="send-button"
              disabled={!input.trim() || isBusy || mode === 'transcribe' || !apiReachable || !providerReady}
              aria-label="Send message"
            >
              <ArrowUp size={18} />
            </button>
          </form>
          <div className="composer-note">
            <span>VOX can make mistakes. Check important information.</span>
            <span>ENTER TO SEND <kbd>↵</kbd></span>
          </div>
        </section>

        <footer className="app-footer">
          <span><ShieldCheck size={13} /> Your API key stays in the local Python backend.</span>
          <span>VOX AI · PERSONAL VOICE ASSISTANT</span>
        </footer>
      </main>
    </div>
  );
}
