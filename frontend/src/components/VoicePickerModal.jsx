import { useEffect, useState, useRef, useCallback } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { X, Play, Stop, MagnifyingGlass, SpeakerHigh, GenderMale, GenderFemale, Globe, CaretDown } from "@phosphor-icons/react";
import axios from "axios";
import { toast } from "sonner";
import { API } from "./constants";
import { VOICE_CATEGORIES, useLibraryPlayer } from "./VoiceLibrary";

// Fallback hardcoded voices (used if API fails)
const FALLBACK_VOICES = {
  km: { name: "Khmer", male: [{ id: "mms_khmer", name: "Meta AI (Male)", code: "mms-tts-khm" }], female: [{ id: "mms_khmer_f", name: "Meta AI (Female)", code: "mms-tts-khm-f" }] },
  en: { name: "English", male: [{ id: "en_m1", name: "Guy (Male)", code: "en-US-GuyNeural" }], female: [{ id: "en_f1", name: "Jenny (Female)", code: "en-US-JennyNeural" }] },
  th: { name: "Thai", male: [{ id: "th_m1", name: "Niwat (Male)", code: "th-TH-NiwatNeural" }], female: [{ id: "th_f1", name: "Premwadee (Female)", code: "th-TH-PremwadeeNeural" }] },
};

// Language display names
const LANG_NAMES = {
  km: "Khmer", en: "English", zh: "Chinese", ja: "Japanese", ko: "Korean", th: "Thai",
  vi: "Vietnamese", es: "Spanish", fr: "French", de: "German", hi: "Hindi", id: "Indonesian",
  pt: "Portuguese", ru: "Russian", ar: "Arabic", it: "Italian", ms: "Malay", lo: "Lao",
  my: "Myanmar", tl: "Filipino", nl: "Dutch", pl: "Polish", tr: "Turkish", sv: "Swedish",
  da: "Danish", fi: "Finnish", nb: "Norwegian", cs: "Czech", el: "Greek", he: "Hebrew",
  hu: "Hungarian", ro: "Romanian", sk: "Slovak", uk: "Ukrainian", bg: "Bulgarian",
  hr: "Croatian", lt: "Lithuanian", lv: "Latvian", et: "Estonian", sl: "Slovenian",
  sr: "Serbian", ca: "Catalan", eu: "Basque", gl: "Galician", ta: "Tamil", te: "Telugu",
  bn: "Bengali", gu: "Gujarati", kn: "Kannada", ml: "Malayalam", mr: "Marathi", pa: "Punjabi",
  ur: "Urdu", fa: "Persian", sw: "Swahili", am: "Amharic", ne: "Nepali", si: "Sinhala",
  af: "Afrikaans", cy: "Welsh", ga: "Irish", mt: "Maltese", is: "Icelandic", mk: "Macedonian",
  bs: "Bosnian", sq: "Albanian", az: "Azerbaijani", ka: "Georgian", hy: "Armenian",
  uz: "Uzbek", kk: "Kazakh", mn: "Mongolian", ps: "Pashto", so: "Somali", zu: "Zulu",
  jv: "Javanese", su: "Sundanese", fil: "Filipino", wuu: "Wu Chinese", yue: "Cantonese",
};

const VoicePickerModal = ({ open, onClose, onSelect, actorGender, actorName, targetLanguage, isDark, token }) => {
  const d = isDark;
  const [allVoices, setAllVoices] = useState(null);
  const [loading, setLoading] = useState(false);
  const [search, setSearch] = useState("");
  const [expandedLang, setExpandedLang] = useState(null);
  const [playingVoice, setPlayingVoice] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(null);
  const [geminiVoices, setGeminiVoices] = useState([]);
  const [geminiExpanded, setGeminiExpanded] = useState(true);
  const [kiriVoices, setKiriVoices] = useState([]);
  const [kiriEnabled, setKiriEnabled] = useState(false);
  const [kiriExpanded, setKiriExpanded] = useState(true);
  // Shared Voice Library (VoxCPM2 clone voices for all users)
  const [libVoices, setLibVoices] = useState([]);
  const [libExpanded, setLibExpanded] = useState(true);
  const lib = useLibraryPlayer(token);
  useEffect(() => {
    if (!open || !token) return;
    axios.get(`${API}/voice-library`, { headers: { Authorization: `Bearer ${token}` } })
      .then(r => setLibVoices(r.data.voices || []))
      .catch(() => setLibVoices([]));
  }, [open, token]);
  // VoxCPM2 state
  const [voxcpmExpanded, setVoxcpmExpanded] = useState(true);
  const [voxcpmInstruction, setVoxcpmInstruction] = useState("");
  const [voxcpmRefFile, setVoxcpmRefFile] = useState(null);
  const [voxcpmUploading, setVoxcpmUploading] = useState(false);
  const voxcpmFileRef = useRef(null);
  // KiriTTS OAuth session (for voice clones). Stored in localStorage.
  const [kiriSession, setKiriSession] = useState(() => {
    try {
      const raw = localStorage.getItem("voxidub_kiri_session");
      return raw ? JSON.parse(raw) : null;
    } catch { return null; }
  });
  const [kiriLoginOpen, setKiriLoginOpen] = useState(false);
  const [kiriEmail, setKiriEmail] = useState("");
  const [kiriPassword, setKiriPassword] = useState("");
  const [kiriLoggingIn, setKiriLoggingIn] = useState(false);
  const [kiriLoginErr, setKiriLoginErr] = useState("");
  const [customClones, setCustomClones] = useState(() => {
    // Load user-added Kiri voice clone IDs from localStorage (survives reloads)
    try {
      const raw = localStorage.getItem("voxidub_kiri_clones");
      return raw ? JSON.parse(raw) : [];
    } catch { return []; }
  });
  const [cloneInputOpen, setCloneInputOpen] = useState(false);
  const [cloneIdInput, setCloneIdInput] = useState("");
  const [cloneLabelInput, setCloneLabelInput] = useState("");
  const [cloneGenderInput, setCloneGenderInput] = useState("MALE");
  const audioRef = useRef(null);

  // Fetch all Edge TTS voices + Gemini voices + Kiri voices from API
  const fetchAllVoices = useCallback(async () => {
    setLoading(true);
    try {
      const [edgeRes, gemRes, kiriRes] = await Promise.allSettled([
        axios.get(`${API}/edge-voices`),
        axios.get(`${API}/gemini-voices`),
        axios.get(`${API}/kiri-voices`),
      ]);
      if (edgeRes.status === "fulfilled") setAllVoices(edgeRes.value.data);
      else setAllVoices(null);
      if (gemRes.status === "fulfilled") setGeminiVoices(gemRes.value.data.voices || []);
      else setGeminiVoices([]);
      if (kiriRes.status === "fulfilled" && kiriRes.value.data.enabled) {
        setKiriVoices(kiriRes.value.data.voices || []);
        setKiriEnabled(true);
      } else {
        setKiriVoices([]);
        setKiriEnabled(false);
      }
      // Auto-expand target language or Khmer
      const targetLang = targetLanguage?.split("-")[0] || "km";
      setExpandedLang(targetLang);
    } finally {
      setLoading(false);
    }
  }, [targetLanguage]);

  useEffect(() => {
    if (open) fetchAllVoices();
  }, [open, fetchAllVoices]);

  const stopPreview = () => {
    if (audioRef.current) { audioRef.current.pause(); audioRef.current = null; }
    setPlayingVoice(null);
    setPreviewLoading(null);
  };

  const addKiriClone = () => {
    const id = cloneIdInput.trim();
    if (!id) return;
    const label = cloneLabelInput.trim() || id;
    const next = [...customClones, { name: id, khmer_name: label, gender: cloneGenderInput, style: "My clone" }];
    setCustomClones(next);
    try { localStorage.setItem("voxidub_kiri_clones", JSON.stringify(next)); } catch { /* noop */ }
    setCloneIdInput(""); setCloneLabelInput(""); setCloneInputOpen(false);
  };
  const removeKiriClone = (voiceId) => {
    const next = customClones.filter(c => c.name !== voiceId);
    setCustomClones(next);
    try { localStorage.setItem("voxidub_kiri_clones", JSON.stringify(next)); } catch { /* noop */ }
  };

  // Login to KiriTTS and cache JWT + clone list in localStorage.
  const connectKiriAccount = async () => {
    if (!kiriEmail.trim() || !kiriPassword) return;
    setKiriLoggingIn(true); setKiriLoginErr("");
    try {
      const r = await axios.post(
        `${API}/kiri-login`,
        { email: kiriEmail.trim(), password: kiriPassword },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 20000 }
      );
      const session = {
        jwt: r.data.jwt,
        clones: r.data.clones || [],
        connectedAt: Date.now(),
        email: kiriEmail.trim(),
      };
      setKiriSession(session);
      try { localStorage.setItem("voxidub_kiri_session", JSON.stringify(session)); } catch { /* noop */ }
      setKiriLoginOpen(false);
      setKiriEmail(""); setKiriPassword("");
    } catch (e) {
      setKiriLoginErr(e.response?.data?.detail || e.message || "Login failed");
    } finally {
      setKiriLoggingIn(false);
    }
  };

  const disconnectKiri = () => {
    setKiriSession(null);
    try { localStorage.removeItem("voxidub_kiri_session"); } catch { /* noop */ }
  };

  // Preview a Kiri clone voice (uses JWT + clone id)
  const previewKiriClone = async (cloneId) => {
    if (!kiriSession?.jwt) return;
    const key = `kiri_clone_${cloneId}`;
    if (playingVoice === key) { stopPreview(); return; }
    stopPreview();
    setPreviewLoading(key);
    try {
      const r = await axios.post(
        `${API}/kiri-clone-preview`,
        { text: "សួស្តី! នេះ​ជា​សម្លេង​ក្លូន​ប្រើ​បាន​ល្អ។", voice_clone_id: cloneId, jwt: kiriSession.jwt },
        { responseType: "blob", timeout: 60000 }
      );
      const url = URL.createObjectURL(r.data);
      const audio = new Audio(url);
      audioRef.current = audio;
      setPlayingVoice(key);
      setPreviewLoading(null);
      audio.onended = () => { setPlayingVoice(null); URL.revokeObjectURL(url); };
      audio.play();
    } catch {
      setPreviewLoading(null);
      setPlayingVoice(null);
    }
  };

  const previewVoice = async (voiceName, provider = "edge") => {
    if (playingVoice === voiceName) { stopPreview(); return; }
    stopPreview();
    setPreviewLoading(voiceName);
    try {
      let r;
      if (provider === "gemini") {
        r = await axios.post(`${API}/gemini-tts-preview`, {
          text: "Hello, this is a voice preview.",
          voice_name: voiceName,
        }, { responseType: "blob", timeout: 20000 });
      } else if (provider === "kiri") {
        r = await axios.post(`${API}/kiri-tts-preview`, {
          text: "សួស្តី! នេះជាសំឡេងសាកល្បង។",
          voice_name: voiceName,
        }, { responseType: "blob", timeout: 20000 });
      } else if (provider === "voxcpm") {
        const formData = new FormData();
        formData.append("text", "សួស្តី! នេះជាសំឡេង VoxCPM clone សាកល្បង។");
        formData.append("control_instruction", voiceName || "");
        formData.append("cfg_value", "2.0");
        if (voxcpmRefFile) {
          formData.append("reference_audio", voxcpmRefFile);
          // 10 min timeout — primary HF Space is fast, but alternate Space (Kremon96/VoxCPM2)
          // can take several minutes when used as fallback after primary quota is exhausted.
          toast.info("VoxCPM2 cloning… this can take up to 5 minutes if the alternate Space is used.", { duration: 4000 });
          r = await axios.post(`${API}/voxcpm-clone-preview`, formData, {
            headers: { Authorization: `Bearer ${token}`, "Content-Type": "multipart/form-data" },
            responseType: "blob", timeout: 600000
          });
        } else {
          r = await axios.post(`${API}/voxcpm-preview`, {
            text: "សួស្តី! នេះជាសំឡេង VoxCPM សាកល្បង។",
            control_instruction: voiceName,
            cfg_value: 2.0,
          }, { headers: { Authorization: `Bearer ${token}` }, responseType: "blob", timeout: 120000 });
        }
      } else {
        r = await axios.post(`${API}/edge-tts-preview`, {
          text: "Hello, this is a voice preview test.",
          voice: voiceName,
        }, { responseType: "blob", timeout: 15000 });
      }
      const url = URL.createObjectURL(r.data);
      const audio = new Audio(url);
      audioRef.current = audio;
      setPlayingVoice(voiceName);
      setPreviewLoading(null);
      audio.onended = () => { setPlayingVoice(null); URL.revokeObjectURL(url); };
      audio.play();
    } catch (err) {
      setPreviewLoading(null);
      setPlayingVoice(null);
      if (provider === "voxcpm") {
        // Per user policy: VoxCPM clone must NOT fall back to Edge TTS.
        // If the user uploaded a reference audio, play THAT directly so they at
        // least hear the voice they uploaded — same behavior as segment fallback.
        if (voxcpmRefFile) {
          try {
            const url = URL.createObjectURL(voxcpmRefFile);
            const audio = new Audio(url);
            audioRef.current = audio;
            setPlayingVoice(voiceName);
            audio.onended = () => { setPlayingVoice(null); URL.revokeObjectURL(url); };
            audio.play();
            // Surface the real reason so the user knows it's not a fresh clone
            const detail = await readErrorDetail(err);
            toast.warning(`VoxCPM clone unavailable — playing your uploaded reference audio. ${detail}`, { duration: 5000 });
            return;
          } catch (refErr) {
            // fall through to error toast below
          }
        }
        // No reference uploaded → show the real backend error so the user can act
        const detail = await readErrorDetail(err);
        toast.error(`VoxCPM2 preview failed. ${detail}`, { duration: 7000 });
      }
    }
  };

  // Extract a human-readable error message from an axios blob/JSON error response.
  const readErrorDetail = async (err) => {
    try {
      const resp = err?.response;
      if (!resp) return err?.message || "Network error.";
      if (resp.status === 429) {
        // ZeroGPU quota exhausted — give actionable message
        let raw = "";
        if (resp.data instanceof Blob) {
          try { raw = await resp.data.text(); } catch { raw = ""; }
          try { raw = JSON.parse(raw)?.detail || raw; } catch { /* keep raw */ }
        } else if (resp.data?.detail) {
          raw = resp.data.detail;
        }
        return raw || "HuggingFace ZeroGPU daily quota exhausted. Retry in ~24h or add credits at huggingface.co/settings/billing.";
      }
      if (resp.data instanceof Blob) {
        let txt = "";
        try { txt = await resp.data.text(); } catch { txt = ""; }
        try { txt = JSON.parse(txt)?.detail || txt; } catch { /* keep txt */ }
        return txt || `HTTP ${resp.status}`;
      }
      return resp.data?.detail || `HTTP ${resp.status}`;
    } catch {
      return "Unknown error.";
    }
  };

  useEffect(() => { return () => stopPreview(); }, []);

  if (!open) return null;

  // Build display data
  let languages = [];
  if (allVoices?.languages) {
    languages = allVoices.languages;
  } else {
    // Fallback to hardcoded
    languages = Object.entries(FALLBACK_VOICES).map(([code, lang]) => ({
      code,
      male: lang.male.map(v => ({ id: v.id, name: v.name, voice: v.code, locale: "" })),
      female: lang.female.map(v => ({ id: v.id, name: v.name, voice: v.code, locale: "" })),
    }));
  }

  // Search filter
  const searchLower = search.toLowerCase();
  const filtered = searchLower
    ? languages.filter(lang => {
        const langName = (LANG_NAMES[lang.code] || lang.code).toLowerCase();
        if (langName.includes(searchLower) || lang.code.includes(searchLower)) return true;
        const allV = [...(lang.male || []), ...(lang.female || [])];
        return allV.some(v => v.name.toLowerCase().includes(searchLower) || v.voice.toLowerCase().includes(searchLower));
      })
    : languages;

  // Add Khmer MMS voices at the top of km section
  const khmerMMS = [
    { id: "mms_khmer", name: "Meta AI (Male)", voice: "mms-tts-khm", isMMS: true },
    { id: "mms_khmer_f", name: "Meta AI (Female)", voice: "mms-tts-khm-f", isMMS: true },
  ];

  return (
    <AnimatePresence>
      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
        className="fixed inset-0 z-50 bg-black/30 backdrop-blur-sm flex items-center justify-center"
        onClick={onClose}>
        <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.9, opacity: 0 }}
          className={`border rounded-sm max-w-2xl w-full mx-4 shadow-2xl max-h-[85vh] flex flex-col ${d ? 'bg-zinc-900 border-zinc-700' : 'bg-white border-black/10'}`}
          onClick={e => e.stopPropagation()}>
          
          {/* Header */}
          <div className={`flex items-center justify-between px-5 py-4 border-b ${d ? 'border-zinc-700' : 'border-black/10'}`}>
            <div className="flex items-center gap-2">
              <SpeakerHigh className={`w-5 h-5 ${d ? 'text-white' : 'text-zinc-950'}`} weight="fill" />
              <h2 className={`font-semibold text-base ${d ? 'text-white' : 'text-zinc-950'}`} style={{ fontFamily: "'Outfit', sans-serif" }}>
                Voice Picker
              </h2>
              {actorName && (
                <span className={`text-xs px-2 py-0.5 rounded-sm ${d ? 'bg-emerald-900/50 text-emerald-400' : 'bg-emerald-50 text-emerald-700'}`} data-testid="voice-picker-actor-name">
                  for {actorName}
                </span>
              )}
            </div>
            <button onClick={onClose} data-testid="voice-picker-close" className={`p-1.5 rounded-sm transition-colors ${d ? 'hover:bg-zinc-700 text-zinc-400' : 'hover:bg-zinc-100 text-zinc-500'}`}>
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* Search */}
          <div className={`px-5 py-3 border-b ${d ? 'border-zinc-700' : 'border-black/10'}`}>
            <div className="flex items-center justify-between">
              <p className={`text-[10px] ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
                VoxCPM2 — Voice cloning + 30 languages · <span className={d ? 'text-emerald-400' : 'text-emerald-700'}>Khmer lines use VoxPocket on your GPU first</span>
              </p>
              <span className={`text-[10px] font-bold px-2 py-0.5 rounded-sm ${d ? 'bg-teal-900/40 text-teal-400' : 'bg-teal-50 text-teal-700'}`}>
                Clone Voice
              </span>
            </div>
          </div>

          {/* Voice List */}
          <div className="flex-1 overflow-y-auto px-5 py-3" style={{ maxHeight: '50vh' }}>
            {loading ? (
              <div className="flex items-center justify-center py-12">
                <div className={`animate-spin w-6 h-6 border-2 border-t-transparent rounded-full ${d ? 'border-emerald-400' : 'border-emerald-600'}`} />
                <span className={`ml-3 text-sm ${d ? 'text-zinc-400' : 'text-zinc-500'}`}>Loading all voices...</span>
              </div>
            ) : (
              <div className="space-y-1">
                {/* Voice Library — shared clone voices */}
                <div>
                  <button data-testid="lang-toggle-library" onClick={() => setLibExpanded(e => !e)}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-sm transition-colors ${d ? 'hover:bg-zinc-800' : 'hover:bg-zinc-50'} ${libExpanded ? (d ? 'bg-zinc-800' : 'bg-zinc-50') : ''}`}>
                    <div className="flex items-center gap-2">
                      <SpeakerHigh className={`w-3.5 h-3.5 ${d ? 'text-emerald-400' : 'text-emerald-600'}`} weight="fill" />
                      <span className={`text-xs font-bold uppercase tracking-wider ${d ? 'text-emerald-300' : 'text-emerald-700'}`}>Voice Library</span>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded ${d ? 'bg-emerald-900/40 text-emerald-400' : 'bg-emerald-50 text-emerald-700'}`}>{libVoices.length}</span>
                      <span className={`text-[9px] font-semibold uppercase tracking-wider ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>បណ្ណាល័យសំឡេង · VoxCPM2 clone</span>
                    </div>
                    <CaretDown className={`w-3.5 h-3.5 transition-transform ${libExpanded ? 'rotate-180' : ''} ${d ? 'text-zinc-500' : 'text-zinc-400'}`} />
                  </button>
                  {libExpanded && (
                    <div className={`px-2 py-2 border rounded-b-sm ${d ? 'bg-zinc-900/50 border-zinc-800' : 'bg-white border-black/10'}`} data-testid="library-voices-list">
                      {libVoices.length === 0 ? (
                        <p className={`text-[11px] px-1 py-2 ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
                          No library voices yet — add them on the Voices page, or use {'"'}Save to library{'"'} on an actor.
                        </p>
                      ) : (
                        <div className="space-y-1 max-h-56 overflow-y-auto">
                          {[...libVoices].sort((a, b) => (b.gender === actorGender) - (a.gender === actorGender)).map(v => (
                            <div key={v.voice_id} className={`flex items-center gap-2 px-2 py-1.5 rounded-sm ${d ? 'hover:bg-zinc-800' : 'hover:bg-zinc-50'}`}>
                              <button onClick={() => lib.toggle(v.voice_id)} data-testid={`library-play-${v.voice_id}`}
                                className={`w-7 h-7 shrink-0 rounded-full flex items-center justify-center ${v.gender === 'female' ? 'bg-pink-500' : v.gender === 'male' ? 'bg-sky-600' : 'bg-zinc-500'}`}>
                                {lib.playingId === v.voice_id ? <Stop className="w-3 h-3 text-white" weight="fill" /> : <Play className="w-3 h-3 text-white" weight="fill" />}
                              </button>
                              <div className="min-w-0 flex-1">
                                <div className={`text-xs font-medium truncate ${d ? 'text-white' : 'text-zinc-900'}`}>{v.name}</div>
                                <div className={`text-[10px] truncate ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>{VOICE_CATEGORIES[v.category] || v.category} · {v.duration}s{v.source ? ` · ${v.source}` : ''}</div>
                              </div>
                              <button data-testid={`library-use-${v.voice_id}`}
                                onClick={() => onSelect({
                                  provider: "voxcpm", voiceId: "voxcpm",
                                  voiceName: `Library: ${v.name}`,
                                  voxcpm_instruction: "", voxcpm_cfg: 2.0,
                                  voxcpm_reference_audio: v.audio_path,
                                })}
                                className={`px-2.5 py-1 text-[11px] font-semibold rounded-sm ${d ? 'bg-emerald-600 text-white hover:bg-emerald-500' : 'bg-emerald-600 text-white hover:bg-emerald-700'}`}>
                                Use
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
                {/* VoxCPM2 — Free, 30 languages, voice design + cloning */}
                <div>
                  <button
                    data-testid="lang-toggle-voxcpm"
                    onClick={() => setVoxcpmExpanded(e => !e)}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-sm transition-colors ${
                      d ? 'hover:bg-zinc-800' : 'hover:bg-zinc-50'
                    } ${voxcpmExpanded ? (d ? 'bg-zinc-800' : 'bg-zinc-50') : ''}`}
                  >
                    <div className="flex items-center gap-2">
                      <SpeakerHigh className={`w-3.5 h-3.5 ${d ? 'text-teal-400' : 'text-teal-600'}`} weight="fill" />
                      <span className={`text-xs font-bold uppercase tracking-wider ${d ? 'text-teal-300' : 'text-teal-700'}`}>
                        VoxCPM2
                      </span>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded ${d ? 'bg-teal-900/40 text-teal-400' : 'bg-teal-50 text-teal-700'}`}>
                        FREE
                      </span>
                      <span className={`text-[9px] font-semibold uppercase tracking-wider ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
                        30 languages · voice design · cloning
                      </span>
                    </div>
                    <CaretDown className={`w-3.5 h-3.5 transition-transform ${voxcpmExpanded ? 'rotate-180' : ''} ${d ? 'text-zinc-500' : 'text-zinc-400'}`} />
                  </button>
                  {voxcpmExpanded && (
                    <div className={`px-3 py-2 space-y-2 border rounded-b-sm ${d ? 'bg-zinc-900/50 border-zinc-800' : 'bg-white border-black/10'}`}>
                      {/* Voice Clone Upload */}
                      <div className={`rounded-sm border-2 border-dashed p-2 text-center cursor-pointer transition-colors ${
                        voxcpmRefFile
                          ? (d ? 'border-teal-500 bg-teal-900/20' : 'border-teal-400 bg-teal-50')
                          : (d ? 'border-zinc-700 hover:border-teal-600' : 'border-zinc-300 hover:border-teal-400')
                      }`}
                        onClick={() => voxcpmFileRef.current?.click()}
                        data-testid="voxcpm-upload-ref"
                      >
                        <input
                          ref={voxcpmFileRef}
                          type="file"
                          accept="audio/*"
                          className="hidden"
                          onChange={(e) => {
                            if (e.target.files?.[0]) setVoxcpmRefFile(e.target.files[0]);
                          }}
                        />
                        {voxcpmRefFile ? (
                          <div className="flex items-center justify-center gap-2">
                            <SpeakerHigh className={`w-4 h-4 ${d ? 'text-teal-400' : 'text-teal-600'}`} weight="fill" />
                            <span className={`text-[11px] font-bold ${d ? 'text-teal-300' : 'text-teal-700'}`}>
                              {voxcpmRefFile.name.slice(0, 30)}
                            </span>
                            <button onClick={(e) => { e.stopPropagation(); setVoxcpmRefFile(null); }}
                              className={`text-[10px] px-1.5 py-0.5 rounded ${d ? 'bg-zinc-800 text-zinc-400 hover:text-white' : 'bg-zinc-200 text-zinc-600 hover:text-zinc-900'}`}>
                              x
                            </button>
                          </div>
                        ) : (
                          <p className={`text-[11px] ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
                            Upload reference audio (3-10s) for voice cloning — or skip for voice design
                          </p>
                        )}
                      </div>

                      {/* Voice Instruction */}
                      <input
                        type="text"
                        placeholder={voxcpmRefFile ? 'Style control (optional): "cheerful", "slow and deep"' : 'Voice description: "A mature male voice with royal authority"'}
                        value={voxcpmInstruction}
                        onChange={(e) => setVoxcpmInstruction(e.target.value)}
                        data-testid="voxcpm-instruction-input"
                        className={`w-full text-[11px] px-2 py-1.5 rounded-sm border ${d ? 'bg-zinc-900 border-zinc-700 text-zinc-100 placeholder:text-zinc-600' : 'bg-white border-black/20 text-zinc-900 placeholder:text-zinc-400'} focus:outline-none focus:ring-1 focus:ring-teal-500/50`}
                      />

                      {/* Action buttons */}
                      <div className="grid grid-cols-2 gap-1.5">
                        <button
                          data-testid="voxcpm-preview-btn"
                          onClick={() => previewVoice(voxcpmInstruction || "A natural speaking voice", "voxcpm")}
                          disabled={previewLoading}
                          className={`text-[11px] font-bold px-2 py-1.5 rounded-sm flex items-center justify-center gap-1 ${d ? 'bg-teal-500/20 text-teal-300 hover:bg-teal-500/30 disabled:opacity-40' : 'bg-teal-50 text-teal-700 hover:bg-teal-100 disabled:opacity-40'}`}
                        >
                          <Play weight="fill" className="w-3 h-3" /> {previewLoading ? 'Loading...' : voxcpmRefFile ? 'Preview Clone' : 'Preview Voice'}
                        </button>
                        <button
                          data-testid="voxcpm-select-btn"
                          onClick={async () => {
                            let refPath = null;
                            // Upload reference audio to server if provided
                            if (voxcpmRefFile) {
                              setVoxcpmUploading(true);
                              try {
                                const fd = new FormData();
                                fd.append("file", voxcpmRefFile);
                                const ur = await axios.post(`${API}/upload-voxcpm-reference`, fd, {
                                  headers: { Authorization: `Bearer ${token}`, "Content-Type": "multipart/form-data" },
                                  timeout: 30000
                                });
                                refPath = ur.data?.path || null;
                              } catch (e) { console.warn("Ref upload failed:", e); }
                              setVoxcpmUploading(false);
                            }
                            onSelect({
                              provider: "voxcpm",
                              voiceId: "voxcpm",
                              voiceName: voxcpmRefFile
                                ? `VoxCPM2 Clone (${voxcpmRefFile.name.slice(0, 20)})`
                                : `VoxCPM2${voxcpmInstruction ? ` (${voxcpmInstruction.slice(0, 25)})` : ''}`,
                              gender: actorGender || "female",
                              voxcpm_instruction: voxcpmInstruction || "",
                              voxcpm_cfg: 2.0,
                              voxcpm_reference_audio: refPath,
                            });
                          }}
                          disabled={voxcpmUploading}
                          className={`text-[11px] font-bold px-2 py-1.5 rounded-sm ${
                            voxcpmUploading ? 'opacity-50 cursor-wait' : ''
                          } ${d ? 'bg-teal-600 text-white hover:bg-teal-500' : 'bg-teal-600 text-white hover:bg-teal-700'}`}
                        >
                          {voxcpmUploading ? 'Uploading...' : voxcpmRefFile ? 'Use Clone Voice' : 'Use VoxCPM2'}
                        </button>
                      </div>

                      {/* Khmer drama-themed Voice Design presets (15) — clone-free,
                          VoxCPM generates a brand-new voice matching the description */}
                      {!voxcpmRefFile && (
                        <div className="space-y-1">
                          <p className={`text-[9px] uppercase font-bold tracking-wider ${d?'text-zinc-500':'text-zinc-400'}`}>
                            Khmer Character Presets
                          </p>
                          <div className="grid grid-cols-3 gap-1" data-testid="voxcpm-presets-grid">
                            {[
                              { khm: "ព្រះអង្គម្ចាស់",  en: "Prince",         instruction: "A young royal prince, refined and authoritative male voice" },
                              { khm: "ព្រះមហាក្សត្រ",  en: "King",           instruction: "A mature king, deep commanding majestic male voice" },
                              { khm: "នាងសុរ",         en: "Royal Maiden",   instruction: "A young noble maiden, soft elegant female voice" },
                              { khm: "ព្រះមហេសី",      en: "Queen",          instruction: "A graceful queen, warm dignified mature female voice" },
                              { khm: "ឳពុក",           en: "Father",         instruction: "A caring father, warm mature male voice with gentle authority" },
                              { khm: "ម្តាយ",          en: "Mother",         instruction: "A loving mother, warm tender mature female voice" },
                              { khm: "កូនប្រុស",       en: "Young Boy",      instruction: "A playful young boy, energetic bright male voice" },
                              { khm: "កូនស្រី",        en: "Young Girl",     instruction: "A cheerful young girl, sweet bright female voice" },
                              { khm: "ភិក្ខុ",          en: "Monk",           instruction: "A peaceful Buddhist monk, calm wise slow male voice" },
                              { khm: "ឆ្មាំ",           en: "Guard",          instruction: "A strong palace guard, firm commanding loud male voice" },
                              { khm: "មនុស្សចាស់",     en: "Elder Man",      instruction: "An elderly wise man, slow gentle aged male voice" },
                              { khm: "ស្ត្រីចំណាស់",    en: "Elder Woman",    instruction: "An elderly kind woman, soft gentle aged female voice" },
                              { khm: "មនុស្សអាក្រក់", en: "Villain",        instruction: "A menacing villain, dark threatening male voice with cold tone" },
                              { khm: "មេធាវី",         en: "Counselor",      instruction: "A wise intellectual counselor, measured thoughtful male voice" },
                              { khm: "អ្នកនិទាន",      en: "Narrator",       instruction: "A clear professional narrator, neutral expressive storytelling voice" },
                            ].map(preset => {
                              const active = voxcpmInstruction === preset.instruction;
                              return (
                                <button
                                  key={preset.en}
                                  data-testid={`voxcpm-preset-${preset.en.replace(/\s+/g, '-').toLowerCase()}`}
                                  onClick={() => setVoxcpmInstruction(preset.instruction)}
                                  title={preset.instruction}
                                  className={`flex flex-col items-center px-1.5 py-1.5 rounded-sm border transition-all ${
                                    active
                                      ? (d ? 'bg-teal-600 text-white border-teal-500 ring-1 ring-teal-400'
                                           : 'bg-teal-600 text-white border-teal-700 ring-1 ring-teal-300')
                                      : (d ? 'bg-zinc-800 text-zinc-300 border-zinc-700 hover:bg-zinc-700 hover:border-teal-700'
                                           : 'bg-white text-zinc-700 border-zinc-200 hover:bg-zinc-50 hover:border-teal-400')
                                  }`}
                                >
                                  <span className={`text-[10px] font-bold leading-tight truncate w-full text-center ${active ? 'text-white' : ''}`}>
                                    {preset.khm}
                                  </span>
                                  <span className={`text-[8px] uppercase tracking-wider ${
                                    active ? 'text-white/80' : (d ? 'text-zinc-500' : 'text-zinc-400')
                                  }`}>
                                    {preset.en}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {filtered.length === 0 && false && (
                  <div className={`text-center py-8 text-sm ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
                    No voices found for "{search}"
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Footer */}
          <div className={`px-5 py-3 border-t flex items-center justify-between ${d ? 'border-zinc-700' : 'border-black/10'}`}>
            <p className={`text-[10px] ${d ? 'text-zinc-500' : 'text-zinc-400'}`}>
              VoxCPM2 voice cloning
            </p>
            <button onClick={onClose} data-testid="voice-picker-cancel" className={`px-4 py-1.5 text-xs font-semibold rounded-sm transition-colors ${d ? 'bg-zinc-800 text-white hover:bg-zinc-700' : 'bg-zinc-100 text-zinc-950 hover:bg-zinc-200'}`}>
              Cancel
            </button>
          </div>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
};

// Single voice button component
const VoiceButton = ({ voice, isMale, d, isPlaying, isLoading, onSelect, onPreview, isMMS, isGemini, isKiri }) => (
  <div className={`flex items-center gap-1.5 px-2.5 py-2 rounded-sm border text-left transition-all group ${
    d ? 'bg-zinc-800 border-zinc-700 hover:border-zinc-500' : 'bg-white border-black/10 hover:border-zinc-400'
  }`}>
    {isMale
      ? <GenderMale className="w-3 h-3 text-blue-500 shrink-0" weight="bold" />
      : <GenderFemale className="w-3 h-3 text-pink-500 shrink-0" weight="bold" />}
    <button
      data-testid={`voice-select-${voice.id || voice.voice}`}
      onClick={onSelect}
      className={`text-[11px] font-medium flex-1 truncate text-left ${d ? 'text-zinc-200' : 'text-zinc-700'}`}
      title={voice.voice}
    >
      {voice.name}
    </button>
    {isMMS ? (
      <span className="text-[9px] text-cyan-500 font-bold shrink-0">AI</span>
    ) : (
      <>
        <button
          data-testid={`voice-preview-${voice.voice}`}
          onClick={e => { e.stopPropagation(); onPreview(); }}
          className={`p-1 rounded transition-colors shrink-0 ${
            isPlaying ? (d ? 'bg-red-900/30 text-red-400' : 'bg-red-50 text-red-500')
              : (d ? 'hover:bg-zinc-700 text-zinc-500' : 'hover:bg-zinc-100 text-zinc-400')
          }`}
          title="Preview"
        >
          {isLoading ? (
            <div className="w-3 h-3 border border-t-transparent rounded-full animate-spin" />
          ) : isPlaying ? (
            <Stop className="w-3 h-3" weight="fill" />
          ) : (
            <Play className="w-3 h-3" weight="fill" />
          )}
        </button>
        <span className={`text-[8px] font-bold shrink-0 ${
          isKiri
            ? (d ? 'text-orange-400' : 'text-orange-600')
            : isGemini
            ? (d ? 'text-purple-400' : 'text-purple-600')
            : (d ? 'text-emerald-400' : 'text-emerald-500')
        }`}>{isKiri ? 'KIRI' : isGemini ? 'GEMINI' : 'EDGE'}</span>
      </>
    )}
  </div>
);

export default VoicePickerModal;
