import { useState, useEffect, useRef, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import axios from "axios";
import { toast } from "sonner";
import {
  ArrowLeft, Books, Plus, Play, Pause, Trash, UploadSimple, SpinnerGap,
  MagnifyingGlass, X, ShieldCheck, MicrophoneStage
} from "@phosphor-icons/react";
import { useAuth, ThemeToggle } from "./AuthContext";
import { API } from "./constants";

export const VOICE_CATEGORIES = {
  hero: "តួឯកប្រុស · Hero",
  heroine: "តួឯកស្រី · Heroine",
  old_man: "តាចាស់ · Old man",
  old_woman: "យាយចាស់ · Old woman",
  boy: "ក្មេងប្រុស · Boy",
  girl: "ក្មេងស្រី · Girl",
  villain: "តួអាក្រក់ · Villain",
  king_boss: "ស្តេច / មេធំ · King / Boss",
  narrator: "អ្នកនិទាន · Narrator",
  other: "ផ្សេងៗ · Other",
};

// Plays a library clip (auth-protected endpoint → fetch as blob).
export function useLibraryPlayer(token) {
  const audioRef = useRef(null);
  const cache = useRef({});
  const [playingId, setPlayingId] = useState(null);
  const [loadingId, setLoadingId] = useState(null);
  const toggle = async (voiceId) => {
    if (playingId === voiceId) { audioRef.current?.pause(); setPlayingId(null); return; }
    audioRef.current?.pause();
    try {
      let url = cache.current[voiceId];
      if (!url) {
        setLoadingId(voiceId);
        const r = await axios.get(`${API}/voice-library/${voiceId}/audio`, { headers: { Authorization: `Bearer ${token}` }, responseType: "blob" });
        url = URL.createObjectURL(r.data);
        cache.current[voiceId] = url;
      }
      const a = new Audio(url);
      audioRef.current = a;
      a.onended = () => setPlayingId(null);
      await a.play();
      setPlayingId(voiceId);
    } catch { toast.error("Could not play this voice"); }
    finally { setLoadingId(null); }
  };
  useEffect(() => () => audioRef.current?.pause(), []);
  return { playingId, loadingId, toggle };
}

const fmt = (t) => {
  const s = Math.max(0, t || 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
};

const AddVoicePanel = ({ d, token, onSaved, onClose }) => {
  const [file, setFile] = useState(null);
  const [fileUrl, setFileUrl] = useState(null);
  const [name, setName] = useState("");
  const [gender, setGender] = useState("auto");
  const [category, setCategory] = useState("hero");
  const [source, setSource] = useState("");
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(10);
  const [cleanMusic, setCleanMusic] = useState(true);
  const [consent, setConsent] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [saving, setSaving] = useState(false);
  const [progress, setProgress] = useState(0);
  const mediaRef = useRef(null);
  const fileInput = useRef(null);

  useEffect(() => () => { if (fileUrl) URL.revokeObjectURL(fileUrl); }, [fileUrl]);

  const pick = (f) => {
    if (!f) return;
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    setFile(f); setFileUrl(URL.createObjectURL(f)); setStart(0); setEnd(10);
    if (!name) setName(f.name.replace(/\.[^.]+$/, "").slice(0, 40));
  };
  const isVideo = file && file.type.startsWith("video");
  const dur = Math.max(0, end - start);
  const durOk = dur >= 3 && dur <= 20;

  const save = async () => {
    if (!file) return toast.error("Please choose an audio or video file");
    if (!name.trim()) return toast.error("Please give the voice a name");
    if (!durOk) return toast.error("Clip length must be 3–20 seconds (5–10 s is best)");
    if (!consent) return toast.error("Please confirm you have the voice owner's permission");
    setSaving(true); setProgress(0);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", name.trim());
      fd.append("gender", gender);
      fd.append("category", category);
      fd.append("source", source.trim());
      fd.append("start", String(start));
      fd.append("end", String(end));
      fd.append("clean_music", cleanMusic ? "true" : "false");
      fd.append("consent", consent ? "true" : "false");
      fd.append("transcript", transcript.trim());
      const r = await axios.post(`${API}/voice-library`, fd, {
        headers: { Authorization: `Bearer ${token}` }, timeout: 600000,
        onUploadProgress: (e) => e.total && setProgress(Math.round((e.loaded / e.total) * 100)),
      });
      toast.success(`Saved "${r.data.name}" to the library`);
      onSaved(r.data);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Could not save this voice");
    } finally { setSaving(false); }
  };

  const inp = `w-full px-3 py-2 text-sm rounded-lg border outline-none focus:ring-1 focus:ring-violet-400 ${d ? 'bg-zinc-800 border-zinc-700 text-white placeholder-zinc-500' : 'bg-white border-zinc-200 text-zinc-900 placeholder-zinc-400'}`;
  const lbl = `text-[10px] uppercase tracking-[0.14em] font-medium mb-1.5 block ${d ? 'text-zinc-500' : 'text-zinc-500'}`;

  return (
    <div className={`rounded-xl border p-5 mb-8 ${d ? 'bg-zinc-900 border-zinc-800' : 'bg-white border-zinc-200'}`} data-testid="add-voice-panel">
      <div className="flex items-center justify-between mb-4">
        <h2 className={`text-base font-semibold ${d ? 'text-white' : 'text-zinc-900'}`}>Add a voice · បន្ថែមសំឡេង</h2>
        <button onClick={onClose} className={d ? 'text-zinc-500 hover:text-white' : 'text-zinc-400 hover:text-zinc-900'} data-testid="close-add-voice"><X className="w-4 h-4" /></button>
      </div>
      <div className="grid md:grid-cols-2 gap-5">
        <div>
          <input ref={fileInput} type="file" accept="audio/*,video/*" className="hidden" data-testid="voice-file-input"
            onChange={(e) => pick(e.target.files?.[0])} />
          {!file ? (
            <button onClick={() => fileInput.current?.click()} data-testid="voice-choose-file"
              className={`w-full h-48 border-2 border-dashed rounded-xl flex flex-col items-center justify-center gap-2 transition-colors ${d ? 'border-zinc-700 hover:border-zinc-500 text-zinc-500' : 'border-zinc-200 hover:border-zinc-400 text-zinc-400'}`}>
              <UploadSimple className="w-8 h-8" />
              <span className="text-sm">Choose an audio or video file</span>
              <span className="text-[11px]">e.g. a Khmer-dubbed episode — then pick 5–10 s where one person speaks</span>
            </button>
          ) : (
            <div>
              {isVideo
                ? <video ref={mediaRef} src={fileUrl} controls className="w-full rounded-lg max-h-56 bg-black" data-testid="voice-media" />
                : <audio ref={mediaRef} src={fileUrl} controls className="w-full" data-testid="voice-media" />}
              <div className="flex items-center gap-2 mt-3">
                <button onClick={() => setStart(+(mediaRef.current?.currentTime || 0).toFixed(1))} data-testid="set-start-btn"
                  className={`flex-1 px-2 py-1.5 text-xs rounded-md ${d ? 'bg-zinc-800 text-zinc-200 hover:bg-zinc-700' : 'bg-zinc-100 text-zinc-700 hover:bg-zinc-200'}`}>
                  Set start = {fmt(start)}
                </button>
                <button onClick={() => setEnd(+(mediaRef.current?.currentTime || 0).toFixed(1))} data-testid="set-end-btn"
                  className={`flex-1 px-2 py-1.5 text-xs rounded-md ${d ? 'bg-zinc-800 text-zinc-200 hover:bg-zinc-700' : 'bg-zinc-100 text-zinc-700 hover:bg-zinc-200'}`}>
                  Set end = {fmt(end)}
                </button>
              </div>
              <div className="flex items-center gap-2 mt-2">
                <input type="number" step="0.1" min="0" value={start} onChange={(e) => setStart(parseFloat(e.target.value) || 0)} className={inp} data-testid="voice-start-input" />
                <span className={d ? 'text-zinc-500' : 'text-zinc-400'}>→</span>
                <input type="number" step="0.1" min="0" value={end} onChange={(e) => setEnd(parseFloat(e.target.value) || 0)} className={inp} data-testid="voice-end-input" />
              </div>
              <p className={`text-[11px] mt-1.5 ${durOk ? (d ? 'text-zinc-500' : 'text-zinc-400') : 'text-red-500'}`}>
                Clip: {dur.toFixed(1)} s {durOk ? '' : '— must be 3–20 s'} · Play the file, pause where one person starts speaking, tap {'"'}Set start{'"'}, then {'"'}Set end{'"'}.
              </p>
              <button onClick={() => fileInput.current?.click()} className="text-[11px] text-violet-500 hover:underline mt-1">Choose another file</button>
            </div>
          )}
        </div>
        <div className="space-y-3">
          <div>
            <label className={lbl}>Voice name · ឈ្មោះសំឡេង</label>
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. តួឯកប្រុស សំឡេងក្រាស់" className={inp} data-testid="voice-name-input" />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className={lbl}>Type · ប្រភេទតួ</label>
              <select value={category} onChange={(e) => setCategory(e.target.value)} className={inp} data-testid="voice-category-select">
                {Object.entries(VOICE_CATEGORIES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </div>
            <div>
              <label className={lbl}>Gender · ភេទ</label>
              <select value={gender} onChange={(e) => setGender(e.target.value)} className={inp} data-testid="voice-gender-select">
                <option value="auto">Auto-detect · ស្វ័យប្រវត្តិ</option>
                <option value="male">Male · ប្រុស</option>
                <option value="female">Female · ស្រី</option>
              </select>
            </div>
          </div>
          <div>
            <label className={lbl}>Source (optional) · ប្រភព</label>
            <input value={source} onChange={(e) => setSource(e.target.value)} placeholder="Where this voice comes from" className={inp} data-testid="voice-source-input" />
          </div>
          <div>
            <label className={lbl}>Exact words spoken in the clip (recommended) · ពាក្យដែលនិយាយក្នុងឃ្លីប</label>
            <textarea value={transcript} onChange={(e) => setTranscript(e.target.value)} rows={2} data-testid="voice-transcript-input"
              placeholder="Type exactly what the person says between start and end — VoxPocket clones Khmer voices much better with it"
              className={`${inp} resize-none`} />
          </div>
          <label className={`flex items-center gap-2 text-xs cursor-pointer ${d ? 'text-zinc-300' : 'text-zinc-700'}`}>
            <input type="checkbox" checked={cleanMusic} onChange={(e) => setCleanMusic(e.target.checked)} data-testid="voice-clean-music" />
            Remove background music (recommended) · ដកភ្លេងចេញ
          </label>
          <label className={`flex items-start gap-2 text-xs cursor-pointer p-3 rounded-lg border ${consent ? (d ? 'border-emerald-700 bg-emerald-900/20 text-emerald-300' : 'border-emerald-300 bg-emerald-50 text-emerald-800') : (d ? 'border-amber-800 bg-amber-900/20 text-amber-300' : 'border-amber-300 bg-amber-50 text-amber-800')}`}>
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-0.5" data-testid="voice-consent-checkbox" />
            <span>
              <ShieldCheck className="w-3.5 h-3.5 inline mr-1" weight="bold" />
              I confirm I have permission from the owner of this voice to use it. · ខ្ញុំបញ្ជាក់ថាខ្ញុំមានការអនុញ្ញាតពីម្ចាស់សំឡេងនេះ។
              <span className="block mt-1 opacity-80">This voice will be visible to and usable by everyone in the app.</span>
            </span>
          </label>
          <button onClick={save} disabled={saving || !consent || !file} data-testid="save-voice-btn"
            className={`w-full py-2.5 text-sm font-semibold rounded-lg flex items-center justify-center gap-2 transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${d ? 'bg-white text-zinc-950 hover:bg-zinc-200' : 'bg-zinc-950 text-white hover:bg-zinc-800'}`}>
            {saving ? <><SpinnerGap className="w-4 h-4 animate-spin" /> {progress < 100 ? `Uploading ${progress}%` : 'Cleaning voice…'}</> : <><Books className="w-4 h-4" /> Save to library</>}
          </button>
        </div>
      </div>
    </div>
  );
};

// Modal used in the Editor: save a detected actor's voice into the library.
export const SaveToLibraryModal = ({ open, onClose, actor, projectId, token, isDark }) => {
  const d = isDark;
  const [name, setName] = useState("");
  const [category, setCategory] = useState("other");
  const [source, setSource] = useState("");
  const [consent, setConsent] = useState(false);
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    if (open && actor) {
      setName((actor.name || actor.role || actor.id || "").toString().slice(0, 40));
      setCategory(actor.gender === "male" ? "hero" : actor.gender === "female" ? "heroine" : "other");
      setConsent(false); setSource("");
    }
  }, [open, actor]);
  if (!open || !actor) return null;
  const save = async () => {
    if (!name.trim()) return toast.error("Please give the voice a name");
    if (!consent) return toast.error("Please confirm you have the voice owner's permission");
    setSaving(true);
    try {
      const r = await axios.post(`${API}/voice-library/from-actor`, {
        project_id: projectId, actor_id: actor.id, name: name.trim(), category, source: source.trim(),
        gender: actor.gender || "auto", consent: true,
      }, { headers: { Authorization: `Bearer ${token}` }, timeout: 300000 });
      toast.success(`Saved "${r.data.name}" (${r.data.duration}s) to the Voice Library`);
      onClose();
    } catch (e) { toast.error(e.response?.data?.detail || "Could not save this voice"); }
    finally { setSaving(false); }
  };
  const inp = `w-full px-3 py-2 text-sm rounded-lg border outline-none focus:ring-1 focus:ring-emerald-400 ${d ? 'bg-zinc-800 border-zinc-700 text-white' : 'bg-white border-zinc-200 text-zinc-900'}`;
  return (
    <div className="fixed inset-0 z-[200] bg-black/50 flex items-center justify-center p-4" onClick={onClose}>
      <div onClick={(e) => e.stopPropagation()} data-testid="save-to-library-modal"
        className={`w-full max-w-md rounded-xl border p-5 space-y-3 ${d ? 'bg-zinc-900 border-zinc-700' : 'bg-white border-zinc-200'}`}>
        <div className="flex items-center justify-between">
          <h3 className={`text-sm font-semibold flex items-center gap-2 ${d ? 'text-white' : 'text-zinc-900'}`}><Books className="w-4 h-4" /> Save voice to library · រក្សាទុកសំឡេង</h3>
          <button onClick={onClose} className={d ? 'text-zinc-500 hover:text-white' : 'text-zinc-400 hover:text-zinc-900'}><X className="w-4 h-4" /></button>
        </div>
        <p className={`text-[11px] ${d ? 'text-zinc-500' : 'text-zinc-500'}`}>
          A clean 6–15 s clip is taken from this actor{"'"}s longest lines (background noise reduced). Everyone in the app will be able to use it.
        </p>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Voice name · ឈ្មោះសំឡេង" className={inp} data-testid="save-lib-name" />
        <select value={category} onChange={(e) => setCategory(e.target.value)} className={inp} data-testid="save-lib-category">
          {Object.entries(VOICE_CATEGORIES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <input value={source} onChange={(e) => setSource(e.target.value)} placeholder="Source (optional) · ប្រភព" className={inp} data-testid="save-lib-source" />
        <label className={`flex items-start gap-2 text-xs cursor-pointer p-3 rounded-lg border ${consent ? (d ? 'border-emerald-700 bg-emerald-900/20 text-emerald-300' : 'border-emerald-300 bg-emerald-50 text-emerald-800') : (d ? 'border-amber-800 bg-amber-900/20 text-amber-300' : 'border-amber-300 bg-amber-50 text-amber-800')}`}>
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-0.5" data-testid="save-lib-consent" />
          <span><ShieldCheck className="w-3.5 h-3.5 inline mr-1" weight="bold" />I confirm I have permission from the owner of this voice to use it. · ខ្ញុំបញ្ជាក់ថាខ្ញុំមានការអនុញ្ញាតពីម្ចាស់សំឡេងនេះ។</span>
        </label>
        <button onClick={save} disabled={saving || !consent} data-testid="save-lib-submit"
          className="w-full py-2.5 text-sm font-semibold rounded-lg flex items-center justify-center gap-2 bg-emerald-600 text-white hover:bg-emerald-700 disabled:opacity-40 disabled:cursor-not-allowed">
          {saving ? <><SpinnerGap className="w-4 h-4 animate-spin" /> Extracting voice…</> : <><Books className="w-4 h-4" /> Save to library</>}
        </button>
      </div>
    </div>
  );
};

const VoiceLibrary = () => {
  const { token, isDark } = useAuth();
  const d = isDark;
  const navigate = useNavigate();
  const [voices, setVoices] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showAdd, setShowAdd] = useState(false);
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("all");
  const [gen, setGen] = useState("all");
  const { playingId, loadingId, toggle } = useLibraryPlayer(token);

  const load = async () => {
    try {
      const r = await axios.get(`${API}/voice-library`, { headers: { Authorization: `Bearer ${token}` } });
      setVoices(r.data.voices || []);
    } catch { toast.error("Could not load the voice library"); }
    finally { setLoading(false); }
  };
  useEffect(() => { load(); }, []);

  const remove = async (v) => {
    if (!window.confirm(`Remove "${v.name}" from the library? Projects already using it keep working.`)) return;
    try {
      await axios.delete(`${API}/voice-library/${v.voice_id}`, { headers: { Authorization: `Bearer ${token}` } });
      setVoices((vs) => vs.filter((x) => x.voice_id !== v.voice_id));
      toast.success("Voice removed");
    } catch (e) { toast.error(e.response?.data?.detail || "Could not remove voice"); }
  };

  const shown = useMemo(() => voices.filter((v) =>
    (cat === "all" || v.category === cat) && (gen === "all" || v.gender === gen) &&
    (!q || `${v.name} ${v.source || ""} ${v.owner_name || ""}`.toLowerCase().includes(q.toLowerCase()))
  ), [voices, cat, gen, q]);

  const chip = (active) => `px-3 py-1.5 text-xs rounded-full border transition-colors whitespace-nowrap ${active ? (d ? 'bg-white text-zinc-950 border-white' : 'bg-zinc-950 text-white border-zinc-950') : (d ? 'border-zinc-700 text-zinc-400 hover:border-zinc-500' : 'border-zinc-200 text-zinc-600 hover:border-zinc-400')}`;

  return (
    <div className={`min-h-screen ${d ? 'bg-zinc-950' : 'bg-gray-50'}`} style={{ fontFamily: "'IBM Plex Sans',sans-serif" }}>
      <header className={`sticky top-0 z-50 backdrop-blur-xl shadow-sm ${d ? 'bg-zinc-950/80 border-b border-zinc-800' : 'bg-white/80 border-b border-zinc-200'}`}>
        <div className="max-w-6xl mx-auto px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button onClick={() => navigate("/dashboard")} className="flex items-center gap-2 transition-opacity hover:opacity-80">
              <img src="/voxidub-logo.png" alt="VoxiDub.AI" className="h-10 w-10 rounded-full object-cover border-2 border-zinc-200" />
              <span className={`text-lg font-bold tracking-tight whitespace-nowrap ${d ? 'text-white' : 'text-zinc-950'}`} style={{ fontFamily: "'Outfit',sans-serif" }}>VoxiDub.AI</span>
            </button>
            <span className={`hidden sm:inline whitespace-nowrap text-[10px] px-2 py-0.5 rounded-full font-medium tracking-wide uppercase ${d ? 'bg-emerald-500/20 text-emerald-400' : 'bg-emerald-100 text-emerald-700'}`}>Voice Library</span>
          </div>
          <div className="flex items-center gap-2">
            <ThemeToggle />
            <button onClick={() => navigate("/dashboard")} data-testid="voices-back-btn" className={`text-xs px-3 py-1.5 rounded-lg transition-colors flex items-center gap-1.5 ${d ? 'bg-zinc-800 text-zinc-300 hover:bg-zinc-700' : 'bg-zinc-100 text-zinc-700 hover:bg-zinc-200'}`}>
              <ArrowLeft className="w-3 h-3" />Dashboard
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-8">
        <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
          <div>
            <h1 className={`text-2xl font-bold tracking-tight ${d ? 'text-white' : 'text-zinc-900'}`} style={{ fontFamily: "'Outfit',sans-serif" }}>Voice Library · បណ្ណាល័យសំឡេង</h1>
            <p className={`text-sm mt-1 ${d ? 'text-zinc-500' : 'text-zinc-500'}`}>Shared VoxCPM2 clone voices — use the same voice for a character across every episode.</p>
          </div>
          {!showAdd && (
            <button onClick={() => setShowAdd(true)} data-testid="add-voice-btn"
              className={`px-5 py-2.5 text-sm font-semibold rounded-lg flex items-center gap-2 ${d ? 'bg-white text-zinc-950 hover:bg-zinc-200' : 'bg-zinc-950 text-white hover:bg-zinc-800'}`}>
              <Plus className="w-4 h-4" weight="bold" /> Add voice
            </button>
          )}
        </div>

        {showAdd && <AddVoicePanel d={d} token={token} onClose={() => setShowAdd(false)}
          onSaved={(v) => { setVoices((vs) => [v, ...vs]); setShowAdd(false); }} />}

        <div className="flex flex-wrap items-center gap-2 mb-5">
          <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full border ${d ? 'border-zinc-700 bg-zinc-900' : 'border-zinc-200 bg-white'}`}>
            <MagnifyingGlass className={`w-3.5 h-3.5 ${d ? 'text-zinc-500' : 'text-zinc-400'}`} />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search voices" data-testid="voice-search"
              className={`bg-transparent outline-none text-xs w-36 ${d ? 'text-white placeholder-zinc-500' : 'text-zinc-900 placeholder-zinc-400'}`} />
          </div>
          {["all", "male", "female"].map((g) => (
            <button key={g} onClick={() => setGen(g)} className={chip(gen === g)} data-testid={`gender-filter-${g}`}>
              {g === "all" ? "All · ទាំងអស់" : g === "male" ? "Male · ប្រុស" : "Female · ស្រី"}
            </button>
          ))}
        </div>
        <div className="flex gap-2 overflow-x-auto pb-2 mb-6">
          <button onClick={() => setCat("all")} className={chip(cat === "all")} data-testid="cat-filter-all">All types</button>
          {Object.entries(VOICE_CATEGORIES).map(([k, v]) => (
            <button key={k} onClick={() => setCat(k)} className={chip(cat === k)} data-testid={`cat-filter-${k}`}>{v}</button>
          ))}
        </div>

        {loading ? (
          <div className="flex justify-center py-20"><SpinnerGap className="w-8 h-8 text-zinc-400 animate-spin" /></div>
        ) : shown.length === 0 ? (
          <div className={`border-2 border-dashed rounded-xl p-16 text-center ${d ? 'border-zinc-800 text-zinc-500' : 'border-zinc-200 text-zinc-400'}`} data-testid="voice-library-empty">
            <MicrophoneStage className="w-12 h-12 mx-auto mb-3" weight="duotone" />
            <p className="text-sm">{voices.length ? "No voices match these filters." : "No voices yet. Add one from a clip, or use \"Save to library\" on an actor in the Editor."}</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4" data-testid="voice-library-grid">
            {shown.map((v) => (
              <div key={v.voice_id} data-testid={`voice-card-${v.voice_id}`}
                className={`p-4 rounded-xl border flex items-center gap-3 ${d ? 'bg-zinc-900/80 border-zinc-800' : 'bg-white border-zinc-200'}`}>
                <button onClick={() => toggle(v.voice_id)} data-testid={`voice-play-${v.voice_id}`}
                  className={`w-11 h-11 shrink-0 rounded-full flex items-center justify-center ${v.gender === 'female' ? 'bg-gradient-to-br from-pink-500 to-rose-600' : v.gender === 'male' ? 'bg-gradient-to-br from-sky-500 to-indigo-600' : 'bg-gradient-to-br from-zinc-500 to-zinc-700'}`}>
                  {loadingId === v.voice_id ? <SpinnerGap className="w-4 h-4 text-white animate-spin" />
                    : playingId === v.voice_id ? <Pause className="w-4 h-4 text-white" weight="fill" /> : <Play className="w-4 h-4 text-white" weight="fill" />}
                </button>
                <div className="min-w-0 flex-1">
                  <div className={`text-sm font-semibold truncate ${d ? 'text-white' : 'text-zinc-900'}`}>{v.name}</div>
                  <div className={`text-[11px] truncate ${d ? 'text-zinc-500' : 'text-zinc-500'}`}>
                    {VOICE_CATEGORIES[v.category] || v.category} · {v.gender === 'female' ? 'ស្រី' : v.gender === 'male' ? 'ប្រុស' : '?'} · {v.duration}s
                  </div>
                  <div className={`text-[10px] truncate ${d ? 'text-zinc-600' : 'text-zinc-400'}`}>
                    by {v.owner_name || '—'}{v.source ? ` · ${v.source}` : ''}
                  </div>
                </div>
                {v.is_owner && (
                  <button onClick={() => remove(v)} data-testid={`voice-delete-${v.voice_id}`} title="Remove"
                    className={`p-2 rounded-md ${d ? 'text-zinc-600 hover:text-red-400 hover:bg-red-900/20' : 'text-zinc-400 hover:text-red-600 hover:bg-red-50'}`}>
                    <Trash className="w-4 h-4" />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </main>
    </div>
  );
};

export default VoiceLibrary;
