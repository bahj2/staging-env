import { useRef, useEffect, useState, useCallback } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import axios from "axios";
import { toast } from "sonner";
import { AnimatePresence, motion } from "framer-motion";
import {
  Upload, Play, Download, User, Plus, CheckCircle, Spinner,
  VideoCamera, SpeakerHigh, Waveform,
  GenderMale, GenderFemale, ArrowLeft, Subtitles, FilmStrip,
  Record, Stop, Eye, ShareNetwork, Link, Copy, Globe,
  MusicNote, FileText, MagnifyingGlass, Scissors,
  ArrowsMerge, PencilSimple, Package, FloppyDisk, ArrowsClockwise
} from "@phosphor-icons/react";
import { useAuth, ThemeToggle } from "./AuthContext";
import { API, GENERATE_TIMEOUT_MS, AUTO_PROCESS_TIMEOUT_MS, PROGRESS_POLL_MS, OUTPUT_LANGUAGES } from "./constants";
import { StepProgress, ProcessingOverlay } from "./EditorWidgets";
import VoicePickerModal from "./VoicePickerModal";
import { SaveToLibraryModal } from "./VoiceLibrary";
import WaveformTimeline from "./WaveformTimeline";
import SegmentPropertiesPanel from "./SegmentPropertiesPanel";

const useProjectId = () => {
  const location = useLocation();
  const parts = location.pathname.split('/');
  return { projectId: parts[parts.length - 1] };
};

// Normalize a segment speed (number OR string) to a 1-decimal string like "1.0"
// so it always matches the <option> values in the per-segment speed dropdown.
const fmtSpeed = (v) => {
  const n = parseFloat(v);
  return Number.isFinite(n) ? n.toFixed(1) : '1.0';
};

const Editor = () => {
  const { token, isDark } = useAuth();
  const d = isDark;
  const navigate = useNavigate();
  const { projectId } = useProjectId();
  const [project, setProject] = useState(null);
  const [segments, setSegments] = useState([]);
  const [actors, setActors] = useState([]);
  const [loading, setLoading] = useState(true);
  const [processingMsg, setProcessingMsg] = useState(null);
  const [progressInfo, setProgressInfo] = useState(null);
  const progressPollRef = useRef(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [burnSubs, setBurnSubs] = useState(false);
  const [bgVolume, setBgVolume] = useState(100);
  const [voiceVolume, setVoiceVolume] = useState(85);
  const [voiceDuck, setVoiceDuck] = useState(true);
  const [studioPolish, setStudioPolish] = useState(true);
  const [extractingBg, setExtractingBg] = useState(false);
  const [bgAudioUrl, setBgAudioUrl] = useState(null);
  const [ttsSpeed, setTtsSpeed] = useState(2);
  const [previewingIdx, setPreviewingIdx] = useState(null);
  const [originalVideoUrl, setOriginalVideoUrl] = useState(null);
  const [compareMode, setCompareMode] = useState(false);
  const [recordingIdx, setRecordingIdx] = useState(null);
  const [recordingActorId, setRecordingActorId] = useState(null);
  const [recordingTime, setRecordingTime] = useState(0);
  const [shareToken, setShareToken] = useState(null);
  const [showShareModal, setShowShareModal] = useState(false);
  const [shareCopied, setShareCopied] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [speakerFilter, setSpeakerFilter] = useState(null);
  const [saveStatus, setSaveStatus] = useState("saved");
  const [selectedSegments, setSelectedSegments] = useState(new Set());
  const [editingTitle, setEditingTitle] = useState(false);
  const [titleInput, setTitleInput] = useState("");
  const [targetLanguage, setTargetLanguage] = useState("km");
  const [ytUrl, setYtUrl] = useState("");
  const [ytLoading, setYtLoading] = useState(null);
  const [voicePickerOpen, setVoicePickerOpen] = useState(false);
  const [saveLibActor, setSaveLibActor] = useState(null);
  const [voicePickerActorId, setVoicePickerActorId] = useState(null);
  const [voicePickerScope, setVoicePickerScope] = useState("actor"); // "actor" | "segment"
  const [voicePickerSegmentIdx, setVoicePickerSegmentIdx] = useState(null);
  // Character-name detection (🎭 Detect character names)
  const [detectingChars, setDetectingChars] = useState(false);
  const [charNameModal, setCharNameModal] = useState(null); // {detections:[{speaker_id, character_name, khmer_name, confidence, reason}]}
  const [charNameEdits, setCharNameEdits] = useState({}); // speaker_id → {character_name, khmer_name}
  // Preview mode: show original Chinese text (vs Khmer translated) + character name prefix
  const [previewOriginal, setPreviewOriginal] = useState(false);
  // Speaker splitting (🔀 Find more characters — splits merged speakers into multiple actors)
  const [splittingSpeakers, setSplittingSpeakers] = useState(false);
  const [splitModal, setSplitModal] = useState(null); // {proposals:[{original_speaker_id, original_label, characters:[...]}]}
  const [splitSelections, setSplitSelections] = useState({}); // original_speaker_id → bool (apply or skip)
  // 🧹 Clean hallucinated junk segments (Whisper repeats like "孔子孔子孔子")
  const [cleaningHallucinations, setCleaningHallucinations] = useState(false);
  // 🔄 Pending KiriTTS resume after JWT expired mid-batch
  // shape: { actorId, failedIndices: number[], doneCount, total }
  const [pendingKiriResume, setPendingKiriResume] = useState(null);
  // ➕ Add character modal
  const [addCharOpen, setAddCharOpen] = useState(false);
  const [newCharForm, setNewCharForm] = useState({ character_name: "", khmer_name: "", gender: "female", age: "" });
  const [addingChar, setAddingChar] = useState(false);
  const submitNewCharacter = async () => {
    if (!newCharForm.character_name.trim()) {
      toast.error("Please enter a character name");
      return;
    }
    setAddingChar(true);
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/add-actor`,
        {
          character_name: newCharForm.character_name.trim(),
          khmer_name: newCharForm.khmer_name.trim() || undefined,
          gender: newCharForm.gender,
          age: newCharForm.age || undefined,
          tts_provider: "edge",
        },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 }
      );
      const newActor = r.data?.actor;
      if (newActor) {
        setActors(prev => [...prev, newActor]);
        toast.success(`✨ Added ${newActor.label}. Tip: select segments → use Voice picker to assign them to this character.`, { duration: 6000 });
      }
      setNewCharForm({ character_name: "", khmer_name: "", gender: "female", age: "" });
      setAddCharOpen(false);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Failed to add character");
    } finally {
      setAddingChar(false);
    }
  };
  // 🗑️ Delete an actor (manually-added or otherwise)
  const deleteActor = async (actorId) => {
    const actor = actors.find(a => a.id === actorId);
    if (!actor) return;
    const segCount = segments.filter(s => s.speaker === actorId).length;
    const msg = segCount > 0
      ? `Delete "${actor.label}"? Its ${segCount} line(s) will be reassigned to another speaker.`
      : `Delete "${actor.label}"?`;
    if (!window.confirm(msg)) return;
    try {
      const r = await axios.delete(`${API}/projects/${projectId}/actors/${actorId}`, {
        headers: { Authorization: `Bearer ${token}` }, timeout: 10000,
      });
      // Reload actors + segments
      const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
      if (proj.data?.actors) setActors(proj.data.actors);
      if (proj.data?.segments) setSegments(proj.data.segments);
      const reassigned = r.data?.reassigned_count || 0;
      toast.success(`🗑️ Deleted ${actor.label}${reassigned > 0 ? ` (${reassigned} line${reassigned===1?'':'s'} moved)` : ''}`);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Failed to delete");
    }
  };
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);
  const recordTimerRef = useRef(null);
  const fileInputRef = useRef(null);
  const audioRef = useRef(null);
  const originalVideoRef = useRef(null);
  const dubbedVideoRef = useRef(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [selectedSegmentIdx, setSelectedSegmentIdx] = useState(null);

  const currentLangVoices = OUTPUT_LANGUAGES[targetLanguage] || OUTPUT_LANGUAGES.km;
  const femaleVoices = currentLangVoices.female;
  const maleVoices = currentLangVoices.male;

  const getCurrentStep = () => {
    if (!project) return 0;
    if (videoUrl) return 5;
    if (audioUrl) return 4;
    if (segments.some(s => s.translated)) return 3;
    if (segments.length > 0) return 2;
    if (project.original_file_path) return 1;
    return 0;
  };

  const loadFile = useCallback(async (path, type) => {
    try {
      // For video files, use a direct URL with ?auth= query param so the
      // <video> element can stream + seek via HTTP Range requests.
      // Fetching as Blob would force a full 100+MB download into RAM and
      // block the UI. Audio is small enough that blob is fine.
      if (type === 'video' || type === 'original') {
        const directUrl = `${API}/files/${path}?auth=${encodeURIComponent(token)}`;
        if (type === 'video') setVideoUrl(directUrl);
        else setOriginalVideoUrl(directUrl);
        return;
      }
      const r = await axios.get(`${API}/files/${path}`, { headers: { Authorization: `Bearer ${token}` }, responseType: 'blob' });
      const url = URL.createObjectURL(r.data);
      if (type === 'audio') setAudioUrl(url);
    } catch (e) { console.warn(`Load ${type} failed:`, e.message); }
  }, [token]);

  const fetchProject = useCallback(async () => {
    try {
      const r = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
      setProject(r.data);
      if (r.data.segments) setSegments(r.data.segments);
      if (r.data.actors) setActors(r.data.actors);
      if (r.data.target_language) setTargetLanguage(r.data.target_language);
      if (r.data.dubbed_audio_path) loadFile(r.data.dubbed_audio_path, 'audio');
      if (r.data.dubbed_video_path) loadFile(r.data.dubbed_video_path, 'video');
      if (r.data.original_file_path && r.data.file_type === 'video') loadFile(r.data.original_file_path, 'original');
      if (r.data.share_token) setShareToken(r.data.share_token);
    } catch { toast.error("Failed to load project"); navigate("/dashboard"); }
    finally { setLoading(false); }
  }, [projectId, token, navigate, loadFile]);

  useEffect(() => { fetchProject(); }, [fetchProject]);

  // 🛡️ Global 404 guard — when the project no longer exists (deleted, expired, etc.)
  // ANY axios call to /api/projects/{id} returns 404. We intercept once here and
  // redirect to the dashboard so the user isn't stuck staring at error toasts.
  useEffect(() => {
    const interceptorId = axios.interceptors.response.use(
      (r) => r,
      (err) => {
        const status = err?.response?.status;
        const url = err?.config?.url || "";
        if (status === 404 && url.includes(`/projects/${projectId}`)) {
          toast.error("This project no longer exists. Returning to Dashboard…", {
            id: "project-deleted",
            duration: 3000,
          });
          setTimeout(() => { window.location.href = "/dashboard"; }, 2500);
        }
        return Promise.reject(err);
      }
    );
    return () => { axios.interceptors.response.eject(interceptorId); };
  }, [projectId]);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0]; if (!file) return;
    setProcessingMsg("Uploading video...");
    try {
      const fd = new FormData(); fd.append('file', file);
      const r = await axios.post(`${API}/projects/${projectId}/upload`, fd, { headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'multipart/form-data' } });
      setProject(r.data); toast.success("Video uploaded!");
    } catch { toast.error("Upload failed"); }
    finally { setProcessingMsg(null); }
  };

  // Speaker count hint for pyannote diarization (0 = auto-detect). Saved on the
  // project and used by the next Transcribe / Auto Process run.
  const saveNumSpeakers = async (n) => {
    const val = parseInt(n, 10) || 0;
    setProject(p => (p ? { ...p, num_speakers: val } : p));
    try {
      await axios.patch(`${API}/projects/${projectId}`, { num_speakers: val }, { headers: { Authorization: `Bearer ${token}` } });
      toast.success(val ? `Speakers set to ${val}` : "Speakers: auto-detect");
    } catch { toast.error("Could not save speaker count"); }
  };

  const transcribe = async () => {
    setProcessingMsg("Detecting speakers & extracting text...");
    try {
      const r = await axios.post(`${API}/projects/${projectId}/transcribe-segments`, {}, { headers: { Authorization: `Bearer ${token}` }, timeout: 900000 });
      setProject(r.data); setSegments(r.data.segments || []); setActors(r.data.actors || []);
      toast.success("Speakers detected!");
      sendNotification("VoxiDub", "Speaker detection complete!");
    } catch (e) { toast.error(e.response?.data?.detail || "Detection failed"); }
    finally { setProcessingMsg(null); }
  };

  const translate = async () => {
    const langName = OUTPUT_LANGUAGES[targetLanguage]?.name || "Khmer";
    setProcessingMsg(`Translating to ${langName}...`);
    startProgressPoll();
    try {
      const r = await axios.post(`${API}/projects/${projectId}/translate-segments?target_language=${targetLanguage}`, {}, { headers: { Authorization: `Bearer ${token}` }, timeout: 900000 });
      setProject(r.data); setSegments(r.data.segments || []);
      toast.success(`Translation to ${langName} complete!`);
      sendNotification("VoxiDub", `Translation to ${langName} complete!`);
    } catch { toast.error("Translation failed"); }
    finally { setProcessingMsg(null); stopProgressPoll(); }
  };

  const extractBackground = async () => {
    setExtractingBg(true);
    startProgressPoll();
    try {
      const r = await axios.post(`${API}/projects/${projectId}/extract-background`, {}, {
        headers: { Authorization: `Bearer ${token}` },
        timeout: 30000,
      });
      // Check if response is JSON (async processing) or blob (direct file)
      if (r.data?.status === "processing") {
        toast.info("Removing human voice with AI... Please wait.");
        setProcessingMsg("Extracting background audio (removing voice)...");
        // Poll until bg_audio is ready
        for (let i = 0; i < 300; i++) {
          await new Promise(res => setTimeout(res, 3000));
          try {
            const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
            if (proj.data.bg_audio_path) {
              // Download the bg audio
              const bgResp = await axios.get(`${API}/projects/${projectId}/bg-audio`, {
                headers: { Authorization: `Bearer ${token}` },
                responseType: 'blob',
              });
              const url = URL.createObjectURL(bgResp.data);
              setBgAudioUrl(url);
              toast.success("Background audio extracted! Voice removed.");
              break;
            }
            // Check queue status for error
            const qs = await axios.get(`${API}/projects/${projectId}/queue-status`, { headers: { Authorization: `Bearer ${token}` } });
            setProgressInfo(qs.data);
            if (qs.data?.queue_status === "error") {
              toast.error("Extraction failed");
              break;
            }
          } catch (err) { console.warn("Poll error:", err.message); }
        }
        setProcessingMsg(null);
      } else if (r.data instanceof Blob || r.headers?.['content-type']?.includes('audio')) {
        const url = URL.createObjectURL(r.data);
        setBgAudioUrl(url);
        toast.success("Background audio extracted! Voice removed.");
      }
    } catch (e) { toast.error(e.response?.data?.detail || "Extraction failed"); }
    finally { setExtractingBg(false); stopProgressPoll(); }
  };

  const generateAudio = async (forceRegen = false) => {
    setProcessingMsg("Generating voices...");
    startProgressPoll();
    // Poll helper — reused by both sync-ack path and timeout fallback
    const pollUntilAudioReady = async () => {
      for (let i = 0; i < 600; i++) { // up to 30 min (600 * 3s)
        await new Promise(res => setTimeout(res, 3000));
        try {
          const proj = await axios.get(`${API}/projects/${projectId}`, {
            headers: { Authorization: `Bearer ${token}` }, timeout: 15000
          });
          if (proj.data?.status === "error") { toast.error("Audio generation failed on server"); return false; }
          if (proj.data?.status === "audio_ready" || proj.data?.status === "completed" || proj.data?.dubbed_audio_path) {
            setProject(proj.data);
            if (proj.data.segments) setSegments(proj.data.segments);
            if (proj.data.actors) setActors(proj.data.actors);
            if (proj.data.dubbed_audio_path) loadFile(proj.data.dubbed_audio_path, 'audio');
            toast.success("Audio generated!");
            sendNotification("VoxiDub", "Audio generation complete!");
            return true;
          }
          // Also update live queue/progress banner
          try {
            const status = await axios.get(`${API}/projects/${projectId}/queue-status`, { headers: { Authorization: `Bearer ${token}` }, timeout: 8000 });
            setProgressInfo(status.data);
          } catch { /* non-fatal */ }
        } catch (err) { console.warn("Poll error:", err.message); }
      }
      toast.error("Audio generation timed out. Please refresh to see the result.");
      return false;
    };
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/generate-audio-segments?speed=${ttsSpeed}&bg_volume=${bgVolume}&voice_volume=${voiceVolume}&voice_duck=${voiceDuck}&studio_polish=${studioPolish}&force_regen=${forceRegen}`,
        {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 900000 }
      );
      if (r.data.status === "processing") {
        // Async background mode — poll for completion
        toast.info(r.data.message || "Processing in background...");
        await pollUntilAudioReady();
        return;
      }
      // Sync success path
      setProject(r.data);
      if (r.data.dubbed_audio_path) loadFile(r.data.dubbed_audio_path, 'audio');
      toast.success("Audio generated!");
      sendNotification("VoxiDub", "Khmer audio generation complete!");
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || "";
      const status = e.response?.status;
      // Project deleted (404)? Auto-redirect to dashboard.
      if (status === 404) {
        toast.error("This project was deleted. Redirecting to Dashboard…", { duration: 4000 });
        setTimeout(() => { window.location.href = "/dashboard"; }, 2500);
        return;
      }
      // Network/ingress timeout OR 502/503/504? Backend likely still working — poll
      // for the result instead of misleading the user with "Audio generation failed".
      const isTransient = e.code === "ECONNABORTED" || e.code === "ERR_NETWORK"
        || /timeout|network error|ECONNRESET/i.test(String(msg))
        || status === 502 || status === 503 || status === 504;
      if (isTransient) {
        toast.info(`Still processing (ingress ${status || "timeout"}) — polling for result…`, { duration: 3000 });
        await pollUntilAudioReady();
      } else {
        toast.error("Audio generation failed: " + msg);
      }
    }
    finally { setProcessingMsg(null); stopProgressPoll(); }
  };

  // Auto-Sync Timing: ask the backend to measure each translated line's natural
  // length and write the per-segment speed slider so the dub fits its time slot.
  // Non-destructive — the user reviews/tweaks the sliders, then Generate Audio.
  const autoSyncTiming = async () => {
    if (!segments.some(s => s.translated)) {
      toast.error("Translate the segments first, then run Auto-Sync.");
      return;
    }
    setProcessingMsg("Auto-syncing timing… (measuring each line)");
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/auto-sync-timing`,
        {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 }
      );
      if (r.data?.segments) setSegments(r.data.segments);
      const sped = r.data?.sped_up ?? 0;
      const total = r.data?.total_segments ?? 0;
      toast.success(
        sped > 0
          ? `Timing synced — sped up ${sped}/${total} line${sped === 1 ? "" : "s"} to fit. Review the speed sliders, then Generate Audio.`
          : `Timing checked — all ${total} line${total === 1 ? "" : "s"} already fit their slots.`,
        { duration: 5000 }
      );
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || "";
      const status = e.response?.status;
      if (status === 404) {
        toast.error("This project was not found.");
      } else if (e.code === "ECONNABORTED") {
        toast.error("Auto-Sync timed out — try again, or use fewer/shorter segments.");
      } else {
        toast.error("Auto-Sync failed: " + msg);
      }
    } finally {
      setProcessingMsg(null);
    }
  };

  // One-click "Upgrade & Generate with my Clone" flow:
  //   1. User uploads reference audio via VoxCPM2 in Voice Picker
  //   2. Assign VoxCPM2 clone to all actors
  //   3. Trigger Generate Audio (background)
  //   4. After audio completes → auto-trigger Generate Video
  const generateWithMyClone = async () => {
    if (!actors.length) { toast.error("No actors detected yet"); return; }

    // Check if any actor already has VoxCPM2 reference
    const hasVoxRef = actors.some(a => a.voxcpm_reference_audio);
    if (!hasVoxRef) {
      toast.error("Upload reference audio first: open Voice Picker → VoxCPM2 → Upload reference audio (3-10s)", { duration: 5000 });
      return;
    }

    // Use the first actor's reference for all actors
    const refAudio = actors.find(a => a.voxcpm_reference_audio)?.voxcpm_reference_audio;
    const refInstruction = actors.find(a => a.voxcpm_instruction)?.voxcpm_instruction || "";

    let assigned = 0;
    const updated = actors.map(actor => {
      assigned++;
      return {
        ...actor,
        tts_provider: "voxcpm",
        voxcpm_reference_audio: refAudio,
        voxcpm_instruction: refInstruction,
        voxcpm_cfg: 2.0,
        kiri_clone_id: null,
        kiri_clone_jwt: null,
        kiri_voice: null,
      };
    });

    const changedActorIds = new Set(
      updated
        .filter((a, i) => a.tts_provider !== actors[i].tts_provider || a.voxcpm_reference_audio !== actors[i].voxcpm_reference_audio)
        .map(a => a.id)
    );
    const clearedSegments = segments.map(s => (
      changedActorIds.has(s.speaker) && !s.voice_override && !s.custom_audio
        ? { ...s, audio_path: null }
        : s
    ));
    setSegments(clearedSegments);

    setActors(updated);
    const savedOk = await savePatch({ actors: updated, segments: clearedSegments });
    if (!savedOk) { toast.error("Couldn't save — try again"); return; }
    toast.success(`🎤 VoxCPM2 clone assigned to ${assigned} actors → generating audio…`, { duration: 3000 });

    await generateAudio();

    if (project?.file_type === "video") {
      await new Promise(res => setTimeout(res, 800));
      try {
        await generateVideo();
        toast.success("🎬 Video ready with VoxCPM2 clone voice!", { duration: 4000 });
      } catch (e) {
        toast.error(`Video step failed: ${e.message || "see console"}`);
      }
    }
  };

  /**
   * One-tap "Combine Clone + BG Music + Video" — orchestrates the whole flow
   * with a SINGLE persistent progress overlay so the user always sees what's
   * happening (instead of just a tiny toast that disappears).
   *
   * Flow:
   *   1. Save any pending segment edits
   *   2. If audio mix is already running on the server → just join its poll
   *      (no double-trigger). Otherwise, trigger smart audio mix.
   *   3. Once audio is mixed clean (audio_mix_dirty=false), kick off video render
   *   4. Poll until dubbed_video_path appears, then auto-load it into the player
   *      and scroll into view.
   */
  const combineCloneBgVideo = async () => {
    if (project?.file_type !== 'video') {
      toast.error("This project doesn't have a video to combine.");
      return;
    }
    if (processingMsg) {
      toast.info("Already processing — please wait…");
      return;
    }
    setProcessingMsg("Step 1/3 — Mixing cloned voices + background music…");
    startProgressPoll();

    try {
      // ---- STEP 1: ensure audio is mixed clean ----
      let proj;
      try {
        const r = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 });
        proj = r.data;
      } catch (e) {
        toast.error("Couldn't load project — try again.");
        return;
      }

      const needsAudioMix = proj?.audio_mix_dirty || !proj?.dubbed_audio_path;
      const alreadyRunning = proj?.status === "generating_audio";

      if (alreadyRunning) {
        setProcessingMsg("Step 1/3 — Audio mix already in progress — waiting…");
      } else if (needsAudioMix) {
        // Kick off audio mix in background; we'll poll below
        try {
          await axios.post(
            `${API}/projects/${projectId}/generate-audio-segments?speed=${ttsSpeed}&bg_volume=${bgVolume}&voice_volume=${voiceVolume}&voice_duck=${voiceDuck}&studio_polish=${studioPolish}&force_regen=false`,
            {},
            { headers: { Authorization: `Bearer ${token}` }, timeout: 60000 }
          );
        } catch (e) {
          // Likely ingress timeout — backend probably still started the bg task
          const status = e.response?.status;
          if (status && ![502, 503, 504].includes(status) && e.code !== "ECONNABORTED") {
            toast.error(`Couldn't start audio mix: ${e.response?.data?.detail || e.message}`);
            return;
          }
        }
      }

      // Poll until audio is mixed cleanly (or use existing mix if it was already clean)
      if (needsAudioMix || alreadyRunning) {
        let mixed = false;
        for (let i = 0; i < 600; i++) { // up to 30 min
          await new Promise(r => setTimeout(r, 3000));
          try {
            const cur = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 });
            if (cur.data?.status === "error") {
              toast.error("Audio mix failed on server.");
              return;
            }
            if (cur.data?.dubbed_audio_path && cur.data?.audio_mix_dirty === false) {
              setProject(cur.data);
              if (cur.data.segments) setSegments(cur.data.segments);
              if (cur.data.dubbed_audio_path) loadFile(cur.data.dubbed_audio_path, 'audio');
              mixed = true;
              break;
            }
            try {
              const status = await axios.get(`${API}/projects/${projectId}/queue-status`, { headers: { Authorization: `Bearer ${token}` }, timeout: 8000 });
              setProgressInfo(status.data);
            } catch { /* non-fatal */ }
          } catch { /* keep polling */ }
        }
        if (!mixed) {
          toast.error("Audio mix is taking too long. Please try again in a moment.");
          return;
        }
      } else {
        // Already had a clean mix — just make sure it's loaded
        if (proj.dubbed_audio_path) loadFile(proj.dubbed_audio_path, 'audio');
      }

      // ---- STEP 2: render the dubbed video ----
      setProcessingMsg(burnSubs ? "Step 2/3 — Rendering video with Khmer subtitles…" : "Step 2/3 — Rendering dubbed video…");

      try {
        await axios.post(
          `${API}/projects/${projectId}/generate-video?burn_subtitles=${burnSubs}`,
          {},
          { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 }
        );
      } catch (e) {
        const status = e.response?.status;
        const isTransient = e.code === "ECONNABORTED"
          || [502, 503, 504].includes(status)
          || /timeout|network error|ECONNRESET/i.test(String(e.message || ""));
        if (!isTransient) {
          toast.error(`Video render failed: ${e.response?.data?.detail || e.message}`);
          return;
        }
        // ingress hung up — backend almost certainly still rendering, fall through to poll
      }

      // ---- STEP 3: poll for video output ----
      setProcessingMsg("Step 3/3 — Finalizing video…");
      let rendered = false;
      const intervals = [1500, 1500, 2000, 2000, 3000, 3000, 5000];
      for (let i = 0; i < 200; i++) {
        await new Promise(res => setTimeout(res, intervals[Math.min(i, intervals.length - 1)]));
        try {
          const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 15000 });
          if (p.data?.status === "error") {
            toast.error("Video generation failed on server.");
            return;
          }
          if (p.data?.dubbed_video_path) {
            setProject(p.data);
            loadFile(p.data.dubbed_video_path, 'video');
            rendered = true;
            break;
          }
        } catch { /* keep polling */ }
      }

      if (rendered) {
        toast.success("🎬 Done! Cloned voice + background music combined.", { duration: 5000 });
        sendNotification("VoxiDub", "Your combined video is ready!");
        // Auto-scroll the dubbed video into view so the user immediately sees it
        setTimeout(() => {
          try {
            dubbedVideoRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
            dubbedVideoRef.current?.play?.().catch(() => {});
          } catch {}
        }, 500);
      } else {
        toast.error("Video render timed out — please refresh in a moment.");
      }
    } finally {
      setProcessingMsg(null);
      stopProgressPoll();
    }
  };

  const generateVideo = async () => {
    // If any segment has been edited/regenerated since the last audio mix,
    // automatically re-mix audio first so the edits make it into the video.
    // Without this, a fresh single-segment regen wouldn't show up in the video.
    try {
      const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 });
      // If audio gen is already in flight from another tab/click, just join its progress
      if (proj.data?.status === "generating_audio") {
        toast.info("Audio re-mix already running — waiting for it to finish…", { duration: 4000 });
        // Wait for dirty=false (true completion signal) up to 15 min
        let ready = false;
        for (let i = 0; i < 300; i++) {
          await new Promise(r => setTimeout(r, 3000));
          try {
            const cur = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 });
            if (cur.data?.status === "error") { toast.error("Audio re-mix failed on server"); return; }
            if (cur.data?.audio_mix_dirty === false && cur.data?.dubbed_audio_path) { ready = true; break; }
          } catch { /* keep polling */ }
        }
        if (!ready) { toast.error("Audio re-mix is taking too long. Try again in a moment."); return; }
      } else if (proj.data?.audio_mix_dirty) {
        toast.info("Segments changed — re-mixing audio first…", { duration: 3000 });
        await generateAudio();
        // Re-confirm that the mix actually completed cleanly before continuing
        const proj2 = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 10000 });
        if (proj2.data?.status === "error") {
          toast.error("Audio re-mix failed on server — cannot continue to video");
          return;
        }
        // dirty still true means generateAudio's poll loop exited early without success
        if (proj2.data?.audio_mix_dirty) {
          toast.error("Audio re-mix did not complete. Click Generate Video again to retry.");
          return;
        }
      }
    } catch (err) {
      console.warn("Stale-mix check failed:", err.message);
    }

    setProcessingMsg(burnSubs ? "Generating video with Khmer subtitles..." : "Generating dubbed video...");
    // Background video polling helper — kicks in both on successful ack AND on client timeout/502.
    const pollForVideo = async () => {
      // Faster initial polls (1.5s) to catch quick completions, slower later
      const intervals = [1500, 1500, 2000, 2000, 3000, 3000, 5000];
      for (let i = 0; i < 200; i++) { // up to ~10 min
        await new Promise(res => setTimeout(res, intervals[Math.min(i, intervals.length - 1)]));
        try {
          const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` }, timeout: 15000 });
          if (p.data?.status === "error") throw new Error("Video generation failed on server");
          if (p.data?.dubbed_video_path) {
            setProject(p.data);
            loadFile(p.data.dubbed_video_path, 'video');
            setProcessingMsg(null);  // Dismiss modal IMMEDIATELY
            toast.success("Video ready!");
            sendNotification("VoxiDub", "Your dubbed video is ready!");
            return true;
          }
        } catch (e) {
          console.warn("poll error:", e.message);
        }
      }
      toast.error("Video generation timed out. Please refresh the page to see the result.");
      return false;
    };
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/generate-video?burn_subtitles=${burnSubs}`, {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 } // 2min ack timeout
      );
      if (r.data?.status === "processing") {
        await pollForVideo();
      } else {
        // Legacy sync response
        setProject(r.data);
        if (r.data.dubbed_video_path) loadFile(r.data.dubbed_video_path, 'video');
        toast.success("Video ready!");
        sendNotification("VoxiDub", "Your dubbed video is ready!");
      }
    } catch (e) {
      // Network/ingress timeout OR 502/503/504? The backend may have still started
      // the bg task — fall back to polling so the user isn't abandoned mid-generation.
      const msg = e.response?.data?.detail || e.message || "";
      const status = e.response?.status;
      // Project deleted (404)? Auto-redirect to dashboard instead of confusing the user.
      if (status === 404) {
        toast.error("This project was deleted. Redirecting to Dashboard…", { duration: 4000 });
        setTimeout(() => { window.location.href = "/dashboard"; }, 2500);
        return;
      }
      const isTransient = e.code === "ECONNABORTED"
        || /timeout|network error|ECONNRESET/i.test(String(msg))
        || status === 502 || status === 503 || status === 504;
      if (isTransient) {
        toast.info(`Still starting video generation (ingress ${status || "timeout"})… polling for result`);
        await pollForVideo();
      } else {
        toast.error(`Video generation failed (${status || "?"}): ${String(msg).slice(0, 120)}`);
      }
    }
    finally { setProcessingMsg(null); }
  };

  const updateActor = async (actorId, field, value) => {
    let updated = actors.map(a => a.id === actorId ? { ...a, [field]: value } : a);
    let updatedSegs = segments;
    if (field === 'gender') {
      const newVoice = value === 'male' ? 'mms_khmer' : 'mms_khmer_f';
      updated = updated.map(a => a.id === actorId ? { ...a, voice: newVoice } : a);
      updatedSegs = segments.map(s => s.speaker === actorId ? { ...s, gender: value, voice: newVoice } : s);
    } else if (field === 'voice') {
      updatedSegs = segments.map(s => s.speaker === actorId ? { ...s, voice: value } : s);
    }
    setActors(updated); setSegments(updatedSegs);
    try { await axios.patch(`${API}/projects/${projectId}`, { actors: updated, segments: updatedSegs }, { headers: { Authorization: `Bearer ${token}` } }); } catch (err) { console.warn("Actor update save failed:", err.message); }
  };

  const uploadActorVoice = async (actorId, file) => {
    const fd = new FormData(); fd.append('file', file); fd.append('actor_id', actorId);
    try {
      const r = await axios.post(`${API}/projects/${projectId}/upload-actor-voice`, fd, { headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'multipart/form-data' } });
      setActors(actors.map(a => a.id === actorId ? { ...a, custom_voice: r.data.voice_path } : a));
      setSegments(segments.map(s => s.speaker === actorId ? { ...s, custom_audio: r.data.voice_path } : s));
      toast.success("Voice uploaded!");
    } catch { toast.error("Upload failed"); }
  };

  const removeActorVoice = (actorId) => {
    const updated = actors.map(a => a.id === actorId ? { ...a, custom_voice: null } : a);
    const updatedSegs = segments.map(s => s.speaker === actorId ? { ...s, custom_audio: null } : s);
    setActors(updated); setSegments(updatedSegs);
    axios.patch(`${API}/projects/${projectId}`, { actors: updated, segments: updatedSegs }, { headers: { Authorization: `Bearer ${token}` } }).catch(() => {});
  };

  const extractYoutubeVoice = async (actorId) => {
    if (!ytUrl.trim()) { toast.error("Paste YouTube URL first"); return; }
    setYtLoading(actorId);
    try {
      const r = await axios.post(`${API}/projects/${projectId}/youtube-voice`,
        { url: ytUrl.trim(), actor_id: actorId },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 });
      setActors(actors.map(a => a.id === actorId ? { ...a, custom_voice: r.data.path } : a));
      toast.success(`Voice from "${r.data.title}" added!`);
      setYtUrl("");
    } catch (e) { toast.error(e.response?.data?.detail || "YouTube download failed"); }
    finally { setYtLoading(null); }
  };

  // Automatically match available voices (Kiri clones + Gemini) to actors by gender.
  // Preference order per actor: 1) Kiri clone of same gender  2) Gemini voice of same gender
  // If only 1 clone for the dominant gender, it's assigned to the FIRST actor of that gender.
  const autoMatchVoices = async () => {
    if (actors.length === 0) { toast.error("No actors detected yet"); return; }
    // Pull cached Kiri session from localStorage (set by voice picker)
    let kiriSession = null;
    try {
      const raw = localStorage.getItem("voxidub_kiri_session");
      kiriSession = raw ? JSON.parse(raw) : null;
    } catch { kiriSession = null; }

    // Fetch Gemini voice list as fallback pool
    let geminiVoices = [];
    try {
      const g = await axios.get(`${API}/gemini-voices`);
      geminiVoices = g.data?.voices || [];
    } catch { /* noop */ }

    const cloneMales = (kiriSession?.clones || []).filter(c => (c.gender || "MALE") === "MALE");
    const cloneFemales = (kiriSession?.clones || []).filter(c => (c.gender || "MALE") === "FEMALE");
    const gemMales = geminiVoices.filter(v => v.gender === "MALE");
    const gemFemales = geminiVoices.filter(v => v.gender === "FEMALE");

    if (cloneMales.length + cloneFemales.length + gemMales.length + gemFemales.length === 0) {
      toast.error("No voices available. Check voice settings.");
      return;
    }

    // Walk actors; for each, pick next matching voice from clone pool first, then Gemini
    let cmIdx = 0, cfIdx = 0, gmIdx = 0, gfIdx = 0;
    const updated = actors.map(actor => {
      const isMale = (actor.gender || "").toLowerCase() === "male";
      let patch = null, label = "";
      if (isMale) {
        if (cmIdx < cloneMales.length) {
          const c = cloneMales[cmIdx++];
          patch = { tts_provider: "kiri", kiri_voice: null, kiri_voice_display: c.name, kiri_clone_id: c.id, kiri_clone_jwt: kiriSession.jwt, gemini_voice: null, gcloud_voice: null };
          label = `${actor.id} → 🎤 Kiri Clone "${c.name}"`;
        } else if (gmIdx < gemMales.length) {
          const g = gemMales[gmIdx++];
          const display = g.khmer_name ? `${g.khmer_name} · ${g.name}` : g.name;
          patch = { tts_provider: "gemini", gemini_voice: g.name, gemini_voice_display: display, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null, gcloud_voice: null };
          label = `${actor.id} → 🟣 Gemini "${display}"`;
        }
      } else {
        if (cfIdx < cloneFemales.length) {
          const c = cloneFemales[cfIdx++];
          patch = { tts_provider: "kiri", kiri_voice: null, kiri_voice_display: c.name, kiri_clone_id: c.id, kiri_clone_jwt: kiriSession.jwt, gemini_voice: null, gcloud_voice: null };
          label = `${actor.id} → 🎤 Kiri Clone "${c.name}"`;
        } else if (gfIdx < gemFemales.length) {
          const g = gemFemales[gfIdx++];
          const display = g.khmer_name ? `${g.khmer_name} · ${g.name}` : g.name;
          patch = { tts_provider: "gemini", gemini_voice: g.name, gemini_voice_display: display, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null, gcloud_voice: null };
          label = `${actor.id} → 🟣 Gemini "${display}"`;
        }
      }
      if (patch) console.log("Auto-match:", label);
      return patch ? { ...actor, ...patch } : actor;
    });

    // Clear cached audio for segments belonging to actors whose voice actually changed
    const changedIds = new Set(
      updated
        .filter((a, i) => a.tts_provider !== actors[i].tts_provider
                     || a.gemini_voice !== actors[i].gemini_voice
                     || a.kiri_clone_id !== actors[i].kiri_clone_id
                     || a.voice !== actors[i].voice)
        .map(a => a.id)
    );
    const clearedSegs = segments.map(s => (
      changedIds.has(s.speaker) && !s.voice_override && !s.custom_audio
        ? { ...s, audio_path: null }
        : s
    ));
    setSegments(clearedSegs);
    setActors(updated);
    const ok = await savePatch({ actors: updated, segments: clearedSegs });
    const assigned = changedIds.size;
    if (ok) {
      toast.success(`🤖 Auto-matched ${assigned}/${actors.length} actors by gender`);
    }
  };

  // 🎤 Batch regenerate ALL lines for one actor — respects the actor's
  // current voice (Kiri clone, Gemini, Edge). Uses concurrency=3 so Kiri
  // doesn't rate-limit us. Tracks failures + offers one retry.
  const [batchRegenActorId, setBatchRegenActorId] = useState(null);
  const [batchRegenProgress, setBatchRegenProgress] = useState(null);

  // Async regenerate helper: starts a background job on the server (avoiding the
  // 60-second K8s ingress timeout that breaks slow VoxCPM Khmer cloning ~60–120 s)
  // and polls /regenerate-job/{job_id} until completion. Returns an axios-shaped
  // {data, headers} object on success or throws an axios-shaped error on failure.
  // ms_total is the absolute hard timeout (default 10 min).
  const regenerateSegmentViaJob = async (idx, opts = {}) => {
    const { speed = 0, raw = false, ms_total = 600000, poll_interval = 2500 } = opts;
    const qs = `?speed=${encodeURIComponent(speed)}${raw ? "&raw=true" : ""}`;
    // Step 1: kick off the background job
    const start = await axios.post(
      `${API}/projects/${projectId}/regenerate-segment-async/${idx}${qs}`,
      null,
      { headers: { Authorization: `Bearer ${token}` }, timeout: 30000 }
    );
    const jobId = start.data?.job_id;
    if (!jobId) throw new Error("No job_id returned from regenerate-segment-async");
    const t0 = Date.now();
    // Step 2: poll. Each individual poll has a short timeout so we recover fast
    // from transient proxy hiccups; the OUTER loop gives us up to ms_total.
    while (Date.now() - t0 < ms_total) {
      try {
        const r = await axios.get(`${API}/regenerate-job/${jobId}`, {
          headers: { Authorization: `Bearer ${token}` },
          responseType: "blob",
          timeout: 30000,
          validateStatus: () => true, // we'll inspect status manually
        });
        const ct = (r.headers?.["content-type"] || "").toLowerCase();
        if (r.status === 200 && ct.startsWith("audio/")) {
          // Done — audio returned
          return r;
        }
        if (r.status === 200 && (ct.includes("application/json") || ct.includes("text/"))) {
          // Still in progress — read JSON body and wait
          let stillRunning = false;
          try {
            const text = await r.data.text();
            const parsed = JSON.parse(text);
            stillRunning = parsed?.status === "in_progress";
          } catch { /* ignore */ }
          if (!stillRunning) break; // odd response — bail out of loop
        } else if (r.status >= 400) {
          // Failure — synthesize an axios-like error so callers see proper status/detail
          const err = new Error(`Regenerate job failed (${r.status})`);
          err.response = { status: r.status, data: r.data, headers: r.headers };
          throw err;
        }
      } catch (e) {
        if (e.response) throw e; // real failure
        // network blip → keep polling
      }
      await new Promise(res => setTimeout(res, poll_interval));
    }
    const err = new Error("Regenerate job did not finish in time");
    err.response = { status: 504, data: { detail: "Job timed out client-side" } };
    throw err;
  };

  const batchRegenAllForActor = async (actorId, retryIndices = null) => {
    if (batchRegenActorId) { toast.error("Another batch regen is running"); return; }
    const actor = actors.find(a => a.id === actorId);
    if (!actor) { toast.error("Actor not found"); return; }
    const pool = retryIndices
      ? retryIndices.filter(i => segments[i]?.speaker === actorId)
      : segments.map((s, i) => s.speaker === actorId ? i : null).filter(i => i !== null);
    if (!pool.length) { toast.info(`No lines found for ${actor.label || actor.id}`); return; }
    setBatchRegenActorId(actorId);
    setBatchRegenProgress({ done: 0, total: pool.length, actorLabel: actor.label || actor.id });

    const CONCURRENCY = 3;
    const failures = [];
    let doneCount = 0;
    let firstFailureDetail = null;
    let kiriJwtDead = false;

    const runOne = async (idx) => {
      if (kiriJwtDead) { failures.push(idx); return; }
      try {
        await regenerateSegmentViaJob(idx, { ms_total: 720000 });
        doneCount++;
        setBatchRegenProgress({ done: doneCount, total: pool.length, actorLabel: actor.label || actor.id });
      } catch (e) {
        failures.push(idx);
        if (!firstFailureDetail) {
          let detail = e.message || "unknown";
          if (e.response?.data instanceof Blob) {
            try { const t = await e.response.data.text(); const p = JSON.parse(t); detail = p?.detail || t.slice(0, 160); } catch { /* ignore */ }
          } else {
            detail = e.response?.data?.detail || detail;
          }
          firstFailureDetail = String(detail);
          if (/jwt.*expired|Kiri clone failed|Could not validate credentials/i.test(firstFailureDetail)) {
            kiriJwtDead = true;
          }
        }
      }
    };

    for (let i = 0; i < pool.length; i += CONCURRENCY) {
      const chunk = pool.slice(i, i + CONCURRENCY);
      await Promise.all(chunk.map(runOne));
      if (kiriJwtDead) break;
    }

    try {
      const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
      if (p.data?.segments) setSegments(p.data.segments);
    } catch { /* noop */ }

    setBatchRegenActorId(null);
    setBatchRegenProgress(null);

    if (kiriJwtDead) {
      // Save pending state so we can auto-resume after user re-connects KiriTTS
      setPendingKiriResume({
        actorId,
        failedIndices: failures.slice(),
        doneCount,
        total: pool.length,
        actorLabel: actor.label || actor.id,
      });
      toast.error(
        (t) => (
          <div className="flex items-center gap-2 flex-wrap" data-testid="kiri-jwt-expired-toast">
            <span>🔐 Kiri JWT expired — done {doneCount}/{pool.length}.</span>
            <button data-testid="kiri-reconnect-btn"
              onClick={() => {
                toast.dismiss(t.id);
                // Open VoicePicker for this actor so user can re-connect KiriTTS
                setVoicePickerActorId(actorId);
                setVoicePickerScope("actor");
                setVoicePickerOpen(true);
              }}
              className="px-2 py-0.5 bg-cyan-600 text-white rounded text-[10px] font-bold hover:bg-cyan-700">Re-connect KiriTTS</button>
          </div>
        ),
        { duration: 12000 }
      );
      return;
    }
    if (failures.length === 0) {
      toast.success(`🎤 ${actor.label || actor.id}: all ${doneCount} lines regenerated ✓`);
    } else {
      const retryFailures = () => batchRegenAllForActor(actorId, failures);
      toast.error(
        (t) => (
          <div className="flex items-center gap-2">
            <span>⚠ {doneCount}/{pool.length} done, {failures.length} failed{firstFailureDetail ? ` (${firstFailureDetail.slice(0, 80)})` : ''}</span>
            <button data-testid="batch-regen-retry-btn"
              onClick={() => { toast.dismiss(t.id); retryFailures(); }}
              className="px-2 py-0.5 bg-amber-500 text-white rounded text-[10px] font-bold hover:bg-amber-600">Retry failed</button>
          </div>
        ),
        { duration: 15000 }
      );
    }
  };

  const openVoicePicker = (actorId) => {
    setVoicePickerActorId(actorId);
    setVoicePickerScope("actor");
    setVoicePickerOpen(true);
  };
  // Open picker to change the voice of ONE segment only (leaves other segments of same speaker untouched)
  const openVoicePickerForSegment = (segIdx) => {
    setVoicePickerActorId(segments[segIdx]?.speaker || null);
    setVoicePickerScope("segment");
    setVoicePickerSegmentIdx(segIdx);
    setVoicePickerOpen(true);
  };

  // 🔄 Auto-resume KiriTTS batch after user re-connects (JWT refreshed in localStorage)
  // Watches `voxidub_kiri_session` localStorage key — when JWT changes, propagate new
  // JWT to all kiri-using actors and surface a "Resume X lines" toast.
  useEffect(() => {
    if (!pendingKiriResume) return;
    const checkAndResume = async () => {
      let session = null;
      try {
        const raw = localStorage.getItem("voxidub_kiri_session");
        session = raw ? JSON.parse(raw) : null;
      } catch { session = null; }
      if (!session?.jwt) return;
      // Update every actor that uses KiriTTS with the fresh JWT (in-place)
      const newJwt = session.jwt;
      const refreshed = actors.map((a) =>
        a.kiri_clone_id ? { ...a, kiri_clone_jwt: newJwt } : a
      );
      const changedAny = refreshed.some((a, i) => a.kiri_clone_jwt !== actors[i].kiri_clone_jwt);
      if (changedAny) {
        setActors(refreshed);
        try {
          await axios.patch(
            `${API}/projects/${projectId}`,
            { actors: refreshed },
            { headers: { Authorization: `Bearer ${token}` } }
          );
        } catch (err) {
          // Silently ignore — JWT will still work for synthesis since backend
          // reads it from request payload. 404 (deleted project) is handled by savePatch.
          if (err?.response?.status === 404) return;
        }
      }
      // Offer one-click resume
      const { actorId, failedIndices, doneCount, total, actorLabel } = pendingKiriResume;
      const remaining = failedIndices.length;
      toast.success(
        (t) => (
          <div className="flex items-center gap-2 flex-wrap" data-testid="kiri-resume-toast">
            <span>✅ Kiri reconnected — {remaining} line{remaining === 1 ? '' : 's'} remaining for {actorLabel}</span>
            <button data-testid="kiri-resume-btn"
              onClick={() => {
                toast.dismiss(t.id);
                setPendingKiriResume(null);
                batchRegenAllForActor(actorId, failedIndices);
              }}
              className="px-2 py-0.5 bg-emerald-600 text-white rounded text-[10px] font-bold hover:bg-emerald-700">
              ▶ Resume {remaining} lines
            </button>
            <button
              onClick={() => { toast.dismiss(t.id); setPendingKiriResume(null); }}
              className="px-2 py-0.5 bg-zinc-200 text-zinc-700 rounded text-[10px] font-bold hover:bg-zinc-300">
              Dismiss
            </button>
          </div>
        ),
        { duration: 20000 }
      );
    };
    // Listen for cross-tab + same-tab session updates
    const onStorage = (e) => {
      if (e.key === "voxidub_kiri_session" && e.newValue) checkAndResume();
    };
    window.addEventListener("storage", onStorage);
    // Same-tab: poll once after voice picker closes
    const interval = setInterval(checkAndResume, 1500);
    return () => {
      window.removeEventListener("storage", onStorage);
      clearInterval(interval);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingKiriResume, voicePickerOpen]);

  // 🎭 Detect character names — enhanced Strategy B+C
  // Full-script analysis + voice samples for user confirmation
  const detectCharacterNames = async () => {
    if (!actors.length) { toast.error("No actors yet — run transcription first"); return; }
    if (!segments.some(s => s.translated)) { toast.error("Run translation first, then try again"); return; }
    setDetectingChars(true);
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/detect-character-names`, {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 }
      );
      const detections = r.data?.detections || [];
      const analysisMode = r.data?.analysis_mode || "single_pass";
      const totalLines = r.data?.total_script_lines || 0;
      if (!detections.length) {
        toast.error("AI couldn't identify any names. Keep current labels.");
        return;
      }
      const edits = {};
      detections.forEach(d => {
        edits[d.speaker_id] = {
          character_name: d.character_name || "",
          khmer_name: d.khmer_name || "",
          age: d.age || "",
        };
      });
      setCharNameEdits(edits);
      setCharNameModal({ detections, analysisMode, totalLines });
      if (analysisMode === "multi_pass") {
        toast.success(`Full-script analysis completed (${totalLines} lines, multi-pass)`, { duration: 4000 });
      }
    } catch (e) {
      toast.error(e.response?.data?.detail || "Character detection failed");
    } finally {
      setDetectingChars(false);
    }
  };

  // Commit user-confirmed character names to actor labels
  const applyCharacterNames = async () => {
    if (!charNameModal) return;
    const assignments = Object.entries(charNameEdits)
      .filter(([, v]) => (v.character_name || "").trim())
      .map(([speaker_id, v]) => ({
        speaker_id,
        character_name: v.character_name.trim(),
        khmer_name: (v.khmer_name || "").trim(),
        age: (v.age || "").trim() || null,
      }));
    if (!assignments.length) {
      toast.error("No names to apply — type at least one character name");
      return;
    }
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/apply-character-names`,
        { assignments },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 15000 }
      );
      setActors(r.data?.actors || actors);
      toast.success(`🎭 Applied ${r.data?.updated || 0} character name(s)`);
      setCharNameModal(null);
      setCharNameEdits({});
    } catch (e) {
      toast.error(e.response?.data?.detail || "Apply failed");
    }
  };

  // 🧹 Clean junk Whisper hallucinations from existing segments
  const cleanHallucinations = async () => {
    if (cleaningHallucinations) return;
    setCleaningHallucinations(true);
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/clean-hallucinations`, {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 30000 }
      );
      const dropped = r.data?.dropped || 0;
      const remaining = r.data?.remaining || 0;
      if (dropped === 0) {
        toast.success("✨ No junk segments found — your transcript is clean!");
      } else {
        const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
        if (proj.data?.segments) setSegments(proj.data.segments);
        toast.success(`🧹 Removed ${dropped} junk segment${dropped === 1 ? '' : 's'} (${remaining} clean lines remain)`, { duration: 5000 });
      }
    } catch (e) {
      toast.error(e.response?.data?.detail || "Cleanup failed");
    } finally {
      setCleaningHallucinations(false);
    }
  };

  // 🔀 Find more characters — split merged speakers into multiple actors
  const splitSpeakersByScript = async (aggressive = false) => {
    if (!actors.length) { toast.error("No actors yet"); return; }
    if (!segments.some(s => s.translated)) { toast.error("Run translation first"); return; }
    setSplittingSpeakers(true);
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/split-speakers-by-script${aggressive ? '?aggressive=true' : ''}`, {},
        { headers: { Authorization: `Bearer ${token}` }, timeout: 90000 }
      );
      const proposals = r.data?.proposals || [];
      if (!proposals.length) {
        if (!aggressive) {
          // Offer aggressive retry with one click
          toast((t) => (
            <div className="flex items-center gap-2">
              <span>✨ AI says current speakers look correct. Want a deeper search?</span>
              <button data-testid="split-aggressive-retry"
                onClick={() => { toast.dismiss(t.id); splitSpeakersByScript(true); }}
                className="px-2 py-0.5 bg-violet-500 text-white rounded text-[10px] font-bold hover:bg-violet-600">Try harder</button>
            </div>
          ), { duration: 12000 });
        } else {
          toast.success("✨ Even with deeper search, AI is confident your current speakers are correct.");
        }
        return;
      }
      // Default: pre-select all proposals as "apply"
      const sel = {};
      proposals.forEach(p => { sel[p.original_speaker_id] = true; });
      setSplitSelections(sel);
      setSplitModal({ proposals });
    } catch (e) {
      toast.error(e.response?.data?.detail || "Speaker split failed");
    } finally {
      setSplittingSpeakers(false);
    }
  };

  const applySpeakerSplit = async () => {
    if (!splitModal) return;
    const splits = (splitModal.proposals || [])
      .filter(p => splitSelections[p.original_speaker_id])
      .map(p => ({
        original_speaker_id: p.original_speaker_id,
        characters: p.characters.map(c => ({
          character_name: c.character_name,
          khmer_name: c.khmer_name,
          age: c.age,
          segment_indices: c.segment_indices,
        })),
      }));
    if (!splits.length) {
      toast.error("No splits selected");
      return;
    }
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/apply-speaker-split`,
        { splits },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 15000 }
      );
      // reload project to refresh actors + segments (speaker re-assignment)
      const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
      setActors(proj.data?.actors || actors);
      setSegments(proj.data?.segments || segments);
      toast.success(`🔀 Created ${r.data?.new_actors || 0} new character(s)`);
      setSplitModal(null);
      setSplitSelections({});
    } catch (e) {
      toast.error(e.response?.data?.detail || "Apply split failed");
    }
  };

  const handleVoiceSelect = async (voiceData) => {
    setVoicePickerOpen(false);
    // Per-SEGMENT override — write voice info onto the segment, keep actor untouched
    if (voicePickerScope === "segment" && voicePickerSegmentIdx != null && voicePickerSegmentIdx >= 0) {
      const idx = voicePickerSegmentIdx;
      const override = { provider: voiceData.provider };
      if (voiceData.provider === "edge" || voiceData.provider === "mms") override.voice = voiceData.voiceId;
      if (voiceData.provider === "gcloud") { override.gcloud_voice = voiceData.voiceName; override.gcloud_language = voiceData.languageCode; }
      if (voiceData.provider === "gemini") { override.gemini_voice = voiceData.voiceId; override.display = voiceData.voiceName; }
      if (voiceData.provider === "kiri") {
        if (voiceData.kiri_clone_id) {
          override.kiri_clone_id = voiceData.kiri_clone_id;
          override.kiri_clone_jwt = voiceData.kiri_clone_jwt;
        } else {
          override.kiri_voice = voiceData.voiceId;
        }
        override.display = voiceData.voiceName;
      }
      if (voiceData.provider === "voxcpm") {
        override.voxcpm_instruction = voiceData.voxcpm_instruction || "";
        override.voxcpm_cfg = voiceData.voxcpm_cfg || 2.0;
        override.voxcpm_reference_audio = voiceData.voxcpm_reference_audio || null;
        override.display = voiceData.voiceName;
      }
      const updated = segments.map((s, i) => i === idx ? { ...s, voice_override: override, audio_path: null } : s);
      setSegments(updated);
      await savePatch({ segments: updated });
      toast.success(`Segment ${idx + 1} → ${voiceData.voiceName}`);
      setVoicePickerScope("actor");
      setVoicePickerSegmentIdx(null);
      return;
    }

    // Actor-wide change (old behavior)
    const actorId = voicePickerActorId;
    if (!actorId) return;

    let updated;
    let toastMsg = "";
    if (voiceData.provider === "edge" || voiceData.provider === "mms") {
      updated = actors.map(a => a.id === actorId ? { ...a, voice: voiceData.voiceId, tts_provider: "edge", gcloud_voice: null, gcloud_language: null, gemini_voice: null, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null } : a);
      toastMsg = `Voice: ${voiceData.voiceName}`;
    } else if (voiceData.provider === "gcloud") {
      updated = actors.map(a => a.id === actorId ? { ...a, tts_provider: "gcloud", gcloud_voice: voiceData.voiceName, gcloud_language: voiceData.languageCode, gemini_voice: null, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null } : a);
      toastMsg = `Google Voice: ${voiceData.voiceName}`;
    } else if (voiceData.provider === "gemini") {
      updated = actors.map(a => a.id === actorId ? { ...a, tts_provider: "gemini", gemini_voice: voiceData.voiceId, gemini_voice_display: voiceData.voiceName, gcloud_voice: null, gcloud_language: null, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null } : a);
      toastMsg = `Gemini Voice: ${voiceData.voiceName}`;
    } else if (voiceData.provider === "kiri") {
      const patch = voiceData.kiri_clone_id
        ? { tts_provider: "kiri", kiri_voice: null, kiri_voice_display: voiceData.voiceName, kiri_clone_id: voiceData.kiri_clone_id, kiri_clone_jwt: voiceData.kiri_clone_jwt, gemini_voice: null, gcloud_voice: null, gcloud_language: null, voxcpm_instruction: null }
        : { tts_provider: "kiri", kiri_voice: voiceData.voiceId, kiri_voice_display: voiceData.voiceName, kiri_clone_id: null, kiri_clone_jwt: null, gemini_voice: null, gcloud_voice: null, gcloud_language: null, voxcpm_instruction: null };
      updated = actors.map(a => a.id === actorId ? { ...a, ...patch } : a);
      toastMsg = `${voiceData.kiri_clone_id ? "Kiri Clone" : "Kiri Voice"}: ${voiceData.voiceName}`;
    } else if (voiceData.provider === "voxcpm") {
      updated = actors.map(a => a.id === actorId ? { ...a, tts_provider: "voxcpm", voxcpm_instruction: voiceData.voxcpm_instruction || "", voxcpm_cfg: voiceData.voxcpm_cfg || 2.0, voxcpm_reference_audio: voiceData.voxcpm_reference_audio || null, voxcpm_voice_name: voiceData.voiceName || null, kiri_voice: null, kiri_clone_id: null, kiri_clone_jwt: null, gemini_voice: null, gcloud_voice: null, gcloud_language: null } : a);
      toastMsg = `VoxCPM2: ${voiceData.voiceName}`;
    }
    if (!updated) return;

    // Clear cached audio for segments of this actor (keep per-segment overrides and customs)
    const clearedSegs = segments.map(s => (
      s.speaker === actorId && !s.voice_override && !s.custom_audio
        ? { ...s, audio_path: null }
        : s
    ));
    setSegments(clearedSegs);
    setActors(updated);
    try {
      await axios.patch(`${API}/projects/${projectId}`, { actors: updated, segments: clearedSegs }, { headers: { Authorization: `Bearer ${token}` } });
    } catch (err) { console.warn("Save failed:", err.message); }
    toast.success(toastMsg);
  };

  const startRecording = async (segIdx, actorId) => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      mediaRecorderRef.current = mediaRecorder;
      recordedChunksRef.current = [];
      
      mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunksRef.current.push(e.data); };
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        clearInterval(recordTimerRef.current);
        const blob = new Blob(recordedChunksRef.current, { type: 'audio/webm' });
        const file = new File([blob], 'recording.webm', { type: 'audio/webm' });
        
        if (actorId) {
          await uploadActorVoice(actorId, file);
          setRecordingActorId(null);
        } else if (segIdx !== null) {
          const fd = new FormData(); fd.append('file', file); fd.append('segment_id', String(segIdx));
          try {
            const r = await axios.post(`${API}/projects/${projectId}/upload-segment-audio`, fd,
              { headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'multipart/form-data' } });
            const updated = [...segments]; updated[segIdx].custom_audio = r.data.audio_path; setSegments(updated);
            toast.success("Recording saved!");
          } catch { toast.error("Save failed"); }
          setRecordingIdx(null);
        }
        setRecordingTime(0);
      };

      mediaRecorder.start();
      if (actorId) setRecordingActorId(actorId); else setRecordingIdx(segIdx);
      setRecordingTime(0);
      recordTimerRef.current = setInterval(() => setRecordingTime(t => t + 0.1), 100);
    } catch { toast.error("Microphone access denied"); }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop();
    }
  };

  const updateSegment = async (idx, field, value) => {
    const updated = [...segments]; updated[idx][field] = value;
    // Fields that are BAKED into TTS audio → invalidate cache so the next
    // "Generate Audio" run regenerates ONLY this segment (others keep cache).
    // effect + volume are applied at mix-time → no invalidation needed.
    if (field === "translated" || field === "style" || field === "speed") {
      updated[idx].audio_path = null;
    }
    setSegments(updated);
    setSaveStatus("saving");
    try {
      await axios.patch(`${API}/projects/${projectId}`, { segments: updated }, { headers: { Authorization: `Bearer ${token}` } });
      setSaveStatus("saved");
    } catch { setSaveStatus("error"); }
  };

  // Centralized PATCH helper that also drives the "Saving… / Saved" indicator.
  // Use for any segment/actor field change on the canvas (resize, split, speed, voice, drop).
  const savePatch = async (payload) => {
    setSaveStatus("saving");
    try {
      await axios.patch(
        `${API}/projects/${projectId}`,
        payload,
        { headers: { Authorization: `Bearer ${token}` } }
      );
      setSaveStatus("saved");
      return true;
    } catch (err) {
      setSaveStatus("error");
      const detail = err.response?.data?.detail || err.message || "unknown";
      const status = err.response?.status || "?";
      console.error("savePatch failed:", status, detail, err.response?.data);
      // 404 = project deleted (6-hour auto-delete or manual). Stop retrying and
      // redirect user to dashboard so they don't keep hammering a dead URL.
      if (status === 404) {
        toast.error("This project was deleted (auto-cleanup after 6 hours). Redirecting to Dashboard…", {
          id: 'save-failed',
          duration: 4000,
        });
        setTimeout(() => { window.location.href = "/dashboard"; }, 3000);
        return false;
      }
      // Other errors: show a one-time toast so user knows why (not for every debounced call)
      toast.error(`Save failed (${status}): ${String(detail).slice(0, 120)}`, { id: 'save-failed', duration: 3000 });
      return false;
    }
  };

  const fmt = (s) => { const m = Math.floor(s / 60); return `${m}:${(s % 60).toFixed(1).padStart(4, '0')}`; };

  const saveTitle = async () => {
    if (!titleInput.trim() || titleInput === project?.title) { setEditingTitle(false); return; }
    setSaveStatus("saving");
    try {
      await axios.patch(`${API}/projects/${projectId}`, { title: titleInput.trim() }, { headers: { Authorization: `Bearer ${token}` } });
      setProject({ ...project, title: titleInput.trim() });
      setSaveStatus("saved");
    } catch { setSaveStatus("error"); }
    setEditingTitle(false);
  };

  const mergeSelected = async () => {
    if (selectedSegments.size < 2) { toast.error("Select 2+ segments to merge"); return; }
    try {
      const r = await axios.post(`${API}/projects/${projectId}/merge-segments`,
        { segment_ids: [...selectedSegments] },
        { headers: { Authorization: `Bearer ${token}` } });
      setSegments(r.data.segments || []);
      setSelectedSegments(new Set());
      toast.success("Segments merged!");
    } catch (e) { toast.error(e.response?.data?.detail || "Merge failed"); }
  };

  const splitSegment = async (idx, splitTime = null) => {
    try {
      const payload = { segment_id: idx };
      if (splitTime != null) payload.split_time = splitTime;
      const r = await axios.post(`${API}/projects/${projectId}/split-segment`,
        payload,
        { headers: { Authorization: `Bearer ${token}` } });
      setSegments(r.data.segments || []);
      toast.success("Segment split!");
    } catch (e) { toast.error(e.response?.data?.detail || "Split failed"); }
  };

  // Split the active segment (at the video's current playhead position)
  const splitSegmentAtPlayhead = async () => {
    const idx = activeSegmentIdx >= 0 ? activeSegmentIdx : selectedSegmentIdx;
    if (idx == null || idx < 0 || idx >= segments.length) {
      toast.error("Play the video to a segment first, then split");
      return;
    }
    const seg = segments[idx];
    const ph = currentTime;
    if (ph <= (seg.start || 0) + 0.1 || ph >= (seg.end || 0) - 0.1) {
      toast.error("Move the playhead inside the segment (not too close to edges)");
      return;
    }
    await splitSegment(idx, ph);
  };

  // Split a segment's TEXT at a given character position in `translated`.
  // Duration is split proportionally to character count of each part.
  // Voice/speaker/gender/tts settings are inherited by BOTH new segments.
  // custom_audio is kept on the FIRST half only (user can re-upload/regenerate the 2nd).
  const splitSegmentAtTextPos = async (idx, charPos) => {
    if (idx < 0 || idx >= segments.length) return;
    const seg = segments[idx];
    const full = String(seg.translated || "");
    const pos = Math.max(1, Math.min(full.length - 1, charPos));
    const leftText = full.slice(0, pos).trim();
    const rightText = full.slice(pos).trim();
    if (!leftText || !rightText) {
      toast.error("Pick a position that leaves text on both sides");
      return;
    }
    const start = seg.start || 0;
    const end = seg.end || 0;
    const dur = Math.max(0.1, end - start);
    // proportional by character length
    const ratio = leftText.length / (leftText.length + rightText.length);
    const splitT = start + dur * ratio;

    // Try to also preserve original text proportionally if present
    const origFull = String(seg.original || "");
    const oSplit = origFull
      ? Math.max(1, Math.min(origFull.length - 1, Math.round(origFull.length * ratio)))
      : 0;
    const leftOrig = origFull ? origFull.slice(0, oSplit).trim() : "";
    const rightOrig = origFull ? origFull.slice(oSplit).trim() : "";

    const common = {
      speaker: seg.speaker,
      gender: seg.gender,
      speed: seg.speed,
    };
    const left = {
      ...seg,
      ...common,
      start,
      end: Number(splitT.toFixed(2)),
      original: leftOrig,
      translated: leftText,
      // keep custom audio on left, drop audio_path since it's stale now
      custom_audio: seg.custom_audio || null,
      audio_path: null,
    };
    const right = {
      ...seg,
      ...common,
      start: Number(splitT.toFixed(2)),
      end,
      original: rightOrig,
      translated: rightText,
      custom_audio: null,
      audio_path: null,
    };

    const newSegments = [
      ...segments.slice(0, idx),
      left,
      right,
      ...segments.slice(idx + 1),
    ];
    setSegments(newSegments);
    try {
      await axios.patch(
        `${API}/projects/${projectId}`,
        { segments: newSegments },
        { headers: { Authorization: `Bearer ${token}` } }
      );
      toast.success("Text split into 2 segments — regenerate each for new audio");
      // select the right half so user sees the follow-up
      setSelectedSegmentIdx(idx + 1);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Split failed");
    }
  };

  // Auto-split the active segment on Khmer/latin sentence endings: ។ ? ! . 
  // Multiple sentences → multiple new segments with proportional timing.
  const autoSplitSegmentBySentences = async (idx) => {
    if (idx < 0 || idx >= segments.length) return;
    const seg = segments[idx];
    const text = String(seg.translated || "").trim();
    if (!text) { toast.error("No translation text to split"); return; }
    // Split on Khmer full-stop ។ and Latin . ? ! while keeping the delimiter with the preceding part
    const parts = [];
    let buf = "";
    for (const ch of text) {
      buf += ch;
      if (/[។?!\.]/.test(ch)) {
        const t = buf.trim();
        if (t) parts.push(t);
        buf = "";
      }
    }
    if (buf.trim()) parts.push(buf.trim());
    if (parts.length < 2) {
      toast.error("No sentence boundary found (។ ? ! .)");
      return;
    }
    const start = seg.start || 0;
    const end = seg.end || 0;
    const dur = Math.max(0.1, end - start);
    const totalChars = parts.reduce((a, p) => a + p.length, 0) || 1;

    const origText = String(seg.original || "").trim();
    // Split original text by the same punctuation (best effort, for display only)
    const origParts = origText
      ? (() => {
          const op = [];
          let ob = "";
          for (const ch of origText) {
            ob += ch;
            if (/[។?!\.]/.test(ch)) { const t = ob.trim(); if (t) op.push(t); ob = ""; }
          }
          if (ob.trim()) op.push(ob.trim());
          // pad/trim to match parts length
          while (op.length < parts.length) op.push("");
          return op.slice(0, parts.length);
        })()
      : parts.map(() => "");

    const newPieces = [];
    let cursor = start;
    for (let i = 0; i < parts.length; i++) {
      const share = parts[i].length / totalChars;
      const pieceDur = dur * share;
      const pStart = i === 0 ? start : cursor;
      const pEnd = i === parts.length - 1 ? end : Number((cursor + pieceDur).toFixed(2));
      newPieces.push({
        ...seg,
        start: Number(pStart.toFixed(2)),
        end: Number(pEnd.toFixed(2)),
        translated: parts[i],
        original: origParts[i] || "",
        custom_audio: null,
        audio_path: null,
      });
      cursor = pEnd;
    }

    const newSegments = [
      ...segments.slice(0, idx),
      ...newPieces,
      ...segments.slice(idx + 1),
    ];
    setSegments(newSegments);
    try {
      await axios.patch(
        `${API}/projects/${projectId}`,
        { segments: newSegments },
        { headers: { Authorization: `Bearer ${token}` } }
      );
      toast.success(`Split into ${newPieces.length} sentences`);
      setSelectedSegmentIdx(idx);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Auto-split failed");
    }
  };

  // Delete a segment
  const deleteSegmentAction = async (idx) => {
    if (idx < 0 || idx >= segments.length) return;
    if (!window.confirm(`Delete segment ${idx + 1}?`)) return;
    const newSegs = segments.filter((_, i) => i !== idx).map((s, i) => ({ ...s, id: i }));
    setSegments(newSegs);
    if (selectedSegmentIdx === idx) setSelectedSegmentIdx(null);
    else if (selectedSegmentIdx > idx) setSelectedSegmentIdx(selectedSegmentIdx - 1);
    try {
      await axios.patch(`${API}/projects/${projectId}`, { segments: newSegs },
        { headers: { Authorization: `Bearer ${token}` } });
      toast.success("Segment deleted");
    } catch (e) { toast.error("Delete failed"); }
  };

  // Upload custom voice for a specific segment (used by properties panel)
  const uploadCustomForSegment = async (idx, file) => {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await axios.post(`${API}/projects/${projectId}/upload-segment-audio?segment_id=${idx}`, fd,
        { headers: { Authorization: `Bearer ${token}`, "Content-Type": "multipart/form-data" } });
      // Backend returns {audio_path, segment_id} — patch locally
      setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, custom_audio: r.data.audio_path } : s)));
      toast.success("Custom voice uploaded");
    } catch (e) { toast.error(e.response?.data?.detail || "Upload failed"); }
  };

  const [regenIdx, setRegenIdx] = useState(null);
  const regenerateSegment = async (idx) => {
    setRegenIdx(idx);
    try {
      const r = await regenerateSegmentViaJob(idx, { ms_total: 600000 });
      // Play the regenerated audio
      const url = URL.createObjectURL(r.data);
      const audio = new Audio(url);
      audio.play();
      // Show which voice provider was actually used so user can spot silent fallbacks
      const provider = r.headers?.['x-voice-provider'] || r.headers?.['X-Voice-Provider'];
      const label = {
        kiri_clone: "🎤 Your Kiri clone",
        kiri_standard: "🗣️ Kiri voice",
        gemini: "🟣 Gemini voice",
        edge: "🔵 Edge voice",
        mms: "🟢 Meta MMS",
      }[provider] || "voice";
      toast.success(`Regenerated with ${label}`);
      // Refresh project to pick up the new audio_path on this segment
      try {
        const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
        if (p.data?.segments) setSegments(p.data.segments);
      } catch { /* non-fatal */ }
    } catch (e) {
      // Surface the specific reason (e.g. "Kiri clone failed — re-connect KiriTTS")
      const status = e.response?.status || "?";
      // When responseType is 'blob', error detail lives in a Blob that must be read
      let detail = e.message || "Regenerate failed";
      if (e.response?.data instanceof Blob) {
        try {
          const text = await e.response.data.text();
          const parsed = JSON.parse(text);
          detail = parsed?.detail || text.slice(0, 200);
        } catch { /* keep default */ }
      } else {
        detail = e.response?.data?.detail || detail;
      }
      toast.error(`Regenerate failed (${status}): ${String(detail).slice(0, 160)}`, { duration: 6000 });
    }
    finally { setRegenIdx(null); }
  };

  const toggleSelect = (idx) => {
    const next = new Set(selectedSegments);
    if (next.has(idx)) next.delete(idx); else next.add(idx);
    setSelectedSegments(next);
  };

  const batchExport = async () => {
    toast.info("Starting batch export...");
    const downloads = [];
    if (audioUrl) downloads.push({ url: audioUrl, name: `${project?.title || 'dubbed'}_khmer.wav` });
    if (videoUrl) downloads.push({ url: videoUrl, name: `${project?.title || 'dubbed'}_khmer.mp4` });
    try {
      const r = await axios.get(`${API}/projects/${projectId}/download-mp3`, {
        headers: { Authorization: `Bearer ${token}` }, responseType: 'blob', timeout: 60000
      });
      const url = URL.createObjectURL(r.data);
      downloads.push({ url, name: `${project?.title || 'dubbed'}_khmer.mp3` });
    } catch (err) { console.warn("MP3 batch download failed:", err.message); }
    if (segments.some(s => s.translated)) {
      try {
        const r = await axios.get(`${API}/projects/${projectId}/download-srt`, {
          headers: { Authorization: `Bearer ${token}` }, responseType: 'blob'
        });
        const url = URL.createObjectURL(r.data);
        downloads.push({ url, name: `${project?.title || 'subtitles'}_khmer.srt` });
      } catch (err) { console.warn("SRT batch download failed:", err.message); }
    }
    downloads.forEach((dl, i) => {
      setTimeout(() => {
        const a = document.createElement('a'); a.href = dl.url; a.download = dl.name; a.click();
      }, i * 500);
    });
    toast.success(`Downloading ${downloads.length} files!`);
  };

  const sendNotification = (title, body) => {
    if ('Notification' in window && Notification.permission === 'granted') {
      new Notification(title, { body, icon: '/favicon.ico' });
    }
  };

  const startProgressPoll = () => {
    stopProgressPoll();
    progressPollRef.current = setInterval(async () => {
      try {
        const r = await axios.get(`${API}/projects/${projectId}/queue-status`, { headers: { Authorization: `Bearer ${token}` } });
        setProgressInfo(r.data);
      } catch (err) { console.warn("Progress poll error:", err.message); }
    }, PROGRESS_POLL_MS);
  };
  const stopProgressPoll = useCallback(() => {
    if (progressPollRef.current) { clearInterval(progressPollRef.current); progressPollRef.current = null; }
    setProgressInfo(null);
  }, []);
  useEffect(() => { return () => stopProgressPoll(); }, [stopProgressPoll]);

  useEffect(() => {
    if ('Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission();
    }
  }, []);

  const filteredSegments = segments.map((seg, idx) => ({ ...seg, _origIdx: idx })).filter(seg => {
    if (speakerFilter && seg.speaker !== speakerFilter) return false;
    if (searchQuery) {
      const q = searchQuery.toLowerCase();
      if (!(seg.original || '').toLowerCase().includes(q) && !(seg.translated || '').toLowerCase().includes(q)) return false;
    }
    return true;
  });

  // Timeline sync: find which segment is currently playing based on video currentTime
  const activeSegmentIdx = segments.findIndex(s => currentTime >= (s.start || 0) && currentTime < (s.end || 0));

  // Seek the active video (dubbed preferred, else original) to a given time and play
  const seekToTime = (time, play = true) => {
    const v = (dubbedVideoRef.current && videoUrl) ? dubbedVideoRef.current : originalVideoRef.current;
    if (!v) return;
    try {
      v.currentTime = Math.max(0, time);
      if (play) { v.play().catch(() => {}); }
    } catch (e) { /* ignore */ }
  };

  // Speaker color palette (must match row border colors)
  const speakerBgColors = ['bg-cyan-500', 'bg-pink-500', 'bg-amber-500', 'bg-emerald-500', 'bg-purple-500', 'bg-rose-500'];
  const getSpeakerColor = (speakerId) => {
    const i = actors.findIndex(a => a.id === speakerId);
    return speakerBgColors[i >= 0 ? i % speakerBgColors.length : 0];
  };

  // Persist a segment timing change (from waveform drag)
  const handleSegmentResize = async (idx, newStart, newEnd) => {
    if (idx < 0 || idx >= segments.length) return;
    const updated = segments.map((s, i) =>
      i === idx ? { ...s, start: Math.max(0, newStart), end: Math.max(newStart + 0.1, newEnd) } : s
    );
    setSegments(updated);
    const ok = await savePatch({ segments: updated });
    if (!ok) toast.error("Couldn't save timing change");
  };

  // Snap all segments to the nearest voice-active region in the original audio (ffmpeg silencedetect)
  const [snapping, setSnapping] = useState(false);
  const snapSegmentsToVoice = async () => {
    if (!segments.length) { toast.error("No segments yet — detect speakers first"); return; }
    setSnapping(true);
    try {
      const r = await axios.post(
        `${API}/projects/${projectId}/snap-to-voice`,
        { max_snap_sec: 0.6 },
        { headers: { Authorization: `Bearer ${token}` }, timeout: 120000 }
      );
      if (r.data.segments) setSegments(r.data.segments);
      toast.success(`Snapped ${r.data.snapped_count || 0} / ${r.data.total || segments.length} segments to voice`);
    } catch (e) {
      toast.error(e.response?.data?.detail || "Snap-to-voice failed");
    } finally {
      setSnapping(false);
    }
  };

  // Update per-segment delivery style (drama, movie, news, angry, whisper, etc.) — Gemini only.
  const handleSegmentStyleChange = async (idx, styleId) => {
    if (idx < 0 || idx >= segments.length) return;
    // Style is baked into TTS (Gemini inline prompting) → invalidate cache
    const updated = segments.map((s, i) => (i === idx ? { ...s, style: styleId || null, audio_path: null } : s));
    setSegments(updated);
    await savePatch({ segments: updated });
  };

  // Update per-segment voice filter/character (telephone, robot, teen, giant, etc.)
  const handleSegmentEffectChange = async (idx, effectId) => {
    if (idx < 0 || idx >= segments.length) return;
    const updated = segments.map((s, i) => (i === idx ? { ...s, effect: effectId || null } : s));
    setSegments(updated);
    await savePatch({ segments: updated });
  };

  // Update per-segment volume multiplier (0.3 - 1.5, 1.0 = default).
  const handleSegmentVolumeChange = (idx, newVol) => {
    const clamped = Math.max(0.3, Math.min(1.5, Number(newVol) || 1.0));
    setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, volume: clamped } : s)));
    if (volSaveTimerRef.current) clearTimeout(volSaveTimerRef.current);
    setSaveStatus("saving");
    volSaveTimerRef.current = setTimeout(async () => {
      const updated = segments.map((s, i) => (i === idx ? { ...s, volume: clamped } : s));
      await savePatch({ segments: updated });
    }, 500);
  };
  const volSaveTimerRef = useRef(null);

  // Update per-segment speed multiplier (0.5-2.0) from properties panel
  const handleSegmentSpeedChange = (idx, newSpeed) => {
    const clamped = Math.max(0.5, Math.min(2.0, Number(newSpeed) || 1.0));
    // Canvas speed is baked into TTS → invalidate cache so regen uses new speed
    setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, speed: clamped, audio_path: null } : s)));
    if (speedSaveTimerRef.current) clearTimeout(speedSaveTimerRef.current);
    setSaveStatus("saving");
    speedSaveTimerRef.current = setTimeout(async () => {
      const updated = segments.map((s, i) => (i === idx ? { ...s, speed: clamped, audio_path: null } : s));
      await savePatch({ segments: updated });
    }, 600);
  };
  const speedSaveTimerRef = useRef(null);

  // Drop custom audio onto a waveform segment → uploads and attaches
  const handleDropAudioOnSegment = async (idx, file) => {
    if (idx < 0 || idx >= segments.length || !file) return;
    toast.info(`Uploading audio for segment ${idx + 1}…`);
    await uploadCustomForSegment(idx, file);
  };

  const autoProcess = async () => {
    setProcessingMsg("Auto-processing: Detect → Translate → Prepare VoxCPM...");
    startProgressPoll();
    try {
      const r = await axios.post(`${API}/projects/${projectId}/auto-process?speed=${ttsSpeed}&target_language=${targetLanguage}&bg_volume=${bgVolume}&voice_volume=${voiceVolume}&voice_duck=${voiceDuck}`, {}, {
        headers: { Authorization: `Bearer ${token}` }, timeout: 30000
      });
      if (r.data.status === "processing") {
        toast.info(r.data.message || "Processing in background...");
        // Poll until done — auto-process now stops at `translated` (VoxCPM-ready)
        for (let i = 0; i < 200; i++) {
          await new Promise(res => setTimeout(res, 3000));
          try {
            const proj = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
            if (proj.data.status === "translated" || proj.data.status === "audio_ready" || proj.data.status === "completed" || proj.data.status === "error") {
              setProject(proj.data);
              if (proj.data.segments) setSegments(proj.data.segments);
              if (proj.data.actors) setActors(proj.data.actors);
              if (proj.data.dubbed_audio_path) loadFile(proj.data.dubbed_audio_path, 'audio');
              if (proj.data.status === "error") { toast.error("Auto-process failed"); }
              else { toast.success("Segments ready — click Combine to render with VoxCPM"); sendNotification("VoxiDub", "Segments ready — click Combine"); }
              break;
            }
          } catch (err) { console.warn("Poll error:", err.message); }
        }
      } else {
        setProject(r.data);
        if (r.data.segments) setSegments(r.data.segments);
        if (r.data.actors) setActors(r.data.actors);
        if (r.data.dubbed_audio_path) loadFile(r.data.dubbed_audio_path, 'audio');
        toast.success("Auto-process complete!");
        sendNotification("VoxiDub", "Auto-process complete!");
      }
    } catch (e) { toast.error(e.response?.data?.detail || "Auto-process failed"); }
    finally { setProcessingMsg(null); stopProgressPoll(); }
  };

  const createShareLink = async () => {
    try {
      const r = await axios.post(`${API}/projects/${projectId}/share`, {}, { headers: { Authorization: `Bearer ${token}` } });
      setShareToken(r.data.share_token);
      setShowShareModal(true);
    } catch { toast.error("Failed to create share link"); }
  };

  const removeShareLink = async () => {
    try {
      await axios.delete(`${API}/projects/${projectId}/share`, { headers: { Authorization: `Bearer ${token}` } });
      setShareToken(null);
      setShowShareModal(false);
      toast.success("Share link removed");
    } catch { toast.error("Failed to remove share link"); }
  };

  const copyShareLink = () => {
    const url = `${window.location.origin}/shared/${shareToken}`;
    navigator.clipboard.writeText(url);
    setShareCopied(true);
    setTimeout(() => setShareCopied(false), 2000);
    toast.success("Link copied!");
  };

  const downloadSrt = async () => {
    try {
      const r = await axios.get(`${API}/projects/${projectId}/download-srt`, {
        headers: { Authorization: `Bearer ${token}` }, responseType: 'blob'
      });
      const url = URL.createObjectURL(r.data);
      const a = document.createElement('a');
      a.href = url; a.download = `${project?.title || 'subtitles'}_khmer.srt`; a.click();
      URL.revokeObjectURL(url);
    } catch { toast.error("Failed to download SRT"); }
  };

  const downloadMp3 = async () => {
    try {
      toast.info("Converting to MP3...");
      const r = await axios.get(`${API}/projects/${projectId}/download-mp3`, {
        headers: { Authorization: `Bearer ${token}` }, responseType: 'blob', timeout: 60000
      });
      const url = URL.createObjectURL(r.data);
      const a = document.createElement('a');
      a.href = url; a.download = `${project?.title || 'dubbed'}_khmer.mp3`; a.click();
      URL.revokeObjectURL(url);
      toast.success("MP3 downloaded!");
    } catch { toast.error("Failed to download MP3"); }
  };

  const previewLine = async (idx) => {
    const seg = segments[idx];
    const text = seg?.translated || seg?.original;
    if (!text) { toast.error("No text to preview"); return; }
    setPreviewingIdx(idx);
    // Default: auto-save the generated audio (raw=false → DB-persisted audio_path).
    // User was explicit: "If it generates, please save it." So Preview is now
    // "Generate + Save + Play" rather than "Generate, play, discard".
    // If the user wants to hear different voice/settings WITHOUT saving, they
    // can preview from the Voice picker's ▶ buttons (those are per-voice-file only).
    try {
      const r = await regenerateSegmentViaJob(idx, { speed: ttsSpeed, ms_total: 600000 });
      // Refresh segment from server so audio_path + "Saved ✓" indicator update
      try {
        const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
        if (p.data?.segments) setSegments(p.data.segments);
      } catch { /* noop */ }
      const url = URL.createObjectURL(r.data);
      const audio = new Audio(url);
      audio.onended = () => { setPreviewingIdx(null); URL.revokeObjectURL(url); };
      audio.play();
      // Show which provider was used so user spots silent fallbacks
      const provider = r.headers?.['x-voice-provider'] || r.headers?.['X-Voice-Provider'];
      const tag = {
        kiri_clone: "🎤 clone",
        kiri_standard: "🗣️ Kiri",
        gemini: "🟣 Gemini",
        edge: "🔵 Edge",
        mms: "🟢 MMS",
        voxcpm: "🎙️ VoxCPM Clone",
        voxcpm_reference_fallback: "🎙️ Clone (uploaded ref)",
        voxcpm_source_clip_fallback: "📼 Source clip (clone unavailable)",
      }[provider] || "voice";
      toast.success(`Saved ✓ Segment ${idx + 1} · ${tag}`, { duration: 2000 });
    } catch (e) {
      // Extract the specific reason from the blob error body
      let detail = e.message || "";
      if (e.response?.data instanceof Blob) {
        try {
          const text = await e.response.data.text();
          const parsed = JSON.parse(text);
          detail = parsed?.detail || text.slice(0, 160);
        } catch { /* keep default */ }
      } else {
        detail = e.response?.data?.detail || detail;
      }
      // Tell the user WHY the primary failed before falling back to Edge preview
      if (detail) toast.error(String(detail).slice(0, 180), { duration: 6000 });
      // Fallback: Edge preview (no save) if clone/Gemini fails
      try {
        const r = await axios.post(`${API}/projects/${projectId}/preview-tts`,
          { text, gender: seg.gender || 'female', speed: ttsSpeed },
          { headers: { Authorization: `Bearer ${token}` }, responseType: 'blob', timeout: 30000 }
        );
        const url = URL.createObjectURL(r.data);
        const audio = new Audio(url);
        audio.onended = () => { setPreviewingIdx(null); URL.revokeObjectURL(url); };
        audio.play();
        toast.info("🔵 Edge preview (not saved)", { duration: 2000 });
      } catch {
        toast.error(e.response?.data?.detail || "Preview failed");
        setPreviewingIdx(null);
      }
    }
  };

  const speakerColors = ['cyan', 'pink', 'amber', 'emerald', 'purple', 'rose'];
  const getSpeakerColorIdx = (speakerId) => {
    const idx = actors.findIndex(a => a.id === speakerId);
    return idx >= 0 ? idx % speakerColors.length : 0;
  };

  if (loading) return <div className={`min-h-screen flex items-center justify-center ${d?'bg-zinc-950':'bg-zinc-50'}`}><Spinner className="w-12 h-12 text-zinc-400 animate-spin" /></div>;

  const step = getCurrentStep();

  return (
    <div className={`min-h-screen flex flex-col ${d?'bg-zinc-950':'bg-zinc-50'}`} data-testid="editor-page" style={{ fontFamily: "'IBM Plex Sans', sans-serif" }}>
      <ProcessingOverlay message={processingMsg} isDark={d} progressInfo={progressInfo} />

      {/* Header */}
      <header className={`px-4 py-2.5 flex items-center justify-between shadow-sm border-b ${d?'bg-zinc-900 border-zinc-800':'bg-white border-black/10'}`}>
        <div className="flex items-center gap-3">
          <button onClick={() => navigate("/dashboard")} className={`transition-colors p-1 ${d?'text-zinc-500 hover:text-white':'text-zinc-400 hover:text-zinc-950'}`} data-testid="back-btn">
            <ArrowLeft className="w-5 h-5" />
          </button>
          {editingTitle ? (
            <input type="text" value={titleInput} onChange={(e) => setTitleInput(e.target.value)}
              onBlur={saveTitle} onKeyDown={(e) => e.key === 'Enter' && saveTitle()}
              autoFocus data-testid="title-input"
              className={`font-semibold text-sm px-2 py-1 rounded-sm border outline-none ${d?'bg-zinc-800 text-white border-zinc-600 focus:border-zinc-400':'bg-zinc-50 text-zinc-950 border-zinc-300 focus:border-zinc-950'}`} style={{ fontFamily: "'Outfit', sans-serif" }} />
          ) : (
            <span className={`font-semibold text-sm cursor-pointer transition-colors flex items-center gap-1 ${d?'text-white hover:text-zinc-300':'text-zinc-950 hover:text-zinc-600'}`}
              onClick={() => { setEditingTitle(true); setTitleInput(project?.title || ""); }}
              data-testid="project-title" style={{ fontFamily: "'Outfit', sans-serif" }}>
              {project?.title} <PencilSimple className={`w-3 h-3 ${d?'text-zinc-500':'text-zinc-400'}`} />
            </span>
          )}
          {project?.detected_language && (
            <span className={`text-[10px] px-2 py-0.5 rounded-sm flex items-center gap-1 font-bold uppercase tracking-wider ${d?'text-zinc-400 bg-zinc-800 border border-zinc-700':'text-zinc-600 bg-zinc-100'}`} data-testid="detected-language">
              <Globe className="w-3 h-3" /> {project.detected_language?.toUpperCase()}
            </span>
          )}
          <span
            data-testid="save-status"
            className={`text-[11px] font-bold flex items-center gap-1.5 px-2 py-1 rounded-sm border transition-all ${
              saveStatus === 'saving'
                ? (d ? 'bg-amber-500/10 border-amber-500/40 text-amber-400 animate-pulse' : 'bg-amber-50 border-amber-300 text-amber-700 animate-pulse')
                : saveStatus === 'error'
                ? (d ? 'bg-rose-500/10 border-rose-500/40 text-rose-400' : 'bg-rose-50 border-rose-300 text-rose-700')
                : (d ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-400' : 'bg-emerald-50 border-emerald-300 text-emerald-700')
            }`}
          >
            <FloppyDisk className="w-3 h-3" weight="fill" />
            {saveStatus === 'saving' ? 'Saving…' : saveStatus === 'error' ? 'Save error' : 'Saved ✓'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <StepProgress currentStep={step} steps={["Upload", "Detect", "Translate", "Audio", "Video"]} isDark={d} />
          <ThemeToggle />
          {(audioUrl || videoUrl) && (
            <button onClick={createShareLink} data-testid="share-btn"
              className={`ml-2 px-3 py-1.5 text-[11px] font-bold rounded-sm flex items-center gap-1.5 border transition-all ${d?'bg-zinc-800 border-zinc-700 text-zinc-300 hover:text-white hover:border-zinc-500':'bg-zinc-100 border-black/10 text-zinc-700 hover:text-zinc-950 hover:border-zinc-400'}`}>
              <ShareNetwork className="w-3.5 h-3.5" /> Share
            </button>
          )}
        </div>
      </header>

      {/* Share Modal */}
      <AnimatePresence>
        {showShareModal && shareToken && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-black/20 backdrop-blur-sm flex items-center justify-center"
            onClick={() => setShowShareModal(false)}>
            <motion.div initial={{ scale: 0.9 }} animate={{ scale: 1 }} exit={{ scale: 0.9 }}
              className={`border rounded-sm p-6 max-w-md w-full mx-4 shadow-xl ${d?'bg-zinc-900 border-zinc-700':'bg-white border-black/10'}`}
              onClick={(e) => e.stopPropagation()}>
              <div className="flex items-center gap-2 mb-4">
                <ShareNetwork className={`w-5 h-5 ${d?'text-white':'text-zinc-950'}`} />
                <h3 className={`font-semibold ${d?'text-white':'text-zinc-950'}`} style={{ fontFamily: "'Outfit', sans-serif" }}>Share Project</h3>
              </div>
              <p className="text-zinc-500 text-xs mb-4">Anyone with this link can view and download the dubbed video.</p>
              <div className={`flex items-center gap-2 border rounded-sm p-2 ${d?'bg-zinc-800 border-zinc-700':'bg-zinc-50 border-black/10'}`}>
                <Link className="w-4 h-4 text-zinc-400 flex-shrink-0" />
                <input type="text" readOnly value={`${window.location.origin}/shared/${shareToken}`}
                  className={`flex-1 bg-transparent text-xs outline-none font-mono ${d?'text-zinc-200':'text-zinc-950'}`} />
                <button onClick={copyShareLink} data-testid="copy-share-link"
                  className={`px-3 py-1.5 rounded-sm text-[11px] font-bold transition-all flex items-center gap-1 ${
                    shareCopied ? 'bg-emerald-50 text-emerald-700' : (d?'bg-white text-zinc-950 hover:bg-zinc-200':'bg-zinc-950 text-white hover:bg-zinc-800')
                  }`}>
                  {shareCopied ? <><CheckCircle className="w-3 h-3" weight="fill" /> Copied</> : <><Copy className="w-3 h-3" /> Copy</>}
                </button>
              </div>
              <div className="flex justify-between mt-4">
                <button onClick={removeShareLink} className="text-red-500 text-[11px] hover:text-red-700 transition-colors font-medium">
                  Remove link
                </button>
                <button onClick={() => setShowShareModal(false)} className={`px-4 py-1.5 text-[11px] font-bold rounded-sm transition-colors ${d?'bg-zinc-800 text-white hover:bg-zinc-700':'bg-zinc-100 text-zinc-950 hover:bg-zinc-200'}`}>
                  Done
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex-1 flex overflow-hidden">
        {/* Left Sidebar */}
        <div className={`w-72 min-w-[288px] border-r flex flex-col overflow-y-auto ${d?'bg-zinc-900 border-zinc-800':'bg-white border-black/10'}`}>
          <div className="p-4 space-y-3 flex-1">
            {/* Upload */}
            <div>
              <label className={`text-[10px] uppercase font-medium tracking-[0.14em] mb-1.5 block ${d?'text-zinc-500':'text-zinc-400'}`}>Upload</label>
              <input ref={fileInputRef} type="file" accept="video/*,audio/*" onChange={handleUpload} className="hidden" />
              {project?.original_filename ? (
                <div className={`border rounded-md p-3 ${d?'bg-zinc-800/60 border-zinc-700':'bg-zinc-50 border-black/10'}`}>
                  <p className={`text-xs truncate font-medium ${d?'text-white':'text-zinc-950'}`}>{project.original_filename}</p>
                  <p className={`text-[10px] mt-0.5 uppercase tracking-wider ${d?'text-zinc-500':'text-zinc-400'}`}>{project.file_type}</p>
                </div>
              ) : (
                <button onClick={() => fileInputRef.current?.click()} disabled={!!processingMsg} data-testid="upload-btn"
                  className={`w-full py-4 border border-dashed rounded-md text-xs transition-all ${d?'border-zinc-700 text-zinc-500 hover:border-zinc-500 hover:text-zinc-300':'border-black/15 text-zinc-500 hover:border-zinc-400 hover:text-zinc-700'}`}>
                  <Upload className="w-5 h-5 mx-auto mb-1" /> Click to upload video
                  <p className={`text-[9px] mt-1 ${d?'text-zinc-600':'text-zinc-400'}`}>Max 60 minutes, 500MB</p>
                </button>
              )}
            </div>

            {project?.original_filename && (
              <div data-testid="num-speakers-control">
                <label className={`text-[10px] uppercase font-medium tracking-[0.14em] mb-1.5 block ${d?'text-zinc-500':'text-zinc-400'}`}>
                  How many speakers? <span className="normal-case tracking-normal">· ចំនួនតួអង្គ</span>
                </label>
                <select
                  value={project?.num_speakers || 0}
                  onChange={(e) => saveNumSpeakers(e.target.value)}
                  disabled={!!processingMsg}
                  data-testid="num-speakers-select"
                  className={`w-full px-2.5 py-2 text-xs rounded-md border outline-none focus:ring-1 focus:ring-zinc-400 ${d?'bg-zinc-800 border-zinc-700 text-white':'bg-white border-black/10 text-zinc-900'}`}
                >
                  <option value={0}>Auto-detect (ស្វ័យប្រវត្តិ)</option>
                  {Array.from({ length: 10 }, (_, i) => i + 1).map(n => (
                    <option key={n} value={n}>{n} {n === 1 ? 'speaker' : 'speakers'} ({n} នាក់)</option>
                  ))}
                </select>
                <p className={`text-[9px] mt-1 ${d?'text-zinc-600':'text-zinc-400'}`}>Set the exact number for more accurate speaker detection. Applies on the next detect.</p>
              </div>
            )}

            {project?.original_filename && !audioUrl && (
              <button onClick={autoProcess} disabled={!!processingMsg} data-testid="auto-process-btn"
                className="w-full py-3 bg-gradient-to-r from-cyan-500/15 to-blue-500/15 border border-zinc-950/20 text-zinc-700 text-xs font-semibold rounded-sm hover:from-cyan-500/25 hover:to-blue-500/25 transition-all disabled:opacity-40 flex items-center justify-center gap-1.5">
                <Spinner className={`w-3.5 h-3.5 ${processingMsg ? 'animate-spin' : ''}`} />
                {processingMsg ? 'Processing...' : 'Auto Process (Detect → Translate)'}
              </button>
            )}

            {originalVideoUrl && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className={`text-[10px] uppercase font-medium tracking-[0.14em] ${d?'text-zinc-500':'text-zinc-400'}`}>Original Video</label>
                  <button
                    onClick={() => setPreviewOriginal(p => !p)}
                    data-testid="preview-original-toggle"
                    title="Toggle subtitles between original (Chinese/source) and translated (Khmer) text"
                    className={`text-[10px] font-medium px-2 py-0.5 rounded-md border transition-colors flex items-center gap-1 ${
                      previewOriginal
                        ? (d ? 'bg-zinc-800 border-zinc-700 text-zinc-200' : 'bg-zinc-900 border-zinc-900 text-white')
                        : (d ? 'bg-transparent border-zinc-700 text-zinc-400 hover:text-white hover:border-zinc-600' : 'bg-white border-zinc-200 text-zinc-600 hover:text-zinc-950 hover:border-zinc-400')
                    }`}
                  >
                    <span className="font-mono text-[9px] opacity-60">{previewOriginal ? 'SRC' : 'KH'}</span>
                    {previewOriginal ? 'Original text' : 'Khmer text'}
                  </button>
                </div>
                <div className="relative">
                  <video ref={originalVideoRef} src={originalVideoUrl} controls
                    className="w-full rounded-sm bg-black" style={{ maxHeight: '200px' }}
                    data-testid="original-video-preview"
                    onTimeUpdate={(e) => setCurrentTime(e.target.currentTime)}
                    onLoadedMetadata={(e) => setVideoDuration(e.target.duration || 0)} />
                  {/* Active speaker name badge — top-left corner of player */}
                  {activeSegmentIdx >= 0 && segments[activeSegmentIdx] && (() => {
                    const seg = segments[activeSegmentIdx];
                    const actor = actors.find(a => a.id === seg.speaker);
                    if (!actor) return null;
                    const charName = actor.character_name || actor.label || actor.id;
                    const khmer = actor.khmer_character_name;
                    const isMale = actor.gender === 'male';
                    return (
                      <div
                        className="pointer-events-none absolute top-2 left-2 px-2 py-1 rounded-md text-[10px] font-medium shadow-lg backdrop-blur-md flex items-center gap-1.5 bg-black/55 text-white border border-white/10"
                        data-testid="active-speaker-badge"
                      >
                        <span className={`w-1.5 h-1.5 rounded-full ${isMale ? 'bg-sky-400' : 'bg-rose-400'} animate-pulse`}></span>
                        <span className="truncate max-w-[140px] tracking-tight">{charName}</span>
                        {khmer && previewOriginal && <span className="opacity-70 truncate max-w-[80px]">· {khmer}</span>}
                      </div>
                    );
                  })()}
                  {/* Subtitle overlay with character name prefix */}
                  {activeSegmentIdx >= 0 && segments[activeSegmentIdx] && (() => {
                    const seg = segments[activeSegmentIdx];
                    const text = previewOriginal
                      ? (seg.original || seg.translated || '')
                      : (seg.translated || seg.original || '');
                    if (!text) return null;
                    const actor = actors.find(a => a.id === seg.speaker);
                    const charName = actor?.character_name;
                    return (
                      <div
                        className="pointer-events-none absolute left-0 right-0 bottom-6 flex justify-center px-2"
                        data-testid="subtitle-overlay"
                      >
                        <div
                          className="bg-black/70 text-white text-[11px] sm:text-xs font-medium px-2 py-0.5 rounded-sm shadow-md max-w-[92%] text-center leading-tight backdrop-blur-sm overflow-hidden"
                          style={{ display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical' }}
                        >
                          {charName && <span className={`mr-1 font-bold ${actor?.gender === 'male' ? 'text-blue-300' : 'text-pink-300'}`}>{charName}:</span>}
                          {text}
                        </div>
                      </div>
                    );
                  })()}
                </div>
                {segments.length > 0 && videoDuration > 0 && (
                  <TimelineBar
                    segments={segments}
                    duration={videoDuration}
                    currentTime={currentTime}
                    activeIdx={activeSegmentIdx}
                    getSpeakerColor={getSpeakerColor}
                    onSeek={(t) => seekToTime(t, false)}
                    onSegmentClick={(idx) => { setSelectedSegmentIdx(idx); seekToTime(segments[idx].start || 0, true); }}
                    isDark={d}
                  />
                )}
              </div>
            )}

            {/* Waveform timeline + Snap-to-voice + drag-drop audio — works for both video and audio-only projects */}
            {segments.length > 0 && (originalVideoUrl || audioUrl) && (
              <div>
                <WaveformTimeline
                  audioUrl={audioUrl || originalVideoUrl}
                  filmstripUrl={project?.file_type === 'video' && projectId ? `${API}/projects/${projectId}/filmstrip?count=80&auth=${token}` : null}
                  segments={segments}
                  actors={actors}
                  activeIdx={activeSegmentIdx}
                  currentTime={currentTime}
                  onSeek={(t) => seekToTime(t, false)}
                  onSegmentClick={(idx) => { setSelectedSegmentIdx(idx); seekToTime(segments[idx].start || 0, true); }}
                  onSegmentResize={handleSegmentResize}
                  onDropAudio={handleDropAudioOnSegment}
                  isDark={d}
                />
                <div className="mt-2 flex items-center gap-1.5 flex-wrap">
                  <button
                    onClick={splitSegmentAtPlayhead}
                    disabled={activeSegmentIdx < 0}
                    data-testid="split-playhead-btn"
                    className={`px-3 py-1.5 rounded-md text-[11px] font-medium transition-all flex items-center gap-1.5 disabled:opacity-40 ${
                      d
                        ? 'bg-zinc-800 hover:bg-zinc-700 text-zinc-100 border border-zinc-700'
                        : 'bg-zinc-900 hover:bg-zinc-800 text-white border border-zinc-900'
                    }`}
                    title="Split active segment at video playhead"
                  >
                    <Scissors className="w-3 h-3" weight="bold" />
                    Split at playhead
                  </button>
                  <button
                    onClick={snapSegmentsToVoice}
                    disabled={snapping || segments.length === 0}
                    data-testid="snap-to-voice-btn"
                    className={`px-3 py-1.5 rounded-md text-[11px] font-medium transition-all flex items-center gap-1.5 disabled:opacity-40 ${
                      d
                        ? 'bg-transparent hover:bg-zinc-800 text-zinc-300 border border-zinc-700'
                        : 'bg-white hover:bg-zinc-50 text-zinc-700 border border-zinc-300'
                    }`}
                    title="Snap each segment's start/end to where the original voice actually speaks (uses ffmpeg silence detection)"
                  >
                    <Waveform className={`w-3 h-3 ${snapping ? 'animate-pulse' : ''}`} weight="bold" />
                    {snapping ? "Snapping…" : "Snap to voice"}
                  </button>
                  {activeSegmentIdx >= 0 && (
                    <span className={`text-[10px] font-mono ${d?'text-zinc-500':'text-zinc-500'}`}>
                      seg {activeSegmentIdx + 1}
                    </span>
                  )}
                  <span
                    title="Drag an audio file from your computer onto a segment in the waveform to replace its voice"
                    className={`hidden md:inline text-[10px] ml-auto truncate ${d?'text-zinc-500':'text-zinc-400'}`}
                  >
                    Tip: drop audio onto a segment to replace
                  </span>
                </div>
              </div>
            )}

            {project?.original_file_path && (
              <button onClick={transcribe} disabled={!!processingMsg} data-testid="transcribe-btn"
                className={`w-full py-2.5 border text-xs font-medium rounded-sm transition-all disabled:opacity-40 ${d?'bg-zinc-800 border-zinc-700 text-white hover:bg-zinc-700':'bg-zinc-100 border-black/10 text-zinc-950 hover:bg-zinc-100'}`}>
                Detect Speakers & Text
              </button>
            )}

            {segments.length > 0 && (
              <div>
                <label className={`text-[10px] uppercase font-semibold tracking-wider mb-1.5 block ${d?'text-zinc-500':'text-zinc-500'}`}>Output Language</label>
                <select value={targetLanguage} onChange={(e) => setTargetLanguage(e.target.value)}
                  data-testid="target-language-select"
                  className={`w-full text-xs px-3 py-2 border rounded-sm outline-none font-medium ${d?'bg-zinc-800 border-zinc-700 text-white':'bg-white border-black/10 text-zinc-950'}`}>
                  {Object.entries(OUTPUT_LANGUAGES).map(([code, lang]) => (
                    <option key={code} value={code}>{lang.name}</option>
                  ))}
                </select>
              </div>
            )}

            {segments.length > 0 && (
              <button onClick={translate} disabled={!!processingMsg} data-testid="translate-btn"
                className={`w-full py-2.5 border text-xs font-semibold rounded-sm transition-all disabled:opacity-40 ${d?'bg-zinc-800 border-zinc-700 text-zinc-200 hover:bg-zinc-700':'bg-zinc-950/5 border-zinc-950/15 text-zinc-700 hover:bg-zinc-100'}`}>
                Translate to {OUTPUT_LANGUAGES[targetLanguage]?.name || "Khmer"}
              </button>
            )}

            {segments.some(s => s.translated || s.custom_audio) && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className={`text-[10px] uppercase font-semibold tracking-wider ${d?'text-zinc-500':'text-zinc-500'}`}>Speed</label>
                  <span className={`text-xs font-bold ${d?'text-zinc-300':'text-zinc-700'}`}>{ttsSpeed >= 0 ? '+' : ''}{ttsSpeed}%</span>
                </div>
                <input type="range" min={-10} max={15} value={ttsSpeed} onChange={(e) => setTtsSpeed(Number(e.target.value))}
                  data-testid="tts-speed-slider"
                  className="w-full h-1 bg-zinc-200 rounded-sm appearance-none cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:bg-cyan-400 [&::-webkit-slider-thumb]:rounded-sm" />
                <div className="flex justify-between text-[9px] text-zinc-400 mt-0.5">
                  <span>Slow</span><span>Normal</span><span>Fast</span>
                </div>
              </div>
            )}

            {segments.some(s => s.translated || s.custom_audio) && (
              <div className={`rounded-md p-3 border ${d?'bg-zinc-800/60 border-zinc-700':'bg-zinc-50 border-zinc-200'}`}>
                <div className="flex items-center justify-between mb-1.5">
                  <span className={`text-[10px] font-medium uppercase tracking-[0.14em] ${d?'text-zinc-400':'text-zinc-500'}`}>Clone Voice Volume</span>
                  <span className={`text-[10px] font-bold font-mono tabular-nums ${voiceVolume === 100 ? (d?'text-emerald-400':'text-emerald-600') : voiceVolume < 100 ? (d?'text-amber-400':'text-amber-600') : (d?'text-cyan-400':'text-cyan-600')}`}>
                    {voiceVolume}%
                  </span>
                </div>
                <input type="range" min={30} max={150} step={5} value={voiceVolume}
                  onChange={e => setVoiceVolume(Number(e.target.value))}
                  data-testid="voice-volume-slider"
                  className="w-full h-1 bg-zinc-200 rounded-sm appearance-none cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:bg-purple-400 [&::-webkit-slider-thumb]:rounded-sm" />
                <div className="flex justify-between text-[9px] text-zinc-400 mt-0.5">
                  <span>Soft</span><span>Normal</span><span>Loud</span>
                </div>
                {/* One-click presets so the user doesn't have to fiddle the slider */}
                <div className="flex gap-1 mt-1.5" data-testid="voice-volume-presets">
                  {[
                    { v: 75,  label: "Quiet",    khmer: "ស្ងាត់" },
                    { v: 85,  label: "Soft",     khmer: "ស្រាល" },
                    { v: 100, label: "Normal",   khmer: "ធម្មតា" },
                    { v: 115, label: "Strong",   khmer: "ខ្លាំង" },
                  ].map(p => (
                    <button
                      key={p.v}
                      onClick={() => setVoiceVolume(p.v)}
                      data-testid={`voice-volume-preset-${p.v}`}
                      title={`${p.label} (${p.khmer}) — ${p.v}%`}
                      className={`flex-1 text-[9px] font-medium px-1 py-0.5 rounded transition-colors ${
                        voiceVolume === p.v
                          ? (d ? 'bg-purple-700 text-white' : 'bg-purple-600 text-white')
                          : (d ? 'bg-zinc-700 text-zinc-300 hover:bg-zinc-600' : 'bg-white border border-zinc-200 text-zinc-600 hover:border-zinc-400')
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                <p className={`text-[9px] mt-1.5 ${d?'text-zinc-500':'text-zinc-400'}`}>
                  {voiceVolume < 80 ? 'Quiet — clone voice sits behind music (good for cinematic scenes)'
                    : voiceVolume < 95 ? 'Soft — recommended default for clone voices · ស្រាល'
                    : voiceVolume <= 105 ? 'Normal — clone equal to original level'
                    : 'Strong — clone forward over the music'}
                </p>
              </div>
            )}

            {segments.some(s => s.translated || s.custom_audio) && project?.file_type === 'video' && (
              <div className={`rounded-sm p-3 border ${d?'bg-zinc-800 border-zinc-700':'bg-zinc-50 border-zinc-200'}`}>
                <div className="flex items-center justify-between mb-1.5">
                  <span className={`text-[10px] font-bold uppercase tracking-wider ${d?'text-zinc-400':'text-zinc-500'}`}>Original Audio</span>
                  <span className={`text-[10px] font-bold ${bgVolume === 0 ? (d?'text-red-400':'text-red-500') : (d?'text-emerald-400':'text-emerald-600')}`}>
                    {bgVolume === 0 ? 'OFF' : `${bgVolume}%`}
                  </span>
                </div>
                <input type="range" min={0} max={100} step={5} value={bgVolume}
                  onChange={e => setBgVolume(Number(e.target.value))}
                  data-testid="bg-volume-slider"
                  className="w-full h-1 bg-zinc-200 rounded-sm appearance-none cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:bg-amber-400 [&::-webkit-slider-thumb]:rounded-sm" />
                <div className="flex justify-between text-[9px] text-zinc-400 mt-0.5">
                  <span>Off</span><span>Low</span><span>Full</span>
                </div>
                <p className={`text-[9px] mt-1 ${d?'text-zinc-600':'text-zinc-400'}`}>
                  {bgVolume === 0 ? 'No original audio - only dubbed voice' : 'Keeps background music + sound effects'}
                </p>
              </div>
            )}

            {/* Voice Ducking — movie-style: music gets quieter when voice speaks */}
            {project?.file_type === 'video' && bgVolume > 0 && (
              <label
                htmlFor="voice-duck-toggle"
                className={`flex items-start gap-2 cursor-pointer p-2 rounded-sm border transition-colors ${
                  voiceDuck
                    ? (d ? 'bg-emerald-500/10 border-emerald-500/40' : 'bg-emerald-50 border-emerald-200')
                    : (d ? 'bg-zinc-900 border-zinc-800' : 'bg-white border-black/10')
                }`}
                data-testid="voice-duck-row"
              >
                <input
                  id="voice-duck-toggle"
                  type="checkbox"
                  checked={voiceDuck}
                  onChange={(e) => setVoiceDuck(e.target.checked)}
                  data-testid="voice-duck-toggle"
                  className="w-3.5 h-3.5 mt-0.5 rounded border-black/10 text-emerald-500 focus:ring-emerald-500/30 shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <div className={`text-[11px] font-semibold ${voiceDuck ? (d?'text-emerald-300':'text-emerald-700') : (d?'text-zinc-300':'text-zinc-700')}`}>
                    Voice ducking {voiceDuck ? 'ON' : 'OFF'}
                  </div>
                  <p className={`text-[9px] mt-0.5 ${d?'text-zinc-500':'text-zinc-500'}`}>
                    {voiceDuck
                      ? 'Music auto-quiets (-12dB) while voice speaks — cinema-style clarity'
                      : 'Voice & music stay at full volume (voice may get drowned out)'}
                  </p>
                </div>
              </label>
            )}

            {/* Keep original effort sounds (grunts, gasps, breaths) between lines */}
            {project?.file_type === 'video' && bgVolume > 0 && (() => {
              const keep = project?.keep_efforts !== false;
              return (
                <label
                  htmlFor="keep-efforts-toggle"
                  className={`flex items-start gap-2 cursor-pointer p-2 rounded-sm border transition-colors ${
                    keep
                      ? (d ? 'bg-amber-500/10 border-amber-500/40' : 'bg-amber-50 border-amber-200')
                      : (d ? 'bg-zinc-900 border-zinc-800' : 'bg-white border-black/10')
                  }`}
                  data-testid="keep-efforts-row"
                >
                  <input
                    id="keep-efforts-toggle"
                    type="checkbox"
                    checked={keep}
                    onChange={async (e) => {
                      const val = e.target.checked;
                      setProject(p => (p ? { ...p, keep_efforts: val } : p));
                      try {
                        await axios.patch(`${API}/projects/${projectId}`, { keep_efforts: val }, { headers: { Authorization: `Bearer ${token}` } });
                      } catch { toast.error("Could not save setting"); }
                    }}
                    data-testid="keep-efforts-toggle"
                    className="w-3.5 h-3.5 mt-0.5 rounded border-black/10 text-amber-500 focus:ring-amber-500/30 shrink-0"
                  />
                  <div className="flex-1 min-w-0">
                    <div className={`text-[11px] font-semibold ${keep ? (d?'text-amber-300':'text-amber-700') : (d?'text-zinc-300':'text-zinc-700')}`}>
                      Keep original effort sounds {keep ? 'ON' : 'OFF'} · សំឡេងហឺត/ដកដង្ហើម
                    </div>
                    <p className={`text-[9px] mt-0.5 ${d?'text-zinc-500':'text-zinc-500'}`}>
                      Keeps the actors{"'"} short grunts, gasps and breaths between lines (fights feel alive). Applies on next Generate.
                    </p>
                  </div>
                </label>
              );
            })()}


            {/* Studio Polish — professional mastering pass on final dubbed audio */}
            <label
              htmlFor="studio-polish-toggle"
              className={`flex items-start gap-2 cursor-pointer p-2 rounded-sm border transition-colors ${
                studioPolish
                  ? (d ? 'bg-purple-500/10 border-purple-500/40' : 'bg-purple-50 border-purple-200')
                  : (d ? 'bg-zinc-900 border-zinc-800' : 'bg-white border-black/10')
              }`}
              data-testid="studio-polish-row"
            >
              <input
                id="studio-polish-toggle"
                type="checkbox"
                checked={studioPolish}
                onChange={(e) => setStudioPolish(e.target.checked)}
                data-testid="studio-polish-toggle"
                className="w-3.5 h-3.5 mt-0.5 rounded border-black/10 text-purple-500 focus:ring-purple-500/30 shrink-0"
              />
              <div className="flex-1 min-w-0">
                <div className={`text-[11px] font-semibold flex items-center gap-1 ${studioPolish ? (d?'text-purple-300':'text-purple-700') : (d?'text-zinc-300':'text-zinc-700')}`}>
                  <span>🎙️</span>
                  <span>Studio polish {studioPolish ? 'ON' : 'OFF'}</span>
                </div>
                <p className={`text-[9px] mt-0.5 ${d?'text-zinc-500':'text-zinc-500'}`}>
                  {studioPolish
                    ? 'Pro mastering chain: EQ + compression + limiter — voice sounds broadcast-quality'
                    : 'Raw audio output (no mastering)'}
                </p>
              </div>
            </label>

            {segments.some(s => s.translated || s.custom_audio) && (
              <>
                <button onClick={autoSyncTiming} disabled={!!processingMsg} data-testid="auto-sync-timing-btn"
                  className={`w-full py-2.5 border text-xs font-semibold rounded-sm transition-all disabled:opacity-40 ${d ? 'bg-sky-500/10 border-sky-500/40 text-sky-300 hover:bg-sky-500/20' : 'bg-sky-50 border-sky-200 text-sky-700 hover:bg-sky-100'}`}>
                  🪄 Auto-Sync Timing (fit dub to original)
                </button>
                <p className={`text-[9px] text-center -mt-1 ${d?'text-zinc-500':'text-zinc-500'}`}>
                  Sets per-line speed so the dub fits its time slot — review sliders, then Generate Audio
                </p>

                <button onClick={() => generateAudio(false)} disabled={!!processingMsg} data-testid="generate-audio-btn"
                  className={`w-full py-2.5 border text-xs font-semibold rounded-sm transition-all disabled:opacity-40 ${d ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/20' : 'bg-emerald-50 border-emerald-200 text-emerald-700 hover:bg-emerald-100'}`}>
                  <SpeakerHigh className="w-3.5 h-3.5 inline mr-1" /> Generate Audio (Smart)
                </button>
                <div className="flex gap-1.5 -mt-0.5">
                  <button onClick={() => generateAudio(true)} disabled={!!processingMsg} data-testid="generate-audio-full-btn"
                    className={`flex-1 py-1.5 border text-[10px] font-bold rounded-sm transition-all disabled:opacity-40 ${d ? 'bg-zinc-800 border-zinc-700 text-zinc-400 hover:bg-zinc-700 hover:text-white' : 'bg-zinc-50 border-zinc-200 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-700'}`}>
                    Regen All From Zero
                  </button>
                  <p className={`flex-1 text-[9px] flex items-center ${d?'text-zinc-600':'text-zinc-400'}`}>
                    Smart = skip cached segments
                  </p>
                </div>

                {/* One-tap clone+generate: assigns Kiri clones to matching-gender actors, then audio, then video */}
                <button
                  onClick={generateWithMyClone}
                  disabled={!!processingMsg}
                  data-testid="generate-with-clone-btn"
                  className={`w-full py-2.5 border text-xs font-bold rounded-sm transition-all disabled:opacity-40 flex items-center justify-center gap-1.5 ${
                    d
                      ? 'bg-pink-500/10 border-pink-500/50 text-pink-300 hover:bg-pink-500/20'
                      : 'bg-pink-50 border-pink-300 text-pink-700 hover:bg-pink-100'
                  }`}
                >
                  <span>🎤</span>
                  <span>Generate with Clone Voice</span>
                </button>
                <p className={`text-[9px] text-center -mt-1 ${d?'text-zinc-500':'text-zinc-500'}`}>
                  Upload ref audio in Voice Picker → VoxCPM2 → then click here
                </p>

                {/* One-click Combine: cached clone voices + background music + video */}
                <button
                  onClick={combineCloneBgVideo}
                  disabled={!!processingMsg}
                  data-testid="combine-export-btn"
                  className={`w-full py-2.5 border text-xs font-bold rounded-sm transition-all disabled:opacity-40 flex items-center justify-center gap-1.5 ${
                    d ? 'bg-amber-500/10 border-amber-500/50 text-amber-300 hover:bg-amber-500/20'
                      : 'bg-amber-50 border-amber-300 text-amber-700 hover:bg-amber-100'
                  }`}
                >
                  🎬 Combine Clone + BG Music + Video
                </button>
                <p className={`text-[9px] text-center -mt-1 ${d?'text-zinc-500':'text-zinc-500'}`}>
                  1 click = mix all cached voices + background music → render & preview video
                </p>
              </>
            )}

            {audioUrl && project?.file_type === 'video' && (
              <div className="space-y-2">
                <label className="flex items-center gap-2 cursor-pointer" data-testid="burn-subs-toggle">
                  <input type="checkbox" checked={burnSubs} onChange={(e) => setBurnSubs(e.target.checked)}
                    className="w-3.5 h-3.5 rounded border-black/10 bg-white/5 text-cyan-500 focus:ring-cyan-500/30" />
                  <span className="text-[10px] text-zinc-500">Burn Khmer subtitles into video</span>
                </label>
                <button onClick={generateVideo} disabled={!!processingMsg} data-testid="generate-video-btn"
                  className="w-full py-2.5 bg-violet-50 border border-violet-200 text-violet-700 text-xs font-semibold rounded-sm hover:bg-violet-100 transition-all disabled:opacity-40">
                  <FilmStrip className="w-3.5 h-3.5 inline mr-1" /> Generate Video
                </button>
              </div>
            )}
          </div>

          {/* Preview & Download */}
          {(audioUrl || videoUrl) && (
            <div className={`border-t p-4 space-y-3 ${d?'border-zinc-800':'border-black/10'}`}>
              <div className="flex items-center justify-between">
                <label className="text-[10px] text-zinc-500 uppercase font-semibold tracking-wider block">Output</label>
                {videoUrl && originalVideoUrl && (
                  <button onClick={() => setCompareMode(!compareMode)} data-testid="compare-btn"
                    className={`text-[10px] font-semibold px-2 py-0.5 rounded-sm transition-all ${
                      compareMode ? 'bg-zinc-100 text-zinc-700' : 'text-zinc-500 hover:text-zinc-950'
                    }`}>
                    <Eye className="w-3 h-3 inline mr-0.5" /> Compare
                  </button>
                )}
              </div>
              {compareMode && originalVideoUrl && videoUrl ? (
                <div className="space-y-2">
                  <div>
                    <p className="text-[9px] text-zinc-400 uppercase mb-1">Original</p>
                    <video src={originalVideoUrl} controls className="w-full rounded-sm bg-black" style={{ maxHeight: '180px' }} />
                  </div>
                  <div>
                    <p className="text-[9px] text-cyan-500 uppercase mb-1">Dubbed</p>
                    <video src={videoUrl} controls className="w-full rounded-sm bg-black" style={{ maxHeight: '180px' }} />
                  </div>
                </div>
              ) : (
                <>
                  {videoUrl && (
                    <video ref={dubbedVideoRef} src={videoUrl} controls className="w-full rounded-sm bg-black" style={{ maxHeight: '240px' }} data-testid="video-preview"
                      onTimeUpdate={(e) => setCurrentTime(e.target.currentTime)}
                      onLoadedMetadata={(e) => setVideoDuration(e.target.duration || videoDuration)} />
                  )}
                </>
              )}
              <div className="flex gap-2">
                {audioUrl && (
                  <a href={audioUrl} download={`${project?.title || 'dubbed'}_khmer.wav`} data-testid="download-audio-btn"
                    className="flex-1 py-2 bg-emerald-50 border border-emerald-200 text-emerald-700 text-center text-[11px] font-semibold rounded-sm hover:bg-emerald-100 flex items-center justify-center gap-1">
                    <Download className="w-3 h-3" /> WAV
                  </a>
                )}
                {audioUrl && (
                  <button onClick={downloadMp3} data-testid="download-mp3-btn"
                    className="flex-1 py-2 bg-emerald-50 border border-emerald-200 text-emerald-700 text-center text-[11px] font-semibold rounded-sm hover:bg-emerald-100 flex items-center justify-center gap-1">
                    <MusicNote className="w-3 h-3" /> MP3
                  </button>
                )}
                {videoUrl && (
                  <a href={videoUrl} download={`${project?.title || 'dubbed'}_khmer.mp4`} data-testid="download-video-btn"
                    className="flex-1 py-2 bg-zinc-950/5 border border-zinc-950/15 text-zinc-700 text-center text-[11px] font-semibold rounded-sm hover:bg-zinc-100 flex items-center justify-center gap-1">
                    <Download className="w-3 h-3" /> MP4
                  </a>
                )}
              </div>
              {segments.some(s => s.translated) && (
                <button onClick={downloadSrt} data-testid="download-srt-btn"
                  className="w-full py-2 bg-violet-50 border border-violet-200 text-violet-700 text-[11px] font-semibold rounded-sm hover:bg-violet-100 flex items-center justify-center gap-1">
                  <Subtitles className="w-3 h-3" /> Download SRT Subtitle
                </button>
              )}
              <button onClick={batchExport} data-testid="batch-export-btn"
                className="w-full py-2 bg-amber-50 border border-amber-200 text-amber-700 text-[11px] font-semibold rounded-sm hover:bg-amber-100 flex items-center justify-center gap-1">
                <Package className="w-3 h-3" /> Export All (MP3+MP4+SRT)
              </button>
              {project?.file_type === 'video' && (
                <div className="mt-1 space-y-1.5">
                  <button onClick={extractBackground} disabled={extractingBg} data-testid="extract-bg-btn"
                    className="w-full py-2 bg-pink-50 border border-pink-200 text-pink-700 text-[11px] font-semibold rounded-sm hover:bg-pink-100 disabled:opacity-50 flex items-center justify-center gap-1">
                    {extractingBg ? <><Spinner className="w-3 h-3 animate-spin" /> Removing voice...</> : <><MusicNote className="w-3 h-3" /> Extract Background Audio</>}
                  </button>
                  {bgAudioUrl && (
                    <a href={bgAudioUrl} download={`${project?.title || 'background'}_music.wav`} data-testid="download-bg-audio-btn"
                      className="w-full py-2 bg-pink-100 border border-pink-300 text-pink-800 text-center text-[11px] font-bold rounded-sm hover:bg-pink-200 flex items-center justify-center gap-1">
                      <Download className="w-3 h-3" /> Download Background Music
                    </a>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Extract Background Audio - always visible for videos */}
          {project?.file_type === 'video' && !(audioUrl || videoUrl) && (
            <div className={`border-t p-4 space-y-1.5 ${d?'border-zinc-800':'border-black/10'}`}>
              <button onClick={extractBackground} disabled={extractingBg} data-testid="extract-bg-btn-standalone"
                className="w-full py-2 bg-pink-50 border border-pink-200 text-pink-700 text-[11px] font-semibold rounded-sm hover:bg-pink-100 disabled:opacity-50 flex items-center justify-center gap-1">
                {extractingBg ? <><Spinner className="w-3 h-3 animate-spin" /> Removing voice...</> : <><MusicNote className="w-3 h-3" /> Extract Background Audio</>}
              </button>
              {bgAudioUrl && (
                <a href={bgAudioUrl} download={`${project?.title || 'background'}_music.wav`} data-testid="download-bg-audio-btn-standalone"
                  className="w-full py-2 bg-pink-100 border border-pink-300 text-pink-800 text-center text-[11px] font-bold rounded-sm hover:bg-pink-200 flex items-center justify-center gap-1">
                  <Download className="w-3 h-3" /> Download Background Music
                </a>
              )}
            </div>
          )}
        </div>
        <div className="flex-1 flex flex-col overflow-hidden">
          {/* Actors Panel */}
          {actors.length > 0 && (
            <div className={`border-b p-4 ${d?'bg-zinc-900/50 border-zinc-800':'bg-white/50 border-black/10'}`}>
              <div className="flex items-center gap-4 mb-3 flex-wrap">
                <h3 className="text-[10px] text-zinc-500 uppercase font-semibold tracking-wider flex items-center gap-1.5">
                  <User className="w-3.5 h-3.5" /> Actors
                </h3>
                <button
                  onClick={autoMatchVoices}
                  data-testid="auto-match-voices-btn"
                  className={`px-2.5 py-1 rounded-sm text-[10px] font-bold border flex items-center gap-1 transition-colors ${
                    d
                      ? 'bg-pink-500/10 border-pink-500/40 text-pink-300 hover:bg-pink-500/20'
                      : 'bg-pink-50 border-pink-200 text-pink-700 hover:bg-pink-100'
                  }`}
                  title="Automatically pick a male voice for male actors, female voice for female actors. Uses connected Kiri clones first, then Gemini voices."
                >
                  🤖 Auto-match voices
                </button>
                <button
                  onClick={detectCharacterNames}
                  disabled={detectingChars}
                  data-testid="detect-character-names-btn"
                  className={`px-2.5 py-1 rounded-sm text-[10px] font-bold border flex items-center gap-1 transition-colors disabled:opacity-50 disabled:cursor-wait ${
                    d
                      ? 'bg-amber-500/10 border-amber-500/40 text-amber-300 hover:bg-amber-500/20'
                      : 'bg-amber-50 border-amber-200 text-amber-700 hover:bg-amber-100'
                  }`}
                  title="AI reads your translated script and identifies each speaker's character name (e.g. 'Emperor', 'Tony Stark'). Works for any movie — no external database needed."
                >
                  {detectingChars ? "🔎 Analyzing full script…" : "🎭 Detect character names"}
                </button>
                <button
                  onClick={splitSpeakersByScript}
                  disabled={splittingSpeakers}
                  data-testid="split-speakers-btn"
                  className={`px-2.5 py-1 rounded-sm text-[10px] font-bold border flex items-center gap-1 transition-colors disabled:opacity-50 disabled:cursor-wait ${
                    d
                      ? 'bg-violet-500/10 border-violet-500/40 text-violet-300 hover:bg-violet-500/20'
                      : 'bg-violet-50 border-violet-200 text-violet-700 hover:bg-violet-100'
                  }`}
                  title="Voice clustering sometimes merges similar-sounding characters (e.g. two men) into one speaker. AI re-analyzes the dialogue to split them into separate actors."
                >
                  {splittingSpeakers ? "🔎 Splitting…" : "🔀 Find more characters"}
                </button>
                <button
                  onClick={cleanHallucinations}
                  disabled={cleaningHallucinations}
                  data-testid="clean-hallucinations-btn"
                  className={`px-2.5 py-1 rounded-sm text-[10px] font-bold border flex items-center gap-1 transition-colors disabled:opacity-50 disabled:cursor-wait ${
                    d
                      ? 'bg-rose-500/10 border-rose-500/40 text-rose-300 hover:bg-rose-500/20'
                      : 'bg-rose-50 border-rose-200 text-rose-700 hover:bg-rose-100'
                  }`}
                  title="Remove garbage segments where Whisper hallucinated repeated text like '孔子孔子孔子' or 'Thanks for watching' on silent/music-only video sections."
                >
                  {cleaningHallucinations ? "🧹 Cleaning…" : "🧹 Remove junk segments"}
                </button>
                <button
                  onClick={() => setAddCharOpen(true)}
                  data-testid="add-character-btn"
                  className={`px-2.5 py-1 rounded-sm text-[10px] font-bold border flex items-center gap-1 transition-colors ${
                    d
                      ? 'bg-cyan-500/10 border-cyan-500/40 text-cyan-300 hover:bg-cyan-500/20'
                      : 'bg-cyan-50 border-cyan-200 text-cyan-700 hover:bg-cyan-100'
                  }`}
                  title="Manually add a new character. Useful when AI didn't detect a speaker or you want to plan ahead."
                >
                  ➕ Add character
                </button>
                {actors.map((actor) => {
                  const isMale = actor.gender === 'male';
                  const actorTotal = segments.filter(s => s.speaker === actor.id).reduce((sum, s) => sum + ((s.end || 0) - (s.start || 0)), 0);
                  const mins = Math.floor(actorTotal / 60);
                  const secs = Math.round(actorTotal % 60);
                  return (
                    <div key={`summary-${actor.id}`} className={`flex items-center gap-1.5 px-3 py-1 rounded-sm text-[11px] font-bold border ${
                      isMale
                        ? (d ? 'bg-blue-900/30 text-blue-300 border-blue-700/40' : 'bg-blue-50 text-blue-700 border-blue-200')
                        : (d ? 'bg-pink-900/30 text-pink-300 border-pink-700/40' : 'bg-pink-50 text-pink-700 border-pink-200')
                    }`}>
                      {isMale ? <GenderMale className="w-3 h-3" weight="bold" /> : <GenderFemale className="w-3 h-3" weight="bold" />}
                      {actor.label}:
                      <span className={`font-bold ml-0.5 ${d?'text-white':'text-zinc-950'}`}>
                        {mins > 0 ? `${mins}m ${secs}s` : `${secs}s`}
                      </span>
                    </div>
                  );
                })}
                <div className="ml-auto text-[10px] text-zinc-500">
                  Total: <span className={`font-semibold ${d?'text-white':'text-zinc-950'}`}>
                    {(() => {
                      const t = segments.reduce((sum, s) => sum + ((s.end || 0) - (s.start || 0)), 0);
                      const m = Math.floor(t / 60); const s = Math.round(t % 60);
                      return m > 0 ? `${m}m ${s}s` : `${s}s`;
                    })()}
                  </span>
                </div>
              </div>

              <div className="flex gap-2 overflow-x-auto pb-1">
                {actors.map((actor) => {
                  const isMale = actor.gender === 'male';
                  const actorSegs = segments.filter(s => s.speaker === actor.id);
                  const totalLen = actorSegs.reduce((sum, s) => sum + ((s.end || 0) - (s.start || 0)), 0);
                  const segCount = actorSegs.length;
                  // Glow when this actor's segment is currently playing
                  const isActive = activeSegmentIdx >= 0 && segments[activeSegmentIdx]?.speaker === actor.id;
                  return (
                    <div key={actor.id} data-testid={`actor-card-${actor.id}`}
                      className={`min-w-[185px] rounded-sm p-2.5 transition-all flex-shrink-0 border-l-4 border ${
                        isActive
                          ? (isMale
                              ? (d ? 'bg-blue-900/40 border-blue-400 border-l-blue-300 ring-2 ring-blue-400/50 shadow-lg shadow-blue-500/30' : 'bg-blue-50 border-blue-400 border-l-blue-500 ring-2 ring-blue-400/50 shadow-lg shadow-blue-500/30')
                              : (d ? 'bg-pink-900/40 border-pink-400 border-l-pink-300 ring-2 ring-pink-400/50 shadow-lg shadow-pink-500/30' : 'bg-pink-50 border-pink-400 border-l-pink-500 ring-2 ring-pink-400/50 shadow-lg shadow-pink-500/30'))
                          : isMale
                            ? (d ? 'bg-zinc-800 border-zinc-700 border-l-blue-500' : 'bg-white border-zinc-200 border-l-blue-500')
                            : (d ? 'bg-zinc-800 border-zinc-700 border-l-pink-500' : 'bg-white border-zinc-200 border-l-pink-500')
                      }`}>
                      <div className={`flex items-center gap-1.5 mb-2 pb-2 border-b ${d ? 'border-zinc-700' : 'border-zinc-200'}`}>
                        <div className={`w-7 h-7 rounded-sm flex items-center justify-center ${isMale ? 'bg-blue-100 dark:bg-blue-900/40' : 'bg-pink-100 dark:bg-pink-900/40'}`}>
                          {isMale ? <GenderMale className="w-3.5 h-3.5 text-blue-600 dark:text-blue-400" weight="bold" /> : <GenderFemale className="w-3.5 h-3.5 text-pink-600 dark:text-pink-400" weight="bold" />}
                        </div>
                        <div className="flex-1 min-w-0">
                          <p className={`font-semibold text-[11px] truncate ${d?'text-white':'text-zinc-900'}`}>{actor.label || actor.id}</p>
                          <div className="flex items-center gap-1 mt-0.5">
                            <select data-testid={`actor-gender-${actor.id}`} value={actor.gender || 'female'}
                              onChange={(e) => updateActor(actor.id, 'gender', e.target.value)}
                              className={`text-[9px] font-bold border-none outline-none cursor-pointer rounded px-1 py-0.5 ${
                                isMale ? (d ? 'bg-blue-900/50 text-blue-300' : 'bg-blue-100 text-blue-700') : (d ? 'bg-pink-900/50 text-pink-300' : 'bg-pink-100 text-pink-700')
                              }`}>
                              <option value="female">Female</option>
                              <option value="male">Male</option>
                            </select>
                            {/* One-click swap gender — fixes wrong auto-detection (e.g. boy detected as girl).
                                Also invalidates cached audio for all segments of this actor so re-generation
                                picks the new gender's default voice. */}
                            <button
                              data-testid={`actor-swap-gender-${actor.id}`}
                              title="Swap gender (fix wrong detection)"
                              onClick={async (e) => {
                                e.stopPropagation();
                                const newGender = (actor.gender || 'female') === 'male' ? 'female' : 'male';
                                const newVoice = newGender === 'male' ? 'mms_khmer' : 'mms_khmer_f';
                                // Cascade: actor + all matching segments, and CLEAR cached audio so
                                // the next Generate Audio uses the swapped voice instead of the
                                // old (wrong) cached clip.
                                const updatedActors = actors.map(a => a.id === actor.id
                                  ? { ...a, gender: newGender, voice: newVoice }
                                  : a);
                                const updatedSegs = segments.map(s => s.speaker === actor.id
                                  ? { ...s, gender: newGender, voice: newVoice, audio_path: null }
                                  : s);
                                setActors(updatedActors);
                                setSegments(updatedSegs);
                                try {
                                  await axios.patch(`${API}/projects/${projectId}`,
                                    { actors: updatedActors, segments: updatedSegs },
                                    { headers: { Authorization: `Bearer ${token}` } });
                                  toast.success(`${actor.label || actor.id} → ${newGender}. Re-run "Generate Audio" to apply.`, { duration: 4000 });
                                } catch (err) {
                                  toast.error("Swap save failed — try again");
                                }
                              }}
                              className={`text-[9px] font-bold px-1.5 py-0.5 rounded transition-colors ${
                                d ? 'bg-zinc-700 text-amber-300 hover:bg-amber-900/40 hover:text-amber-200'
                                  : 'bg-zinc-100 text-amber-700 hover:bg-amber-100 hover:text-amber-800'
                              }`}
                            >
                              ⇅ Swap
                            </button>
                            {/* Pitch confidence hint — shown when detection is uncertain (150-180 Hz overlap zone) */}
                            {(() => {
                              const segWithPitch = segments.find(s => s.speaker === actor.id && s.pitch_confidence);
                              if (segWithPitch?.pitch_confidence === 'uncertain') {
                                return (
                                  <span
                                    title={`Pitch ${segWithPitch.pitch_hz}Hz is in the male/female overlap zone — double-check by listening`}
                                    className={`text-[8px] font-bold px-1 py-0.5 rounded cursor-help ${
                                      d ? 'bg-yellow-900/40 text-yellow-300' : 'bg-yellow-50 text-yellow-700'
                                    }`}
                                  >
                                    ?{Math.round(segWithPitch.pitch_hz)}Hz
                                  </span>
                                );
                              }
                              return null;
                            })()}
                            {actor.role && (
                              <span className={`text-[8px] px-1 py-0.5 rounded font-medium ${d?'bg-cyan-900/30 text-cyan-300':'bg-cyan-50 text-cyan-700'}`} data-testid={`actor-role-${actor.id}`}>
                                {actor.role}
                              </span>
                            )}
                            {/* Khmer term-of-address chip — auto-detected from
                                relationships (green ring) or manually edited
                                (cyan ring). Click to edit; empty = dashed
                                placeholder. Drives the translation glossary. */}
                            <KhmerAddressChip
                              actor={actor}
                              d={d}
                              onSave={async (next) => {
                                const trimmed = (next || "").trim();
                                const prevAddress = actor.khmer_address || "";
                                if (trimmed === prevAddress) return;
                                const updated = actors.map(a => a.id === actor.id
                                  ? { ...a, khmer_address: trimmed || undefined, khmer_address_source: trimmed ? 'manual' : undefined }
                                  : a);
                                setActors(updated);
                                try {
                                  await axios.patch(`${API}/projects/${projectId}/actors/${actor.id}/khmer-address`,
                                    { khmer_address: trimmed }, { headers: { Authorization: `Bearer ${token}` } });
                                  toast.success(trimmed ? `Khmer address set: ${trimmed}` : 'Khmer address cleared', { duration: 2500 });
                                } catch (err) {
                                  setActors(actors);
                                  toast.error('Save failed — try again');
                                }
                              }}
                            />
                            {/* Actor mood preset — adds a delivery tag (soft /
                                sweet / light / tender …) to the VoxCPM
                                control_instruction for ALL of this actor's
                                lines. Per-segment style still wins. */}
                            <ActorMoodChip
                              actor={actor}
                              d={d}
                              onSave={async (mood) => {
                                if ((actor.mood || "") === (mood || "")) return;
                                const updatedActors = actors.map(a => a.id === actor.id
                                  ? { ...a, mood: mood || undefined }
                                  : a);
                                // Clear cached audio for this actor's segments so the
                                // next Combine actually uses the new mood (UI mirror
                                // of what the backend does on PATCH).
                                const updatedSegs = segments.map(s => s.speaker === actor.id
                                  ? { ...s, audio_path: null }
                                  : s);
                                setActors(updatedActors);
                                setSegments(updatedSegs);
                                try {
                                  await axios.patch(`${API}/projects/${projectId}/actors/${actor.id}/mood`,
                                    { mood: mood || "" }, { headers: { Authorization: `Bearer ${token}` } });
                                  toast.success(mood ? `Mood: ${mood} — re-Combine to apply` : 'Mood cleared', { duration: 3000 });
                                } catch (err) {
                                  setActors(actors); setSegments(segments);
                                  toast.error('Mood save failed — try again');
                                }
                              }}
                            />
                          </div>
                        </div>
                        <button
                          onClick={(e) => { e.stopPropagation(); deleteActor(actor.id); }}
                          data-testid={`actor-delete-${actor.id}`}
                          title={`Delete ${actor.label}`}
                          className={`flex-shrink-0 w-6 h-6 rounded-sm flex items-center justify-center text-[14px] transition-colors ${
                            d ? 'text-zinc-500 hover:bg-red-900/30 hover:text-red-400' : 'text-zinc-400 hover:bg-red-50 hover:text-red-600'
                          }`}
                        >×</button>
                      </div>

                      <div className={`rounded-sm px-2 py-1.5 mb-2 border cursor-pointer transition-all ${
                        speakerFilter === actor.id
                          ? (d ? 'bg-emerald-900/30 border-emerald-600 ring-1 ring-emerald-500' : 'bg-emerald-50 border-emerald-400 ring-1 ring-emerald-400')
                          : isMale ? (d ? 'bg-blue-900/20 border-blue-800/30 hover:border-blue-600' : 'bg-blue-50 border-blue-200 hover:border-blue-400') : (d ? 'bg-pink-900/20 border-pink-800/30 hover:border-pink-600' : 'bg-pink-50 border-pink-200 hover:border-pink-400')
                      }`} onClick={() => setSpeakerFilter(speakerFilter === actor.id ? null : actor.id)}
                        data-testid={`actor-filter-lines-${actor.id}`}
                        title={speakerFilter === actor.id ? "Click to show all lines" : `Click to show only ${actor.label || actor.id} lines`}>
                        <div className="flex items-center justify-between">
                          <span className={`text-[9px] font-semibold ${
                            speakerFilter === actor.id ? (d ? 'text-emerald-300' : 'text-emerald-600') : isMale ? (d?'text-blue-300':'text-blue-600') : (d?'text-pink-300':'text-pink-600')
                          }`}>
                            {speakerFilter === actor.id ? '✓ ' : ''}{segCount} {segCount === 1 ? 'line' : 'lines'}
                          </span>
                          <span className={`text-[10px] font-bold ${isMale ? (d?'text-blue-200':'text-blue-700') : (d?'text-pink-200':'text-pink-700')}`}>
                            {totalLen < 60 ? `${totalLen.toFixed(1)}s` : `${Math.floor(totalLen / 60)}m ${Math.round(totalLen % 60)}s`}
                          </span>
                        </div>
                      </div>

                      {/* 🎤 Batch regenerate: one click redoes ALL of this actor's lines with their current voice */}
                      {segCount > 0 && (() => {
                        const isThisOneRunning = batchRegenActorId === actor.id;
                        const isOtherRunning = batchRegenActorId && batchRegenActorId !== actor.id;
                        return (
                          <button
                            onClick={(e) => { e.stopPropagation(); batchRegenAllForActor(actor.id); }}
                            disabled={!!batchRegenActorId}
                            data-testid={`actor-batch-regen-${actor.id}`}
                            className={`w-full mb-2 px-2 py-1 text-[10px] font-bold rounded-md border transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-1 ${
                              d ? 'bg-emerald-900/30 border-emerald-700 text-emerald-200 hover:bg-emerald-900/50' : 'bg-emerald-50 border-emerald-300 text-emerald-700 hover:bg-emerald-100'
                            }`}
                            title={`Regenerate all ${segCount} line${segCount === 1 ? '' : 's'} for this actor with the current voice`}
                          >
                            {isThisOneRunning && batchRegenProgress
                              ? `🎤 ${batchRegenProgress.done}/${batchRegenProgress.total}…`
                              : isOtherRunning ? '⏳ Wait…' : `🎤 Regen all ${segCount} lines`}
                          </button>
                        );
                      })()}

                      <div className="space-y-1.5">
                        {!actor.custom_voice && (() => {
                          // Show the actor's CURRENT voice provider + selection,
                          // not just Edge. Without this, picking VoxCPM Clone or
                          // Gemini/Kiri/etc. wouldn't reflect in the card.
                          const prov = actor.tts_provider
                            || (actor.kiri_voice || actor.kiri_clone_id ? "kiri"
                              : actor.gemini_voice ? "gemini"
                              : actor.gcloud_voice ? "gcloud"
                              : "edge");
                          let badgeLabel = "Edge";
                          let badgeClass = d ? "bg-zinc-600 text-zinc-300" : "bg-zinc-200 text-zinc-600";
                          let voiceText = (isMale ? maleVoices : femaleVoices).find(v => v.id === actor.voice)?.name || actor.voice || "Select voice";
                          if (prov === "voxcpm") {
                            if (actor.voxcpm_reference_audio) {
                              const fname = String(actor.voxcpm_reference_audio).split("/").pop().split("\\").pop() || "";
                              const isAuto = fname.startsWith("voxcpm_auto_ref_");
                              badgeLabel = "🎙️ Clone";
                              badgeClass = d ? "bg-emerald-900/40 text-emerald-300" : "bg-emerald-100 text-emerald-700";
                              const isLib = String(actor.voxcpm_reference_audio).includes("voice_library/");
                              if (isLib) badgeLabel = "📚 Library";
                              const disp = isLib && actor.voxcpm_voice_name ? actor.voxcpm_voice_name.replace(/^Library: /, "") : fname;
                              voiceText = isAuto ? "Auto from source video" : (disp.length > 24 ? disp.slice(0, 22) + "…" : disp);
                            } else {
                              badgeLabel = "VoxCPM";
                              badgeClass = d ? "bg-purple-900/40 text-purple-300" : "bg-purple-100 text-purple-700";
                              voiceText = actor.voxcpm_instruction || "Voice design";
                            }
                          } else if (prov === "kiri") {
                            badgeLabel = actor.kiri_clone_id ? "🎤 Kiri Clone" : "Kiri";
                            badgeClass = d ? "bg-orange-900/40 text-orange-300" : "bg-orange-100 text-orange-700";
                            voiceText = actor.kiri_voice_display || actor.kiri_voice || "Kiri voice";
                          } else if (prov === "gemini") {
                            badgeLabel = "Gemini";
                            badgeClass = d ? "bg-violet-900/40 text-violet-300" : "bg-violet-100 text-violet-700";
                            voiceText = actor.gemini_voice_display || actor.gemini_voice || "Gemini voice";
                          } else if (prov === "gcloud") {
                            badgeLabel = "GCloud";
                            badgeClass = d ? "bg-blue-900/40 text-blue-300" : "bg-blue-100 text-blue-700";
                            voiceText = actor.gcloud_voice || "Google voice";
                          }
                          return (
                            <div className="flex items-center gap-1">
                              <div className={`flex-1 text-[10px] px-1.5 py-1 border rounded-md truncate ${d?'bg-zinc-700 text-zinc-200 border-zinc-600':'bg-zinc-50 text-zinc-700 border-zinc-300'}`}>
                                <span className="flex items-center gap-1">
                                  <span className={`text-[8px] font-bold px-1 py-0.5 rounded ${badgeClass}`}>{badgeLabel}</span>
                                  <span className="truncate">{voiceText}</span>
                                </span>
                              </div>
                              {prov === "voxcpm" && actor.voxcpm_reference_audio &&
                                String(actor.voxcpm_reference_audio).split("/").pop().startsWith("voxcpm_auto_ref_") && (
                                <button
                                  onClick={async () => {
                                    if (!window.confirm("Re-extract a fresh denoised clone reference from the source video for this actor?")) return;
                                    try {
                                      await axios.post(
                                        `${API}/projects/${projectId}/actors/${actor.id}/reset-clone-reference`,
                                        null,
                                        { headers: { Authorization: `Bearer ${token}` } }
                                      );
                                      // Refresh project data so UI shows the cleared reference
                                      const p = await axios.get(`${API}/projects/${projectId}`, { headers: { Authorization: `Bearer ${token}` } });
                                      if (p.data?.actors) setActors(p.data.actors);
                                      toast.success("Clone reference cleared. Next regenerate will create a fresh denoised reference.", { duration: 4500 });
                                    } catch (e) {
                                      toast.error("Failed to reset clone reference: " + (e?.response?.data?.detail || e.message));
                                    }
                                  }}
                                  title="Re-extract clone reference from source video (with denoising)"
                                  className={`px-1.5 py-1 text-[9px] rounded-md border transition-colors ${d?'bg-emerald-900/30 border-emerald-700 text-emerald-300 hover:bg-emerald-900/50':'bg-emerald-50 border-emerald-200 text-emerald-700 hover:bg-emerald-100'}`}
                                >
                                  ↻
                                </button>
                              )}
                              <button onClick={() => openVoicePicker(actor.id)} data-testid={`actor-browse-voices-${actor.id}`}
                                className={`px-2 py-1 text-[9px] font-bold rounded-md border transition-colors ${d?'bg-cyan-900/30 border-cyan-700 text-cyan-300 hover:bg-cyan-900/50':'bg-cyan-50 border-cyan-200 text-cyan-700 hover:bg-cyan-100'}`}>
                                Browse
                              </button>
                              <button onClick={() => setSaveLibActor(actor)} data-testid={`actor-save-library-${actor.id}`}
                                title="Save this actor's voice to the shared Voice Library"
                                className={`px-2 py-1 text-[9px] font-bold rounded-md border transition-colors ${d?'bg-emerald-900/30 border-emerald-700 text-emerald-300 hover:bg-emerald-900/50':'bg-emerald-50 border-emerald-200 text-emerald-700 hover:bg-emerald-100'}`}>
                                + Library
                              </button>
                            </div>
                          );
                        })()}
                        {actor.custom_voice ? (
                          <div className={`flex items-center gap-1 px-2 py-1 rounded-md border ${d?'bg-emerald-900/20 border-emerald-700/30':'bg-emerald-50 border-emerald-200'}`}>
                            <CheckCircle className={`w-3 h-3 flex-shrink-0 ${d?'text-emerald-400':'text-emerald-600'}`} weight="fill" />
                            <span className={`text-[9px] font-semibold flex-1 ${d?'text-emerald-300':'text-emerald-700'}`}>Your Voice</span>
                            <button data-testid={`actor-remove-voice-${actor.id}`} onClick={() => removeActorVoice(actor.id)}
                              className="text-red-400 hover:text-red-600 text-[9px]">Remove</button>
                          </div>
                        ) : (
                          <div>
                            {recordingActorId === actor.id ? (
                              <button onClick={stopRecording} data-testid={`actor-stop-record-${actor.id}`}
                                className="w-full flex items-center justify-center gap-1 px-2 py-1 bg-red-100 dark:bg-red-900/30 border border-red-300 dark:border-red-700 text-red-600 dark:text-red-400 text-[9px] font-semibold rounded-md animate-pulse">
                                <Stop className="w-2.5 h-2.5" weight="fill" /> Stop ({recordingTime.toFixed(1)}s)
                              </button>
                            ) : (
                              <div className="flex gap-1">
                                <label data-testid={`actor-upload-voice-${actor.id}`}
                                  className={`cursor-pointer flex-1 flex items-center justify-center gap-1 px-1.5 py-1 border text-[9px] font-semibold transition-colors rounded-md ${d?'bg-zinc-700 border-zinc-600 text-zinc-200 hover:bg-zinc-600':'bg-zinc-50 border-zinc-300 text-zinc-700 hover:bg-zinc-100'}`}>
                                  <input type="file" accept="audio/*" className="hidden"
                                    onChange={(e) => { const f = e.target.files?.[0]; if (f) uploadActorVoice(actor.id, f); }} />
                                  <Upload className="w-2.5 h-2.5" /> Upload
                                </label>
                                <button onClick={() => startRecording(null, actor.id)} data-testid={`actor-record-voice-${actor.id}`}
                                  className={`flex-1 flex items-center justify-center gap-1 px-1.5 py-1 border text-[9px] font-semibold transition-colors rounded-md ${d?'bg-red-900/30 border-red-700 text-red-400 hover:bg-red-900/50':'bg-red-50 border-red-200 text-red-600 hover:bg-red-100'}`}>
                                  <Record className="w-2.5 h-2.5" weight="fill" /> Rec
                                </button>
                              </div>
                            )}
                            <div className="mt-1">
                              <div className="flex gap-1">
                                <input type="text" placeholder="YouTube URL..."
                                  value={ytLoading === actor.id ? "Downloading..." : ytUrl}
                                  onChange={(e) => setYtUrl(e.target.value)}
                                  disabled={ytLoading === actor.id}
                                  data-testid={`actor-yt-url-${actor.id}`}
                                  className={`flex-1 px-1.5 py-1 border rounded-md text-[9px] outline-none ${d?'bg-zinc-700 border-zinc-600 text-zinc-200 placeholder-zinc-500':'bg-zinc-50 border-zinc-300 text-zinc-700 placeholder-zinc-400'} ${ytLoading === actor.id ? 'opacity-50' : ''}`} />
                                <button onClick={() => extractYoutubeVoice(actor.id)}
                                  disabled={ytLoading === actor.id}
                                  data-testid={`actor-yt-extract-${actor.id}`}
                                  className={`px-1.5 py-1 border text-[9px] font-semibold rounded-md transition-colors ${ytLoading === actor.id ? 'opacity-50' : ''} ${d?'bg-red-900/30 border-red-700 text-red-400':'bg-red-50 border-red-200 text-red-600'}`}>
                                  YT
                                </button>
                              </div>
                            </div>
                          </div>
                        )}

                        {actorSegs.length > 0 && (
                          <button data-testid={`actor-download-script-${actor.id}`}
                            onClick={() => {
                              const LINES_PER_PAGE = 15;
                              const totalPages = Math.ceil(actorSegs.length / LINES_PER_PAGE);
                              const fmtTime = (s) => { const m = Math.floor(s / 60); const sec = Math.round(s % 60); return m > 0 ? `${m}:${String(sec).padStart(2,'0')}` : `0:${String(sec).padStart(2,'0')}`; };
                              const fmtDur = (t) => t < 60 ? `${t.toFixed(0)}s` : `${Math.floor(t / 60)}m ${Math.round(t % 60)}s`;
                              let output = `========================================\n  ${actor.label || actor.id} - Full Script\n  Total: ${segCount} lines, ${fmtDur(totalLen)}\n========================================\n\n`;
                              for (let page = 0; page < totalPages; page++) {
                                const start = page * LINES_PER_PAGE;
                                const end = Math.min(start + LINES_PER_PAGE, actorSegs.length);
                                const pageSegs = actorSegs.slice(start, end);
                                const pageTime = pageSegs.reduce((sum, s) => sum + ((s.end || 0) - (s.start || 0)), 0);
                                output += `--- Page ${page + 1} of ${totalPages} (${fmtDur(pageTime)}) ---\n\n`;
                                pageSegs.forEach((s) => {
                                  const text = s.translated || s.original || '(no text)';
                                  const dur = ((s.end || 0) - (s.start || 0)).toFixed(1);
                                  output += `${fmtTime(s.start || 0)} [${dur}s]  ${text}\n\n`;
                                });
                                output += `\n`;
                              }
                              const blob = new Blob([output], { type: 'text/plain' });
                              const url = URL.createObjectURL(blob);
                              const a = document.createElement('a'); a.href = url; a.download = `${(actor.label || actor.id).replace(/\s/g, '_')}_script.txt`; a.click();
                              URL.revokeObjectURL(url);
                            }}
                            className={`w-full flex items-center justify-center gap-1 px-1.5 py-0.5 text-[8px] border rounded-md transition-colors mt-1 ${d?'text-zinc-400 hover:text-white border-zinc-700 hover:border-zinc-500':'text-zinc-500 hover:text-zinc-900 border-zinc-200 hover:border-zinc-400'}`}>
                            <Download className="w-2 h-2" /> Script
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Search & Tools Bar */}
          {segments.length > 0 && (
            <div className={`border-b px-4 py-2 flex items-center gap-3 ${d?'bg-zinc-900/50 border-zinc-800':'bg-white/50 border-black/10'}`}>
              <div className="relative flex-1 max-w-xs">
                <MagnifyingGlass className="w-3.5 h-3.5 text-zinc-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input type="text" value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search segments..." data-testid="search-segments"
                  className={`w-full border rounded-sm pl-8 pr-3 py-1.5 text-xs placeholder-zinc-400 outline-none ${d?'bg-zinc-800 border-zinc-700 text-white focus:border-zinc-500':'bg-zinc-50 border-black/10 text-zinc-950 focus:border-zinc-400'}`} />
              </div>
              {selectedSegments.size >= 2 && (
                <button onClick={mergeSelected} data-testid="merge-segments-btn"
                  className="px-3 py-1.5 bg-orange-500/10 border border-orange-500/20 text-orange-400 text-[11px] font-semibold rounded-sm hover:bg-orange-500/20 flex items-center gap-1 transition-colors">
                  <ArrowsMerge className="w-3.5 h-3.5" /> Merge ({selectedSegments.size})
                </button>
              )}
              {selectedSegments.size > 0 && (
                <button onClick={() => setSelectedSegments(new Set())}
                  className="text-[10px] text-zinc-500 hover:text-zinc-950 transition-colors">
                  Clear selection
                </button>
              )}
              <span className="text-[10px] text-zinc-400 ml-auto">
                {speakerFilter
                  ? <span className="flex items-center gap-1.5">
                      <span className={`text-emerald-600 font-bold`}>{filteredSegments.length} of {segments.length} lines</span>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded-sm cursor-pointer ${d ? 'bg-emerald-900/40 text-emerald-400' : 'bg-emerald-50 text-emerald-700'}`}>
                        {actors.find(a => a.id === speakerFilter)?.label || speakerFilter}
                      </span>
                      <button onClick={() => setSpeakerFilter(null)} className="text-red-400 hover:text-red-600 text-[10px] font-bold" data-testid="clear-speaker-filter">✕ Clear</button>
                    </span>
                  : searchQuery ? `${filteredSegments.length} of ${segments.length}` : `${segments.length} segments`}
              </span>
            </div>
          )}

          {/* Subtitle Table */}
          <div className="flex-1 overflow-auto">
            <table className="w-full text-xs" data-testid="subtitle-table">
              <thead className={`sticky top-0 z-10 ${d?'bg-zinc-900':'bg-white'}`}>
                <tr className={`text-[10px] uppercase tracking-wider ${d?'text-zinc-500':'text-zinc-400'}`}>
                  <th className="px-1 py-2.5 text-center w-7"></th>
                  <th className="px-2 py-2.5 text-left w-7"></th>
                  <th className="px-2 py-2.5 text-left w-8">#</th>
                  <th className="px-2 py-2.5 text-left w-14">Start</th>
                  <th className="px-2 py-2.5 text-left w-14">End</th>
                  <th className="px-2 py-2.5 text-left w-14">Length</th>
                  <th className="px-2 py-2.5 text-left">Original</th>
                  <th className="px-2 py-2.5 text-left">Khmer (Translated)</th>
                  <th className="px-2 py-2.5 text-left w-24">Speaker</th>
                  <th className="px-2 py-2.5 text-left w-16">Voice</th>
                  <th className="px-2 py-2.5 text-center w-20">Speed</th>
                  <th className="px-2 py-2.5 text-left w-32">Add Voice</th>
                  <th className="px-2 py-2.5 text-center w-8"></th>
                </tr>
              </thead>
              <tbody>
                {segments.length === 0 ? (
                  <tr>
                    <td colSpan={13} className="text-center py-24 text-zinc-400">
                      <VideoCamera className={`w-10 h-10 mx-auto mb-3 ${d?'text-zinc-600':'text-zinc-300'}`} weight="duotone" />
                      <p className="text-sm">Upload a video and detect speakers to get started</p>
                    </td>
                  </tr>
                ) : (
                  filteredSegments.map((seg) => {
                    const idx = seg._origIdx;
                    const actor = actors.find(a => a.id === seg.speaker);
                    const hasCustom = actor?.custom_voice || seg.custom_audio;
                    const isSelected = selectedSegments.has(idx);
                    const speakerIdx = actors.findIndex(a => a.id === seg.speaker);
                    const rowColors = ['border-l-cyan-500/40', 'border-l-pink-500/40', 'border-l-amber-500/40', 'border-l-emerald-500/40', 'border-l-purple-500/40', 'border-l-rose-500/40'];
                    const rowColor = rowColors[speakerIdx >= 0 ? speakerIdx % rowColors.length : 0];
                    return (
                      <tr key={idx} className={`border-b transition-colors border-l-2 ${rowColor} ${isSelected ? 'bg-cyan-500/5' : ''} ${selectedSegmentIdx === idx ? (d?'bg-cyan-500/15 ring-1 ring-cyan-500/60':'bg-cyan-100/50 ring-1 ring-cyan-500/60') : (activeSegmentIdx === idx ? (d?'bg-cyan-500/10 ring-1 ring-cyan-500/40':'bg-cyan-50 ring-1 ring-cyan-400/50') : '')} ${d?'border-b-zinc-800 hover:bg-zinc-800/50':'border-b-black/5 hover:bg-white'}`}
                        onDoubleClick={() => setSelectedSegmentIdx(idx)}
                        data-testid={`segment-row-${idx}`}>
                        <td className="px-1 py-2">
                          <input type="checkbox" checked={isSelected} onChange={() => toggleSelect(idx)}
                            data-testid={`segment-select-${idx}`}
                            className="w-3 h-3 rounded border-black/10 bg-white/5 text-cyan-500 focus:ring-cyan-500/30 cursor-pointer" />
                        </td>
                        <td className="px-1 py-2">
                          <div className="flex items-center gap-0.5">
                            <button onClick={() => previewLine(idx)} disabled={previewingIdx !== null}
                              data-testid={`segment-play-${idx}`}
                              className={`w-6 h-6 rounded-sm flex items-center justify-center transition-all ${
                                previewingIdx === idx ? 'bg-zinc-100 text-zinc-700 animate-pulse' : 'text-zinc-400 hover:text-zinc-700 hover:bg-zinc-50'
                              }`}>
                              <Play className="w-3 h-3" weight="fill" />
                            </button>
                            <button onClick={() => seekToTime(seg.start || 0, true)}
                              data-testid={`segment-seek-${idx}`}
                              title="Jump video to this segment"
                              className="w-6 h-6 rounded-sm flex items-center justify-center transition-all text-zinc-300 hover:text-cyan-600 hover:bg-cyan-50">
                              <FilmStrip className="w-3 h-3" />
                            </button>
                            <button onClick={() => regenerateSegment(idx)} disabled={regenIdx !== null}
                              data-testid={`segment-regen-${idx}`}
                              title="Regenerate audio for this line"
                              className={`w-6 h-6 rounded-sm flex items-center justify-center transition-all ${
                                regenIdx === idx
                                  ? 'bg-emerald-100 text-emerald-600 animate-spin'
                                  : 'text-zinc-300 hover:text-emerald-600 hover:bg-emerald-50'
                              }`}>
                              <ArrowsClockwise className="w-3 h-3" />
                            </button>
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-zinc-400 font-mono">{idx + 1}</td>
                        <td className="px-3 py-2.5 text-zinc-500 font-mono">{fmt(seg.start || 0)}</td>
                        <td className="px-3 py-2.5 text-zinc-500 font-mono">{fmt(seg.end || 0)}</td>
                        <td className="px-3 py-2.5">
                          <span className="text-amber-700 font-mono font-semibold text-[11px]">
                            {((seg.end || 0) - (seg.start || 0)).toFixed(1)}s
                          </span>
                        </td>
                        <td className="px-3 py-2.5">
                          <input type="text" value={seg.original || ""} onChange={(e) => updateSegment(idx, "original", e.target.value)}
                            className={`w-full bg-transparent border-b border-transparent hover:border-black/10 focus:border-zinc-400 outline-none py-0.5 text-xs ${d?'text-zinc-200':'text-zinc-950'}`} />
                        </td>
                        <td className="px-3 py-2.5">
                          <input type="text" value={seg.translated || ""} onChange={(e) => updateSegment(idx, "translated", e.target.value)}
                            className={`w-full bg-transparent border-b border-transparent hover:border-black/10 focus:border-zinc-400 outline-none py-0.5 text-xs ${d?'text-zinc-300':'text-zinc-700/90'}`} />
                        </td>
                        <td className="px-3 py-2.5">
                          <select value={seg.speaker || ''} data-testid={`segment-speaker-${idx}`}
                            onChange={(e) => {
                              const newSpeaker = e.target.value;
                              const newActor = actors.find(a => a.id === newSpeaker);
                              const newGender = newActor?.gender || 'female';
                              const newVoice = newActor?.voice || (newGender === 'male' ? 'mms_khmer' : 'mms_khmer_f');
                              const updated = [...segments];
                              updated[idx] = { ...updated[idx], speaker: newSpeaker, gender: newGender, voice: newVoice };
                              setSegments(updated);
                              axios.patch(`${API}/projects/${projectId}`, { segments: updated }, { headers: { Authorization: `Bearer ${token}` } }).catch(() => {});
                            }}
                            className={`px-2 py-0.5 rounded-sm text-[10px] font-semibold border cursor-pointer outline-none ${
                              seg.gender === 'male'
                                ? (d ? 'bg-blue-900/30 text-blue-300 border-blue-700/40' : 'bg-blue-50 text-blue-700 border-blue-200')
                                : (d ? 'bg-pink-900/30 text-pink-300 border-pink-700/40' : 'bg-pink-50 text-pink-700 border-pink-200')
                            }`}>
                            {actors.map(a => (
                              <option key={a.id} value={a.id}>{a.label || a.id}</option>
                            ))}
                          </select>
                        </td>
                        <td className="px-3 py-2.5">
                          {hasCustom ? (
                            <span className="text-emerald-700 text-[10px] font-semibold flex items-center gap-0.5">
                              <CheckCircle className="w-3 h-3" weight="fill" /> Custom
                            </span>
                          ) : (
                            <span className="text-zinc-500 text-[10px]">{actor?.voice || seg.voice}</span>
                          )}
                        </td>
                        <td className="px-2 py-2.5 text-center">
                          <select value={fmtSpeed(seg.speed)} data-testid={`segment-speed-${idx}`}
                            onChange={(e) => updateSegment(idx, "speed", e.target.value)}
                            className={`text-[9px] px-1 py-0.5 border rounded outline-none cursor-pointer ${
                              fmtSpeed(seg.speed) !== '1.0'
                                ? (d ? 'bg-amber-900/30 border-amber-700/40 text-amber-300' : 'bg-amber-50 border-amber-300 text-amber-700')
                                : (d ? 'bg-zinc-800 border-zinc-700 text-zinc-400' : 'bg-zinc-50 border-zinc-200 text-zinc-500')
                            }`}>
                            <option value="0.5">0.5x</option>
                            <option value="0.6">0.6x</option>
                            <option value="0.7">0.7x</option>
                            <option value="0.8">0.8x</option>
                            <option value="0.9">0.9x</option>
                            <option value="1.0">1.0x</option>
                            <option value="1.1">1.1x</option>
                            <option value="1.2">1.2x</option>
                            <option value="1.3">1.3x</option>
                            <option value="1.4">1.4x</option>
                            <option value="1.5">1.5x</option>
                            <option value="1.6">1.6x</option>
                            <option value="1.7">1.7x</option>
                            <option value="1.8">1.8x</option>
                            <option value="1.9">1.9x</option>
                            <option value="2.0">2.0x</option>
                          </select>
                        </td>
                        <td className="px-3 py-2.5">
                          {seg.custom_audio ? (
                            <div className="flex items-center gap-1.5">
                              <span className="text-emerald-700 text-[10px] font-semibold flex items-center gap-0.5">
                                <CheckCircle className="w-3 h-3" weight="fill" /> Uploaded
                              </span>
                              <button onClick={() => updateSegment(idx, "custom_audio", null)}
                                data-testid={`segment-remove-voice-${idx}`}
                                className="text-red-400/50 hover:text-red-600 text-[10px]">
                                Remove
                              </button>
                            </div>
                          ) : (() => {
                            const len = (seg.end || 0) - (seg.start || 0);
                            const script = seg.translated || seg.original || '';
                            const isRecording = recordingIdx === idx;
                            return (
                              <div className="flex flex-col gap-1 max-w-[240px]">
                                {script && (
                                  <p className="text-zinc-400 text-[9px] leading-snug italic truncate" title={script}>
                                    Say: "{script}"
                                  </p>
                                )}
                                {isRecording ? (
                                  <button onClick={stopRecording} data-testid={`segment-stop-record-${idx}`}
                                    className="inline-flex items-center gap-1 px-2.5 py-1 bg-red-500/15 border border-red-500/25 text-red-400 text-[10px] font-semibold rounded-md animate-pulse">
                                    <Stop className="w-3 h-3" weight="fill" /> Stop ({recordingTime.toFixed(1)}s)
                                  </button>
                                ) : (
                                  <div className="flex items-center gap-1.5">
                                    <label data-testid={`segment-upload-voice-${idx}`}
                                      className="cursor-pointer inline-flex items-center gap-1 px-2 py-1 bg-cyan-500/8 border border-cyan-500/15 text-zinc-700 text-[10px] font-semibold hover:bg-zinc-950/5 transition-colors rounded-md">
                                      <input type="file" accept="audio/*" className="hidden"
                                        onChange={async (e) => {
                                          const file = e.target.files?.[0]; if (!file) return;
                                          const fd = new FormData(); fd.append('file', file); fd.append('segment_id', String(idx));
                                          try {
                                            const r = await axios.post(`${API}/projects/${projectId}/upload-segment-audio`, fd,
                                              { headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'multipart/form-data' } });
                                            const updated = [...segments]; updated[idx].custom_audio = r.data.audio_path; setSegments(updated);
                                            toast.success("Voice uploaded!");
                                          } catch { toast.error("Upload failed"); }
                                        }} />
                                      <Upload className="w-3 h-3" />
                                    </label>
                                    <button onClick={() => startRecording(idx, null)} data-testid={`segment-record-voice-${idx}`}
                                      className="inline-flex items-center gap-1 px-2 py-1 bg-red-500/8 border border-red-500/15 text-red-400 text-[10px] font-semibold hover:bg-red-500/15 transition-colors rounded-md">
                                      <Record className="w-3 h-3" weight="fill" /> Rec
                                    </button>
                                    <span className="text-amber-700/70 text-[9px] whitespace-nowrap">~{len.toFixed(1)}s</span>
                                  </div>
                                )}
                              </div>
                            );
                          })()}
                        </td>
                        <td className="px-1 py-2 text-center">
                          <button onClick={() => splitSegment(idx)} data-testid={`segment-split-${idx}`}
                            title="Split segment"
                            className="w-6 h-6 rounded-sm flex items-center justify-center text-zinc-300 hover:text-amber-700 hover:bg-zinc-50 transition-all">
                            <Scissors className="w-3 h-3" />
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {audioUrl && (
        <div className={`border-t px-4 py-2 flex items-center gap-3 ${d?'bg-zinc-900 border-zinc-800':'bg-white border-black/10'}`}>
          <SpeakerHigh className={`w-4 h-4 flex-shrink-0 ${d?'text-zinc-300':'text-zinc-700'}`} />
          <audio ref={audioRef} src={audioUrl} controls className="flex-1 h-7 opacity-80" />
        </div>
      )}

      <SaveToLibraryModal open={!!saveLibActor} actor={saveLibActor} onClose={() => setSaveLibActor(null)}
        projectId={projectId} token={token} isDark={d} />
      <VoicePickerModal
        open={voicePickerOpen}
        onClose={() => setVoicePickerOpen(false)}
        onSelect={handleVoiceSelect}
        actorGender={actors.find(a => a.id === voicePickerActorId)?.gender || "female"}
        actorName={voicePickerActorId}
        targetLanguage={targetLanguage}
        isDark={d}
        token={token}
      />

      {/* 🎭 Character-name detection review modal (Strategy B+C) */}
      {charNameModal && (
        <div
          data-testid="char-name-modal"
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
          onClick={(e) => { if (e.target === e.currentTarget) setCharNameModal(null); }}
        >
          <div className={`w-full max-w-2xl max-h-[85vh] overflow-hidden rounded-lg shadow-2xl flex flex-col ${d?'bg-zinc-900 border border-zinc-700':'bg-white border border-zinc-200'}`}>
            <div className={`px-5 py-3 border-b flex items-center justify-between ${d?'border-zinc-700':'border-zinc-200'}`}>
              <div>
                <h3 className={`text-sm font-bold ${d?'text-white':'text-zinc-950'}`}>
                  AI Character Detection
                </h3>
                <p className={`text-[11px] mt-0.5 ${d?'text-zinc-400':'text-zinc-500'}`}>
                  {charNameModal.analysisMode === "multi_pass"
                    ? `Multi-pass analysis of ${charNameModal.totalLines} dialogue lines`
                    : "Full script analysis"
                  } — Review names, play voice samples, then Apply.
                </p>
              </div>
              <button
                data-testid="char-name-modal-close"
                onClick={() => setCharNameModal(null)}
                className={`text-lg leading-none px-2 py-1 rounded ${d?'text-zinc-400 hover:text-white hover:bg-zinc-800':'text-zinc-500 hover:text-zinc-950 hover:bg-zinc-100'}`}
              >x</button>
            </div>
            <div className="flex-1 overflow-y-auto px-5 py-3 space-y-3">
              {charNameModal.detections.map((d0) => {
                const actor = actors.find(a => a.id === d0.speaker_id);
                const isMale = (d0.gender || actor?.gender) === "male";
                const conf = d0.confidence || 0;
                const confPercent = Math.round(conf * 100);
                const confColor = conf >= 0.75 ? 'emerald' : conf >= 0.5 ? 'amber' : 'red';
                const lineCount = d0.line_count || 0;
                const totalTime = d0.total_time || 0;
                const mins = Math.floor(totalTime / 60);
                const secs = Math.round(totalTime % 60);
                const timeStr = mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
                return (
                  <div key={d0.speaker_id} data-testid={`char-name-row-${d0.speaker_id}`} className={`rounded-md border p-3 ${d?'border-zinc-700 bg-zinc-800/50':'border-zinc-200 bg-zinc-50'}`}>
                    {/* Header: speaker ID, gender badge, stats, voice sample button */}
                    <div className="flex items-center gap-2 mb-2 flex-wrap">
                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${isMale?(d?'bg-blue-900/40 text-blue-300':'bg-blue-100 text-blue-700'):(d?'bg-pink-900/40 text-pink-300':'bg-pink-100 text-pink-700')}`}>
                        {d0.speaker_id} {isMale ? "Male" : "Female"}
                      </span>
                      <span className={`text-[10px] ${d?'text-zinc-500':'text-zinc-400'}`}>
                        {lineCount} lines / {timeStr}
                      </span>
                      {/* Confidence bar */}
                      <div className="flex items-center gap-1.5 ml-auto">
                        <div className={`w-16 h-1.5 rounded-full overflow-hidden ${d?'bg-zinc-700':'bg-zinc-200'}`}>
                          <div className={`h-full rounded-full transition-all bg-${confColor}-500`}
                            style={{ width: `${confPercent}%` }} />
                        </div>
                        <span className={`text-[10px] font-bold text-${confColor}-${d?'400':'600'}`}>
                          {confPercent}%
                        </span>
                      </div>
                      {/* Voice sample play button */}
                      {d0.voice_sample_start != null && (
                        <button
                          data-testid={`char-play-sample-${d0.speaker_id}`}
                          onClick={() => {
                            const vid = document.querySelector('video');
                            if (vid) {
                              vid.currentTime = d0.voice_sample_start;
                              vid.play().catch(() => {});
                              setTimeout(() => vid.pause(), (d0.voice_sample_end - d0.voice_sample_start) * 1000);
                            }
                          }}
                          className={`px-2 py-0.5 rounded text-[10px] font-bold flex items-center gap-1 transition-colors ${
                            d ? 'bg-teal-900/40 text-teal-300 hover:bg-teal-800/60 border border-teal-700/50'
                              : 'bg-teal-50 text-teal-700 hover:bg-teal-100 border border-teal-200'
                          }`}
                          title={`Play voice sample ${d0.voice_sample_start.toFixed(1)}s - ${d0.voice_sample_end.toFixed(1)}s`}
                        >
                          <Play weight="fill" className="w-3 h-3" /> Listen
                        </button>
                      )}
                    </div>
                    {/* Input fields: name, khmer, age */}
                    <div className="grid grid-cols-[1fr_1fr_90px] gap-2 mb-2">
                      <div>
                        <label className={`block text-[9px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Character name</label>
                        <input
                          type="text"
                          value={charNameEdits[d0.speaker_id]?.character_name || ""}
                          onChange={(e) => setCharNameEdits(prev => ({ ...prev, [d0.speaker_id]: { ...prev[d0.speaker_id], character_name: e.target.value } }))}
                          placeholder="e.g. Emperor"
                          data-testid={`char-name-input-${d0.speaker_id}`}
                          className={`w-full px-2 py-1.5 text-[12px] rounded border ${d?'bg-zinc-900 border-zinc-700 text-white placeholder-zinc-600':'bg-white border-zinc-300 text-zinc-950 placeholder-zinc-400'} focus:outline-none focus:ring-1 focus:ring-amber-400`}
                        />
                      </div>
                      <div>
                        <label className={`block text-[9px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Khmer name</label>
                        <input
                          type="text"
                          value={charNameEdits[d0.speaker_id]?.khmer_name || ""}
                          onChange={(e) => setCharNameEdits(prev => ({ ...prev, [d0.speaker_id]: { ...prev[d0.speaker_id], khmer_name: e.target.value } }))}
                          placeholder="e.g. ព្រះចៅអធិរាជ"
                          data-testid={`char-khmer-input-${d0.speaker_id}`}
                          className={`w-full px-2 py-1.5 text-[12px] rounded border ${d?'bg-zinc-900 border-zinc-700 text-white placeholder-zinc-600':'bg-white border-zinc-300 text-zinc-950 placeholder-zinc-400'} focus:outline-none focus:ring-1 focus:ring-amber-400`}
                        />
                      </div>
                      <div>
                        <label className={`block text-[9px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Age</label>
                        <select
                          value={charNameEdits[d0.speaker_id]?.age || ""}
                          onChange={(e) => setCharNameEdits(prev => ({ ...prev, [d0.speaker_id]: { ...prev[d0.speaker_id], age: e.target.value } }))}
                          data-testid={`char-age-input-${d0.speaker_id}`}
                          className={`w-full px-2 py-1.5 text-[12px] rounded border ${d?'bg-zinc-900 border-zinc-700 text-white':'bg-white border-zinc-300 text-zinc-950'} focus:outline-none focus:ring-1 focus:ring-amber-400`}
                        >
                          <option value="">—</option>
                          <option value="young">young</option>
                          <option value="adult">adult</option>
                          <option value="elder">elder</option>
                        </select>
                      </div>
                    </div>
                    {/* AI reasoning + relationships */}
                    <div className="flex flex-col gap-0.5">
                      {d0.reason && (
                        <p className={`text-[10px] italic ${d?'text-zinc-500':'text-zinc-500'}`}>
                          <span className={`font-bold not-italic ${d?'text-amber-400':'text-amber-600'}`}>Evidence:</span> {d0.reason}
                        </p>
                      )}
                      {d0.relationships && (
                        <p className={`text-[10px] italic ${d?'text-zinc-500':'text-zinc-500'}`}>
                          <span className={`font-bold not-italic ${d?'text-cyan-400':'text-cyan-600'}`}>Relations:</span> {d0.relationships}
                        </p>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className={`px-5 py-3 border-t flex items-center justify-between ${d?'border-zinc-700':'border-zinc-200'}`}>
              <span className={`text-[10px] ${d?'text-zinc-500':'text-zinc-400'}`}>
                {charNameModal.detections.length} speakers detected
              </span>
              <div className="flex items-center gap-2">
                <button
                  data-testid="char-name-cancel-btn"
                  onClick={() => setCharNameModal(null)}
                  className={`px-3 py-1.5 text-[11px] font-bold rounded transition-colors ${d?'bg-zinc-800 text-white hover:bg-zinc-700':'bg-zinc-100 text-zinc-950 hover:bg-zinc-200'}`}
                >Cancel</button>
                <button
                  data-testid="char-name-apply-btn"
                  onClick={applyCharacterNames}
                  className="px-3 py-1.5 text-[11px] font-bold rounded bg-amber-500 hover:bg-amber-600 text-white transition-colors"
                >Apply names</button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 🔀 Speaker-split review modal */}
      {/* 🔀 Speaker-split review modal */}
      {splitModal && (
        <div
          data-testid="split-speakers-modal"
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
          onClick={(e) => { if (e.target === e.currentTarget) setSplitModal(null); }}
        >
          <div className={`w-full max-w-3xl max-h-[85vh] overflow-hidden rounded-lg shadow-2xl flex flex-col ${d?'bg-zinc-900 border border-zinc-700':'bg-white border border-zinc-200'}`}>
            <div className={`px-5 py-3 border-b flex items-center justify-between ${d?'border-zinc-700':'border-zinc-200'}`}>
              <div>
                <h3 className={`text-sm font-bold ${d?'text-white':'text-zinc-950'}`}>🔀 Hidden characters detected</h3>
                <p className={`text-[11px] mt-0.5 ${d?'text-zinc-400':'text-zinc-500'}`}>
                  AI found that some speakers contain multiple characters. Uncheck any split you don't want, then click Apply.
                </p>
              </div>
              <button
                data-testid="split-modal-close"
                onClick={() => setSplitModal(null)}
                className={`text-lg leading-none px-2 py-1 rounded ${d?'text-zinc-400 hover:text-white hover:bg-zinc-800':'text-zinc-500 hover:text-zinc-950 hover:bg-zinc-100'}`}
              >×</button>
            </div>
            <div className="flex-1 overflow-y-auto px-5 py-3 space-y-4">
              {splitModal.proposals.map((p) => (
                <div key={p.original_speaker_id} data-testid={`split-proposal-${p.original_speaker_id}`} className={`rounded-md border p-3 ${d?'border-violet-700/50 bg-violet-900/10':'border-violet-200 bg-violet-50'}`}>
                  <label className="flex items-center gap-2 mb-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={!!splitSelections[p.original_speaker_id]}
                      onChange={(e) => setSplitSelections(prev => ({ ...prev, [p.original_speaker_id]: e.target.checked }))}
                      data-testid={`split-checkbox-${p.original_speaker_id}`}
                      className="w-4 h-4 accent-violet-500"
                    />
                    <span className={`text-xs font-bold ${d?'text-white':'text-zinc-950'}`}>
                      {p.original_label} ({p.line_count} lines) → split into {p.characters.length} characters
                    </span>
                  </label>
                  <div className="ml-6 space-y-2">
                    {p.characters.map((c, ci) => (
                      <div key={ci} className={`rounded border p-2 ${d?'border-zinc-700 bg-zinc-800/50':'border-zinc-200 bg-white'}`}>
                        <div className="flex items-center justify-between mb-1">
                          <div className="flex items-center gap-2">
                            <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${d?'bg-violet-900/40 text-violet-300':'bg-violet-100 text-violet-700'}`}>
                              {ci === 0 ? "Keeps original ID" : "New character"}
                            </span>
                            <span className={`text-[11px] font-bold ${d?'text-white':'text-zinc-950'}`}>
                              {c.character_name}
                              {c.khmer_name && <span className={`ml-1 font-normal ${d?'text-zinc-400':'text-zinc-500'}`}>· {c.khmer_name}</span>}
                            </span>
                          </div>
                          <span className={`text-[10px] font-bold ${c.confidence >= 0.75 ? (d?'text-emerald-400':'text-emerald-700') : (d?'text-amber-400':'text-amber-700')}`}>
                            {Math.round((c.confidence || 0) * 100)}% · {c.segment_indices.length} lines
                          </span>
                        </div>
                        {c.reason && (
                          <p className={`text-[10px] italic ${d?'text-zinc-400':'text-zinc-500'}`}>💡 {c.reason}</p>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
            <div className={`px-5 py-3 border-t flex items-center justify-end gap-2 ${d?'border-zinc-700':'border-zinc-200'}`}>
              <button
                data-testid="split-cancel-btn"
                onClick={() => setSplitModal(null)}
                className={`px-3 py-1.5 text-[11px] font-bold rounded transition-colors ${d?'bg-zinc-800 text-white hover:bg-zinc-700':'bg-zinc-100 text-zinc-950 hover:bg-zinc-200'}`}
              >Cancel</button>
              <button
                data-testid="split-apply-btn"
                onClick={applySpeakerSplit}
                className="px-3 py-1.5 text-[11px] font-bold rounded bg-violet-500 hover:bg-violet-600 text-white transition-colors"
              >Apply splits</button>
            </div>
          </div>
        </div>
      )}

      {/* ➕ Add new character modal */}
      {addCharOpen && (
        <div
          data-testid="add-character-modal"
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
          onClick={(e) => { if (e.target === e.currentTarget) setAddCharOpen(false); }}
        >
          <div className={`w-full max-w-md rounded-lg shadow-2xl ${d?'bg-zinc-900 border border-zinc-700':'bg-white border border-zinc-200'}`}>
            <div className={`px-5 py-3 border-b ${d?'border-zinc-700':'border-zinc-200'}`}>
              <h3 className={`text-sm font-bold ${d?'text-white':'text-zinc-950'}`}>➕ Add new character</h3>
              <p className={`text-[11px] mt-0.5 ${d?'text-zinc-400':'text-zinc-500'}`}>Manually create a character. After adding, use Voice picker on segments to assign lines to it.</p>
            </div>
            <div className="px-5 py-4 space-y-3">
              <div>
                <label className={`block text-[10px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Character name *</label>
                <input
                  type="text"
                  value={newCharForm.character_name}
                  onChange={(e) => setNewCharForm(f => ({ ...f, character_name: e.target.value }))}
                  placeholder="e.g. Emperor, Tony Stark, Maid Lin"
                  data-testid="new-char-name-input"
                  autoFocus
                  className={`w-full px-2.5 py-1.5 text-sm rounded border ${d?'bg-zinc-800 border-zinc-700 text-white placeholder-zinc-600':'bg-white border-zinc-300 text-zinc-950 placeholder-zinc-400'} focus:outline-none focus:ring-2 focus:ring-cyan-400`}
                />
              </div>
              <div>
                <label className={`block text-[10px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Khmer name (TTS-safe, optional)</label>
                <input
                  type="text"
                  value={newCharForm.khmer_name}
                  onChange={(e) => setNewCharForm(f => ({ ...f, khmer_name: e.target.value }))}
                  placeholder="e.g. ព្រះចៅអធិរាជ"
                  data-testid="new-char-khmer-input"
                  className={`w-full px-2.5 py-1.5 text-sm rounded border ${d?'bg-zinc-800 border-zinc-700 text-white placeholder-zinc-600':'bg-white border-zinc-300 text-zinc-950 placeholder-zinc-400'} focus:outline-none focus:ring-2 focus:ring-cyan-400`}
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className={`block text-[10px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Gender *</label>
                  <select
                    value={newCharForm.gender}
                    onChange={(e) => setNewCharForm(f => ({ ...f, gender: e.target.value }))}
                    data-testid="new-char-gender-input"
                    className={`w-full px-2.5 py-1.5 text-sm rounded border ${d?'bg-zinc-800 border-zinc-700 text-white':'bg-white border-zinc-300 text-zinc-950'} focus:outline-none focus:ring-2 focus:ring-cyan-400`}
                  >
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                  </select>
                </div>
                <div>
                  <label className={`block text-[10px] font-bold uppercase tracking-wide mb-1 ${d?'text-zinc-400':'text-zinc-500'}`}>Age (optional, label only)</label>
                  <select
                    value={newCharForm.age}
                    onChange={(e) => setNewCharForm(f => ({ ...f, age: e.target.value }))}
                    data-testid="new-char-age-input"
                    className={`w-full px-2.5 py-1.5 text-sm rounded border ${d?'bg-zinc-800 border-zinc-700 text-white':'bg-white border-zinc-300 text-zinc-950'} focus:outline-none focus:ring-2 focus:ring-cyan-400`}
                  >
                    <option value="">—</option>
                    <option value="young">young</option>
                    <option value="adult">adult</option>
                    <option value="elder">elder</option>
                  </select>
                </div>
              </div>
              <p className={`text-[10px] ${d?'text-zinc-500':'text-zinc-400'}`}>💡 After adding, click any segment → use Voice picker to assign it to this character.</p>
            </div>
            <div className={`px-5 py-3 border-t flex items-center justify-end gap-2 ${d?'border-zinc-700':'border-zinc-200'}`}>
              <button
                data-testid="add-char-cancel-btn"
                onClick={() => setAddCharOpen(false)}
                className={`px-3 py-1.5 text-[11px] font-bold rounded transition-colors ${d?'bg-zinc-800 text-white hover:bg-zinc-700':'bg-zinc-100 text-zinc-950 hover:bg-zinc-200'}`}
              >Cancel</button>
              <button
                data-testid="add-char-submit-btn"
                onClick={submitNewCharacter}
                disabled={addingChar || !newCharForm.character_name.trim()}
                className="px-3 py-1.5 text-[11px] font-bold rounded bg-cyan-500 hover:bg-cyan-600 disabled:opacity-50 disabled:cursor-not-allowed text-white transition-colors"
              >{addingChar ? "Adding…" : "✨ Add character"}</button>
            </div>
          </div>
        </div>
      )}

      {selectedSegmentIdx != null && segments[selectedSegmentIdx] && (
        <SegmentPropertiesPanel
          segment={segments[selectedSegmentIdx]}
          segmentIdx={selectedSegmentIdx}
          totalSegments={segments.length}
          actors={actors}
          speakerLabel={actors.find(a => a.id === segments[selectedSegmentIdx].speaker)?.id || segments[selectedSegmentIdx].speaker}
          voiceLabel={(() => {
            const seg = segments[selectedSegmentIdx];
            // Per-segment override beats actor voice
            const ov = seg?.voice_override;
            if (ov) {
              return ov.display || ov.voice || ov.gcloud_voice || ov.gemini_voice || ov.kiri_voice || "Custom voice";
            }
            const a = actors.find(a => a.id === seg?.speaker);
            if (!a) return "Auto (default)";
            const provider = a.tts_provider
              || (a.kiri_voice || a.kiri_clone_id ? "kiri"
                  : a.gemini_voice ? "gemini"
                  : a.gcloud_voice ? "gcloud"
                  : "edge");
            if (provider === "kiri") return a.kiri_voice_display || a.kiri_voice || "Kiri voice";
            if (provider === "gemini") return a.gemini_voice_display || a.gemini_voice || "Gemini voice";
            if (provider === "gcloud") return a.gcloud_voice || "Google voice";
            if (provider === "voxcpm") {
              if (a.voxcpm_reference_audio) {
                // Clone voice from uploaded or auto-extracted reference
                const fname = String(a.voxcpm_reference_audio).split("/").pop().split("\\").pop() || "";
                const isAuto = fname.startsWith("voxcpm_auto_ref_");
                return `🎙️ ${isAuto ? "Clone (auto from video)" : "Clone Voice"}`;
              }
              return a.voxcpm_instruction
                ? `🎨 VoxCPM2 (${String(a.voxcpm_instruction).slice(0, 30)})`
                : "VoxCPM2";
            }
            return a.voice || "Auto (default)";
          })()}
          voiceProvider={(() => {
            const seg = segments[selectedSegmentIdx];
            const ov = seg?.voice_override;
            if (ov) return ov.provider;
            const a = actors.find(a => a.id === seg?.speaker);
            if (!a) return "edge";
            return a.tts_provider
              || (a.kiri_voice || a.kiri_clone_id ? "kiri"
                  : a.gemini_voice ? "gemini"
                  : a.gcloud_voice ? "gcloud"
                  : "edge");
          })()}
          onClose={() => setSelectedSegmentIdx(null)}
          onTextChange={(newText) => {
            // Text is baked into TTS → invalidate cache so regen uses new text
            setSegments(prev => prev.map((s, i) => i === selectedSegmentIdx ? { ...s, translated: newText, audio_path: null } : s));
          }}
          onTextSave={async () => {
            try {
              await axios.patch(`${API}/projects/${projectId}`,
                { segments },
                { headers: { Authorization: `Bearer ${token}` } });
              toast.success("Saved", { duration: 1500 });
            } catch (e) {
              const detail = e.response?.data?.detail || e.message || "unknown";
              const status = e.response?.status || "?";
              console.error("Save failed:", status, detail, e.response?.data);
              toast.error(`Save failed (${status}): ${String(detail).slice(0, 120)}`);
            }
          }}
          onSpeedChange={(newSpeed) => handleSegmentSpeedChange(selectedSegmentIdx, newSpeed)}
          onResetVoice={async () => {
            const updated = segments.map((s, i) => i === selectedSegmentIdx ? { ...s, voice_override: null, audio_path: null } : s);
            setSegments(updated);
            await savePatch({ segments: updated });
            toast.success(`Segment ${selectedSegmentIdx + 1} → speaker default voice`);
          }}
          onVolumeChange={(newVol) => handleSegmentVolumeChange(selectedSegmentIdx, newVol)}
          onStyleChange={(styleId) => handleSegmentStyleChange(selectedSegmentIdx, styleId)}
          onEffectChange={(effectId) => handleSegmentEffectChange(selectedSegmentIdx, effectId)}
          onSeekToSegment={() => seekToTime(segments[selectedSegmentIdx].start || 0, true)}
          onPlayPreview={() => previewLine(selectedSegmentIdx)}
          onRegenerate={() => regenerateSegment(selectedSegmentIdx)}
          onUploadCustom={(file) => uploadCustomForSegment(selectedSegmentIdx, file)}
          onSplitHere={async () => {
            const seg = segments[selectedSegmentIdx];
            const ph = currentTime;
            if (ph > (seg.start || 0) + 0.1 && ph < (seg.end || 0) - 0.1) {
              await splitSegment(selectedSegmentIdx, ph);
            } else {
              await splitSegment(selectedSegmentIdx);
            }
          }}
          onSplitTextAtCursor={(caretPos) => splitSegmentAtTextPos(selectedSegmentIdx, caretPos)}
          onAutoSplitSentences={() => autoSplitSegmentBySentences(selectedSegmentIdx)}
          onDelete={() => deleteSegmentAction(selectedSegmentIdx)}
          onNavigate={(dir) => {
            const next = dir === "next" ? selectedSegmentIdx + 1 : selectedSegmentIdx - 1;
            if (next >= 0 && next < segments.length) {
              setSelectedSegmentIdx(next);
              seekToTime(segments[next].start || 0, false);
            }
          }}
          onOpenVoicePicker={() => {
            openVoicePickerForSegment(selectedSegmentIdx);
          }}
          previewPlaying={previewingIdx === selectedSegmentIdx}
          regenerating={regenIdx === selectedSegmentIdx}
          isDark={d}
        />
      )}
    </div>
  );
};

export default Editor;

// KhmerAddressChip — inline editable Khmer term-of-address (ម៉ាក់, ពូ, មីង…)
// Auto-detected values have a green ring; manually edited ones a cyan ring;
// empty shows a dashed "+ Khmer address" placeholder. Click to edit; blur or
// Enter saves; Escape cancels.
const KhmerAddressChip = ({ actor, d, onSave }) => {
  const [editing, setEditing] = useState(false);
  const [val, setVal] = useState(actor.khmer_address || "");
  const inputRef = useRef(null);
  useEffect(() => { setVal(actor.khmer_address || ""); }, [actor.khmer_address]);
  useEffect(() => { if (editing && inputRef.current) { inputRef.current.focus(); inputRef.current.select(); } }, [editing]);

  const current = (actor.khmer_address || "").trim();
  const source = actor.khmer_address_source; // 'auto' | 'manual' | undefined
  const isAuto = current && source === 'auto';
  const isManual = current && source === 'manual';

  if (editing) {
    return (
      <input
        ref={inputRef}
        type="text"
        value={val}
        onChange={(e) => setVal(e.target.value)}
        onBlur={() => { setEditing(false); onSave(val); }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') { e.preventDefault(); setEditing(false); onSave(val); }
          if (e.key === 'Escape') { setEditing(false); setVal(actor.khmer_address || ""); }
        }}
        placeholder="ម៉ាក់ / ពូ / មីង…"
        data-testid={`actor-khmer-address-input-${actor.id}`}
        className={`text-[10px] font-medium px-1.5 py-0.5 rounded border outline-none w-24 ${
          d ? 'bg-zinc-900 border-cyan-500 text-cyan-200' : 'bg-white border-cyan-500 text-cyan-700'
        }`}
      />
    );
  }

  if (!current) {
    return (
      <button
        onClick={(e) => { e.stopPropagation(); setEditing(true); }}
        data-testid={`actor-khmer-address-add-${actor.id}`}
        title="Set the Khmer term-of-address (ម៉ាក់, ពូ, មីង, លោកគ្រូពេទ្យ, អែង…) used when others speak to/about this actor. Drives the translation glossary."
        className={`text-[9px] font-medium px-1.5 py-0.5 rounded border border-dashed transition-colors ${
          d ? 'border-zinc-700 text-zinc-500 hover:text-zinc-300 hover:border-zinc-500' : 'border-zinc-300 text-zinc-400 hover:text-zinc-700 hover:border-zinc-500'
        }`}
      >
        + Khmer address
      </button>
    );
  }

  return (
    <button
      onClick={(e) => { e.stopPropagation(); setEditing(true); }}
      data-testid={`actor-khmer-address-${actor.id}`}
      title={`Khmer address: ${current} (${isAuto ? 'auto-detected — click to override' : 'manually set — click to edit'}). Used in the translation glossary.`}
      className={`text-[10px] font-medium px-1.5 py-0.5 rounded border transition-colors flex items-center gap-0.5 ${
        isAuto
          ? (d ? 'bg-emerald-900/30 border-emerald-700 text-emerald-200 hover:border-emerald-500'
               : 'bg-emerald-50 border-emerald-300 text-emerald-700 hover:border-emerald-500')
          : (d ? 'bg-cyan-900/30 border-cyan-700 text-cyan-200 hover:border-cyan-500'
               : 'bg-cyan-50 border-cyan-300 text-cyan-700 hover:border-cyan-500')
      }`}
    >
      <span className="text-[8px] opacity-60">{isAuto ? '✨' : '✏️'}</span>
      {current}
    </button>
  );
};


// ActorMoodChip — voice mood preset (ស្រទន់ / ផ្អែម / ស្រាល / ស្មោះ / អៀន / …).
// Injects a delivery tag into the VoxCPM control_instruction for ALL of this
// actor's lines. Per-segment style still wins. Pre-allowlisted Tailwind color
// classes so JIT doesn't purge them.
const ACTOR_MOODS = [
  { id: "",            label: "No mood",   khmer: "",
    cls: { dark: "bg-transparent border-zinc-700 border-dashed text-zinc-500 hover:text-zinc-300",
           light: "bg-white border-zinc-300 border-dashed text-zinc-400 hover:text-zinc-700" } },
  { id: "soft",        label: "Soft",      khmer: "ស្រទន់",
    cls: { dark: "bg-rose-900/30 border-rose-700 text-rose-200",
           light: "bg-rose-50 border-rose-300 text-rose-700" } },
  { id: "sweet",       label: "Sweet",     khmer: "ផ្អែម",
    cls: { dark: "bg-pink-900/30 border-pink-700 text-pink-200",
           light: "bg-pink-50 border-pink-300 text-pink-700" } },
  { id: "light",       label: "Light",     khmer: "ស្រាល",
    cls: { dark: "bg-amber-900/30 border-amber-700 text-amber-200",
           light: "bg-amber-50 border-amber-300 text-amber-700" } },
  { id: "tender",      label: "Tender",    khmer: "ស្មោះ",
    cls: { dark: "bg-fuchsia-900/30 border-fuchsia-700 text-fuchsia-200",
           light: "bg-fuchsia-50 border-fuchsia-300 text-fuchsia-700" } },
  { id: "warm",        label: "Warm",      khmer: "កក់ក្តៅ",
    cls: { dark: "bg-orange-900/30 border-orange-700 text-orange-200",
           light: "bg-orange-50 border-orange-300 text-orange-700" } },
  { id: "shy",         label: "Shy",       khmer: "អៀន",
    cls: { dark: "bg-violet-900/30 border-violet-700 text-violet-200",
           light: "bg-violet-50 border-violet-300 text-violet-700" } },
  { id: "playful",     label: "Playful",   khmer: "លេងសើច",
    cls: { dark: "bg-sky-900/30 border-sky-700 text-sky-200",
           light: "bg-sky-50 border-sky-300 text-sky-700" } },
  { id: "serious",     label: "Serious",   khmer: "ធ្ងន់ធ្ងរ",
    cls: { dark: "bg-slate-800 border-slate-600 text-slate-200",
           light: "bg-slate-100 border-slate-300 text-slate-700" } },
  { id: "elder_wise",  label: "Elder",     khmer: "បុរាណ",
    cls: { dark: "bg-stone-800 border-stone-600 text-stone-200",
           light: "bg-stone-100 border-stone-300 text-stone-700" } },
  { id: "child",       label: "Child",     khmer: "កុមារ",
    cls: { dark: "bg-yellow-900/30 border-yellow-700 text-yellow-200",
           light: "bg-yellow-50 border-yellow-300 text-yellow-700" } },
];

const ActorMoodChip = ({ actor, d, onSave }) => {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    if (!open) return;
    const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, [open]);

  const current = (actor.mood || "").toLowerCase();
  const meta = ACTOR_MOODS.find(m => m.id === current) || ACTOR_MOODS[0];
  const hasMood = !!current;
  const pillClass = d ? meta.cls.dark : meta.cls.light;

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={(e) => { e.stopPropagation(); setOpen(o => !o); }}
        data-testid={`actor-mood-${actor.id}`}
        title="Voice mood — applies to ALL of this actor's lines as a VoxCPM delivery tag (per-segment style still wins)"
        className={`text-[10px] font-medium px-1.5 py-0.5 rounded border transition-colors flex items-center gap-0.5 ${pillClass}`}
      >
        <span className="text-[9px] opacity-70">🎭</span>
        {hasMood ? `${meta.label} ${meta.khmer}` : '+ Mood'}
      </button>
      {open && (
        <div
          data-testid={`actor-mood-menu-${actor.id}`}
          className={`absolute z-50 mt-1 min-w-[180px] rounded-md shadow-lg p-1 border ${d ? 'bg-zinc-900 border-zinc-700' : 'bg-white border-zinc-200'}`}
        >
          {ACTOR_MOODS.map(m => (
            <button
              key={m.id || 'none'}
              onClick={(e) => { e.stopPropagation(); setOpen(false); onSave(m.id); }}
              data-testid={`actor-mood-opt-${actor.id}-${m.id || 'none'}`}
              className={`w-full text-left text-[11px] px-2 py-1 rounded flex items-center justify-between gap-2 transition-colors ${
                current === m.id
                  ? (d ? 'bg-zinc-700 text-white' : 'bg-zinc-100 text-zinc-900')
                  : (d ? 'text-zinc-300 hover:bg-zinc-800' : 'text-zinc-700 hover:bg-zinc-50')
              }`}
            >
              <span className="font-medium">{m.label || '— No mood'}</span>
              {m.khmer && <span className={`text-[10px] ${d ? 'text-zinc-400' : 'text-zinc-500'}`}>{m.khmer}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};


const TimelineBar = ({ segments, duration, currentTime, activeIdx, getSpeakerColor, onSeek, onSegmentClick, isDark }) => {
  const barRef = useRef(null);
  const handleBarClick = (e) => {
    if (!barRef.current || !duration) return;
    const rect = barRef.current.getBoundingClientRect();
    const pct = (e.clientX - rect.left) / rect.width;
    const t = Math.max(0, Math.min(duration, pct * duration));
    onSeek(t);
  };
  const pct = duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;
  return (
    <div className="mt-2">
      <div className="flex items-center justify-between mb-1">
        <span className="text-[9px] text-zinc-400 uppercase tracking-wider font-semibold">Timeline</span>
        <span className={`text-[10px] font-mono ${isDark?'text-zinc-400':'text-zinc-500'}`}>
          {formatTime(currentTime)} / {formatTime(duration)}
        </span>
      </div>
      <div
        ref={barRef}
        onClick={handleBarClick}
        className={`relative w-full h-7 rounded-sm cursor-pointer overflow-hidden ${isDark?'bg-zinc-800':'bg-zinc-100'}`}
        data-testid="timeline-bar">
        {/* Segment blocks */}
        {segments.map((seg, idx) => {
          const start = ((seg.start || 0) / duration) * 100;
          const width = (((seg.end || 0) - (seg.start || 0)) / duration) * 100;
          const isActive = idx === activeIdx;
          const color = getSpeakerColor(seg.speaker);
          return (
            <div
              key={idx}
              onClick={(e) => { e.stopPropagation(); onSegmentClick(idx); }}
              title={`#${idx+1} ${seg.translated || seg.original || ''}`}
              data-testid={`timeline-block-${idx}`}
              className={`absolute top-0.5 bottom-0.5 ${color} transition-opacity hover:opacity-100 ${isActive?'opacity-100 ring-1 ring-white':'opacity-60'}`}
              style={{ left: `${start}%`, width: `${Math.max(0.3, width)}%` }}
            />
          );
        })}
        {/* Playback head */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-red-500 pointer-events-none z-10"
          style={{ left: `${pct}%` }}
        />
      </div>
    </div>
  );
};

const formatTime = (s) => {
  if (!s || isNaN(s)) return '0:00';
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, '0')}`;
};
