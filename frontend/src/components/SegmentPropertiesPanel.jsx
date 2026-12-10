import { useRef, useEffect, useState } from "react";
import {
  X, Play, ArrowClockwise, Microphone, Scissors, Trash,
  CaretLeft, CaretRight, ClockCounterClockwise, TextT,
} from "@phosphor-icons/react";

/**
 * SegmentPropertiesPanel — Kapwing-style right sidebar for editing a single segment.
 *
 * Shows when a segment is selected (by clicking in table, timeline, or waveform).
 * Contains: big textarea for translated text, voice picker, speed, custom voice upload.
 *
 * Props (all required unless marked optional):
 *   segment: object — the segment being edited
 *   segmentIdx: number — its index in segments[]
 *   totalSegments: number — total count for prev/next nav
 *   actors: array — for speaker color mapping
 *   onClose: () => void
 *   onTextChange: (newText: string) => void       — live, not persisted
 *   onTextSave: () => void                         — persist on blur/Ctrl+S
 *   onSeekToSegment: () => void                    — jump video here
 *   onPlayPreview: () => void                      — preview generated audio
 *   onRegenerate: () => void                       — regenerate this segment's audio
 *   onUploadCustom: (file: File) => void           — upload custom voice
 *   onSplitHere: () => void                        — split at video playhead
 *   onDelete: () => void                           — delete this segment
 *   onNavigate: (direction: 'prev'|'next') => void — prev/next segment
 *   onOpenVoicePicker: () => void                  — open voice picker modal
 *   previewPlaying: boolean
 *   regenerating: boolean
 *   isDark: boolean
 *   // context pass-through
 *   speakerLabel?: string
 *   voiceLabel?: string
 */
const SegmentPropertiesPanel = ({
  segment,
  segmentIdx,
  totalSegments,
  actors = [],
  onClose,
  onTextChange,
  onTextSave,
  onSpeedChange,
  onVolumeChange,
  onStyleChange,
  onEffectChange,
  onSeekToSegment,
  onPlayPreview,
  onRegenerate,
  onUploadCustom,
  onSplitHere,
  onResetVoice,
  onSplitTextAtCursor,
  onAutoSplitSentences,
  onDelete,
  onNavigate,
  onOpenVoicePicker,
  previewPlaying,
  regenerating,
  isDark,
  speakerLabel,
  voiceLabel,
  voiceProvider,
}) => {
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const [caretPos, setCaretPos] = useState(0);

  // Focus textarea when segment changes
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.focus();
      // Auto-grow to content
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(400, textareaRef.current.scrollHeight)}px`;
    }
  }, [segmentIdx, segment?.translated]);

  // Keyboard shortcuts inside the panel
  const handleKeyDown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "s") {
      e.preventDefault();
      onTextSave && onTextSave();
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      onClose && onClose();
      return;
    }
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      onTextSave && onTextSave();
      onNavigate && onNavigate("next");
      return;
    }
  };

  const autoResize = (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(400, e.target.scrollHeight)}px`;
  };

  if (!segment) return null;

  const speakerColor =
    ["#06b6d4", "#ec4899", "#f59e0b", "#10b981", "#a855f7", "#f43f5e"][
      Math.max(0, actors.findIndex((a) => a.id === segment.speaker)) %
        6
    ];

  const fmt = (s) => {
    if (s == null || isNaN(s)) return "0:00";
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    const t = (s % 1).toFixed(1).slice(2);
    return `${m}:${sec.toString().padStart(2, "0")}.${t || "0"}`;
  };

  return (
    <aside
      className={`fixed right-0 top-0 h-screen w-[380px] max-w-[90vw] z-40 shadow-2xl flex flex-col border-l ${
        isDark
          ? "bg-zinc-950 border-zinc-800 text-zinc-100"
          : "bg-white border-black/10 text-zinc-900"
      }`}
      data-testid="segment-properties-panel"
    >
      {/* Header */}
      <div
        className={`flex items-center justify-between px-4 py-3 border-b ${
          isDark ? "border-zinc-800" : "border-black/10"
        }`}
      >
        <div className="flex items-center gap-2">
          <div
            className="w-2 h-2 rounded-full"
            style={{ backgroundColor: speakerColor }}
          />
          <span className="text-xs font-semibold">
            Segment {segmentIdx + 1} / {totalSegments}
          </span>
          <span className={`text-[10px] ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
            {speakerLabel || segment.speaker || "No speaker"}
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => onNavigate && onNavigate("prev")}
            disabled={segmentIdx <= 0}
            className={`w-7 h-7 rounded-sm flex items-center justify-center ${
              isDark ? "hover:bg-zinc-800" : "hover:bg-zinc-100"
            } disabled:opacity-30`}
            title="Previous segment (↑)"
            data-testid="panel-prev-btn"
          >
            <CaretLeft className="w-3.5 h-3.5" weight="bold" />
          </button>
          <button
            onClick={() => onNavigate && onNavigate("next")}
            disabled={segmentIdx >= totalSegments - 1}
            className={`w-7 h-7 rounded-sm flex items-center justify-center ${
              isDark ? "hover:bg-zinc-800" : "hover:bg-zinc-100"
            } disabled:opacity-30`}
            title="Next segment (↓)"
            data-testid="panel-next-btn"
          >
            <CaretRight className="w-3.5 h-3.5" weight="bold" />
          </button>
          <button
            onClick={onClose}
            className={`w-7 h-7 rounded-sm flex items-center justify-center ${
              isDark ? "hover:bg-zinc-800 text-zinc-400" : "hover:bg-zinc-100 text-zinc-500"
            }`}
            title="Close (Esc)"
            data-testid="panel-close-btn"
          >
            <X className="w-3.5 h-3.5" weight="bold" />
          </button>
        </div>
      </div>

      {/* Scrollable body */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
        {/* Timestamp row */}
        <div className="flex items-center justify-between text-[11px] font-mono">
          <button
            onClick={onSeekToSegment}
            className={`px-2 py-1 rounded-sm transition-colors ${
              isDark
                ? "bg-zinc-800 hover:bg-zinc-700 text-cyan-400"
                : "bg-zinc-100 hover:bg-zinc-200 text-cyan-700"
            }`}
            title="Jump video here"
            data-testid="panel-seek-btn"
          >
            ⏱ {fmt(segment.start)} → {fmt(segment.end)}
          </button>
          <span className={`text-[10px] ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
            {((segment.end || 0) - (segment.start || 0)).toFixed(1)}s
          </span>
        </div>

        {/* Original text (read-only) */}
        {segment.original && (
          <div>
            <label
              className={`text-[10px] uppercase tracking-wider font-semibold block mb-1 ${
                isDark ? "text-zinc-500" : "text-zinc-400"
              }`}
            >
              Original
            </label>
            <div
              className={`text-xs px-2.5 py-2 rounded-sm ${
                isDark ? "bg-zinc-900 text-zinc-300" : "bg-zinc-50 text-zinc-600"
              }`}
            >
              {segment.original}
            </div>
          </div>
        )}

        {/* Translated text (editable, auto-grow) */}
        <div>
          <label
            className={`text-[10px] uppercase tracking-wider font-semibold block mb-1 ${
              isDark ? "text-zinc-400" : "text-zinc-500"
            }`}
          >
            Translation
            <span className="ml-2 text-[9px] normal-case font-normal opacity-60">
              (Ctrl+S save, Ctrl+Enter save+next, Esc close)
            </span>
          </label>
          <textarea
            ref={textareaRef}
            value={segment.translated || ""}
            onChange={(e) => {
              onTextChange && onTextChange(e.target.value);
              autoResize(e);
              setCaretPos(e.target.selectionStart || 0);
            }}
            onClick={(e) => setCaretPos(e.target.selectionStart || 0)}
            onKeyUp={(e) => setCaretPos(e.target.selectionStart || 0)}
            onSelect={(e) => setCaretPos(e.target.selectionStart || 0)}
            onBlur={() => onTextSave && onTextSave()}
            onKeyDown={handleKeyDown}
            placeholder="Enter translated text…"
            rows={3}
            className={`w-full px-3 py-2 rounded-sm border text-sm resize-none focus:outline-none focus:ring-2 focus:ring-cyan-500/40 ${
              isDark
                ? "bg-zinc-900 border-zinc-800 text-zinc-100 placeholder-zinc-600"
                : "bg-white border-black/10 text-zinc-900 placeholder-zinc-400"
            }`}
            data-testid="panel-translation-textarea"
            style={{ minHeight: 72 }}
          />

          {/* Text-split tools: manual cursor split + auto-split by sentence */}
          {(onSplitTextAtCursor || onAutoSplitSentences) && (
            <div className="flex items-center gap-1.5 mt-1.5">
              {onSplitTextAtCursor && (
                <button
                  type="button"
                  onClick={() => {
                    // Prefer active selection; otherwise use caretPos
                    const ta = textareaRef.current;
                    let pos = caretPos;
                    if (ta && typeof ta.selectionStart === "number") {
                      pos = ta.selectionStart;
                    }
                    const textLen = String(segment.translated || "").length;
                    if (pos <= 0 || pos >= textLen) {
                      return;
                    }
                    onSplitTextAtCursor(pos);
                  }}
                  disabled={(() => {
                    const len = String(segment.translated || "").length;
                    return len < 2 || caretPos <= 0 || caretPos >= len;
                  })()}
                  className={`px-2 py-1 rounded-sm border text-[10px] font-medium flex items-center gap-1 transition-colors ${
                    isDark
                      ? "bg-amber-500/10 border-amber-500/40 hover:bg-amber-500/20 text-amber-400"
                      : "bg-amber-50 border-amber-200 hover:bg-amber-100 text-amber-700"
                  } disabled:opacity-40`}
                  title="Click inside the text above first, then click this to split at the cursor"
                  data-testid="panel-split-text-btn"
                >
                  <Scissors className="w-3 h-3" weight="bold" />
                  Split text here ({caretPos})
                </button>
              )}
              {onAutoSplitSentences && (
                <button
                  type="button"
                  onClick={() => onAutoSplitSentences()}
                  className={`px-2 py-1 rounded-sm border text-[10px] font-medium flex items-center gap-1 transition-colors ${
                    isDark
                      ? "bg-cyan-500/10 border-cyan-500/40 hover:bg-cyan-500/20 text-cyan-400"
                      : "bg-cyan-50 border-cyan-200 hover:bg-cyan-100 text-cyan-700"
                  }`}
                  title="Auto-split into multiple segments on every ។ ? ! . (Khmer full-stop or Latin)"
                  data-testid="panel-autosplit-btn"
                >
                  <TextT className="w-3 h-3" weight="bold" />
                  Auto-split sentences
                </button>
              )}
            </div>
          )}
        </div>

        {/* Voice selection */}
        <div>
          <label
            className={`text-[10px] uppercase tracking-wider font-semibold block mb-1 ${
              isDark ? "text-zinc-400" : "text-zinc-500"
            }`}
          >
            Voice
          </label>
          <button
            onClick={onOpenVoicePicker}
            className={`w-full px-3 py-2 rounded-sm border text-sm text-left flex items-center justify-between transition-colors ${
              isDark
                ? "bg-zinc-900 border-zinc-800 hover:bg-zinc-800 text-zinc-100"
                : "bg-white border-black/10 hover:bg-zinc-50 text-zinc-900"
            }`}
            data-testid="panel-voice-picker-btn"
          >
            <div className="flex items-center gap-2 min-w-0 flex-1">
              {segment?.voice_override && (
                <span
                  data-testid="panel-voice-override-badge"
                  className={`text-[8px] font-bold px-1.5 py-0.5 rounded shrink-0 ${
                    isDark ? "bg-indigo-500/20 text-indigo-300" : "bg-indigo-100 text-indigo-700"
                  }`}
                  title="This segment uses a different voice than the speaker's default"
                >
                  SEG
                </span>
              )}
              {voiceProvider === "kiri" && (
                <span
                  data-testid="panel-voice-provider-badge"
                  className={`text-[8px] font-bold px-1.5 py-0.5 rounded shrink-0 ${
                    isDark ? "bg-orange-500/20 text-orange-300" : "bg-orange-100 text-orange-700"
                  }`}
                >
                  KIRI
                </span>
              )}
              {voiceProvider === "gemini" && (
                <span
                  data-testid="panel-voice-provider-badge"
                  className={`text-[8px] font-bold px-1.5 py-0.5 rounded shrink-0 ${
                    isDark ? "bg-purple-500/20 text-purple-300" : "bg-purple-100 text-purple-700"
                  }`}
                >
                  GEMINI
                </span>
              )}
              {voiceProvider === "gcloud" && (
                <span className={`text-[8px] font-bold px-1.5 py-0.5 rounded shrink-0 ${
                  isDark ? "bg-amber-500/20 text-amber-300" : "bg-amber-100 text-amber-700"
                }`}>
                  GOOGLE
                </span>
              )}
              {(!voiceProvider || voiceProvider === "edge") && (
                <span className={`text-[8px] font-bold px-1.5 py-0.5 rounded shrink-0 ${
                  isDark ? "bg-emerald-500/20 text-emerald-300" : "bg-emerald-100 text-emerald-700"
                }`}>
                  EDGE
                </span>
              )}
              <span className="truncate">{voiceLabel || "Auto (default voice)"}</span>
            </div>
            <CaretRight className="w-3 h-3 opacity-50 shrink-0" />
          </button>
          {segment.voice_override && onResetVoice && (
            <button
              onClick={onResetVoice}
              data-testid="panel-reset-voice-btn"
              className={`mt-1.5 text-[10px] font-medium px-2 py-1 rounded-sm border flex items-center gap-1 ${
                isDark
                  ? "bg-indigo-500/10 border-indigo-500/30 hover:bg-indigo-500/20 text-indigo-300"
                  : "bg-indigo-50 border-indigo-200 hover:bg-indigo-100 text-indigo-700"
              }`}
              title="Remove the per-line override and use the speaker's default voice again"
            >
              ↺ Reset to speaker default
            </button>
          )}
          {segment.custom_audio && (
            <div
              className={`mt-1.5 text-[10px] flex items-center gap-1 ${
                isDark ? "text-emerald-400" : "text-emerald-600"
              }`}
            >
              <Microphone className="w-3 h-3" weight="fill" />
              Custom voice uploaded for this segment
            </div>
          )}
        </div>

        {/* Per-segment Voice Filter / Character (telephone, robot, teenager, giant, etc.) */}
        {(() => {
          const EFFECTS = [
            { id: "",           label: "Original",   emoji: "🔘", group: "" },
            // Voice filters
            { id: "studio",     label: "Studio",     emoji: "🎙️", group: "filter" },
            { id: "telephone",  label: "Telephone",  emoji: "📞", group: "filter" },
            { id: "radio",      label: "Radio",      emoji: "📻", group: "filter" },
            { id: "underwater", label: "Underwater", emoji: "🌊", group: "filter" },
            { id: "mic_echo",   label: "Mic Echo",   emoji: "🎤", group: "filter" },
            { id: "reverb",     label: "Reverb",     emoji: "🏛️", group: "filter" },
            { id: "robot",      label: "Robot",      emoji: "🤖", group: "filter" },
            { id: "ghost",      label: "Ghost",      emoji: "👻", group: "filter" },
            // Voice characters
            { id: "baby",       label: "Baby",       emoji: "👶", group: "char" },
            { id: "teenager",   label: "Teenager",   emoji: "🧒", group: "char" },
            { id: "elder",      label: "Elder",      emoji: "👴", group: "char" },
            { id: "giant",      label: "Giant",      emoji: "👹", group: "char" },
          ];
          const currentEffect = String(segment.effect || "");
          return (
            <div
              className={`pt-3 border-t ${isDark ? "border-zinc-800" : "border-black/10"}`}
              data-testid="panel-effect-section"
            >
              <div className="flex items-center justify-between mb-1.5">
                <label
                  className={`text-[10px] uppercase tracking-wider font-semibold ${
                    isDark ? "text-zinc-400" : "text-zinc-500"
                  }`}
                >
                  Voice filter / character
                </label>
                <span className={`text-[9px] ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                  All voices
                </span>
              </div>
              <div className="flex flex-wrap gap-1">
                {EFFECTS.map((f) => {
                  const active = currentEffect === f.id;
                  const isChar = f.group === "char";
                  return (
                    <button
                      key={f.id || "orig"}
                      type="button"
                      onClick={() => onEffectChange && onEffectChange(f.id)}
                      data-testid={`panel-effect-${f.id || "original"}`}
                      className={`px-2 py-1 rounded-sm border text-[10px] font-medium flex items-center gap-1 transition-colors ${
                        active
                          ? isChar
                            ? isDark
                              ? "bg-pink-500/20 border-pink-500/60 text-pink-300"
                              : "bg-pink-50 border-pink-300 text-pink-700"
                            : isDark
                              ? "bg-cyan-500/20 border-cyan-500/60 text-cyan-300"
                              : "bg-cyan-50 border-cyan-300 text-cyan-700"
                          : isDark
                          ? "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:border-zinc-600"
                          : "bg-white border-black/10 text-zinc-600 hover:text-zinc-900 hover:border-zinc-400"
                      }`}
                    >
                      <span>{f.emoji}</span>
                      <span>{f.label}</span>
                    </button>
                  );
                })}
              </div>
              <p className={`text-[9px] mt-1 ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                Filters change tone · Characters change voice (pitch-shift). Click Regenerate to hear.
              </p>
            </div>
          );
        })()}

        {/* Per-segment Delivery Style — makes voice sound like movie / drama / horror etc. (Gemini only) */}
        {(() => {
          const STYLES = [
            { id: "",           label: "Natural",      khmer: "ធម្មតា",      emoji: "🔘", tag: "" },
            { id: "drama",      label: "Drama",        khmer: "រឿងភ្ញាក់ផ្អើល", emoji: "🎭", tag: "dramatic, intense" },
            { id: "movie",      label: "Movie",        khmer: "ភាពយន្ត",     emoji: "🎬", tag: "cinematic, narrator" },
            { id: "narrator",   label: "Narrator",     khmer: "និយាយរឿង",   emoji: "📖", tag: "calm, storytelling" },
            { id: "news",       label: "News",         khmer: "ព័ត៌មាន",     emoji: "📺", tag: "professional, clear" },
            { id: "excited",    label: "Excited",      khmer: "រំភើប",      emoji: "🔥", tag: "excited, energetic" },
            { id: "sad",        label: "Sad",          khmer: "ក្រៀមក្រំ",   emoji: "😢", tag: "sad, somber" },
            { id: "angry",      label: "Angry",        khmer: "ខឹង",        emoji: "😠", tag: "angry, intense" },
            { id: "whisper",    label: "Whisper",      khmer: "ខ្សឹប",       emoji: "🤫", tag: "whispering, quiet" },
            { id: "romantic",   label: "Romantic",     khmer: "មនោសញ្ចេតនា", emoji: "💞", tag: "romantic, warm" },
            { id: "horror",     label: "Horror",       khmer: "រន្ធត់",      emoji: "😱", tag: "scared, tense" },
            { id: "comedy",     label: "Comedy",       khmer: "កំប្លែង",     emoji: "🤣", tag: "playful, laughing" },
            // New Khmer-drama styles
            { id: "sweet",      label: "Sweet",        khmer: "ផ្អែម",       emoji: "🍯", tag: "sweet, affectionate, tender" },
            { id: "gentle",     label: "Gentle",       khmer: "ស្រន់",      emoji: "🌸", tag: "soft, gentle, calm" },
            { id: "tender",     label: "Tender",       khmer: "ស្មោះ",      emoji: "🥹", tag: "sincere, heartfelt, warm" },
            { id: "heartbroken",label: "Heartbroken",  khmer: "ខូចចិត្ត",    emoji: "💔", tag: "heartbroken, sorrowful, trembling" },
            // AI auto-emotion tags (also set automatically during translation)
            { id: "shouting",   label: "Shouting",     khmer: "ស្រែក",       emoji: "📢", tag: "shouting loudly, furious" },
            { id: "crying",     label: "Crying",       khmer: "យំ",          emoji: "😭", tag: "crying, sobbing, voice breaking" },
            { id: "happy",      label: "Happy",        khmer: "សប្បាយ",      emoji: "😊", tag: "happy, joyful, bright" },
            { id: "laughing",   label: "Laughing",     khmer: "សើច",         emoji: "😂", tag: "laughing, amused" },
            { id: "worried",    label: "Worried",      khmer: "ព្រួយ",        emoji: "😟", tag: "worried, anxious, concerned" },
            { id: "fearful",    label: "Fearful",      khmer: "ភ័យខ្លាច",     emoji: "😨", tag: "scared, trembling, fearful" },
            { id: "commanding", label: "Commanding",   khmer: "បញ្ជា",        emoji: "🫵", tag: "firm, commanding, urgent" },
            { id: "surprised",  label: "Surprised",    khmer: "ភ្ញាក់ផ្អើល",   emoji: "😲", tag: "surprised, astonished" },
            { id: "sarcastic",  label: "Sarcastic",    khmer: "ចំអក",        emoji: "😏", tag: "sarcastic, mocking" },
            { id: "pleading",   label: "Pleading",     khmer: "អង្វរ",        emoji: "🙏", tag: "pleading, desperate, begging" },
          ];
          const currentStyle = String(segment.style || "");
          const aiStyle = !currentStyle && segment.auto_style ? String(segment.auto_style) : "";
          return (
            <div
              className={`pt-3 border-t ${isDark ? "border-zinc-800" : "border-black/10"}`}
              data-testid="panel-style-section"
            >
              <div className="flex items-center justify-between mb-1.5">
                <label
                  className={`text-[10px] uppercase tracking-wider font-semibold ${
                    isDark ? "text-zinc-400" : "text-zinc-500"
                  }`}
                >
                  Delivery style
                </label>
                <span className={`text-[9px] ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                  {aiStyle ? <span className={isDark ? "text-amber-400" : "text-amber-600"} data-testid="panel-style-ai-note">🤖 AI: {(STYLES.find(x => x.id === aiStyle) || {}).khmer || aiStyle} · </span> : null}
                  Gemini · VoxPocket · VoxCPM2
                </span>
              </div>
              <div className="flex flex-wrap gap-1">
                {STYLES.map((s) => {
                  // "neutral" = user explicitly turned the AI emotion off → shows as Natural
                  const active = currentStyle === s.id || (s.id === "" && currentStyle === "neutral");
                  const aiPick = !!aiStyle && aiStyle === s.id;
                  return (
                    <button
                      key={s.id || "none"}
                      type="button"
                      onClick={() => onStyleChange && onStyleChange(s.id === "" && segment.auto_style ? "neutral" : s.id)}
                      data-testid={`panel-style-${s.id || "natural"}`}
                      className={`px-2 py-1 rounded-sm border text-[10px] font-medium flex items-center gap-1 transition-colors ${aiPick ? (isDark ? "!border-amber-500/70 !border-dashed !text-amber-300" : "!border-amber-400 !border-dashed !text-amber-700") : ""} ${
                        active
                          ? isDark
                            ? "bg-purple-500/20 border-purple-500/60 text-purple-300"
                            : "bg-purple-50 border-purple-300 text-purple-700"
                          : isDark
                          ? "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:border-zinc-600"
                          : "bg-white border-black/10 text-zinc-600 hover:text-zinc-900 hover:border-zinc-400"
                      }`}
                      title={s.tag ? `Gemini tag: [${s.tag}]` : "No style (default)"}
                    >
                      <span>{s.emoji}</span>
                      <span>{s.khmer || s.label}</span>
                      <span className={`text-[8px] opacity-60 ${active ? "" : "hidden sm:inline"}`}>
                        {s.label}
                      </span>
                    </button>
                  );
                })}
              </div>
              {currentStyle && (
                <p className={`text-[9px] mt-1 ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                  Tag applied: <span className={`font-mono ${isDark ? "text-purple-400" : "text-purple-700"}`}>
                    [{STYLES.find(s => s.id === currentStyle)?.tag}]
                  </span> — click Regenerate to hear it
                </p>
              )}
            </div>
          );
        })()}

        {/* Per-segment Speed slider + density/auto-fit indicator */}
        {(() => {
          const segSpeed = Number(segment.speed ?? 1.0);
          const segDur = Math.max(0.01, (segment.end || 0) - (segment.start || 0));
          const text = String(segment.translated || "");
          const chars = text.length;
          // typical comfortable Khmer/English density ~= 12-16 chars/sec at 1.0x
          const effSec = segDur * segSpeed;
          const density = effSec > 0 ? chars / effSec : 0;
          let fit = "ok";
          if (density > 18) fit = "tight";
          if (density > 22) fit = "overflow";
          const fitColor =
            fit === "overflow"
              ? isDark ? "text-rose-400" : "text-rose-600"
              : fit === "tight"
              ? isDark ? "text-amber-400" : "text-amber-600"
              : isDark ? "text-emerald-400" : "text-emerald-600";
          const fitLabel =
            fit === "overflow"
              ? "Overflow — will auto-speed"
              : fit === "tight"
              ? "Tight fit"
              : "Good fit";
          return (
            <div
              className={`pt-3 border-t ${isDark ? "border-zinc-800" : "border-black/10"}`}
              data-testid="panel-speed-section"
            >
              <div className="flex items-center justify-between mb-1">
                <label
                  className={`text-[10px] uppercase tracking-wider font-semibold ${
                    isDark ? "text-zinc-400" : "text-zinc-500"
                  }`}
                >
                  Voice speed
                </label>
                <span
                  className={`text-[11px] font-mono font-bold ${
                    isDark ? "text-zinc-300" : "text-zinc-700"
                  }`}
                  data-testid="panel-speed-value"
                >
                  {segSpeed.toFixed(2)}x
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={segSpeed}
                onChange={(e) => onSpeedChange && onSpeedChange(Number(e.target.value))}
                data-testid="panel-speed-slider"
                className="w-full h-1 bg-zinc-200 rounded-sm appearance-none cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:bg-cyan-400 [&::-webkit-slider-thumb]:rounded-sm"
              />
              <div className="flex justify-between text-[9px] text-zinc-400 mt-0.5">
                <span>0.5x</span>
                <span>1.0x</span>
                <span>2.0x</span>
              </div>
              <div className="flex items-center justify-between mt-2">
                <div
                  className={`flex-1 h-1 rounded-sm overflow-hidden ${
                    isDark ? "bg-zinc-800" : "bg-zinc-100"
                  }`}
                  title={`${chars} chars / ${effSec.toFixed(1)}s = ${density.toFixed(1)} c/s`}
                >
                  <div
                    className={`h-full transition-all ${
                      fit === "overflow"
                        ? "bg-rose-500"
                        : fit === "tight"
                        ? "bg-amber-500"
                        : "bg-emerald-500"
                    }`}
                    style={{ width: `${Math.min(100, (density / 24) * 100)}%` }}
                  />
                </div>
                <span className={`text-[10px] ml-2 font-semibold ${fitColor}`} data-testid="panel-fit-label">
                  {fitLabel}
                </span>
              </div>
              <p className={`text-[9px] mt-1 ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                {chars} chars · {segDur.toFixed(1)}s slot · {density.toFixed(1)} chars/s
              </p>
            </div>
          );
        })()}

        {/* Per-segment Volume slider — tame a too-loud Gemini clip or boost a soft one */}
        {(() => {
          const segVol = Number(segment.volume ?? 1.0);
          const pct = Math.round(segVol * 100);
          const isDefault = Math.abs(segVol - 1.0) < 0.01;
          let label, color;
          if (segVol < 0.7) {
            label = "Quieter"; color = isDark ? "text-amber-400" : "text-amber-600";
          } else if (segVol > 1.2) {
            label = "Louder"; color = isDark ? "text-rose-400" : "text-rose-600";
          } else {
            label = "Balanced"; color = isDark ? "text-emerald-400" : "text-emerald-600";
          }
          return (
            <div
              className={`pt-3 border-t ${isDark ? "border-zinc-800" : "border-black/10"}`}
              data-testid="panel-volume-section"
            >
              <div className="flex items-center justify-between mb-1">
                <label
                  className={`text-[10px] uppercase tracking-wider font-semibold flex items-center gap-1 ${
                    isDark ? "text-zinc-400" : "text-zinc-500"
                  }`}
                >
                  <span>🔊</span>
                  <span>Voice volume</span>
                </label>
                <span
                  className={`text-[11px] font-mono font-bold ${
                    isDark ? "text-zinc-300" : "text-zinc-700"
                  }`}
                  data-testid="panel-volume-value"
                >
                  {pct}%
                </span>
              </div>
              <input
                type="range"
                min={30}
                max={150}
                step={5}
                value={pct}
                onChange={(e) => onVolumeChange && onVolumeChange(Number(e.target.value) / 100)}
                data-testid="panel-volume-slider"
                className="w-full h-1 bg-zinc-200 rounded-sm appearance-none cursor-pointer [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:bg-orange-400 [&::-webkit-slider-thumb]:rounded-sm"
              />
              <div className="flex justify-between text-[9px] text-zinc-400 mt-0.5">
                <span>30%</span>
                <span>100%</span>
                <span>150%</span>
              </div>
              <div className="flex items-center justify-between mt-1.5">
                <span className={`text-[10px] font-semibold ${color}`} data-testid="panel-volume-label">
                  {isDefault ? "Default loudness" : label}
                </span>
                {!isDefault && (
                  <button
                    type="button"
                    onClick={() => onVolumeChange && onVolumeChange(1.0)}
                    className={`text-[9px] font-medium underline ${isDark ? "text-zinc-400 hover:text-zinc-200" : "text-zinc-500 hover:text-zinc-900"}`}
                    data-testid="panel-volume-reset"
                  >
                    Reset
                  </button>
                )}
              </div>
              <p className={`text-[9px] mt-1 ${isDark ? "text-zinc-500" : "text-zinc-400"}`}>
                Gemini voices are auto-normalized. Use this to fine-tune if still too loud/quiet.
              </p>
            </div>
          );
        })()}

        {/* Audio controls */}
        <div
          className={`grid grid-cols-2 gap-2 pt-2 border-t ${
            isDark ? "border-zinc-800" : "border-black/10"
          }`}
        >
          <button
            onClick={onPlayPreview}
            disabled={previewPlaying}
            className={`px-2 py-2 rounded-sm border text-xs font-medium transition-colors flex items-center justify-center gap-1.5 ${
              isDark
                ? "bg-zinc-900 border-zinc-800 hover:bg-zinc-800 text-zinc-100"
                : "bg-white border-black/10 hover:bg-zinc-50 text-zinc-900"
            } disabled:opacity-50`}
            data-testid="panel-preview-btn"
          >
            <Play className="w-3.5 h-3.5" weight="fill" />
            {previewPlaying ? "Playing…" : "Preview"}
          </button>
          <button
            onClick={onRegenerate}
            disabled={regenerating}
            className={`px-2 py-2 rounded-sm border text-xs font-medium transition-colors flex items-center justify-center gap-1.5 ${
              segment.audio_path
                ? (isDark
                    ? "bg-emerald-500/10 border-emerald-500/40 hover:bg-emerald-500/20 text-emerald-400"
                    : "bg-emerald-50 border-emerald-300 hover:bg-emerald-100 text-emerald-700")
                : (isDark
                    ? "bg-cyan-500/10 border-cyan-500/40 hover:bg-cyan-500/20 text-cyan-400"
                    : "bg-cyan-50 border-cyan-200 hover:bg-cyan-100 text-cyan-700")
            } disabled:opacity-50`}
            data-testid="panel-regenerate-btn"
            title={segment.audio_path
              ? "Audio is saved for this segment — will be used in final video. Click to regenerate with current voice."
              : "Generate audio for this segment with current voice + style"}
          >
            <ArrowClockwise
              className={`w-3.5 h-3.5 ${regenerating ? "animate-spin" : ""}`}
              weight="bold"
            />
            {regenerating ? "…" : segment.audio_path ? "Saved ✓ Redo" : "Regenerate"}
          </button>

          <button
            onClick={() => fileInputRef.current?.click()}
            className={`col-span-2 px-2 py-2 rounded-sm border text-xs font-medium transition-colors flex items-center justify-center gap-1.5 ${
              isDark
                ? "bg-zinc-900 border-zinc-800 hover:bg-zinc-800 text-zinc-100"
                : "bg-white border-black/10 hover:bg-zinc-50 text-zinc-900"
            }`}
            data-testid="panel-upload-btn"
          >
            <Microphone className="w-3.5 h-3.5" />
            {segment.custom_audio ? "Replace custom voice" : "Upload custom voice"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files && e.target.files[0];
              if (file && onUploadCustom) onUploadCustom(file);
              e.target.value = "";
            }}
          />

          {/* Persistence status banner — tells user whether this segment's audio
              will be preserved when they click "Generate Khmer Audio" at the top. */}
          {(segment.audio_path || segment.custom_audio) ? (
            <div
              className={`mt-2 text-[10px] px-2 py-1.5 rounded-sm border flex items-start gap-1.5 ${
                isDark ? "bg-emerald-500/5 border-emerald-500/30 text-emerald-400" : "bg-emerald-50 border-emerald-200 text-emerald-700"
              }`}
              data-testid="panel-locked-banner"
            >
              <span className="font-bold">✓</span>
              <span>
                {segment.custom_audio
                  ? "Custom voice uploaded. It WILL be used in the final video."
                  : "Regenerated audio saved. It WILL be used in the final video — Generate Khmer Audio won't overwrite it."}
              </span>
            </div>
          ) : (
            <div
              className={`mt-2 text-[10px] px-2 py-1.5 rounded-sm border flex items-start gap-1.5 ${
                isDark ? "bg-zinc-900 border-zinc-800 text-zinc-500" : "bg-zinc-50 border-zinc-200 text-zinc-500"
              }`}
            >
              <span>ⓘ</span>
              <span>No audio saved yet. Click Regenerate to generate + save with current voice.</span>
            </div>
          )}
        </div>

        {/* Timeline tools */}
        <div
          className={`pt-2 border-t ${
            isDark ? "border-zinc-800" : "border-black/10"
          }`}
        >
          <div
            className={`text-[10px] uppercase tracking-wider font-semibold mb-2 ${
              isDark ? "text-zinc-500" : "text-zinc-400"
            }`}
          >
            Timeline Tools
          </div>
          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={onSplitHere}
              className={`px-2 py-2 rounded-sm border text-xs font-medium transition-colors flex items-center justify-center gap-1.5 ${
                isDark
                  ? "bg-amber-500/10 border-amber-500/40 hover:bg-amber-500/20 text-amber-400"
                  : "bg-amber-50 border-amber-200 hover:bg-amber-100 text-amber-700"
              }`}
              title="Split this segment at the current video playhead"
              data-testid="panel-split-btn"
            >
              <Scissors className="w-3.5 h-3.5" weight="bold" />
              Split at playhead
            </button>
            <button
              onClick={onDelete}
              className={`px-2 py-2 rounded-sm border text-xs font-medium transition-colors flex items-center justify-center gap-1.5 ${
                isDark
                  ? "bg-rose-500/10 border-rose-500/40 hover:bg-rose-500/20 text-rose-400"
                  : "bg-rose-50 border-rose-200 hover:bg-rose-100 text-rose-700"
              }`}
              data-testid="panel-delete-btn"
            >
              <Trash className="w-3.5 h-3.5" weight="bold" />
              Delete
            </button>
          </div>
        </div>

        {/* Hints */}
        <div
          className={`text-[10px] flex items-start gap-1.5 pt-2 ${
            isDark ? "text-zinc-500" : "text-zinc-400"
          }`}
        >
          <ClockCounterClockwise className="w-3 h-3 mt-0.5 flex-shrink-0" />
          <span>Timing changes from the waveform auto-save. Use the waveform to drag segment edges, or split here at the current video position.</span>
        </div>
      </div>
    </aside>
  );
};

export default SegmentPropertiesPanel;
