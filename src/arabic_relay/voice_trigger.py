"""Cross-platform local voice command trigger: Silero VAD + local faster-whisper-tiny (CPU)."""
from collections import deque
import importlib.util
import logging
import math
import os
import queue
import re
import sys
import threading
import time

from . import triggers

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512           # 32 ms at 16 kHz (Silero VAD native frame size)
CONTEXT_SAMPLES = 64          # Silero VAD v6 context prefix
SPEECH_THRESHOLD = 0.45       # VAD probability to start speech (catches softer lapel mic starts)
SILENCE_THRESHOLD = 0.30      # VAD probability hysteresis to end speech
MIN_START_FRAMES = 2          # 64 ms consecutive speech ignores clicks/pops
PRE_ROLL_FRAMES = 10          # ~320 ms pre-roll preserves initial consonants after NR gates
SILENCE_END_FRAMES = 14       # ~448 ms silence closes a speech burst
MIN_SPEECH_SECONDS = 0.25
MAX_TAIL_SECONDS = 3.2        # rolling window keeps only the last ~3.2s before a pause
MIN_RMS = 0.004               # rejects near-silence / static hum while allowing quieter lapel mics
MAX_NO_SPEECH_PROB = 0.75
MIN_AVG_LOGPROB = -1.65
MIN_CONFIDENCE = 0.25
MAX_EXTRA_OPEN_WORDS = 2
COOLDOWN_SECONDS = 2.0
RETRY_BACKOFF_SECONDS = 5.0
STREAM_STALL_SECONDS = 6.0
ZERO_SIGNAL_WARN_SECONDS = 5.0
ZERO_SIGNAL_WARNING = 'الميكروفون ما بيبعتش صوت دلوقتي. راجع زر الكتم أو مستوى الميكروفون.'
ARABIC_LETTER = re.compile(r'[\u0621-\u064a]')
LATIN_LETTER = re.compile(r'[A-Za-z]')
_REPEATED_CHAR = re.compile(r'(.)\1+')
_WORD_HOMOPHONES = (
    frozenset({'hey', 'hay', 'ay', 'eh'}),
    frozenset({'hi', 'high'}),
    frozenset({'bye', 'by', 'buy', 'bi'}),
    frozenset({'ok', 'okay'}),
    frozenset({'send', 'sent'}),
    frozenset({'stop', 'stopped'}),
)


class VoiceTriggerError(RuntimeError):
    """User-facing error from the local voice command microphone or speech model."""


def _module_available(name):
    """True when `name` is already imported or discoverable, even if `__spec__` is None."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def available():
    """True when microphone capture, Silero VAD, and faster-whisper are installed. Never opens the mic."""
    if not (_module_available('faster_whisper') and _module_available('onnxruntime')):
        return False
    if sys.platform == 'win32':
        return _module_available('pyaudiowpatch')
    if sys.platform == 'darwin':
        return _module_available('AVFoundation')
    return False


# PortAudio's Pa_Initialize/Pa_Terminate and stream lifecycle are not thread-safe in C.
# Calling PyAudio() concurrently from two threads (e.g. voice-trigger + /api/status) segfaults.
PORTAUDIO_LOCK = threading.RLock()


def _list_windows_microphones():
    """Enumerate Windows WASAPI input microphones without opening any audio stream."""
    import pyaudiowpatch as pa
    with PORTAUDIO_LOCK:
        audio = pa.PyAudio()
        try:
            try:
                wasapi = audio.get_host_api_info_by_type(pa.paWASAPI)
            except Exception:
                wasapi = None
            default_idx = wasapi.get('defaultInputDevice', -1) if wasapi else -1
            host_idx = wasapi.get('index', -1) if wasapi else -1
            seen = set()
            mics = []
            for idx in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(idx)
                if host_idx >= 0 and info.get('hostApi') != host_idx:
                    continue
                if info.get('maxInputChannels', 0) <= 0 or info.get('isLoopbackDevice'):
                    continue
                name = str(info.get('name') or '').strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                mics.append({'name': name, 'default': idx == default_idx})
            return mics
        finally:
            audio.terminate()


def _list_macos_microphones():
    """Enumerate macOS AVFoundation audio input devices without opening any stream."""
    import AVFoundation
    default_dev = AVFoundation.AVCaptureDevice.defaultDeviceWithMediaType_(AVFoundation.AVMediaTypeAudio)
    default_uid = str(default_dev.uniqueID() or '') if default_dev is not None else ''
    devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeAudio) or []
    seen = set()
    mics = []
    for dev in devices[:32]:
        try:
            name = str(dev.localizedName() or '').strip()
            uid = str(dev.uniqueID() or '')
        except Exception:
            continue
        if not name or name in seen:
            continue
        seen.add(name)
        mics.append({'name': name, 'default': bool(default_uid and uid == default_uid)})
    return mics


def list_microphones():
    """Return available microphones as [{'name': str, 'default': bool}, ...] without opening any mic."""
    try:
        if sys.platform == 'win32':
            return _list_windows_microphones()
        if sys.platform == 'darwin':
            return _list_macos_microphones()
    except Exception:
        logging.debug('Microphone enumeration failed', exc_info=True)
    return []


def infer_phrase_language(phrases):
    """Pin Whisper language from the active phrase script so <1s clips are never misdetected into another script."""
    text = ' '.join(p.strip() for p in phrases if isinstance(p, str) and p.strip())
    if not text:
        return None
    has_arabic = bool(ARABIC_LETTER.search(text))
    has_latin = bool(LATIN_LETTER.search(text))
    if has_latin and not has_arabic:
        return 'en'
    if has_arabic and not has_latin:
        return 'ar'
    return None


def _levenshtein(a, b, limit=2):
    """Bounded Levenshtein edit distance; returns limit + 1 when distance exceeds limit."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return limit + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > limit:
            return limit + 1
        prev = curr
    return prev[lb]


def _phonetic_key(word):
    """Fold common whisper-tiny English phonetic confusions (v/f, o/u, double vowels) for wake-word matching."""
    if not word:
        return ''
    if not word.isascii():
        return _REPEATED_CHAR.sub(r'\1', word)
    s = word.lower()
    s = s.replace('ph', 'f').replace('ck', 'k').replace('qu', 'ku').replace('q', 'k')
    s = s.replace('v', 'f').replace('z', 's').replace('w', 'u').replace('y', 'i').replace('o', 'u')
    return _REPEATED_CHAR.sub(r'\1', s)


def _words_similar(heard_word, target_word):
    """Constrained phonetic/edit-distance match for one normalized token."""
    if not heard_word or not target_word:
        return False
    if heard_word == target_word:
        return True
    for group in _WORD_HOMOPHONES:
        if heard_word in group and target_word in group:
            return True
    # Keep short 2-3 letter words strict (exact or explicit homophones only) to prevent cross-phrase false triggers.
    if len(target_word) <= 3 or len(heard_word) < 3:
        return False
    if _levenshtein(heard_word, target_word, limit=1) <= 1:
        return True
    if len(target_word) >= 5 and target_word.isascii() and heard_word.isascii():
        pk_h = _phonetic_key(heard_word)
        pk_t = _phonetic_key(target_word)
        if pk_h and pk_t and pk_h[0] == pk_t[0] and _levenshtein(pk_h, pk_t, limit=1) <= 1:
            return True
    return False


def _window_matches(window_words, target_words):
    """True when a contiguous window of heard words matches the target phrase (with 1-split/merge tolerance)."""
    if not window_words or not target_words:
        return False
    if len(window_words) == len(target_words):
        return all(_words_similar(h, t) for h, t in zip(window_words, target_words))
    # Tolerate one word split or merge on multi-word phrases (e.g. 'Hey Nu Vra', 'HeyNuvra', 'يانوفرا').
    if len(target_words) >= 2 and abs(len(window_words) - len(target_words)) == 1:
        h_join = ''.join(window_words)
        t_join = ''.join(target_words)
        if len(t_join) >= 6:
            pk_h = _phonetic_key(h_join)
            pk_t = _phonetic_key(t_join)
            if pk_h and pk_t and pk_h[0] == pk_t[0] and _levenshtein(pk_h, pk_t, limit=1) <= 1:
                return True
    return False


def _candidate_window_sizes(target_count, heard_count):
    sizes = [target_count]
    if target_count >= 2:
        sizes.extend((target_count + 1, target_count - 1))
    return [n for n in sizes if 1 <= n <= heard_count]


def _phrase_present(heard_words, phrase_words):
    if not heard_words or not phrase_words:
        return False
    n_heard = len(heard_words)
    for w_len in _candidate_window_sizes(len(phrase_words), n_heard):
        for start in range(n_heard - w_len + 1):
            if _window_matches(heard_words[start:start + w_len], phrase_words):
                return True
    return False


def _ends_with_phrase(heard_words, phrase_words):
    if not heard_words or not phrase_words:
        return False
    for w_len in _candidate_window_sizes(len(phrase_words), len(heard_words)):
        if _window_matches(heard_words[-w_len:], phrase_words):
            return True
    return False


def match_phrase(heard, start_phrase, stop_phrase, pill_open, confidence=1.0, min_confidence=MIN_CONFIDENCE):
    """Return 'open', 'stop', or None for a recognized utterance given the current pill state."""
    if confidence is not None and confidence < min_confidence:
        return None
    heard_norm = triggers.normalize_phrase(heard)
    if not heard_norm:
        return None
    heard_words = heard_norm.split()
    if not pill_open:
        start_norm = triggers.normalize_phrase(start_phrase)
        start_words = start_norm.split()
        if not start_words:
            return None
        # Require a short utterance when opening so passing mentions in long speech never falsely open the pill.
        if len(heard_words) > len(start_words) + MAX_EXTRA_OPEN_WORDS:
            return None
        return 'open' if _phrase_present(heard_words, start_words) else None
    stop_norm = triggers.normalize_phrase(stop_phrase)
    stop_words = stop_norm.split()
    # Require the stop phrase at the end of the utterance so mid-sentence mentions never cut off dictation.
    if stop_words and _ends_with_phrase(heard_words, stop_words):
        return 'stop'
    return None


def strip_trailing_phrase(text, phrase):
    """Remove a trailing stop phrase from dictated text when dictation was stopped by voice."""
    if not isinstance(text, str) or not isinstance(phrase, str):
        return text
    phrase_norm = triggers.normalize_phrase(phrase)
    if not phrase_norm:
        return text
    phrase_words = phrase_norm.split()
    tokens = list(re.finditer(r'\S+', text))
    if not tokens:
        return text
    for w_len in _candidate_window_sizes(len(phrase_words), len(tokens)):
        tail_words = [triggers.normalize_phrase(tok.group(0)) for tok in tokens[-w_len:]]
        tail_words = [w for w in tail_words if w]
        if _window_matches(tail_words, phrase_words):
            cut = tokens[-w_len].start()
            return text[:cut].rstrip(' \t\r\n,\u060c.;:!?\u061f-')
    return text


class SpeechBurstDetector:
    """Segments streaming 32 ms 16 kHz frames into short speech bursts ended by a brief pause."""

    def __init__(self, speech_threshold=SPEECH_THRESHOLD, silence_threshold=SILENCE_THRESHOLD,
                 min_start_frames=MIN_START_FRAMES, pre_roll_frames=PRE_ROLL_FRAMES,
                 silence_end_frames=SILENCE_END_FRAMES, min_speech_seconds=MIN_SPEECH_SECONDS,
                 max_tail_seconds=MAX_TAIL_SECONDS, min_rms=MIN_RMS):
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        self.min_start_frames = min_start_frames
        self.pre_roll_frames = pre_roll_frames
        self.silence_end_frames = silence_end_frames
        self.min_speech_frames = max(1, int(round(min_speech_seconds * SAMPLE_RATE / FRAME_SAMPLES)))
        self.max_frames = max(
            self.min_speech_frames + silence_end_frames,
            int(round(max_tail_seconds * SAMPLE_RATE / FRAME_SAMPLES)) + silence_end_frames,
        )
        self.min_rms = min_rms
        self._pre_roll = deque(maxlen=max(1, pre_roll_frames))
        self._active = deque(maxlen=self.max_frames)
        self._in_speech = False
        self._start_streak = 0
        self._silence_streak = 0
        self._speech_frames = 0

    def reset(self):
        self._pre_roll.clear()
        self._active.clear()
        self._in_speech = False
        self._start_streak = 0
        self._silence_streak = 0
        self._speech_frames = 0

    def feed(self, frame, vad_prob):
        """Consume one 512-sample float32 frame and its VAD probability. Returns a 1D float32 clip or None."""
        import numpy as np
        if not self._in_speech:
            self._pre_roll.append(frame)
            if vad_prob >= self.speech_threshold:
                self._start_streak += 1
                if self._start_streak >= self.min_start_frames:
                    self._in_speech = True
                    self._active.clear()
                    self._active.extend(self._pre_roll)
                    self._speech_frames = self._start_streak
                    self._silence_streak = 0
            else:
                self._start_streak = 0
            return None

        self._active.append(frame)
        if vad_prob >= self.silence_threshold:
            self._speech_frames += 1
            self._silence_streak = 0
            return None

        self._silence_streak += 1
        if self._silence_streak < self.silence_end_frames:
            return None

        # Trim excess trailing silence (keep up to 4 frames = 128 ms for clean Whisper decoding).
        trim = max(0, self._silence_streak - 4)
        frames = list(self._active)
        if trim and len(frames) > trim:
            frames = frames[:-trim]
        enough_speech = self._speech_frames >= self.min_speech_frames
        self.reset()
        if not enough_speech or not frames:
            return None
        audio = np.concatenate(frames).astype(np.float32, copy=False)
        rms = float(math.sqrt(float(np.mean(audio * audio)))) if audio.size else 0.0
        if rms < self.min_rms:
            return None
        return audio


class StreamingSileroVAD:
    """Streaming frame-by-frame Silero VAD v6 via onnxruntime on CPU (~1% CPU)."""

    def __init__(self, model_path=None):
        self.model_path = model_path
        self.session = None
        self.h = None
        self.c = None
        self.context = None

    def open(self):
        import onnxruntime
        if self.model_path is None:
            from faster_whisper.vad import get_assets_path
            self.model_path = os.path.join(get_assets_path(), 'silero_vad_v6.onnx')
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=['CPUExecutionProvider'],
            sess_options=opts,
        )
        self.reset()

    def reset(self):
        import numpy as np
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def prob(self, frame):
        """Score one 512-sample float32 frame at 16 kHz and advance the streaming LSTM state."""
        import numpy as np
        if self.session is None:
            return 0.0
        chunk = np.asarray(frame, dtype=np.float32).reshape(1, FRAME_SAMPLES)
        inp = np.concatenate([self.context, chunk], axis=1)
        speech_probs, self.h, self.c = self.session.run(
            None,
            {'input': inp, 'h': self.h, 'c': self.c},
        )
        self.context = chunk[:, -CONTEXT_SAMPLES:]
        return float(speech_probs[0])

    def close(self):
        self.session = None
        self.h = self.c = self.context = None


class WhisperTinyRecognizer:
    """Local CPU int8 faster-whisper-tiny recognizer for short wake/stop bursts (0 MB GPU VRAM)."""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.model = None
        self.last_stats = {}

    def open(self):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(
            self.model_path,
            device='cpu',
            compute_type='int8',
            cpu_threads=2,
            local_files_only=True,
        )

    def transcribe(self, audio, phrases=()):
        """Return (text, confidence) for a 16 kHz mono float32 clip."""
        if self.model is None or audio is None or len(audio) == 0:
            self.last_stats = {}
            return '', 0.0
        # Pin Whisper's language to the active phrase script (e.g. 'en' for Latin phrases, 'ar' for Arabic)
        # so short <1s wake/stop clips are never misdetected into another script.
        clean_phrases = [p.strip() for p in phrases if isinstance(p, str) and p.strip()]
        language = infer_phrase_language(clean_phrases)
        prompt = (', '.join(clean_phrases) + '.') if clean_phrases else None
        segments, info = self.model.transcribe(
            audio,
            language=language,
            beam_size=2,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            initial_prompt=prompt,
        )
        texts = []
        worst_no_speech = 0.0
        best_logprob = None
        max_no_speech_seen = 0.0
        dropped = 0
        for seg in segments:
            no_speech = float(getattr(seg, 'no_speech_prob', 0.0) or 0.0)
            avg_logprob = float(getattr(seg, 'avg_logprob', 0.0) or 0.0)
            max_no_speech_seen = max(max_no_speech_seen, no_speech)
            best_logprob = avg_logprob if best_logprob is None else max(best_logprob, avg_logprob)
            if no_speech > MAX_NO_SPEECH_PROB or avg_logprob < MIN_AVG_LOGPROB:
                dropped += 1
                continue
            piece = (getattr(seg, 'text', '') or '').strip()
            if piece:
                texts.append(piece)
                worst_no_speech = max(worst_no_speech, no_speech)
        self.last_stats = {
            'language': getattr(info, 'language', None) or language or '',
            'language_prob': float(getattr(info, 'language_probability', 0.0) or 0.0),
            'forced_language': language or 'auto',
            'avg_logprob': best_logprob,
            'no_speech_prob': max_no_speech_seen,
            'kept': len(texts),
            'dropped': dropped,
        }
        if not texts:
            return '', 0.0
        confidence = max(0.0, min(1.0, 1.0 - worst_no_speech))
        return ' '.join(texts), confidence

    def close(self):
        self.model = None


def _downmix_to_mono(raw, channels):
    """Convert interleaved float32 samples to mono without halving single-channel lapel or safety-track mics."""
    import numpy as np
    if channels <= 1:
        return np.ascontiguousarray(raw, dtype=np.float32)
    frames = raw.reshape(-1, channels)
    if frames.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    rms = np.sqrt(np.mean(frames * frames, axis=0))
    peak_ch = int(np.argmax(rms))
    max_rms = float(rms[peak_ch])
    if max_rms <= 0.0:
        return np.zeros(frames.shape[0], dtype=np.float32)
    if float(np.min(rms)) < 0.25 * max_rms:
        return np.ascontiguousarray(frames[:, peak_ch], dtype=np.float32)
    return np.ascontiguousarray(frames.mean(axis=1), dtype=np.float32)


def _lowpass_kernel(source_rate, target_rate=SAMPLE_RATE, taps=19):
    """Hamming-windowed sinc FIR anti-aliasing low-pass kernel for downsampling to target_rate."""
    import numpy as np
    if source_rate <= target_rate:
        return None
    cutoff = 0.45 * target_rate / float(source_rate)
    n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
    sinc = 2.0 * cutoff * np.sinc(2.0 * cutoff * n)
    kernel = sinc * np.hamming(taps)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


class _StreamingResampler:
    """Anti-aliased stateful mono float32 resampler to 16 kHz (zero edge clicks across callbacks)."""

    def __init__(self, source_rate, target_rate=SAMPLE_RATE):
        import numpy as np
        self.source_rate = int(source_rate)
        self.target_rate = int(target_rate)
        self._kernel = _lowpass_kernel(self.source_rate, self.target_rate)
        self._factor = (
            self.source_rate // self.target_rate
            if self.source_rate > self.target_rate and self.source_rate % self.target_rate == 0
            else None
        )
        self._filter_tail = np.empty(0, dtype=np.float32)
        self._phase_tail = np.empty(0, dtype=np.float32)

    def process(self, mono_f32):
        import numpy as np
        if not mono_f32.size or self.source_rate == self.target_rate:
            return np.ascontiguousarray(mono_f32, dtype=np.float32)
        samples = np.asarray(mono_f32, dtype=np.float32)
        if self._kernel is not None:
            taps = self._kernel.size
            if self._filter_tail.size == 0:
                self._filter_tail = np.zeros(taps - 1, dtype=np.float32)
            padded = np.concatenate([self._filter_tail, samples])
            filtered = np.convolve(padded, self._kernel, mode='valid').astype(np.float32, copy=False)
            self._filter_tail = padded[-(taps - 1):].copy()
        else:
            filtered = samples
        if self._factor is not None:
            combined = np.concatenate([self._phase_tail, filtered]) if self._phase_tail.size else filtered
            usable = (combined.size // self._factor) * self._factor
            self._phase_tail = combined[usable:].copy() if usable < combined.size else np.empty(0, dtype=np.float32)
            if usable == 0:
                return np.empty(0, dtype=np.float32)
            return np.ascontiguousarray(combined[:usable:self._factor], dtype=np.float32)
        out_len = max(1, int(round(filtered.size * self.target_rate / float(self.source_rate))))
        src_x = np.linspace(0.0, filtered.size - 1, num=out_len, dtype=np.float64)
        return np.interp(src_x, np.arange(filtered.size, dtype=np.float64), filtered).astype(np.float32, copy=False)


def _resample_mono_16k(mono_f32, source_rate):
    """Anti-aliased mono float32 resampler to 16 kHz."""
    import numpy as np
    if not mono_f32.size or source_rate == SAMPLE_RATE:
        return np.ascontiguousarray(mono_f32, dtype=np.float32)
    samples = np.asarray(mono_f32, dtype=np.float32)
    kernel = _lowpass_kernel(source_rate, SAMPLE_RATE)
    if kernel is not None and samples.size >= kernel.size:
        samples = np.convolve(samples, kernel, mode='same').astype(np.float32, copy=False)
    if source_rate > SAMPLE_RATE and source_rate % SAMPLE_RATE == 0:
        return np.ascontiguousarray(samples[::(source_rate // SAMPLE_RATE)], dtype=np.float32)
    out_len = max(1, int(round(samples.size * SAMPLE_RATE / float(source_rate))))
    src_x = np.linspace(0.0, samples.size - 1, num=out_len, dtype=np.float64)
    return np.interp(src_x, np.arange(samples.size, dtype=np.float64), samples).astype(np.float32, copy=False)


class WindowsMicStream:
    """In-memory Windows WASAPI microphone stream emitting 512-sample 16 kHz float32 frames."""

    def __init__(self, mic_name='', on_frame=None):
        self.mic_name = (mic_name or '').strip()
        self.on_frame = on_frame
        self._pa = None
        self._stream = None
        self._channels = 1
        self._rate = SAMPLE_RATE
        self._pending = None

    def _pick_device(self, pa_mod, audio):
        wasapi = audio.get_host_api_info_by_type(pa_mod.paWASAPI)
        host_idx = wasapi['index']
        if self.mic_name:
            for idx in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(idx)
                if (info.get('hostApi') == host_idx and info.get('maxInputChannels', 0) > 0
                        and not info.get('isLoopbackDevice')
                        and str(info.get('name') or '').strip() == self.mic_name):
                    return info
            raise VoiceTriggerError('الميكروفون المختار مش متوصل دلوقتي. اختار ميكروفون تاني أو وصّله.')
        default_idx = wasapi.get('defaultInputDevice', -1)
        if default_idx < 0:
            raise VoiceTriggerError('ما قدرتش أفتح الميكروفون للأوامر الصوتية.')
        return audio.get_device_info_by_index(default_idx)

    def open(self):
        import numpy as np
        import pyaudiowpatch as pa
        with PORTAUDIO_LOCK:
            audio = pa.PyAudio()
            try:
                info = self._pick_device(pa, audio)
                self._channels = max(1, min(2, int(info.get('maxInputChannels', 1))))
                self._rate = max(8000, int(round(float(info.get('defaultSampleRate', 48000)))))
                self._resampler = _StreamingResampler(self._rate, SAMPLE_RATE)
                self._pending = np.empty(0, dtype=np.float32)
                chunk = max(256, int(round(self._rate * FRAME_SAMPLES / SAMPLE_RATE)))

                def callback(in_data, _frame_count, _time_info, _status):
                    try:
                        raw = np.frombuffer(in_data, dtype=np.float32)
                        mono = self._resampler.process(_downmix_to_mono(raw, self._channels))
                        buf = np.concatenate([self._pending, mono]) if self._pending.size else mono
                        pos = 0
                        total = buf.size
                        while pos + FRAME_SAMPLES <= total:
                            if self.on_frame is not None:
                                self.on_frame(buf[pos:pos + FRAME_SAMPLES])
                            pos += FRAME_SAMPLES
                        self._pending = buf[pos:].copy() if pos < total else np.empty(0, dtype=np.float32)
                    except Exception:
                        logging.debug('Voice mic callback failed', exc_info=True)
                    return (None, pa.paContinue)

                stream = audio.open(
                    format=pa.paFloat32,
                    channels=self._channels,
                    rate=self._rate,
                    input=True,
                    input_device_index=int(info['index']),
                    frames_per_buffer=chunk,
                    stream_callback=callback,
                )
                stream.start_stream()
                self._pa = audio
                self._stream = stream
            except VoiceTriggerError:
                audio.terminate()
                raise
            except Exception as error:
                audio.terminate()
                raise VoiceTriggerError('ما قدرتش أفتح الميكروفون للأوامر الصوتية.') from error

    def is_active(self):
        with PORTAUDIO_LOCK:
            stream = self._stream
            if stream is None:
                return False
            try:
                return bool(stream.is_active())
            except Exception:
                return False

    def close(self):
        with PORTAUDIO_LOCK:
            stream, audio = self._stream, self._pa
            self._stream = self._pa = None
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            if audio is not None:
                try:
                    audio.terminate()
                except Exception:
                    pass


class MacOSMicStream:
    """In-memory macOS AVAudioEngine microphone stream emitting 512-sample 16 kHz float32 frames."""

    def __init__(self, mic_name='', on_frame=None):
        self.mic_name = (mic_name or '').strip()
        self.on_frame = on_frame
        self._engine = None
        self._pending = None

    def open(self):
        import AVFoundation
        import numpy as np
        engine = AVFoundation.AVAudioEngine.alloc().init()
        node = engine.inputNode()
        fmt = node.outputFormatForBus_(0)
        rate = max(8000, int(round(float(fmt.sampleRate() or 48000))))
        resampler = _StreamingResampler(rate, SAMPLE_RATE)
        self._pending = np.empty(0, dtype=np.float32)

        def tap(pcm_buffer, _when):
            try:
                length = int(pcm_buffer.frameLength())
                if length <= 0:
                    return
                channel_data = pcm_buffer.floatChannelData()
                if not channel_data:
                    return
                mono = np.ctypeslib.as_array(channel_data[0], shape=(length,)).astype(np.float32, copy=True)
                mono = resampler.process(mono)
                buf = np.concatenate([self._pending, mono]) if self._pending.size else mono
                pos = 0
                total = buf.size
                while pos + FRAME_SAMPLES <= total:
                    if self.on_frame is not None:
                        self.on_frame(buf[pos:pos + FRAME_SAMPLES])
                    pos += FRAME_SAMPLES
                self._pending = buf[pos:].copy() if pos < total else np.empty(0, dtype=np.float32)
            except Exception:
                logging.debug('macOS voice mic tap failed', exc_info=True)

        node.installTapOnBus_bufferSize_format_block_(0, 1024, fmt, tap)
        engine.prepare()
        ok, _err = engine.startAndReturnError_(None)
        if not ok:
            node.removeTapOnBus_(0)
            raise VoiceTriggerError('ما قدرتش أفتح الميكروفون للأوامر الصوتية.')
        self._engine = engine

    def is_active(self):
        engine = self._engine
        if engine is None:
            return False
        try:
            return bool(engine.isRunning())
        except Exception:
            return False

    def close(self):
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.inputNode().removeTapOnBus_(0)
            except Exception:
                pass
            try:
                engine.stop()
            except Exception:
                pass


def default_mic_stream(mic_name, on_frame):
    if sys.platform == 'win32':
        return WindowsMicStream(mic_name, on_frame)
    if sys.platform == 'darwin':
        return MacOSMicStream(mic_name, on_frame)
    raise VoiceTriggerError('الأوامر الصوتية مش متاحة على الجهاز ده.')


class LocalWhisperVoiceBackend:
    """Streams mic frames through Silero VAD and transcribes short speech bursts with faster-whisper-tiny."""

    def __init__(self, model_path, mic_name, get_phrases, is_pill_open, on_phrase, on_error,
                 mic_factory=None, vad_factory=None, recognizer_factory=None, detector=None, clock=time.monotonic):
        self.model_path = str(model_path)
        self.mic_name = (mic_name or '').strip()
        self.get_phrases = get_phrases
        self.is_pill_open = is_pill_open
        self.on_phrase = on_phrase
        self.on_error = on_error
        self.mic_factory = mic_factory or default_mic_stream
        self.vad_factory = vad_factory or StreamingSileroVAD
        self.recognizer_factory = recognizer_factory or WhisperTinyRecognizer
        self.detector = detector or SpeechBurstDetector()
        self.clock = clock
        self._frames = queue.Queue(maxsize=150)
        self._stopped = threading.Event()
        self._mic = None
        self._vad = None
        self._recognizer = None
        self._thread = None
        self._last_frame_at = 0.0
        self.warning = None
        self._seen_signal = False
        self._zero_frames = 0
        self._zero_warn_frames = max(1, int(round(ZERO_SIGNAL_WARN_SECONDS * SAMPLE_RATE / FRAME_SAMPLES)))

    def _enqueue(self, frame):
        if self._stopped.is_set():
            return
        self._last_frame_at = self.clock()
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(frame)
            except queue.Full:
                pass

    def start(self):
        self._stopped.clear()
        self.warning = None
        self._seen_signal = False
        self._zero_frames = 0
        vad = self.vad_factory()
        recognizer = self.recognizer_factory(self.model_path)
        mic = self.mic_factory(self.mic_name, self._enqueue)
        try:
            vad.open()
            recognizer.open()
            mic.open()
        except Exception:
            mic.close()
            recognizer.close()
            vad.close()
            raise
        self._vad = vad
        self._recognizer = recognizer
        self._mic = mic
        self._last_frame_at = self.clock()
        self._thread = threading.Thread(target=self._run, name='voice-trigger-vad', daemon=True)
        self._thread.start()

    def _run(self):
        import numpy as np
        try:
            while not self._stopped.is_set():
                try:
                    frame = self._frames.get(timeout=0.25)
                except queue.Empty:
                    if not self._stopped.is_set():
                        stalled = (self.clock() - self._last_frame_at) > STREAM_STALL_SECONDS
                        if stalled or (self._mic is not None and not self._mic.is_active()):
                            logging.warning('Voice trigger microphone stream stopped unexpectedly')
                            self.on_error('الميكروفون اتفصل أو وقف. هجرّب أفتحه تاني تلقائيًا.')
                            return
                    continue
                if frame is None:
                    return
                if not self._seen_signal:
                    peak = float(np.max(np.abs(frame))) if len(frame) else 0.0
                    if peak > 0.0:
                        self._seen_signal = True
                        self.warning = None
                    else:
                        self._zero_frames += 1
                        if self._zero_frames == self._zero_warn_frames:
                            self.warning = ZERO_SIGNAL_WARNING
                            logging.warning('Voice trigger mic is producing pure digital silence (check mute/transmitter/input level)')
                start_phrase, stop_phrase = self.get_phrases()
                pill_open = bool(self.is_pill_open())
                # If pill is open and no stop phrase is configured, skip VAD/Whisper completely.
                if pill_open and not stop_phrase:
                    self.detector.reset()
                    continue
                prob = self._vad.prob(frame)
                clip = self.detector.feed(frame, prob)
                if clip is None:
                    continue
                active_phrases = (stop_phrase,) if pill_open else (start_phrase,)
                text, confidence = self._recognizer.transcribe(clip, phrases=active_phrases)
                matched = bool(self.on_phrase(text, confidence)) if text else False
                stats = getattr(self._recognizer, 'last_stats', None) or {}
                clip_rms = float(math.sqrt(float(np.mean(clip * clip)))) if len(clip) else 0.0
                logprob = stats.get('avg_logprob')
                logprob_str = f'{logprob:.2f}' if isinstance(logprob, (int, float)) else 'n/a'
                logging.info(
                    'Voice burst evaluated (mode=%s, dur=%.2fs, rms=%.4f, lang=%s[%s], logprob=%s, no_speech=%.2f, kept=%d, matched=%s)',
                    'stop' if pill_open else 'open',
                    len(clip) / float(SAMPLE_RATE),
                    clip_rms,
                    stats.get('language') or '?',
                    stats.get('forced_language') or 'auto',
                    logprob_str,
                    float(stats.get('no_speech_prob', 0.0) or 0.0),
                    int(stats.get('kept', 0) or 0),
                    'yes' if matched else 'no',
                )
        except Exception:
            if not self._stopped.is_set():
                logging.exception('Voice trigger worker failed')
                self.on_error('الأوامر الصوتية وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.')

    def stop(self):
        self._stopped.set()
        try:
            self._frames.put_nowait(None)
        except queue.Full:
            pass
        if self._mic is not None:
            try:
                self._mic.close()
            except Exception:
                pass
            self._mic = None
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self._thread = None
        if self._recognizer is not None:
            try:
                self._recognizer.close()
            except Exception:
                pass
            self._recognizer = None
        if self._vad is not None:
            try:
                self._vad.close()
            except Exception:
                pass
            self._vad = None


def default_backend(model_path, mic_name, get_phrases, is_pill_open, on_phrase, on_error):
    return LocalWhisperVoiceBackend(model_path, mic_name, get_phrases, is_pill_open, on_phrase, on_error)


class VoiceTriggerMonitor:
    """Owns the local Silero VAD + Whisper voice trigger lifecycle, pause/resume, and cooldown."""

    def __init__(self, get_settings, get_model_path, is_pill_open, is_busy, on_open, on_stop,
                 backend_factory=None, cooldown=COOLDOWN_SECONDS, min_confidence=MIN_CONFIDENCE, clock=time.monotonic):
        self.get_settings = get_settings
        self.get_model_path = get_model_path
        self.is_pill_open = is_pill_open
        self.is_busy = is_busy
        self.on_open = on_open
        self.on_stop = on_stop
        self.backend_factory = backend_factory or default_backend
        self.cooldown = cooldown
        self.min_confidence = min_confidence
        self.clock = clock
        self.lock = threading.Lock()
        self.wakeup = threading.Event()
        self.stopped = threading.Event()
        self.thread = None
        self.backend = None
        self.active_key = None
        self.last_trigger = -1e9
        self.state = 'off'
        self.error = None
        self._next_retry = 0.0
        self._needs_restart = False

    def start(self):
        if self.thread is None and not self.stopped.is_set():
            self.thread = threading.Thread(target=self._run, name='voice-trigger', daemon=True)
            self.thread.start()

    def reconfigure(self):
        self._next_retry = 0.0
        self.wakeup.set()

    def status(self):
        with self.lock:
            error = self.error
            if error is None and self.state == 'listening' and self.backend is not None:
                error = getattr(self.backend, 'warning', None)
            return {'state': self.state, 'error': error}

    def _set_state(self, state, error=None):
        with self.lock:
            self.state = state
            self.error = error

    def _stop_backend(self):
        backend = self.backend
        self.backend = None
        self.active_key = None
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                logging.debug('Voice backend stop failed', exc_info=True)

    def _current_phrases(self):
        settings = self.get_settings()
        return (settings.get('startPhrase', ''), settings.get('stopPhrase', ''))

    def _handle_phrase(self, heard, confidence=1.0):
        if self.stopped.is_set():
            return False
        settings = self.get_settings()
        if not settings.get('enabled') or self.is_busy():
            return False
        now = self.clock()
        with self.lock:
            if now - self.last_trigger < self.cooldown:
                return False
            pill_open = bool(self.is_pill_open())
            action = match_phrase(
                heard,
                settings.get('startPhrase', ''),
                settings.get('stopPhrase', ''),
                pill_open=pill_open,
                confidence=confidence,
                min_confidence=self.min_confidence,
            )
            if action is None:
                return False
            self.last_trigger = now
        logging.info('Voice trigger matched (%s, confidence %.2f)', action, float(confidence or 0.0))
        if action == 'open':
            threading.Thread(target=self.on_open, name='voice-trigger-open', daemon=True).start()
        elif action == 'stop':
            stop_phrase = settings.get('stopPhrase', '')
            threading.Thread(target=lambda: self.on_stop(stop_phrase), name='voice-trigger-stop', daemon=True).start()
        return True

    def _handle_error(self, message):
        self._needs_restart = True
        self._set_state('error', message)
        self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
        self.wakeup.set()

    def step(self):
        if self.stopped.is_set():
            self._stop_backend()
            self._needs_restart = False
            self._set_state('off', None)
            return
        settings = self.get_settings()
        if not settings.get('enabled'):
            self._stop_backend()
            self._needs_restart = False
            self._set_state('off', None)
            return
        if self.is_busy():
            self._stop_backend()
            self._needs_restart = False
            self._set_state('paused', None)
            return
        model_path = self.get_model_path()
        if model_path is None:
            self._stop_backend()
            self._needs_restart = False
            self._set_state('needs_model', 'حمّل نموذج الأوامر الصوتية الأول.')
            return
        if not settings.get('startPhrase', '').strip():
            self._stop_backend()
            self._needs_restart = False
            self._set_state('off', None)
            return
        if self._needs_restart:
            self._stop_backend()
            self._needs_restart = False
        mic_name = (settings.get('micName') or '').strip()
        key = (str(model_path), mic_name)
        if self.backend is not None and self.active_key == key:
            self._set_state('listening', None)
            return
        now = self.clock()
        if self.backend is None and now < self._next_retry:
            return
        self._stop_backend()
        try:
            backend = self.backend_factory(
                model_path,
                mic_name,
                self._current_phrases,
                self.is_pill_open,
                self._handle_phrase,
                self._handle_error,
            )
            backend.start()
        except VoiceTriggerError as error:
            self._set_state('error', str(error))
            self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
            return
        except Exception:
            logging.exception('Voice command backend failed to start')
            self._set_state('error', 'الأوامر الصوتية وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.')
            self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
            return
        self.backend = backend
        self.active_key = key
        self._set_state('listening', None)

    def _run(self):
        try:
            while not self.stopped.is_set():
                self.wakeup.clear()
                self.step()
                wait = 1.0 if self.get_settings().get('enabled') else 5.0
                self.wakeup.wait(wait)
        finally:
            self._stop_backend()
            self._set_state('off', None)

    def stop(self):
        self.stopped.set()
        self.wakeup.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
        self._stop_backend()
