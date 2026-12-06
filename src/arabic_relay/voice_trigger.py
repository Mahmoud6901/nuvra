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
SPEECH_THRESHOLD = 0.50       # VAD probability to start speech
SILENCE_THRESHOLD = 0.35      # VAD probability hysteresis to end speech
MIN_START_FRAMES = 2          # 64 ms consecutive speech ignores clicks/pops
PRE_ROLL_FRAMES = 8           # ~256 ms pre-roll preserves initial consonants
SILENCE_END_FRAMES = 14       # ~448 ms silence closes a speech burst
MIN_SPEECH_SECONDS = 0.30
MAX_TAIL_SECONDS = 3.2        # rolling window keeps only the last ~3.2s before a pause
MIN_RMS = 0.008               # rejects near-silence / static hum before Whisper
MAX_NO_SPEECH_PROB = 0.65
MIN_AVG_LOGPROB = -1.25
MIN_CONFIDENCE = 0.35
MAX_EXTRA_OPEN_WORDS = 2
COOLDOWN_SECONDS = 2.0
RETRY_BACKOFF_SECONDS = 5.0
STREAM_STALL_SECONDS = 6.0
ARABIC_LETTER = re.compile(r'[\u0621-\u064a]')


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


def _list_windows_microphones():
    """Enumerate Windows WASAPI input microphones without opening any audio stream."""
    import pyaudiowpatch as pa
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


def _whole_phrase_present(text_norm, phrase_norm):
    if not text_norm or not phrase_norm:
        return False
    return text_norm == phrase_norm or f' {phrase_norm} ' in f' {text_norm} '


def _ends_with_phrase(heard_words, phrase_words):
    if not heard_words or not phrase_words or len(heard_words) < len(phrase_words):
        return False
    return heard_words[-len(phrase_words):] == phrase_words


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
        return 'open' if _whole_phrase_present(heard_norm, start_norm) else None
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
    if len(tokens) < len(phrase_words):
        return text
    tail_text = ' '.join(tok.group(0) for tok in tokens[-len(phrase_words):])
    if triggers.normalize_phrase(tail_text) != phrase_norm:
        return text
    cut = tokens[-len(phrase_words)].start()
    return text[:cut].rstrip(' \t\r\n,\u060c.;:!?\u061f-')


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
            return '', 0.0
        # Auto-detect language so Arabic dictation transcribes as Arabic rather than being forced into English.
        # Only hint with an initial prompt when phrases are configured, and gate strictly on no_speech_prob & logprob.
        clean_phrases = [p.strip() for p in phrases if isinstance(p, str) and p.strip()]
        prompt = ', '.join(clean_phrases) if clean_phrases else None
        segments, _info = self.model.transcribe(
            audio,
            language=None,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            initial_prompt=prompt,
        )
        texts = []
        worst_no_speech = 0.0
        for seg in segments:
            no_speech = float(getattr(seg, 'no_speech_prob', 0.0) or 0.0)
            avg_logprob = float(getattr(seg, 'avg_logprob', 0.0) or 0.0)
            if no_speech > MAX_NO_SPEECH_PROB or avg_logprob < MIN_AVG_LOGPROB:
                continue
            piece = (getattr(seg, 'text', '') or '').strip()
            if piece:
                texts.append(piece)
                worst_no_speech = max(worst_no_speech, no_speech)
        if not texts:
            return '', 0.0
        confidence = max(0.0, min(1.0, 1.0 - worst_no_speech))
        return ' '.join(texts), confidence

    def close(self):
        self.model = None


def _resample_mono_16k(mono_f32, source_rate):
    """Fast mono float32 resampler to 16 kHz using linear interpolation (zero external state)."""
    import numpy as np
    if not mono_f32.size or source_rate == SAMPLE_RATE:
        return np.ascontiguousarray(mono_f32, dtype=np.float32)
    out_len = max(1, int(round(mono_f32.size * SAMPLE_RATE / float(source_rate))))
    src_x = np.linspace(0.0, mono_f32.size - 1, num=out_len, dtype=np.float64)
    return np.interp(src_x, np.arange(mono_f32.size, dtype=np.float64), mono_f32).astype(np.float32, copy=False)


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
        audio = pa.PyAudio()
        try:
            info = self._pick_device(pa, audio)
            self._channels = max(1, min(2, int(info.get('maxInputChannels', 1))))
            self._rate = max(8000, int(round(float(info.get('defaultSampleRate', 48000)))))
            self._pending = np.empty(0, dtype=np.float32)
            chunk = max(256, int(round(self._rate * FRAME_SAMPLES / SAMPLE_RATE)))

            def callback(in_data, _frame_count, _time_info, _status):
                try:
                    raw = np.frombuffer(in_data, dtype=np.float32)
                    if self._channels > 1:
                        raw = raw.reshape(-1, self._channels).mean(axis=1)
                    mono = _resample_mono_16k(raw, self._rate)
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
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.is_active())
        except Exception:
            return False

    def close(self):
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
                mono = _resample_mono_16k(mono, rate)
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
                if text:
                    self.on_phrase(text, confidence)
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
            return {'state': self.state, 'error': self.error}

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
