"""OS-native local voice command trigger: Windows System.Speech and macOS on-device SFSpeechRecognizer."""
import importlib.util
import logging
import re
import sys
import threading
import time

from . import triggers

MIN_CONFIDENCE = 0.70
COOLDOWN_SECONDS = 2.0
RETRY_BACKOFF_SECONDS = 5.0
MAC_TASK_ROLLOVER_SECONDS = 50.0
SYSTEM_SPEECH_ASSEMBLY = 'System.Speech, Version=4.0.0.0, Culture=neutral, PublicKeyToken=31bf3856ad364e35'
ARABIC_LETTER = re.compile(r'[\u0621-\u064a]')


class VoiceTriggerError(RuntimeError):
    """User-facing error from an OS speech backend."""


def _module_available(name):
    """True when `name` is already imported or discoverable, even if `__spec__` is None (e.g., pythonnet `clr`)."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def available():
    """True when the OS speech framework bindings are present on this platform. Never opens the mic."""
    if sys.platform == 'win32':
        return _module_available('clr')
    if sys.platform == 'darwin':
        return _module_available('Speech') and _module_available('AVFoundation')
    return False


def _whole_phrase_present(text_norm, phrase_norm):
    if not text_norm or not phrase_norm:
        return False
    return text_norm == phrase_norm or f' {phrase_norm} ' in f' {text_norm} '


def match_phrase(heard, start_phrase, stop_phrase, pill_open, confidence=1.0, min_confidence=MIN_CONFIDENCE):
    """Return 'open', 'stop', or None for a recognized utterance given the current pill state."""
    if confidence is not None and confidence < min_confidence:
        return None
    heard_norm = triggers.normalize_phrase(heard)
    if not heard_norm:
        return None
    if not pill_open:
        start_norm = triggers.normalize_phrase(start_phrase)
        return 'open' if _whole_phrase_present(heard_norm, start_norm) else None
    stop_norm = triggers.normalize_phrase(stop_phrase)
    if stop_norm and _whole_phrase_present(heard_norm, stop_norm):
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


class WindowsSpeechBackend:
    """In-process Windows System.Speech recognizer with exact and trailing command grammars."""

    def __init__(self, phrases, on_phrase, on_error):
        self.phrases = [p for p in phrases if isinstance(p, str) and p.strip()]
        self.on_phrase = on_phrase
        self.on_error = on_error
        self.engine = None
        self._handler = None
        self._completed_handler = None
        self._stopping = False

    def _select_recognizer(self, SpeechRecognitionEngine):
        installed = list(SpeechRecognitionEngine.InstalledRecognizers())
        if not installed:
            raise VoiceTriggerError('مفيش محرك تعرّف على الكلام متثبّت على Windows.')
        wants_arabic = any(ARABIC_LETTER.search(p) for p in self.phrases)
        if wants_arabic:
            for info in installed:
                if str(info.Culture.Name).lower().startswith('ar'):
                    return info
        for info in installed:
            if str(info.Culture.Name).lower() == 'en-us':
                return info
        for info in installed:
            if str(info.Culture.Name).lower().startswith('en'):
                return info
        return installed[0]

    def start(self):
        import clr
        clr.AddReference(SYSTEM_SPEECH_ASSEMBLY)
        from System.Speech.Recognition import (
            Choices,
            Grammar,
            GrammarBuilder,
            RecognizeMode,
            SpeechRecognitionEngine,
        )
        self._stopping = False
        info = self._select_recognizer(SpeechRecognitionEngine)
        engine = SpeechRecognitionEngine(info)
        try:
            choices = Choices(*self.phrases)
            builder = GrammarBuilder(choices)
            builder.Culture = info.Culture
            command_grammar = Grammar(builder)
            command_grammar.Name = 'nuvra-commands'
            command_grammar.Priority = 1
            engine.LoadGrammar(command_grammar)

            trailing_builder = GrammarBuilder()
            trailing_builder.Culture = info.Culture
            trailing_builder.AppendWildcard()
            trailing_builder.Append(Choices(*self.phrases))
            trailing_grammar = Grammar(trailing_builder)
            trailing_grammar.Name = 'nuvra-commands'
            trailing_grammar.Priority = 0
            engine.LoadGrammar(trailing_grammar)

            try:
                engine.SetInputToDefaultAudioDevice()
            except Exception as error:
                raise VoiceTriggerError('ما قدرتش أفتح الميكروفون للأوامر الصوتية.') from error

            def recognized(_sender, args):
                try:
                    result = getattr(args, 'Result', None)
                    grammar = getattr(result, 'Grammar', None)
                    if result is None or grammar is None or getattr(grammar, 'Name', '') != 'nuvra-commands':
                        return
                    self.on_phrase(str(result.Text), float(result.Confidence))
                except Exception:
                    logging.debug('Voice command recognition handler failed', exc_info=True)

            def completed(_sender, args):
                if self._stopping:
                    return
                error = getattr(args, 'Error', None)
                ended = bool(getattr(args, 'InputStreamEnded', False))
                cancelled = bool(getattr(args, 'Cancelled', False))
                if error is not None or ended or not cancelled:
                    logging.warning('Windows speech recognizer ended unexpectedly (error=%s, ended=%s)', error, ended)
                    self.on_error('الأوامر الصوتية وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.')

            self._handler = recognized
            self._completed_handler = completed
            engine.SpeechRecognized += recognized
            engine.RecognizeCompleted += completed
            engine.RecognizeAsync(RecognizeMode.Multiple)
            self.engine = engine
        except VoiceTriggerError:
            engine.Dispose()
            raise
        except Exception as error:
            engine.Dispose()
            raise VoiceTriggerError('الأوامر الصوتية وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.') from error

    def stop(self):
        self._stopping = True
        engine = self.engine
        self.engine = None
        if engine is None:
            return
        try:
            if self._handler is not None:
                engine.SpeechRecognized -= self._handler
        except Exception:
            pass
        try:
            if self._completed_handler is not None:
                engine.RecognizeCompleted -= self._completed_handler
        except Exception:
            pass
        self._handler = None
        self._completed_handler = None
        try:
            engine.RecognizeAsyncCancel()
        except Exception:
            pass
        try:
            engine.Dispose()
        except Exception:
            pass


class MacOSSpeechBackend:
    """On-device macOS Speech recognizer using SFSpeechRecognizer + AVAudioEngine."""

    def __init__(self, phrases, on_phrase, on_error):
        self.phrases = [p for p in phrases if isinstance(p, str) and p.strip()]
        self.on_phrase = on_phrase
        self.on_error = on_error
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.audio_engine = None
        self.recognizer = None
        self.request = None
        self.task = None
        self.rollover = None
        self.consumed_words = 0

    def _authorize(self, Speech):
        status = Speech.SFSpeechRecognizer.authorizationStatus()
        if status == Speech.SFSpeechRecognizerAuthorizationStatusAuthorized:
            return
        if status == Speech.SFSpeechRecognizerAuthorizationStatusNotDetermined:
            done = threading.Event()
            granted = [status]

            def callback(result):
                granted[0] = result
                done.set()

            Speech.SFSpeechRecognizer.requestAuthorization_(callback)
            done.wait(15)
            if granted[0] == Speech.SFSpeechRecognizerAuthorizationStatusAuthorized:
                return
        raise VoiceTriggerError('اسمح لـ Nuvra بالتعرّف على الكلام والميكروفون من إعدادات الخصوصية في النظام.')

    def _pick_recognizer(self, Speech, Foundation):
        wants_arabic = any(ARABIC_LETTER.search(p) for p in self.phrases)
        locales = (['ar-EG', 'ar-SA', 'en-US'] if wants_arabic else ['en-US', 'ar-EG'])
        for code in locales:
            rec = Speech.SFSpeechRecognizer.alloc().initWithLocale_(Foundation.NSLocale.localeWithLocaleIdentifier_(code))
            if rec is not None and rec.isAvailable() and rec.supportsOnDeviceRecognition():
                return rec
        rec = Speech.SFSpeechRecognizer.alloc().init()
        if rec is not None and rec.isAvailable() and rec.supportsOnDeviceRecognition():
            return rec
        raise VoiceTriggerError('الأوامر الصوتية مش متاحة على الجهاز ده.')

    def _begin_task(self, Speech):
        with self.lock:
            if self.stopped.is_set() or self.recognizer is None:
                return
            self._finish_task_locked()
            request = Speech.SFSpeechAudioBufferRecognitionRequest.alloc().init()
            request.setShouldReportPartialResults_(True)
            request.setRequiresOnDeviceRecognition_(True)
            request.setContextualStrings_(list(self.phrases))
            self.request = request
            self.consumed_words = 0

            def handle(result, error):
                if self.stopped.is_set():
                    return
                if result is not None:
                    text = str(result.bestTranscription().formattedString() or '')
                    words = triggers.normalize_phrase(text).split()
                    if len(words) > self.consumed_words:
                        fresh = ' '.join(words[self.consumed_words:])
                        if self.on_phrase(fresh, 1.0):
                            self.consumed_words = len(words)
                    if result.isFinal():
                        self._schedule_restart(Speech, 0.1)
                elif error is not None and not self.stopped.is_set():
                    self._schedule_restart(Speech, 0.5)

            self.task = self.recognizer.recognitionTaskWithRequest_resultHandler_(request, handle)
            self._schedule_restart(Speech, MAC_TASK_ROLLOVER_SECONDS)

    def _schedule_restart(self, Speech, delay):
        if self.rollover is not None:
            self.rollover.cancel()
        if self.stopped.is_set():
            return
        timer = threading.Timer(delay, self._begin_task, args=(Speech,))
        timer.daemon = True
        self.rollover = timer
        timer.start()

    def _finish_task_locked(self):
        if self.rollover is not None:
            self.rollover.cancel()
            self.rollover = None
        if self.request is not None:
            try:
                self.request.endAudio()
            except Exception:
                pass
            self.request = None
        if self.task is not None:
            try:
                self.task.cancel()
            except Exception:
                pass
            self.task = None

    def start(self):
        import AVFoundation
        import Foundation
        import Speech
        self._authorize(Speech)
        self.recognizer = self._pick_recognizer(Speech, Foundation)
        audio_engine = AVFoundation.AVAudioEngine.alloc().init()
        node = audio_engine.inputNode()
        fmt = node.outputFormatForBus_(0)

        def tap(buffer, _when):
            with self.lock:
                req = self.request
            if req is not None:
                req.appendAudioPCMBuffer_(buffer)

        node.installTapOnBus_bufferSize_format_block_(0, 1024, fmt, tap)
        audio_engine.prepare()
        ok, err = audio_engine.startAndReturnError_(None)
        if not ok:
            node.removeTapOnBus_(0)
            raise VoiceTriggerError('ما قدرتش أفتح الميكروفون للأوامر الصوتية.')
        self.audio_engine = audio_engine
        self._begin_task(Speech)

    def stop(self):
        self.stopped.set()
        with self.lock:
            self._finish_task_locked()
            engine = self.audio_engine
            self.audio_engine = None
            self.recognizer = None
        if engine is not None:
            try:
                engine.inputNode().removeTapOnBus_(0)
            except Exception:
                pass
            try:
                engine.stop()
            except Exception:
                pass


def default_backend(phrases, on_phrase, on_error):
    if sys.platform == 'win32':
        return WindowsSpeechBackend(phrases, on_phrase, on_error)
    if sys.platform == 'darwin':
        return MacOSSpeechBackend(phrases, on_phrase, on_error)
    raise VoiceTriggerError('الأوامر الصوتية مش متاحة على الجهاز ده.')


class VoiceTriggerMonitor:
    """Owns the OS-native voice command recognizer thread and coordinates start/stop/pause/cooldown."""

    def __init__(self, get_settings, is_pill_open, is_busy, on_open, on_stop,
                 backend_factory=None, cooldown=COOLDOWN_SECONDS, min_confidence=MIN_CONFIDENCE, clock=time.monotonic):
        self.get_settings = get_settings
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
        self.active_phrases = None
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
        self.active_phrases = None
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                logging.debug('Voice backend stop failed', exc_info=True)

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
        phrases = tuple(p for p in (settings.get('startPhrase', ''), settings.get('stopPhrase', '')) if p)
        if not phrases:
            self._stop_backend()
            self._needs_restart = False
            self._set_state('off', None)
            return
        if self._needs_restart:
            self._stop_backend()
            self._needs_restart = False
        if self.backend is not None and self.active_phrases == phrases:
            self._set_state('listening', None)
            return
        now = self.clock()
        if self.backend is None and now < self._next_retry:
            return
        self._stop_backend()
        try:
            backend = self.backend_factory(phrases, self._handle_phrase, self._handle_error)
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
        self.active_phrases = phrases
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
