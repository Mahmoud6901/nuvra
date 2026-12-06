"""Hands-free triggers: persisted settings, on-demand gesture model download, and runtime status."""
import logging
import os
import re
import sys
import threading
import unicodedata as ud
import urllib.error

from . import models, store

DEFAULT_VOICE_START = 'Hey Nuvra'
DEFAULT_VOICE_STOP = 'Send Nuvra'
DEFAULT_GESTURE_START = 'Victory'
DEFAULT_GESTURE_STOP = 'Closed_Fist'

GESTURES = ('Victory', 'Open_Palm', 'Thumb_Up', 'Pointing_Up', 'Closed_Fist', 'Thumb_Down', 'ILoveYou')
STOP_GESTURES = ('none', *GESTURES)

GESTURE_MODEL = {
    'name': 'gesture_recognizer',
    'filename': 'gesture_recognizer.task',
    'url': 'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task',
    'sha256': '97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482',
    'bytes': 8_373_440,
}

MAX_PHRASE = 60
MIN_PHRASE = 2
MAX_CAMERA_INDEX = 15
ARABIC_DIACRITICS = re.compile(r'[\u064b-\u065f\u0670\u0640]')
PUNCTUATION = re.compile(r'[^\w\s]+', re.UNICODE)

_CONTROLLER_LOCK = threading.Lock()
_CONTROLLER = None


def normalize_phrase(text):
    """Case-fold, strip punctuation and Arabic diacritics, and collapse whitespace for matching."""
    if not isinstance(text, str):
        return ''
    text = ARABIC_DIACRITICS.sub('', text)
    text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا').replace('ى', 'ي').replace('ة', 'ه')
    text = PUNCTUATION.sub(' ', text)
    return ' '.join(text.casefold().split())


def _valid_phrase(value, *, allow_empty=False, error=''):
    if not isinstance(value, str):
        raise ValueError(error)
    cleaned = ' '.join(value.strip().split())
    if not cleaned:
        if allow_empty:
            return ''
        raise ValueError(error)
    if len(cleaned) < MIN_PHRASE or len(cleaned) > MAX_PHRASE:
        raise ValueError(error)
    if any(ud.category(c) in ('Cc', 'Cs', 'Cf') for c in cleaned):
        raise ValueError(error)
    if not normalize_phrase(cleaned):
        raise ValueError(error)
    return cleaned


def voice_settings():
    start = store.get_setting('voice_trigger_start_phrase', DEFAULT_VOICE_START)
    stop = store.get_setting('voice_trigger_stop_phrase', DEFAULT_VOICE_STOP)
    if not isinstance(start, str) or not start.strip():
        start = DEFAULT_VOICE_START
    if not isinstance(stop, str):
        stop = DEFAULT_VOICE_STOP
    return {
        'enabled': bool(store.get_setting('voice_trigger_enabled', 0)),
        'startPhrase': start,
        'stopPhrase': stop,
    }


def set_voice_settings(enabled=None, start_phrase=None, stop_phrase=None):
    if enabled is None and start_phrase is None and stop_phrase is None:
        raise ValueError('مافيش إعدادات لتحديثها.')
    current = voice_settings()
    if enabled is not None:
        if type(enabled) is not bool:
            raise ValueError('اختار هل الأمر الصوتي شغّال ولا لأ.')
        next_enabled = enabled
    else:
        next_enabled = current['enabled']
    next_start = (
        _valid_phrase(start_phrase, allow_empty=False, error='اكتب عبارة فتح التسجيل (من حرفين لـ 60 حرف).')
        if start_phrase is not None else current['startPhrase']
    )
    next_stop = (
        _valid_phrase(stop_phrase, allow_empty=True, error='عبارة إيقاف التسجيل لازم تكون فاضية أو من حرفين لـ 60 حرف.')
        if stop_phrase is not None else current['stopPhrase']
    )
    if next_stop and normalize_phrase(next_stop) == normalize_phrase(next_start):
        raise ValueError('عبارة الإيقاف لازم تكون مختلفة عن عبارة الفتح.')
    store.set_setting('voice_trigger_enabled', int(next_enabled))
    store.set_setting('voice_trigger_start_phrase', next_start)
    store.set_setting('voice_trigger_stop_phrase', next_stop)
    notify_controller('voice')
    return status()


def gesture_settings():
    start = store.get_setting('gesture_trigger_start', DEFAULT_GESTURE_START)
    stop = store.get_setting('gesture_trigger_stop', DEFAULT_GESTURE_STOP)
    camera = store.get_setting('gesture_trigger_camera', 0)
    if start not in GESTURES:
        start = DEFAULT_GESTURE_START
    if stop not in STOP_GESTURES or stop == start:
        stop = DEFAULT_GESTURE_STOP if DEFAULT_GESTURE_STOP != start else 'none'
    if type(camera) is not int or camera < 0 or camera > MAX_CAMERA_INDEX:
        camera = 0
    return {
        'enabled': bool(store.get_setting('gesture_trigger_enabled', 0)),
        'startGesture': start,
        'stopGesture': stop,
        'cameraIndex': camera,
    }


def set_gesture_settings(enabled=None, start_gesture=None, stop_gesture=None, camera_index=None):
    if enabled is None and start_gesture is None and stop_gesture is None and camera_index is None:
        raise ValueError('مافيش إعدادات لتحديثها.')
    current = gesture_settings()
    if enabled is not None:
        if type(enabled) is not bool:
            raise ValueError('اختار هل إيماءة اليد شغّالة ولا لأ.')
        next_enabled = enabled
    else:
        next_enabled = current['enabled']
    if start_gesture is not None:
        if not isinstance(start_gesture, str) or start_gesture not in GESTURES:
            raise ValueError('اختار إيماءة لفتح التسجيل من القائمة.')
        next_start = start_gesture
    else:
        next_start = current['startGesture']
    if stop_gesture is not None:
        if not isinstance(stop_gesture, str) or stop_gesture not in STOP_GESTURES:
            raise ValueError('اختار إيماءة لإيقاف التسجيل من القائمة.')
        next_stop = stop_gesture
    else:
        next_stop = current['stopGesture']
    if camera_index is not None:
        if type(camera_index) is not int or camera_index < 0 or camera_index > MAX_CAMERA_INDEX:
            raise ValueError('اختار الكاميرا من القائمة.')
        next_camera = camera_index
    else:
        next_camera = current['cameraIndex']
    if next_stop != 'none' and next_stop == next_start:
        raise ValueError('إيماءة الإيقاف لازم تكون مختلفة عن إيماءة الفتح.')
    store.set_setting('gesture_trigger_enabled', int(next_enabled))
    store.set_setting('gesture_trigger_start', next_start)
    store.set_setting('gesture_trigger_stop', next_stop)
    store.set_setting('gesture_trigger_camera', next_camera)
    notify_controller('gesture')
    return status()


def gesture_model_dest():
    return models.models_dir() / GESTURE_MODEL['filename']


def gesture_model_path():
    path = gesture_model_dest()
    try:
        if path.is_file() and path.stat().st_size == GESTURE_MODEL['bytes']:
            return path
    except OSError:
        pass
    return None


class GestureModelJob:
    """One background download for MediaPipe's gesture_recognizer.task with SHA-256 verification."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {'state': 'idle', 'done': 0, 'total': GESTURE_MODEL['bytes'], 'error': None}
        self.cancelled = threading.Event()
        self.thread = None

    def progress(self):
        with self.lock:
            return dict(self.state)

    def start(self, model_name):
        if model_name != GESTURE_MODEL['name']:
            raise ValueError('اختار نموذج الإيماءات للتحميل.')
        if gesture_model_path() is not None:
            with self.lock:
                self.state = {'state': 'done', 'done': GESTURE_MODEL['bytes'], 'total': GESTURE_MODEL['bytes'], 'error': None}
            notify_controller('gesture')
            return self.progress()
        with self.lock:
            if self.state['state'] == 'downloading':
                raise ValueError('فيه تحميل شغال بالفعل.')
            need = GESTURE_MODEL['bytes'] + 20_000_000
            free = models.free_bytes()
            if free < need:
                raise ValueError(f'فضّي مساحة الأول: التحميل محتاج {need / 1e9:.1f} GB والمتاح {free / 1e9:.1f} GB.')
            self.cancelled.clear()
            self.state = {'state': 'downloading', 'done': 0, 'total': GESTURE_MODEL['bytes'], 'error': None}
            self.thread = threading.Thread(target=self._run, name='gesture-model-download', daemon=True)
            self.thread.start()
        return self.progress()

    def cancel(self):
        self.cancelled.set()
        with self.lock:
            if self.state['state'] == 'downloading':
                self.state['state'] = 'cancelled'
        return self.progress()

    def _run(self):
        dest = gesture_model_dest()

        def report(_stage, done, total):
            if self.cancelled.is_set():
                raise InterruptedError()
            with self.lock:
                self.state.update(done=done, total=total)

        try:
            models.fetch(GESTURE_MODEL['url'], dest, GESTURE_MODEL['sha256'], GESTURE_MODEL['bytes'], report)
        except InterruptedError:
            with self.lock:
                self.state.update(state='cancelled', error=None)
            return
        except ValueError as error:
            with self.lock:
                self.state.update(state='error', error=str(error))
            return
        except (urllib.error.URLError, OSError):
            logging.exception('Gesture model download failed')
            with self.lock:
                self.state.update(state='error', error='التحميل فشل. راجع النت وجرّب تاني.')
            return
        except Exception:
            logging.exception('Gesture model download failed')
            with self.lock:
                self.state.update(state='error', error='التحميل فشل. جرّب تاني.')
            return
        with self.lock:
            self.state.update(state='done', done=GESTURE_MODEL['bytes'], total=GESTURE_MODEL['bytes'], error=None)
        notify_controller('gesture')


DOWNLOAD_JOB = GestureModelJob()


def register_controller(controller):
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        _CONTROLLER = controller


def unregister_controller(controller):
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        if _CONTROLLER is controller:
            _CONTROLLER = None


def notify_controller(kind=None):
    with _CONTROLLER_LOCK:
        controller = _CONTROLLER
    if controller is not None:
        controller.reconfigure(kind)


def status():
    from . import gesture_trigger, voice_trigger

    voice = voice_settings()
    gesture = gesture_settings()
    with _CONTROLLER_LOCK:
        controller = _CONTROLLER
    runtime = controller.status() if controller is not None else {}
    voice_runtime = runtime.get('voice') or {}
    gesture_runtime = runtime.get('gesture') or {}
    voice_avail = voice_trigger.available()
    gesture_avail = gesture_trigger.available()
    model_ready = gesture_model_path() is not None
    default_voice_state = 'unavailable' if not voice_avail else ('listening' if voice['enabled'] else 'off')
    if not gesture_avail:
        default_gesture_state = 'unavailable'
    elif not gesture['enabled']:
        default_gesture_state = 'off'
    elif not model_ready:
        default_gesture_state = 'needs_model'
    else:
        default_gesture_state = 'watching'
    return {
        'voice': {
            **voice,
            'available': voice_avail,
            'state': voice_runtime.get('state', default_voice_state),
            'error': voice_runtime.get('error'),
            'platform': sys.platform,
            'supported': sys.platform in ('win32', 'darwin'),
        },
        'gesture': {
            **gesture,
            'available': gesture_avail,
            'modelReady': model_ready,
            'modelMb': round(GESTURE_MODEL['bytes'] / 1e6, 1),
            'download': DOWNLOAD_JOB.progress(),
            'state': gesture_runtime.get('state', default_gesture_state),
            'error': gesture_runtime.get('error'),
            'choices': list(GESTURES),
            'stopChoices': list(STOP_GESTURES),
            'cameras': gesture_trigger.list_cameras(),
            'supported': sys.platform in ('win32', 'darwin'),
        },
        'nativeDesktop': os.environ.get('ARABIC_RELAY_NATIVE') == '1',
    }
