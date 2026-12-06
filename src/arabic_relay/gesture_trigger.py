"""Cross-platform local hand gesture trigger using OpenCV and MediaPipe GestureRecognizer."""
import importlib.util
import logging
import sys
import threading
import time

HOLD_SECONDS = 0.45
GRACE_SECONDS = 0.16
MIN_CONFIDENCE = 0.72
COOLDOWN_SECONDS = 2.5
IDLE_INTERVAL = 0.25      # 4 FPS when no hand is in frame
ACTIVE_INTERVAL = 0.10    # 10 FPS when a hand is visible
RETRY_BACKOFF_SECONDS = 5.0
MAX_FAILURES = 5


class GestureTriggerError(RuntimeError):
    """User-facing error from the camera or gesture recognizer backend."""


def _module_available(name):
    """True when `name` is already imported or discoverable, even if `__spec__` is None."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def available():
    """True when MediaPipe and OpenCV are installed on this platform. Never opens the camera."""
    if sys.platform not in ('win32', 'darwin'):
        return False
    return _module_available('mediapipe') and _module_available('cv2')


def _list_windows_cameras():
    """Enumerate DirectShow video capture devices in OpenCV CAP_DSHOW index order without opening any camera."""
    import ctypes
    from ctypes import wintypes
    import uuid

    class GUID(ctypes.Structure):
        _fields_ = [
            ('Data1', wintypes.DWORD),
            ('Data2', wintypes.WORD),
            ('Data3', wintypes.WORD),
            ('Data4', ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_str(cls, text):
            u = uuid.UUID(text)
            g = cls()
            g.Data1, g.Data2, g.Data3 = u.fields[0], u.fields[1], u.fields[2]
            tail = u.bytes[8:]
            for i in range(8):
                g.Data4[i] = tail[i]
            return g

    class VARIANT(ctypes.Structure):
        _fields_ = [
            ('vt', wintypes.USHORT),
            ('r1', wintypes.WORD),
            ('r2', wintypes.WORD),
            ('r3', wintypes.WORD),
            ('val', ctypes.c_void_p),
            ('pad', ctypes.c_void_p),
        ]

    def vtbl(ptr, idx, restype, *argtypes):
        table = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(table[idx])

    def release(ptr):
        if ptr and ptr.value:
            try:
                vtbl(ptr, 2, wintypes.ULONG)(ptr)
            except Exception:
                pass

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32
    clsid_sys_dev_enum = GUID.from_str('{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}')
    iid_create_dev_enum = GUID.from_str('{29840822-5B84-11D0-BD3B-00A0C911CE86}')
    clsid_video_input = GUID.from_str('{860BB310-5D01-11d0-BD3B-00A0C911CE86}')
    iid_property_bag = GUID.from_str('{55272A00-42CB-11CE-8135-00AA004BB851}')

    cameras = []
    hr_init = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    dev_enum = ctypes.c_void_p()
    enum_moniker = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_sys_dev_enum), None, 1,
            ctypes.byref(iid_create_dev_enum), ctypes.byref(dev_enum),
        )
        if hr != 0 or not dev_enum.value:
            return []
        create_enum = vtbl(dev_enum, 3, ctypes.c_long, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD)
        hr = create_enum(dev_enum, ctypes.byref(clsid_video_input), ctypes.byref(enum_moniker), 0)
        if hr != 0 or not enum_moniker.value:
            return []
        next_fn = vtbl(enum_moniker, 3, ctypes.c_long, wintypes.ULONG, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.ULONG))
        idx = 0
        while idx < 16:
            moniker = ctypes.c_void_p()
            fetched = wintypes.ULONG(0)
            if next_fn(enum_moniker, 1, ctypes.byref(moniker), ctypes.byref(fetched)) != 0 or fetched.value == 0:
                break
            bag = ctypes.c_void_p()
            name = f'Camera {idx + 1}'
            try:
                bind_storage = vtbl(
                    moniker, 9, ctypes.c_long,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
                )
                if bind_storage(moniker, None, None, ctypes.byref(iid_property_bag), ctypes.byref(bag)) == 0 and bag.value:
                    read_fn = vtbl(bag, 3, ctypes.c_long, wintypes.LPCWSTR, ctypes.POINTER(VARIANT), ctypes.c_void_p)
                    variant = VARIANT()
                    if read_fn(bag, 'FriendlyName', ctypes.byref(variant), None) == 0:
                        if variant.vt == 8 and variant.val:
                            found = (ctypes.wstring_at(variant.val) or '').strip()
                            if found:
                                name = found
                        oleaut32.VariantClear(ctypes.byref(variant))
            finally:
                release(bag)
                release(moniker)
            cameras.append({'index': idx, 'name': name})
            idx += 1
    finally:
        release(enum_moniker)
        release(dev_enum)
        if hr_init in (0, 1):
            ole32.CoUninitialize()
    return cameras


def _list_macos_cameras():
    """Enumerate AVFoundation video capture devices without opening any camera."""
    import AVFoundation
    devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo) or []
    cameras = []
    for idx, dev in enumerate(devices[:16]):
        name = ''
        try:
            name = str(dev.localizedName() or '').strip()
        except Exception:
            pass
        cameras.append({'index': idx, 'name': name or f'Camera {idx + 1}'})
    return cameras


def list_cameras():
    """Return available cameras as [{'index': int, 'name': str}, ...] without opening camera hardware."""
    try:
        if sys.platform == 'win32':
            return _list_windows_cameras()
        if sys.platform == 'darwin':
            return _list_macos_cameras()
    except Exception:
        logging.debug('Camera enumeration failed', exc_info=True)
    return []


class GestureHoldState:
    """Requires a sustained gesture hold above confidence threshold, with flicker grace and cooldown."""

    def __init__(self, hold_seconds=HOLD_SECONDS, grace_seconds=GRACE_SECONDS,
                 min_confidence=MIN_CONFIDENCE, cooldown_seconds=COOLDOWN_SECONDS):
        self.hold_seconds = hold_seconds
        self.grace_seconds = grace_seconds
        self.min_confidence = min_confidence
        self.cooldown_seconds = cooldown_seconds
        self.hold_action = None
        self.hold_started = None
        self.last_seen = None
        self.last_trigger = -1e9
        self.last_match = (None, 0.0)

    def reset(self):
        self.hold_action = None
        self.hold_started = None
        self.last_seen = None

    def evaluate(self, gestures, start_gesture, stop_gesture, pill_open, now):
        """Return 'open', 'stop', or None. `gestures` is an iterable of (name, score) pairs."""
        if now - self.last_trigger < self.cooldown_seconds:
            self.reset()
            return None
        target = stop_gesture if pill_open else start_gesture
        action = 'stop' if pill_open else 'open'
        if not target or target == 'none':
            self.reset()
            return None
        scores = [score for name, score in gestures if name == target and score >= self.min_confidence]
        if scores:
            best_score = max(scores)
            if self.hold_action != action or self.hold_started is None:
                self.hold_action = action
                self.hold_started = now
            self.last_seen = now
            if now - self.hold_started >= self.hold_seconds:
                self.last_trigger = now
                self.last_match = (target, float(best_score))
                self.reset()
                return action
            return None
        if self.hold_started is not None and self.last_seen is not None and now - self.last_seen <= self.grace_seconds:
            return None
        self.reset()
        return None


class OpenCVCamera:
    """Lightweight 320x240 RGB webcam reader. Frames stay in memory only."""

    def __init__(self, index=0):
        self.index = index
        self.capture = None

    def open(self):
        import cv2
        apis = ([cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == 'win32'
                else [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if sys.platform == 'darwin'
                else [cv2.CAP_ANY])
        for api in apis:
            cap = cv2.VideoCapture(self.index, api)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.capture = cap
                return
            if cap is not None:
                cap.release()
        raise GestureTriggerError('ما لقيتش كاميرا متاحة. اتأكد إنها مش مستخدمة في تطبيق تاني واسمح بإذن الكاميرا.')

    def read_rgb(self):
        import cv2
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if width > 320:
            scale = 320.0 / width
            frame = cv2.resize(frame, (320, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        cap = self.capture
        self.capture = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


class MediaPipeRecognizer:
    """Thin wrapper around MediaPipe's on-device GestureRecognizer."""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.recognizer = None
        self._mp = None

    def open(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions, RunningMode
        options = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.recognizer = GestureRecognizer.create_from_options(options)
        self._mp = mp

    def recognize(self, rgb_frame):
        """Return (hand_present, [(gesture_name, score), ...])."""
        if self.recognizer is None:
            return False, []
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.recognizer.recognize(image)
        hands = getattr(result, 'gestures', None) or []
        found = []
        for hand in hands:
            if not hand:
                continue
            top = hand[0]
            name = getattr(top, 'category_name', '') or ''
            score = float(getattr(top, 'score', 0.0) or 0.0)
            if name and name != 'None':
                found.append((name, score))
        return bool(hands), found

    def close(self):
        rec = self.recognizer
        self.recognizer = None
        if rec is not None:
            try:
                rec.close()
            except Exception:
                pass


class GestureTriggerMonitor:
    """Owns the background webcam + gesture loop with adaptive FPS and immediate hardware release."""

    def __init__(self, get_settings, get_model_path, is_pill_open, on_open, on_stop,
                 camera_factory=None, recognizer_factory=None, hold_state=None, clock=time.monotonic):
        self.get_settings = get_settings
        self.get_model_path = get_model_path
        self.is_pill_open = is_pill_open
        self.on_open = on_open
        self.on_stop = on_stop
        self.camera_factory = camera_factory or OpenCVCamera
        self.recognizer_factory = recognizer_factory or MediaPipeRecognizer
        self.hold = hold_state or GestureHoldState()
        self.clock = clock
        self.lock = threading.Lock()
        self.wakeup = threading.Event()
        self.stopped = threading.Event()
        self.thread = None
        self.camera = None
        self.recognizer = None
        self.active_model = None
        self.active_camera = None
        self.state = 'off'
        self.error = None
        self._failures = 0
        self._next_retry = 0.0

    def start(self):
        if self.thread is None and not self.stopped.is_set():
            self.thread = threading.Thread(target=self._run, name='gesture-trigger', daemon=True)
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

    def _release(self):
        camera, recognizer = self.camera, self.recognizer
        self.camera = self.recognizer = self.active_model = self.active_camera = None
        self._failures = 0
        self.hold.reset()
        if camera is not None:
            try:
                camera.close()
            except Exception:
                logging.debug('Camera close failed', exc_info=True)
        if recognizer is not None:
            try:
                recognizer.close()
            except Exception:
                logging.debug('Gesture recognizer close failed', exc_info=True)

    def _make_camera(self, camera_index):
        try:
            return self.camera_factory(camera_index)
        except TypeError:
            return self.camera_factory()

    def _ensure_ready(self, model_path, camera_index=0):
        if (self.camera is not None and self.recognizer is not None
                and self.active_model == str(model_path) and self.active_camera == camera_index):
            return True
        now = self.clock()
        if now < self._next_retry:
            return False
        self._release()
        camera = self._make_camera(camera_index)
        recognizer = self.recognizer_factory(model_path)
        try:
            recognizer.open()
            camera.open()
        except GestureTriggerError as error:
            recognizer.close()
            camera.close()
            self._set_state('error', str(error))
            self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
            return False
        except Exception:
            logging.exception('Hand gesture monitor failed to start')
            recognizer.close()
            camera.close()
            self._set_state('error', 'إيماءات اليد وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.')
            self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
            return False
        self.camera = camera
        self.recognizer = recognizer
        self.active_model = str(model_path)
        self.active_camera = camera_index
        self._set_state('watching', None)
        return True

    def step(self):
        """Run one iteration and return how long to wait before the next frame."""
        if self.stopped.is_set():
            self._release()
            self._set_state('off', None)
            return 1.0
        settings = self.get_settings()
        if not settings.get('enabled'):
            self._release()
            self._set_state('off', None)
            return 5.0
        model_path = self.get_model_path()
        if model_path is None:
            self._release()
            self._set_state('needs_model', 'حمّل نموذج الإيماءات الأول.')
            return 2.0
        camera_index = int(settings.get('cameraIndex', 0))
        if not self._ensure_ready(model_path, camera_index):
            return RETRY_BACKOFF_SECONDS
        try:
            frame = self.camera.read_rgb()
        except Exception:
            frame = None
        if frame is None:
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._release()
                self._set_state('error', 'ما لقيتش كاميرا متاحة. اتأكد إنها مش مستخدمة في تطبيق تاني واسمح بإذن الكاميرا.')
                self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
                return RETRY_BACKOFF_SECONDS
            return IDLE_INTERVAL
        self._failures = 0
        try:
            hand_present, gestures = self.recognizer.recognize(frame)
        except Exception:
            logging.exception('Hand gesture recognition failed on frame')
            self._release()
            self._set_state('error', 'إيماءات اليد وقفت بسبب خطأ. جرّب تقفلها وتشغّلها تاني.')
            self._next_retry = self.clock() + RETRY_BACKOFF_SECONDS
            return RETRY_BACKOFF_SECONDS
        self._set_state('watching', None)
        action = self.hold.evaluate(
            gestures,
            settings.get('startGesture', ''),
            settings.get('stopGesture', 'none'),
            bool(self.is_pill_open()),
            self.clock(),
        )
        if action == 'open':
            matched_name, matched_score = getattr(self.hold, 'last_match', (settings.get('startGesture', ''), 0.0))
            logging.info('Gesture trigger matched (open, gesture=%s, score=%.2f)', matched_name, float(matched_score or 0.0))
            threading.Thread(target=self.on_open, name='gesture-trigger-open', daemon=True).start()
        elif action == 'stop':
            matched_name, matched_score = getattr(self.hold, 'last_match', (settings.get('stopGesture', ''), 0.0))
            logging.info('Gesture trigger matched (stop, gesture=%s, score=%.2f)', matched_name, float(matched_score or 0.0))
            threading.Thread(target=self.on_stop, name='gesture-trigger-stop', daemon=True).start()
        return ACTIVE_INTERVAL if hand_present else IDLE_INTERVAL

    def _run(self):
        try:
            while not self.stopped.is_set():
                self.wakeup.clear()
                wait = self.step()
                if not self.stopped.is_set():
                    self.wakeup.wait(wait)
        finally:
            self._release()
            self._set_state('off', None)

    def stop(self):
        self.stopped.set()
        self.wakeup.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
        self._release()
