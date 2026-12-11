"""Native desktop host: WebView2 on Windows and WKWebView on macOS."""
import ctypes
from ctypes import wintypes
import json
import logging
import os
import sys
import threading
import time
import traceback
import urllib.parse
import secrets
import sqlite3
import webbrowser

os.environ.setdefault('ARABIC_RELAY_PORT', '8791')  # sandbox and dev runs pick another
os.environ['ARABIC_RELAY_NATIVE'] = '1'

import webview

from . import diagnostics, gesture_trigger, server, locate, meeting_prompt, meetings, paths, speech, store, t3, triggers, updates, paste, history, inline, voice_trigger
from .hotkey import RecordingHotkey, CaptureHotkeys

if sys.platform == 'darwin':
    from .macos import RecordingHotkey, CaptureHotkeys


# Logical pixels. The recording window opens at its transcript size, including before any words arrive.
PILL = {'message': (400, 60), 'live': (420, 60)}
FRAME = 0 if sys.platform == 'darwin' else 16  # WinForms frameless window adjustment
HISTORY_KEPT = 'اتنسخ، ما اتلصقش'


def see_through(window):
    """Windows paints a default backdrop behind WebView2's transparent page. Turning it off and extending the frame over
    the whole window lets the page's own alpha reach the desktop, so the pill has smooth edges and nothing around it.
    If any of this fails, a grey box shows behind the pill and recording still works."""
    if sys.platform == 'darwin':
        return  # Cocoa implements transparent windows directly.
    try:
        import System
        from System.Drawing import Color
        native = window.native

        def apply():
            handle = ctypes.c_void_p(native.Handle.ToInt64())
            dwm = ctypes.windll.dwmapi
            native.BackColor = Color.Black      # black reads as fully see-through once the frame covers the window
            dwm.DwmExtendFrameIntoClientArea(handle, ctypes.byref((ctypes.c_int * 4)(-1, -1, -1, -1)))
            dwm.DwmSetWindowAttribute(handle, 38, ctypes.byref(ctypes.c_int(1)), 4)   # backdrop type: none
            native.Invalidate()
        native.Invoke(System.Action(apply))
    except Exception:
        logging.exception('The recording pill could not be made see-through')


def leave_keyboard_alone(window):
    """The pill shows while the user's app stays in front, so keys typed during a recording still reach that app.
    pywebview activates a transparent window whatever its focus option says, so that one call is switched off here.
    If this fails, the pill takes the keyboard while it is open and the paste still gives it back."""
    if sys.platform == 'darwin':
        return  # Cocoa's canBecomeKeyWindow respects focus=False.
    try:
        window.native.Activate = lambda: None
    except Exception:
        logging.exception('The recording pill could not leave the keyboard alone')


def keep_on_top(window):
    """Re-assert topmost z-order without stealing focus; pywebview's resize() passes HWND_TOP (0) without SWP_NOZORDER."""
    if sys.platform != 'win32' or window is None:
        return
    native = getattr(window, 'native', None)
    if native is None:
        return
    try:
        import System
    except ImportError:
        return
    try:
        def apply():
            user32 = ctypes.windll.user32
            user32.SetWindowPos.argtypes = [
                wintypes.HWND, wintypes.HWND,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            hwnd = ctypes.c_void_p(native.Handle.ToInt64())
            # HWND_TOPMOST (-1) with SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_SHOWWINDOW.
            user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
        native.Invoke(System.Action(apply))
    except Exception:
        logging.exception('The recording pill could not be kept on top')


def take_keyboard(window):
    """Wispr Flow and Granola put their text in the pill, so with them alone the pill needs the keyboard."""
    if sys.platform == 'darwin':
        from PyObjCTools import AppHelper
        def apply():
            window.focus = window.native.focus = True
            window.native.makeKeyAndOrderFront_(None)
        AppHelper.callAfter(apply)
        return
    import System
    native = window.native

    def apply():
        window.focus = True     # until this changes, pywebview puts no-activate back on every activation
        del native.Activate
        user32 = ctypes.windll.user32
        handle = native.Handle.ToInt32()
        user32.SetWindowLongW(handle, -20, user32.GetWindowLongW(handle, -20) & ~0x08000000)
        native.Activate()
    native.Invoke(System.Action(apply))


def save_history(entry_id, english, destination):
    with store.database() as db:
        history.initialize(db)
        history.record(db, entry_id, {'english': english, 'targets': [{'title': destination}]})


def history_changed():
    """The main window lists History. Refreshing it runs apart from the paste, so it can never delay or fail one."""
    def tell():
        try:
            webview.windows[0].evaluate_js('window.relayHistoryChanged?.()')
        except Exception:
            logging.debug('The main window did not refresh History', exc_info=True)
    threading.Thread(target=tell, daemon=True).start()


class MeetingPromptApi:
    def __init__(self, send, token):
        self._send, self._token = send, token

    def choose(self, action, token):
        if token != self._token or action not in ('record', 'dismiss'):
            raise ValueError('Invalid meeting prompt.')
        self._send(action, token)


class MeetingPromptWindow:
    def __init__(self, app, token, send):
        screens = webview.screens
        screen = next((s for s in screens if s.x == 0 and s.y == 0), screens[0])
        scale = ctypes.windll.user32.GetDpiForSystem() / 96
        width, height = 388, 212
        fragment = urllib.parse.urlencode({'app': app, 'token': token})
        self.window = webview.create_window(
            'Nuvra · Meeting', server.ORIGIN + '/meeting-prompt#' + fragment, js_api=MeetingPromptApi(send, token),
            width=width, height=height, min_size=(320, 170), resizable=False, on_top=True, focus=False,
            x=int((screen.x + screen.width) / scale) - width - 18,
            y=int((screen.y + screen.height) / scale) - height - 64,
            frameless=True, easy_drag=False, background_color='#151719')
        self.window.events.closed += lambda: send('dismiss', token)

    def close(self):
        if self.window in webview.windows:
            self.window.destroy()

    def failed(self):
        if self.window in webview.windows:
            self.window.evaluate_js('window.promptFailed?.()')


def make_meeting_monitor():
    from . import meeting_detection

    def available():
        status = meetings.status()
        return status['available'] and status['state'] in ('idle', 'stopped', 'error') and not meetings.active()

    def record():
        server.start_meeting(microphone=True, speakers=True)
        if webview.windows:
            try:
                webview.windows[0].evaluate_js('void window.refreshMeeting?.()')
            except Exception:
                logging.debug('Could not refresh meeting status in the main window')

    monitor = meeting_prompt.PromptMonitor(meeting_prompt.enabled, available, meeting_detection.detect,
                                          lambda app, token: MeetingPromptWindow(app, token, monitor.action), record)
    return monitor


def make_trigger_controller(capture):
    return TriggerController(capture)


class TriggerController:
    """Owns the optional hands-free voice command and hand gesture monitors for QuickCapture."""

    def __init__(self, capture):
        self.capture = capture
        self.voice = voice_trigger.VoiceTriggerMonitor(
            triggers.voice_settings,
            triggers.voice_model_path,
            lambda: capture.is_open,
            meetings.active,
            lambda: capture.open(source='voice'),
            lambda phrase='': capture.finish_active(phrase, source='voice'),
        )
        self.gesture = gesture_trigger.GestureTriggerMonitor(
            triggers.gesture_settings,
            triggers.gesture_model_path,
            lambda: capture.is_open,
            lambda: capture.open(source='gesture'),
            lambda: capture.finish_active(source='gesture'),
        )

    def start(self):
        triggers.register_controller(self)
        self.voice.start()
        self.gesture.start()

    def reconfigure(self, kind=None):
        if kind in (None, 'voice'):
            self.voice.reconfigure()
        if kind in (None, 'gesture'):
            self.gesture.reconfigure()

    def status(self):
        return {'voice': self.voice.status(), 'gesture': self.gesture.status()}

    def stop(self):
        triggers.unregister_controller(self)
        self.voice.stop()
        self.gesture.stop()


class QuickCapture:
    """The recording pill: a small temporary window that exists from the shortcut until the words are delivered."""
    def __init__(self, choice='ctrl-alt-space'):
        self.window = None
        self.ready = False
        self.exiting = False
        self.allow_close = False
        self.stage = 'live'
        self.lock = threading.Lock()
        self.paster = paste.Paster()
        self.target = None
        self.next_target = None
        self.capture_id = None
        self.paste_attempted = False
        self.hotkey = RecordingHotkey(self.toggle, choice)
        self.capture_keys = None

    @property
    def is_open(self):
        return self.window is not None

    def _open_locked(self):
        self.ready = False
        self.allow_close = False
        screens = webview.screens
        screen = next((s for s in screens if s.x == 0 and s.y == 0), screens[0])
        # WinForms reports physical bounds; create_window takes DPI-scaled units.
        scale = 1 if sys.platform == 'darwin' else ctypes.windll.user32.GetDpiForSystem() / 96
        screen_width, screen_height = int(screen.width / scale), int(screen.height / scale)
        self.screen_bounds = (int(screen.x / scale), int(screen.y / scale), screen_width, screen_height)
        self.stage = 'live'
        width, height = PILL[self.stage]
        width = min(width, screen_width - 40)
        self.window = webview.create_window(
            'Nuvra', server.ORIGIN + '/?quick=1',
            js_api=DesktopApi(self, quick=True), width=width + FRAME, height=height + FRAME,
            x=int(screen.x / scale) + (screen_width - width) // 2,
            y=int(screen.y / scale) + screen_height - height - 70,
            min_size=(120, 40), frameless=True, easy_drag=False,
            on_top=True, focus=False, transparent=True, shadow=False, background_color='#000000')
        see_through(self.window)    # the form exists by now, and shows only once its page starts loading
        leave_keyboard_alone(self.window)
        window = self.window
        window.events.shown += lambda: keep_on_top(window)
        window.events.closing += self.closing
        window.events.closed += self.closed

    def open(self, source='trigger'):
        """Open the recording pill only when it is currently closed."""
        if self.exiting or not self.lock.acquire(blocking=False):
            return
        try:
            if self.window is not None:
                return
            logging.info('QuickCapture open (source=%s)', source)
            candidate = self.paster.capture()
            if candidate is not None:
                self.next_target = candidate
            self._open_locked()
        except Exception:
            logging.exception('Quick capture could not open')
        finally:
            self.lock.release()

    def toggle(self, source='hotkey'):
        if self.exiting or not self.lock.acquire(blocking=False):
            return
        try:
            candidate = self.paster.capture()
            if candidate is not None:
                self.next_target = candidate
            if self.window is None:
                logging.info('QuickCapture open (source=%s)', source)
                self._open_locked()
            elif self.ready:
                logging.info('QuickCapture toggle (source=%s)', source)
                self.window.restore()
                self.window.show()
                keep_on_top(self.window)
                self.window.evaluate_js('void window.relayQuickToggle()')
        except Exception:
            logging.exception('Quick capture could not open')
        finally:
            self.lock.release()

    def loaded(self):
        with self.lock:
            if self.window and not self.exiting and not self.ready:
                self.ready = True
                self.place()    # WinForms' take-off for a frameless window depends on the display scale
                window = self.window
                self.capture_keys = CaptureHotkeys(lambda: self.finish(window), lambda: self.request_close(window))
                self.capture_keys.start()
                if not self.capture_keys.registered:
                    logging.warning('Enter/Esc could not be reserved: %s', self.capture_keys.error)
                self.window.evaluate_js('void window.relayQuickToggle()')

    def finish(self, window, strip_phrase=''):
        with self.lock:
            if self.window is window and self.ready and not self.exiting:
                arg = json.dumps(strip_phrase) if strip_phrase else ''
                window.evaluate_js(f'void window.relayQuickFinish({arg})')

    def finish_active(self, strip_phrase='', source='trigger'):
        with self.lock:
            window = self.window
            if window is not None and self.ready and not self.exiting:
                logging.info('QuickCapture finish (source=%s)', source)
                arg = json.dumps(strip_phrase) if strip_phrase else ''
                window.evaluate_js(f'void window.relayQuickFinish({arg})')

    def place(self):
        """Exact size, centred above the bottom of the screen."""
        x, y, screen_width, screen_height = self.screen_bounds
        width, height = PILL[self.stage]
        width = min(width, screen_width - 40)
        self.window.resize(width, height)
        self.window.move(x + (screen_width - width) // 2, y + screen_height - height - 70)
        keep_on_top(self.window)

    def set_stage(self, stage):
        with self.lock:
            if not self.window or self.stage == stage:
                return
            self.stage = stage
            self.place()

    def closing(self):
        if self.allow_close or self.exiting:
            return True
        # Closing events run on the UI thread. Query the editor on another thread.
        threading.Thread(target=self.request_close, daemon=True).start()
        return False

    def request_close(self, expected_window=None):
        if not self.lock.acquire(blocking=False):
            return
        try:
            if expected_window is not None and self.window is not expected_window:
                return
            if self.window and (not self.ready or self.window.evaluate_js('window.relayQuickClose()')):
                self.allow_close = True
                self.window.destroy()
        finally:
            self.lock.release()

    def closed(self):
        if self.capture_keys:
            self.capture_keys.stop()
            self.capture_keys = None
        self.window = None
        self.ready = False
        self.target = self.next_target = None
        self.capture_id = None

    def stop(self):
        self.exiting = True
        self.hotkey.stop()
        if self.capture_keys:
            self.capture_keys.stop()
        if self.window:
            self.window.destroy()


class DesktopApi:
    def __init__(self, capture=None, quick=False):
        self._capture = capture
        self._quick = quick

    def begin_capture(self, token):
        if token != server.CSRF or not self._quick or not self._capture:
            raise ValueError('Invalid recording request.')
        capture = self._capture
        with capture.lock:
            capture.target = capture.next_target or capture.target
            capture.next_target = None
            capture.capture_id = secrets.token_urlsafe(24)
            capture.paste_attempted = False
            return {'captureId': capture.capture_id, 'available': capture.target is not None,
                    'app': capture.target.name if capture.target else None}

    def paste_to_target(self, body, token):
        if token != server.CSRF or not self._quick or not self._capture or not isinstance(body, dict):
            raise ValueError('Invalid paste request.')
        capture = self._capture
        with capture.lock:
            if not capture.capture_id or body.get('captureId') != capture.capture_id or capture.paste_attempted:
                raise ValueError('This recording already attempted paste or expired. Check the target before copying again.')
            if body.get('mode') == 'inline':
                inline.verify_send(body)
            target = capture.target
            def attempted():
                capture.paste_attempted = True
            # Granola pastes through the clipboard too; ours must wait until it has put the old one back.
            settle = {'settle': True} if body.get('source') == 'granola' else {}
            result = capture.paster.paste(target, body.get('english'), attempted, **settle)
            try:
                save_history(capture.capture_id, body['english'], target.name)
            except sqlite3.Error:
                result['message'] += ' History could not be saved; do not paste again just to save history.'
        history_changed()
        return result

    def keep_text(self, body, token):
        """The paste could not land: the words stay in History and on the clipboard, and the pill says where."""
        if token != server.CSRF or not self._quick or not self._capture or not isinstance(body, dict):
            raise ValueError('Invalid paste request.')
        text = body.get('text')
        if not isinstance(text, str) or not text.strip() or len(text) > 16000 or '\0' in text:
            raise ValueError('Invalid paste request.')
        capture = self._capture
        saved = copied = True
        with capture.lock:
            entry = capture.capture_id or secrets.token_urlsafe(24)
            try:
                save_history(entry, text, HISTORY_KEPT)
            except sqlite3.Error:
                logging.exception('Kept text could not be saved to History')
                saved = False
            try:
                capture.paster.copy(text)
            except (ValueError, OSError):
                logging.exception('Kept text could not be copied')
                copied = False
        history_changed()
        return {'saved': saved, 'copied': copied}

    def show_main(self, tab, token):
        """The recording cannot start without a setting: show the place to fix it."""
        if token != server.CSRF or not self._capture or tab not in ('history', 'models', 'settings'):
            raise ValueError('Invalid request.')
        webview.windows[0].evaluate_js(f"window.relayShowTab?.('{tab}')")
        focus_window(os.getpid())

    def finish_paste(self, capture_id, token):
        if token != server.CSRF or not self._quick or not self._capture:
            raise ValueError('Invalid paste request.')
        capture = self._capture
        if capture_id == capture.capture_id and capture.paste_attempted and capture.window:
            capture.allow_close = True
            capture.window.destroy()

    def shortcut_status(self, token):
        if token != server.CSRF or not self._capture:
            raise ValueError('Invalid request.')
        key = self._capture.hotkey
        return {'available': key.registered, 'error': key.error, 'choice': key.choice, 'label': key.label,
                'platform': sys.platform,
                'choices': {choice: binding[0] for choice, binding in RecordingHotkey.CHOICES.items()}}

    def set_shortcut(self, choice, token):
        if token != server.CSRF or not self._capture:
            raise ValueError('Invalid shortcut.')
        with self._capture.lock:
            parsed = RecordingHotkey.parse(choice)
            if not parsed:
                return {**self.shortcut_status(token), 'warning': 'استخدم Ctrl أو Alt أو مفتاح النظام مع حرف أو رقم، أو مفتاح تعديل مع Space، أو F1–F11.'}
            edit = 'meta' if sys.platform == 'darwin' else 'ctrl'
            if parsed[0] in (edit + '-c', edit + '-v', edit + '-x'):
                return {**self.shortcut_status(token), 'warning': 'الاختصار ده بيستخدمه النسخ أو القص أو اللصق. اختار اختصار تاني.'}
            previous = self._capture.hotkey
            if previous.choice == parsed[0] and previous.registered:
                return self.shortcut_status(token)
            candidate = RecordingHotkey(self._capture.toggle, parsed[0])
            try:
                candidate.start()
                if not candidate.registered:
                    return {**self.shortcut_status(token), 'warning': candidate.error or 'اختصار التسجيل ما اشتغلش. أعد تشغيل البرنامج أو اختار اختصار تاني.'}
                store.set_setting('capture_shortcut', candidate.choice)
                self._capture.hotkey = candidate
            finally:
                if self._capture.hotkey is not candidate:
                    candidate.stop()
            previous.stop()
        return self.shortcut_status(token)

    def open_quick(self, token):
        if token != server.CSRF or not self._capture:
            raise ValueError('Invalid request.')
        self._capture.toggle()

    def quick_ready(self, token):
        if token != server.CSRF or not self._quick or not self._capture:
            raise ValueError('Invalid request.')
        self._capture.loaded()

    def quick_keyboard(self, token):
        if token != server.CSRF or not self._quick or not self._capture:
            raise ValueError('Invalid request.')
        window = self._capture.window
        if window:
            # Flow and Granola need normal keyboard/IME input; the focused page handles Enter/Esc itself.
            if self._capture.capture_keys:
                self._capture.capture_keys.stop()
            take_keyboard(window)

    def quick_stage(self, stage, token):
        if token != server.CSRF or not self._quick or not self._capture or stage not in PILL:
            raise ValueError('Invalid request.')
        self._capture.set_stage(stage)

    def close_quick(self, token):
        if token != server.CSRF or not self._quick or not self._capture:
            raise ValueError('Invalid request.')
        self._capture.request_close()

    def open_sign_in(self, url, token):
        raise ValueError('Session connections have been removed. Start dictation from the app where you want to paste.')


    def quit(self, token):
        """Restart and update: close the window so the installer can replace the files."""
        if token != server.CSRF:
            raise ValueError('Invalid request.')
        webview.windows[0].destroy()

    def pick_folder(self, token):
        if token != server.CSRF:
            raise ValueError('Invalid folder request.')
        chosen = webview.windows[0].create_file_dialog(webview.FileDialog.FOLDER)
        return chosen[0] if chosen else None

    def open_meetings_folder(self, token):
        if token != server.CSRF or sys.platform != 'win32':
            raise ValueError('Invalid request.')
        config = server.speech_learning.settings()
        if config is None:
            raise ValueError('Training inbox is unavailable.')
        folder = config['inbox'].parent / 'meetings'
        if folder.resolve() != folder:
            raise ValueError('Meeting folder must be local.')
        folder.mkdir(exist_ok=True)
        os.startfile(folder)

    def pick_file(self, token):
        """Browse… for Codex, Claude Code, Wispr Flow or Granola: one .exe."""
        if token != server.CSRF:
            raise ValueError('Invalid file request.')
        types = ('All files (*.*)',) if sys.platform == 'darwin' else ('Programs (*.exe)',)
        chosen = webview.windows[0].create_file_dialog(webview.FileDialog.OPEN, file_types=types)
        return chosen[0] if chosen else None


def run():
    if sys.platform == 'darwin':
        from .macos import configure_webview
        configure_webview()
    with store.database():
        pass
    if getattr(sys, 'frozen', False):  # a source checkout never replaces itself
        updates.start_background()
    httpd = server.bind(server.PORT)
    (paths.DATA / 'instance.json').write_text(json.dumps({'pid': os.getpid(), 'port': httpd.server_address[1]}), encoding='utf-8')
    capture = QuickCapture(store.get_setting('capture_shortcut', 'ctrl-alt-space'))
    monitor = make_meeting_monitor() if sys.platform == 'win32' else None
    trigger_controller = make_trigger_controller(capture)
    try:
        meetings.recover()
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        window = webview.create_window('Nuvra', server.ORIGIN, js_api=DesktopApi(capture),
                             width=900, height=680, min_size=(640, 520),
                             background_color='#08090a', text_select=True)
        if sys.platform == 'win32':
            window.events.shown += activate_on_launch
        window.events.closed += capture.stop
        if monitor:
            window.events.loaded += monitor.start
            window.events.closed += monitor.stop
        if trigger_controller:
            window.events.loaded += trigger_controller.start
            window.events.closed += trigger_controller.stop
        window.events.loaded += speech.prewarm   # only when the user asked for it; never blocks the window
        webview.start(capture.hotkey.start, gui='cocoa' if sys.platform == 'darwin' else 'edgechromium', private_mode=False,
                      storage_path=str(paths.DATA / 'NativeWebView'),
                      icon=str(server.ROOT / ('assets/icon.png' if sys.platform == 'darwin' else 'assets/relay.ico')))
    finally:
        if trigger_controller:
            trigger_controller.stop()
        if monitor:
            monitor.stop()
        meetings.shutdown()
        capture.stop()
        speech.cancel_preparation()
        speech.shutdown_engine()
        httpd.shutdown()
        httpd.server_close()
        updates.install_on_quit()


MUTEX = None


def instance_name():
    """One window per data folder: the default folder keeps the original name; a separate development or
    verification folder (ARABIC_RELAY_DATA_DIR) gets its own, so it never focuses or replaces the user's app."""
    if not os.environ.get('ARABIC_RELAY_DATA_DIR'):
        return r'Local\ArabicRelay.Window'
    import hashlib
    return r'Local\ArabicRelay.Window-' + hashlib.sha256(str(paths.DATA.resolve()).lower().encode()).hexdigest()[:16]


def single_instance(name=r'Local\ArabicRelay.Window'):
    """True for the first window of this Windows user; the handle lives as long as the process."""
    global MUTEX
    if sys.platform == 'darwin':
        import fcntl
        import hashlib
        lock = open(paths.DATA / (hashlib.sha256(name.encode()).hexdigest()[:16] + '.lock'), 'a')
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return False
        MUTEX = lock  # The OS releases the lock when this process exits.
        return True
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel.CreateMutexW(None, False, name)
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return False
    MUTEX = handle
    return True


def main_window_handle(pid):
    """The dictation pill also has the Nuvra title, but only the main window has a caption."""
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(owner))
        handle = ctypes.c_void_p(hwnd)
        caption = 0x00C00000  # WS_CAPTION
        if (owner.value == pid and user32.IsWindowVisible(handle)
                and user32.GetWindowLongW(handle, -16) & caption == caption):
            title = ctypes.create_unicode_buffer(64)
            user32.GetWindowTextW(ctypes.c_void_p(hwnd), title, 64)
            if title.value in ('Nuvra', 'Arabic Relay'):
                found.append(hwnd)
                return False
        return True
    user32.EnumWindows(visit, 0)
    return ctypes.c_void_p(found[0]) if found else None


def activate_on_launch(window):
    """Request focus once, as soon as WinForms shows the primary window."""
    hwnd = ctypes.c_void_p(window.native.Handle.ToInt64())
    if not ctypes.windll.user32.IsIconic(hwnd):
        ctypes.windll.user32.SetForegroundWindow(hwnd)


def activate_window(hwnd):
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    return bool(user32.SetForegroundWindow(hwnd))


def focus_window(pid):
    if sys.platform == 'darwin':
        from .macos import focus_window as focus
        return focus(pid)
    hwnd = main_window_handle(pid)
    return bool(hwnd) and activate_window(hwnd)


def focus_existing(wait_seconds=0):
    """A launch can reach the mutex before the primary has written its PID or shown its window."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            pid = json.loads((paths.DATA / 'instance.json').read_text(encoding='utf-8'))['pid']
        except (OSError, ValueError, KeyError, TypeError):
            pid = None
        if type(pid) is int:
            if sys.platform == 'darwin':
                return focus_window(pid)
            hwnd = main_window_handle(pid)
            if hwnd:
                return activate_window(hwnd)
        if time.monotonic() >= deadline:
            return False
        time.sleep(.1)


def main():
    diagnostics.start_logging()
    if not single_instance(instance_name()):
        focus_existing(wait_seconds=5 if sys.platform == 'win32' else 0)
        return
    try:
        run()
    except Exception as error:
        logging.exception('Desktop startup failed')
        diagnostics.record_crash(traceback.format_exc())
        if sys.platform == 'darwin':
            import AppKit
            alert = AppKit.NSAlert.alloc().init()
            alert.setMessageText_('Nuvra could not start')
            alert.setInformativeText_(str(error))
            alert.runModal()
        else:
            ctypes.windll.user32.MessageBoxW(None, str(error), 'Nuvra', 0x10)
        sys.exit(1)
