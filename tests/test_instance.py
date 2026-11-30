"""One window per user, focus on a second launch, and a free port when the preferred one is busy."""
import json
import ctypes
from pathlib import Path
import socket
import sys
import tempfile
import unittest
import uuid
from unittest.mock import MagicMock, patch
from arabic_relay import desktop, paths, server


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


class Port(unittest.TestCase):
    def setUp(self):
        saved = server.PORT, server.ORIGIN

        def restore():
            server.PORT, server.ORIGIN = saved
        self.addCleanup(restore)

    def serve(self, port):
        httpd = server.Server(('127.0.0.1', port), server.Handler)
        self.addCleanup(httpd.server_close)
        return httpd

    def test_second_server_on_the_same_port_fails(self):
        first = self.serve(0)
        with self.assertRaises(OSError):
            self.serve(first.server_address[1])

    def test_bind_prefers_the_requested_port(self):
        port = free_port()
        httpd = server.bind(port)
        self.addCleanup(httpd.server_close)
        self.assertEqual(httpd.server_address[1], port)
        self.assertEqual((server.PORT, server.ORIGIN), (port, f'http://127.0.0.1:{port}'))

    def test_busy_port_falls_back(self):
        busy = self.serve(0).server_address[1]
        httpd = server.bind(busy)
        self.addCleanup(httpd.server_close)
        self.assertNotEqual(httpd.server_address[1], busy)
        self.assertEqual(server.ORIGIN, f'http://127.0.0.1:{httpd.server_address[1]}')
        with self.assertRaises(OSError):
            server.bind(busy, fallback=False)


class Instance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch.object(paths, 'DATA', Path(temp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_mutex_allows_one_instance(self):
        name = f'Local\\ArabicRelayTest-{uuid.uuid4()}'
        saved = desktop.MUTEX
        self.addCleanup(setattr, desktop, 'MUTEX', saved)
        self.assertTrue(desktop.single_instance(name))
        first = desktop.MUTEX
        self.assertFalse(desktop.single_instance(name))
        desktop.MUTEX = first  # the first instance's handle stays alive

    def test_focus_tolerates_missing_or_bad_instance_file(self):
        target = paths.DATA / 'instance.json'
        self.assertFalse(desktop.focus_existing())
        for text in ('{bad json', '{"pid": "x"}', json.dumps({'pid': 4_000_000_000, 'port': 8791}), '[]'):
            target.write_text(text, encoding='utf-8')
            self.assertFalse(desktop.focus_existing(), text)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows taskbar activation')
    def test_relaunch_waits_for_the_main_window_then_requests_activation_once(self):
        (paths.DATA / 'instance.json').write_text('{"pid": 1234}', encoding='utf-8')
        with patch.object(desktop, 'main_window_handle', side_effect=[None, 22]) as find, \
                patch.object(desktop, 'activate_window', return_value=False) as activate, \
                patch.object(desktop.time, 'sleep') as sleep:
            self.assertFalse(desktop.focus_existing(wait_seconds=5))
        self.assertEqual(find.call_count, 2)
        sleep.assert_called_once()
        activate.assert_called_once_with(22)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows taskbar activation')
    def test_main_window_skips_same_title_recording_pill(self):
        user = MagicMock()
        def enumerate_windows(visit, param):
            for handle in (11, 22):
                if not visit(handle, param):
                    break
        def set_pid(handle, output):
            output._obj.value = 1234
        def set_title(handle, buffer, size):
            buffer.value = 'Nuvra'
        user.EnumWindows.side_effect = enumerate_windows
        user.GetWindowThreadProcessId.side_effect = set_pid
        user.GetWindowTextW.side_effect = set_title
        user.GetWindowLongW.side_effect = lambda handle, index: 0 if handle.value == 11 else 0x00C00000
        with patch.object(ctypes.windll, 'user32', user):
            self.assertEqual(desktop.main_window_handle(1234).value, 22)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows taskbar activation')
    def test_shown_window_uses_its_own_handle_and_respects_minimization(self):
        window = MagicMock()
        window.native.Handle.ToInt64.return_value = 22
        with patch.object(ctypes.windll, 'user32') as user:
            user.IsIconic.side_effect = [False, True]
            desktop.activate_on_launch(window)
            desktop.activate_on_launch(window)
        user.SetForegroundWindow.assert_called_once()
        self.assertEqual(user.SetForegroundWindow.call_args.args[0].value, 22)

    def test_a_separate_data_folder_is_a_separate_instance(self):
        with patch.dict('os.environ', {}, clear=False) as env:
            env.pop('ARABIC_RELAY_DATA_DIR', None)
            self.assertEqual(desktop.instance_name(), 'Local\\ArabicRelay.Window')
            env['ARABIC_RELAY_DATA_DIR'] = str(paths.DATA)
            separate = desktop.instance_name()
        self.assertTrue(separate.startswith('Local\\ArabicRelay.Window-'))
        self.assertNotEqual(separate, 'Local\\ArabicRelay.Window')


if __name__ == '__main__':
    unittest.main()
