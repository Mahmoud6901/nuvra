"""Unit and integration tests for voice command and hand gesture triggers. Never opens real mic or webcam."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from arabic_relay import desktop, gesture_trigger, paths, server, triggers, voice_trigger


class TriggerSettings(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patcher = patch.object(paths, 'DATA', Path(self.temp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_defaults_are_off_and_valid(self):
        self.assertEqual(triggers.voice_settings(), {
            'enabled': False,
            'startPhrase': triggers.DEFAULT_VOICE_START,
            'stopPhrase': triggers.DEFAULT_VOICE_STOP,
            'micName': '',
        })
        self.assertEqual(triggers.gesture_settings(), {
            'enabled': False,
            'startGesture': triggers.DEFAULT_GESTURE_START,
            'stopGesture': triggers.DEFAULT_GESTURE_STOP,
            'cameraIndex': 0,
        })

    def test_voice_settings_validation_and_persistence(self):
        controller = MagicMock()
        triggers.register_controller(controller)
        self.addCleanup(triggers.unregister_controller, controller)

        triggers.set_voice_settings(enabled=True, start_phrase='  يا نوفرا  ', stop_phrase='ابعت يا نوفرا', mic_name='Microphone (BOYA mini 2)')
        self.assertEqual(triggers.voice_settings(), {
            'enabled': True,
            'startPhrase': 'يا نوفرا',
            'stopPhrase': 'ابعت يا نوفرا',
            'micName': 'Microphone (BOYA mini 2)',
        })
        controller.reconfigure.assert_called_with('voice')

        # Empty stop phrase is allowed (disables voice stop); empty micName resets to default.
        triggers.set_voice_settings(stop_phrase='', mic_name='')
        self.assertEqual(triggers.voice_settings()['stopPhrase'], '')
        self.assertEqual(triggers.voice_settings()['micName'], '')

        for kwargs in (
            {},
            {'enabled': 'yes'},
            {'start_phrase': ''},
            {'start_phrase': 'a'},
            {'start_phrase': 'x' * 61},
            {'stop_phrase': 'a'},
            {'start_phrase': 'Hey Nuvra', 'stop_phrase': 'hey nuvra!'},
            {'mic_name': 123},
            {'mic_name': 'x' * 201},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                triggers.set_voice_settings(**kwargs)

    def test_gesture_settings_validation_and_persistence(self):
        controller = MagicMock()
        triggers.register_controller(controller)
        self.addCleanup(triggers.unregister_controller, controller)

        triggers.set_gesture_settings(enabled=True, start_gesture='Open_Palm', stop_gesture='Thumb_Down', camera_index=1)
        self.assertEqual(triggers.gesture_settings(), {
            'enabled': True,
            'startGesture': 'Open_Palm',
            'stopGesture': 'Thumb_Down',
            'cameraIndex': 1,
        })
        controller.reconfigure.assert_called_with('gesture')

        triggers.set_gesture_settings(stop_gesture='none')
        self.assertEqual(triggers.gesture_settings()['stopGesture'], 'none')

        for kwargs in (
            {},
            {'enabled': 1},
            {'start_gesture': 'Unknown'},
            {'stop_gesture': 'Unknown'},
            {'start_gesture': 'Victory', 'stop_gesture': 'Victory'},
            {'camera_index': -1},
            {'camera_index': 16},
            {'camera_index': True},
            {'camera_index': '1'},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                triggers.set_gesture_settings(**kwargs)

    def test_gesture_model_download_job_checks_name_and_notifies_controller(self):
        job = triggers.GestureModelJob()
        with self.assertRaises(ValueError):
            job.start('wrong')
        controller = MagicMock()
        triggers.register_controller(controller)
        self.addCleanup(triggers.unregister_controller, controller)

        def fake_fetch(_url, dest, _sha, size, report):
            report('gesture', size // 2, size)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b'x' * size)
            report('gesture', size, size)

        with patch.object(triggers.models, 'free_bytes', return_value=10**9), \
                patch.object(triggers.models, 'fetch', side_effect=fake_fetch):
            job.start('gesture_recognizer')
            job.thread.join(timeout=5)
        self.assertEqual(job.progress()['state'], 'done')
        self.assertIsNotNone(triggers.gesture_model_path())
        controller.reconfigure.assert_called_with('gesture')

    def test_voice_model_download_job_checks_name_and_notifies_controller(self):
        job = triggers.VoiceModelJob()
        with self.assertRaises(ValueError):
            job.start('wrong')
        controller = MagicMock()
        triggers.register_controller(controller)
        self.addCleanup(triggers.unregister_controller, controller)

        def fake_fetch(_url, dest, _sha, size, report):
            report('voice', size // 2, size)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b'x' * size)
            report('voice', size, size)

        with patch.object(triggers.models, 'free_bytes', return_value=10**9), \
                patch.object(triggers.models, 'fetch', side_effect=fake_fetch):
            job.start('whisper_tiny')
            job.thread.join(timeout=5)
        self.assertEqual(job.progress()['state'], 'done')
        self.assertEqual(job.progress()['done'], triggers.VOICE_MODEL['bytes'])
        self.assertIsNotNone(triggers.voice_model_path())
        controller.reconfigure.assert_called_with('voice')


class VoiceTriggerLogic(unittest.TestCase):
    def test_phrase_matching_arabic_and_english(self):
        self.assertEqual(voice_trigger.match_phrase('Hey Nuvra!', 'Hey Nuvra', 'Send Nuvra', pill_open=False, confidence=0.9), 'open')
        self.assertIsNone(voice_trigger.match_phrase('Hey Nuvra', 'Hey Nuvra', 'Send Nuvra', pill_open=False, confidence=0.2))
        # Long sentence mentioning the start phrase must not falsely open the pill.
        self.assertIsNone(voice_trigger.match_phrase('I told him Hey Nuvra yesterday at work', 'Hey Nuvra', 'Send Nuvra', pill_open=False, confidence=0.95))
        self.assertIsNone(voice_trigger.match_phrase('Hey Nuvra', 'Hey Nuvra', 'Send Nuvra', pill_open=True, confidence=0.95))
        # Stop phrase only matches at the very end of the utterance, never in the middle.
        self.assertEqual(voice_trigger.match_phrase('please fix this send nuvra', 'Hey Nuvra', 'Send Nuvra', pill_open=True, confidence=0.85), 'stop')
        self.assertIsNone(voice_trigger.match_phrase('do not say send nuvra yet', 'Hey Nuvra', 'Send Nuvra', pill_open=True, confidence=0.95))
        self.assertIsNone(voice_trigger.match_phrase('send nuvra', 'Hey Nuvra', '', pill_open=True, confidence=0.95))
        self.assertEqual(voice_trigger.match_phrase('يَا نُوفْرَا', 'يا نوفرا', 'خلاص نوفرا', pill_open=False, confidence=0.9), 'open')
        self.assertEqual(voice_trigger.match_phrase('ابعت كلامي خلاص نوفرا', 'يا نوفرا', 'خلاص نوفرا', pill_open=True, confidence=0.9), 'stop')

    def test_speech_burst_detector_segments_speech_and_ignores_noise(self):
        import numpy as np
        det = voice_trigger.SpeechBurstDetector(min_speech_seconds=0.1, silence_end_frames=3, min_start_frames=2, pre_roll_frames=2)
        loud = np.full(voice_trigger.FRAME_SAMPLES, 0.2, dtype=np.float32)
        quiet = np.zeros(voice_trigger.FRAME_SAMPLES, dtype=np.float32)

        # Single-frame spike never starts a burst.
        self.assertIsNone(det.feed(loud, 0.9))
        self.assertIsNone(det.feed(quiet, 0.1))

        # Sustained speech followed by silence emits a clip.
        for _ in range(5):
            self.assertIsNone(det.feed(loud, 0.9))
        self.assertIsNone(det.feed(quiet, 0.1))
        self.assertIsNone(det.feed(quiet, 0.1))
        clip = det.feed(quiet, 0.1)
        self.assertIsNotNone(clip)
        self.assertGreaterEqual(len(clip), 5 * voice_trigger.FRAME_SAMPLES)

        # Near-silent frames (RMS below MIN_RMS) never emit even if VAD fired.
        near_silent = np.full(voice_trigger.FRAME_SAMPLES, 0.0005, dtype=np.float32)
        for _ in range(5):
            self.assertIsNone(det.feed(near_silent, 0.9))
        for _ in range(3):
            self.assertIsNone(det.feed(near_silent, 0.1))

    def test_strip_trailing_phrase(self):
        self.assertEqual(voice_trigger.strip_trailing_phrase('Fix the login bug. Send Nuvra!', 'Send Nuvra'), 'Fix the login bug')
        self.assertEqual(voice_trigger.strip_trailing_phrase('Fix the login bug. By Nova!', 'Bye Nuvra'), 'Fix the login bug')
        self.assertEqual(voice_trigger.strip_trailing_phrase('Send Nuvra is the phrase', 'Send Nuvra'), 'Send Nuvra is the phrase')
        self.assertEqual(voice_trigger.strip_trailing_phrase('صلّح المشكلة، خلاص نوفرا', 'خلاص نوفرا'), 'صلّح المشكلة')

    def test_infer_phrase_language_pins_script(self):
        self.assertEqual(voice_trigger.infer_phrase_language(('Hey Nuvra',)), 'en')
        self.assertEqual(voice_trigger.infer_phrase_language(('Bye Nuvra',)), 'en')
        self.assertEqual(voice_trigger.infer_phrase_language(('يا نوفرا',)), 'ar')
        self.assertIsNone(voice_trigger.infer_phrase_language(('Hey نوفرا',)))
        self.assertIsNone(voice_trigger.infer_phrase_language(()))

    def test_fuzzy_phonetic_matching_and_false_positive_guards(self):
        # Common whisper-tiny misspellings & homophones of 'Hey Nuvra' and 'Bye Nuvra'.
        for heard in ('Hey Nova!', 'Hey Nufra', 'Hey Novra', 'Hey Nura', 'Hey New Vra', 'HeyNuvra', 'Hay Nuvra'):
            with self.subTest(open_heard=heard):
                self.assertEqual(
                    voice_trigger.match_phrase(heard, 'Hey Nuvra', 'Bye Nuvra', pill_open=False, confidence=0.8),
                    'open',
                )
        for heard in ('please fix this by nuvra', 'please fix this buy nova', 'bye nufra', 'please send this sent nuvra'):
            stop = 'Send Nuvra' if 'sent' in heard else 'Bye Nuvra'
            with self.subTest(stop_heard=heard):
                self.assertEqual(
                    voice_trigger.match_phrase(heard, 'Hey Nuvra', stop, pill_open=True, confidence=0.8),
                    'stop',
                )
        # Arabic merge/single-char drift.
        self.assertEqual(voice_trigger.match_phrase('يانوفرا', 'يا نوفرا', 'خلاص نوفرا', pill_open=False, confidence=0.8), 'open')
        self.assertEqual(voice_trigger.match_phrase('ابعت كلامي خلاص نوفره', 'يا نوفرا', 'خلاص نوفرا', pill_open=True, confidence=0.8), 'stop')

        # False-positive guards: unrelated words, cross-phrase confusion, long sentences, and mid-sentence stops must reject.
        for heard in ('Hey Never', 'Hey Normal', 'Hey Number', 'Hey Over', 'Say Nuvra', 'Day Nuvra', 'Bye Nuvra',
                      'I told him Hey Nova yesterday at work'):
            with self.subTest(reject_open=heard):
                self.assertIsNone(voice_trigger.match_phrase(heard, 'Hey Nuvra', 'Bye Nuvra', pill_open=False, confidence=0.95))
        for heard in ('Hey Nuvra', 'my nuvra', 'do not say by nuvra yet', 'please fix this bye never'):
            with self.subTest(reject_stop=heard):
                self.assertIsNone(voice_trigger.match_phrase(heard, 'Hey Nuvra', 'Bye Nuvra', pill_open=True, confidence=0.95))

    def test_downmix_and_antialiased_resampler_preserve_lapel_signal(self):
        import numpy as np
        # Single-channel lapel mic (ch0 active, ch1 silent) must keep full amplitude instead of halving.
        t = np.arange(4800, dtype=np.float32) / 48000.0
        tone_1k = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
        interleaved_mono_in_stereo = np.column_stack([tone_1k, np.zeros_like(tone_1k)]).ravel()
        mono = voice_trigger._downmix_to_mono(interleaved_mono_in_stereo, 2)
        self.assertAlmostEqual(float(np.max(np.abs(mono))), 0.5, places=3)

        # Dual-mono (both channels identical) stays at full amplitude.
        interleaved_dual = np.column_stack([tone_1k, tone_1k]).ravel()
        dual = voice_trigger._downmix_to_mono(interleaved_dual, 2)
        self.assertAlmostEqual(float(np.max(np.abs(dual))), 0.5, places=3)

        # Anti-aliased 48 kHz -> 16 kHz streaming resampler preserves 1 kHz speech and attenuates 15 kHz aliasing tone.
        resampler_speech = voice_trigger._StreamingResampler(48000, 16000)
        chunks_speech = [resampler_speech.process(tone_1k[i:i + 1536]) for i in range(0, len(tone_1k), 1536)]
        out_speech = np.concatenate(chunks_speech)
        self.assertEqual(len(out_speech), len(tone_1k) // 3)
        speech_rms = float(np.sqrt(np.mean(out_speech[20:] ** 2)))

        tone_15k = 0.5 * np.sin(2.0 * np.pi * 15000.0 * t).astype(np.float32)
        resampler_alias = voice_trigger._StreamingResampler(48000, 16000)
        out_alias = np.concatenate([resampler_alias.process(tone_15k[i:i + 1536]) for i in range(0, len(tone_15k), 1536)])
        alias_rms = float(np.sqrt(np.mean(out_alias[20:] ** 2)))
        self.assertGreater(speech_rms, 0.30)
        self.assertLess(alias_rms, speech_rms * 0.05)

    def test_whisper_recognizer_pins_language_and_records_privacy_safe_stats(self):
        import numpy as np
        rec = voice_trigger.WhisperTinyRecognizer('fake-model')
        captured_calls = []

        class FakeSeg:
            text = 'Hey Nuvra'
            no_speech_prob = 0.1
            avg_logprob = -0.8

        class FakeInfo:
            language = 'en'
            language_probability = 1.0

        class FakeModel:
            def transcribe(self, _audio, **kwargs):
                captured_calls.append(kwargs)
                return [FakeSeg()], FakeInfo()

        rec.model = FakeModel()
        text, conf = rec.transcribe(np.ones(8000, dtype=np.float32) * 0.1, phrases=('Hey Nuvra',))
        self.assertEqual(text, 'Hey Nuvra')
        self.assertAlmostEqual(conf, 0.9, places=2)
        self.assertEqual(captured_calls[-1]['language'], 'en')
        self.assertEqual(captured_calls[-1]['beam_size'], 2)
        self.assertEqual(rec.last_stats['forced_language'], 'en')
        self.assertNotIn('text', rec.last_stats)

        rec.transcribe(np.ones(8000, dtype=np.float32) * 0.1, phrases=('يا نوفرا',))
        self.assertEqual(captured_calls[-1]['language'], 'ar')

    def test_backend_surfaces_zero_signal_warning_until_audio_arrives(self):
        import numpy as np
        import time

        class FakeMic:
            def __init__(self, _name, on_frame):
                self.on_frame = on_frame
            def open(self): pass
            def is_active(self): return True
            def close(self): pass

        class FakeVad:
            def open(self): pass
            def prob(self, _frame): return 0.0
            def close(self): pass

        class FakeRec:
            def __init__(self, _path): pass
            def open(self): pass
            def transcribe(self, _clip, phrases=()): return '', 0.0
            def close(self): pass

        backend = voice_trigger.LocalWhisperVoiceBackend(
            'fake', 'BOYA', lambda: ('Hey Nuvra', 'Bye Nuvra'), lambda: False,
            lambda _t, _c: False, lambda _e: None,
            mic_factory=FakeMic, vad_factory=FakeVad, recognizer_factory=FakeRec,
        )
        backend._zero_warn_frames = 3
        backend.start()
        try:
            zero = np.zeros(voice_trigger.FRAME_SAMPLES, dtype=np.float32)
            for _ in range(4):
                backend._enqueue(zero)
            deadline = time.monotonic() + 2.0
            while backend.warning is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(backend.warning, voice_trigger.ZERO_SIGNAL_WARNING)

            # Once non-zero signal arrives, warning clears immediately.
            backend._enqueue(np.full(voice_trigger.FRAME_SAMPLES, 0.05, dtype=np.float32))
            deadline = time.monotonic() + 2.0
            while backend.warning is not None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIsNone(backend.warning)
        finally:
            backend.stop()

    def test_monitor_lifecycle_needs_model_mic_switch_pause_and_recovery(self):
        now = [100.0]
        state = {'enabled': False, 'startPhrase': 'Hey Nuvra', 'stopPhrase': 'Send Nuvra', 'micName': ''}
        model_path = [None]
        pill_open = [False]
        busy = [False]
        opened, stopped = [], []
        open_event, stop_event = threading.Event(), threading.Event()
        backends = []

        class FakeBackend:
            def __init__(self, path, mic_name, get_phrases, is_pill_open, on_phrase, on_error):
                self.path = path
                self.mic_name = mic_name
                self.get_phrases = get_phrases
                self.is_pill_open = is_pill_open
                self.on_phrase = on_phrase
                self.on_error = on_error
                self.started = False
                self.stopped = False
                backends.append(self)

            def start(self):
                self.started = True

            def stop(self):
                self.stopped = True

        monitor = voice_trigger.VoiceTriggerMonitor(
            lambda: dict(state),
            lambda: model_path[0],
            lambda: pill_open[0],
            lambda: busy[0],
            lambda: (opened.append(now[0]), open_event.set()),
            lambda phrase: (stopped.append(phrase), stop_event.set()),
            backend_factory=FakeBackend,
            cooldown=2.0,
            clock=lambda: now[0],
        )

        # Off: never starts backend.
        monitor.step()
        self.assertEqual(len(backends), 0)
        self.assertEqual(monitor.status()['state'], 'off')

        # Enabled without model: stays in needs_model and never opens mic.
        state['enabled'] = True
        monitor.step()
        self.assertEqual(len(backends), 0)
        self.assertEqual(monitor.status()['state'], 'needs_model')

        # Model ready: starts backend on default mic.
        model_path[0] = Path('voice-trigger-tiny')
        monitor.step()
        self.assertEqual(len(backends), 1)
        self.assertTrue(backends[0].started)
        self.assertEqual(backends[0].mic_name, '')
        self.assertEqual(monitor.status()['state'], 'listening')

        # Trigger open, then verify cooldown blocks immediate repeat.
        self.assertTrue(backends[0].on_phrase('Hey Nuvra', 0.9))
        self.assertTrue(open_event.wait(2))
        self.assertEqual(len(opened), 1)
        now[0] = 101.0
        self.assertFalse(backends[0].on_phrase('Hey Nuvra', 0.9))

        # Pill opens: after cooldown, stop phrase triggers stop with phrase.
        pill_open[0] = True
        now[0] = 103.0
        self.assertTrue(backends[0].on_phrase('Send Nuvra', 0.92))
        self.assertTrue(stop_event.wait(2))
        self.assertEqual(stopped, ['Send Nuvra'])

        # Switching microphone stops old backend and opens the selected mic.
        state['micName'] = 'Microphone (BOYA mini 2)'
        monitor.step()
        self.assertTrue(backends[0].stopped)
        self.assertEqual(len(backends), 2)
        self.assertEqual(backends[1].mic_name, 'Microphone (BOYA mini 2)')

        # Meeting active pauses and stops backend.
        busy[0] = True
        monitor.step()
        self.assertTrue(backends[1].stopped)
        self.assertEqual(monitor.status()['state'], 'paused')

        # Meeting ends: restarts backend.
        busy[0] = False
        monitor.step()
        self.assertEqual(len(backends), 3)

        # Unexpected runtime error tears down the dead backend and restarts after backoff.
        backends[2].on_error('Audio reset')
        self.assertEqual(monitor.status()['state'], 'error')
        monitor.step()  # within retry backoff: stops dead backend, stays in error
        self.assertTrue(backends[2].stopped)
        self.assertEqual(len(backends), 3)
        now[0] += voice_trigger.RETRY_BACKOFF_SECONDS + 1.0
        monitor.step()  # after backoff: starts fresh backend
        self.assertEqual(len(backends), 4)
        self.assertEqual(monitor.status()['state'], 'listening')

        # Disable releases backend.
        state['enabled'] = False
        monitor.step()
        self.assertTrue(backends[3].stopped)
        self.assertEqual(monitor.status()['state'], 'off')


class GestureTriggerLogic(unittest.TestCase):
    def test_hold_threshold_grace_separate_stop_and_cooldown(self):
        hold = gesture_trigger.GestureHoldState(hold_seconds=0.4, grace_seconds=0.15, min_confidence=0.75, cooldown_seconds=2.0)

        # Too low confidence never triggers.
        self.assertIsNone(hold.evaluate([('Victory', 0.5)], 'Victory', 'Closed_Fist', False, 10.0))
        self.assertIsNone(hold.evaluate([('Victory', 0.5)], 'Victory', 'Closed_Fist', False, 10.6))

        # Sustained hold with brief single-frame flicker triggers open.
        self.assertIsNone(hold.evaluate([('Victory', 0.9)], 'Victory', 'Closed_Fist', False, 11.0))
        self.assertIsNone(hold.evaluate([], 'Victory', 'Closed_Fist', False, 11.1))  # within 0.15s grace
        self.assertIsNone(hold.evaluate([('Victory', 0.9)], 'Victory', 'Closed_Fist', False, 11.3))
        self.assertEqual(hold.evaluate([('Victory', 0.9)], 'Victory', 'Closed_Fist', False, 11.45), 'open')

        # Cooldown blocks immediate re-trigger.
        self.assertIsNone(hold.evaluate([('Closed_Fist', 0.95)], 'Victory', 'Closed_Fist', True, 12.0))
        self.assertIsNone(hold.evaluate([('Closed_Fist', 0.95)], 'Victory', 'Closed_Fist', True, 12.6))

        # After cooldown, separate stop gesture triggers stop while pill is open.
        self.assertIsNone(hold.evaluate([('Victory', 0.95)], 'Victory', 'Closed_Fist', True, 14.0))
        self.assertIsNone(hold.evaluate([('Closed_Fist', 0.92)], 'Victory', 'Closed_Fist', True, 14.0))
        self.assertEqual(hold.evaluate([('Closed_Fist', 0.92)], 'Victory', 'Closed_Fist', True, 14.45), 'stop')

        # 'none' stop gesture disables stopping by gesture.
        self.assertIsNone(hold.evaluate([('Closed_Fist', 0.95)], 'Victory', 'none', True, 18.0))
        self.assertIsNone(hold.evaluate([('Closed_Fist', 0.95)], 'Victory', 'none', True, 18.6))

    def test_monitor_adaptive_fps_needs_model_and_clean_release(self):
        now = [50.0]
        state = {'enabled': True, 'startGesture': 'Victory', 'stopGesture': 'Closed_Fist'}
        model_path = [None]
        pill_open = [False]
        opened, stopped = [], []
        open_event, stop_event = threading.Event(), threading.Event()
        frames = [True, True, True, True, True]
        results = [
            (False, []),
            (True, [('Victory', 0.9)]),
            (True, [('Victory', 0.9)]),
            (True, [('Closed_Fist', 0.9)]),
            (True, [('Closed_Fist', 0.9)]),
        ]
        cameras, recognizers = [], []

        class FakeCamera:
            def __init__(self):
                self.opened = False
                self.closed = False
                cameras.append(self)

            def open(self):
                self.opened = True

            def read_rgb(self):
                return frames.pop(0) if frames else None

            def close(self):
                self.closed = True

        class FakeRecognizer:
            def __init__(self, path):
                self.path = path
                self.closed = False
                recognizers.append(self)

            def open(self):
                pass

            def recognize(self, _frame):
                return results.pop(0)

            def close(self):
                self.closed = True

        monitor = gesture_trigger.GestureTriggerMonitor(
            lambda: dict(state),
            lambda: model_path[0],
            lambda: pill_open[0],
            lambda: (opened.append(now[0]), open_event.set()),
            lambda: (stopped.append(now[0]), stop_event.set()),
            camera_factory=FakeCamera,
            recognizer_factory=FakeRecognizer,
            hold_state=gesture_trigger.GestureHoldState(hold_seconds=0.4, cooldown_seconds=2.0),
            clock=lambda: now[0],
        )

        # Missing model never opens camera.
        monitor.step()
        self.assertEqual(len(cameras), 0)
        self.assertEqual(monitor.status()['state'], 'needs_model')

        # Model ready: opens camera; no hand -> IDLE_INTERVAL.
        model_path[0] = Path('gesture_recognizer.task')
        self.assertEqual(monitor.step(), gesture_trigger.IDLE_INTERVAL)
        self.assertEqual(len(cameras), 1)
        self.assertEqual(monitor.status()['state'], 'watching')

        # Hand present -> ACTIVE_INTERVAL, then sustained hold triggers open.
        now[0] = 51.0
        self.assertEqual(monitor.step(), gesture_trigger.ACTIVE_INTERVAL)
        now[0] = 51.5
        self.assertEqual(monitor.step(), gesture_trigger.ACTIVE_INTERVAL)
        self.assertTrue(open_event.wait(2))
        self.assertEqual(len(opened), 1)

        # Pill open -> Closed_Fist triggers stop.
        pill_open[0] = True
        now[0] = 55.0
        monitor.step()
        now[0] = 55.5
        monitor.step()
        self.assertTrue(stop_event.wait(2))
        self.assertEqual(len(stopped), 1)

        # Disabling immediately releases camera and recognizer.
        state['enabled'] = False
        monitor.step()
        self.assertTrue(cameras[0].closed)
        self.assertTrue(recognizers[0].closed)
        self.assertEqual(monitor.status()['state'], 'off')

    def test_monitor_switches_camera_when_camera_index_changes(self):
        state = {'enabled': True, 'startGesture': 'Victory', 'stopGesture': 'Closed_Fist', 'cameraIndex': 0}
        opened_indices = []
        cameras = []

        class FakeCamera:
            def __init__(self, index=0):
                self.index = index
                self.closed = False
                opened_indices.append(index)
                cameras.append(self)

            def open(self):
                pass

            def read_rgb(self):
                return True

            def close(self):
                self.closed = True

        class FakeRecognizer:
            def __init__(self, _path):
                pass

            def open(self):
                pass

            def recognize(self, _frame):
                return False, []

            def close(self):
                pass

        monitor = gesture_trigger.GestureTriggerMonitor(
            lambda: dict(state),
            lambda: Path('gesture_recognizer.task'),
            lambda: False,
            lambda: None,
            lambda: None,
            camera_factory=FakeCamera,
            recognizer_factory=FakeRecognizer,
        )
        monitor.step()
        self.assertEqual(opened_indices, [0])
        self.assertFalse(cameras[0].closed)

        # Switching to external camera (index 1) closes camera 0 and opens camera 1.
        state['cameraIndex'] = 1
        monitor.step()
        self.assertTrue(cameras[0].closed)
        self.assertEqual(opened_indices, [0, 1])
        self.assertFalse(cameras[1].closed)
        monitor.stop()
        self.assertTrue(cameras[1].closed)


class QuickCaptureAndRoutes(unittest.TestCase):
    def test_quick_capture_open_is_idempotent_and_finish_active_passes_phrase(self):
        capture = desktop.QuickCapture()
        fake_window = MagicMock()
        fake_screen = MagicMock(x=0, y=0, width=1920, height=1080)
        with patch.object(desktop.webview, 'screens', [fake_screen]), \
                patch.object(desktop.webview, 'create_window', return_value=fake_window) as create, \
                patch.object(desktop, 'see_through'), patch.object(desktop, 'leave_keyboard_alone'), \
                patch.object(capture.paster, 'capture', return_value=None):
            capture.open()
            capture.open()  # already open: must not toggle or create a second window
        create.assert_called_once()
        self.assertTrue(capture.is_open)
        capture.ready = True
        capture.finish_active('Send Nuvra')
        fake_window.evaluate_js.assert_called_with('void window.relayQuickFinish("Send Nuvra")')
        capture.finish_active()
        fake_window.evaluate_js.assert_called_with('void window.relayQuickFinish()')

    def test_trigger_routes_enforce_csrf_and_round_trip(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(paths, 'DATA', Path(temp)):
            httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
            port = httpd.server_address[1]
            with patch.object(server, 'ORIGIN', f'http://127.0.0.1:{port}'):
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                try:
                    def call(method, path, body=None, token=server.CSRF):
                        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
                        try:
                            headers = {'Origin': server.ORIGIN, 'X-Relay-Token': token, 'Content-Type': 'application/json'}
                            conn.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=headers)
                            resp = conn.getresponse()
                            return resp.status, json.loads(resp.read())
                        finally:
                            conn.close()

                    code, initial = call('GET', '/api/triggers')
                    self.assertEqual(code, 200)
                    self.assertFalse(initial['voice']['enabled'])
                    self.assertFalse(initial['gesture']['enabled'])

                    code, _ = call('POST', '/api/triggers/voice', {'enabled': True}, token='bad')
                    self.assertEqual(code, 403)

                    code, updated = call('POST', '/api/triggers/voice', {'enabled': True, 'startPhrase': 'Hey Nuvra', 'stopPhrase': 'Done Nuvra', 'micName': 'USB Mic'})
                    self.assertEqual(code, 200)
                    self.assertTrue(updated['voice']['enabled'])
                    self.assertEqual(updated['voice']['stopPhrase'], 'Done Nuvra')
                    self.assertEqual(updated['voice']['micName'], 'USB Mic')

                    code, _ = call('POST', '/api/triggers/voice/download', {})
                    self.assertEqual(code, 400)

                    code, updated = call('POST', '/api/triggers/gesture', {'enabled': True, 'startGesture': 'Open_Palm', 'stopGesture': 'Closed_Fist'})
                    self.assertEqual(code, 200)
                    self.assertTrue(updated['gesture']['enabled'])
                    self.assertEqual(updated['gesture']['startGesture'], 'Open_Palm')

                    code, _ = call('POST', '/api/triggers/gesture/download', {})
                    self.assertEqual(code, 400)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_available_handles_loaded_modules_without_spec(self):
        """Module availability checks tolerate loaded modules whose __spec__ is None."""
        import sys
        import types
        synthetic_pa = types.ModuleType('pyaudiowpatch')
        synthetic_pa.__spec__ = None
        synthetic_fw = types.ModuleType('faster_whisper')
        synthetic_fw.__spec__ = None
        synthetic_ort = types.ModuleType('onnxruntime')
        synthetic_ort.__spec__ = None
        with patch.object(sys, 'platform', 'win32'), \
                patch.dict(sys.modules, {'pyaudiowpatch': synthetic_pa, 'faster_whisper': synthetic_fw, 'onnxruntime': synthetic_ort}):
            self.assertTrue(voice_trigger.available())
        with patch.object(sys, 'platform', 'win32'), patch.dict(sys.modules, {'pyaudiowpatch': None}):
            self.assertFalse(voice_trigger.available())
        synthetic_mp = types.ModuleType('mediapipe')
        synthetic_mp.__spec__ = None
        synthetic_cv2 = types.ModuleType('cv2')
        synthetic_cv2.__spec__ = None
        with patch.object(sys, 'platform', 'win32'), patch.dict(sys.modules, {'mediapipe': synthetic_mp, 'cv2': synthetic_cv2}):
            self.assertTrue(gesture_trigger.available())

    def test_windows_portaudio_calls_are_serialized_across_threads(self):
        """Concurrent mic enumeration and stream open/close never overlap Pa_Initialize/Pa_Terminate."""
        import sys
        import time
        import types

        overlap = []
        in_critical = {'active': False}
        guard = threading.Lock()
        entered = threading.Event()
        release = threading.Event()
        errors = []

        class FakeStream:
            def start_stream(self):
                pass
            def is_active(self):
                return True
            def stop_stream(self):
                pass
            def close(self):
                pass

        class FakePyAudio:
            def __init__(self):
                with guard:
                    if in_critical['active']:
                        overlap.append('concurrent-init')
                    in_critical['active'] = True
                if not entered.is_set():
                    entered.set()
                    release.wait(timeout=2.0)

            def get_host_api_info_by_type(self, _t):
                return {'index': 2, 'defaultInputDevice': 0}

            def get_device_count(self):
                return 1

            def get_device_info_by_index(self, _idx):
                return {'index': 0, 'hostApi': 2, 'maxInputChannels': 1, 'isLoopbackDevice': False, 'name': 'Test Mic', 'defaultSampleRate': 48000.0}

            def open(self, **_kwargs):
                return FakeStream()

            def terminate(self):
                with guard:
                    in_critical['active'] = False

        fake_pa = types.ModuleType('pyaudiowpatch')
        fake_pa.PyAudio = FakePyAudio
        fake_pa.paWASAPI = 13
        fake_pa.paFloat32 = 1
        fake_pa.paContinue = 0

        def open_stream(s):
            try:
                s.open()
            except Exception as exc:
                errors.append(exc)

        with patch.dict(sys.modules, {'pyaudiowpatch': fake_pa}):
            t1 = threading.Thread(target=voice_trigger._list_windows_microphones)
            stream = voice_trigger.WindowsMicStream('Test Mic', lambda _f: None)
            t2 = threading.Thread(target=open_stream, args=(stream,))
            try:
                t1.start()
                self.assertTrue(entered.wait(timeout=2.0))
                t2.start()
                time.sleep(0.05)
                # t2 must still be blocked on PORTAUDIO_LOCK until t1 terminates.
                self.assertTrue(t2.is_alive())
            finally:
                release.set()
                t1.join(timeout=2.0)
                t2.join(timeout=2.0)
                stream.close()
        self.assertEqual(errors, [])
        self.assertEqual(overlap, [])


if __name__ == '__main__':
    unittest.main()
