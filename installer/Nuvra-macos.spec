"""Build on the target Mac architecture via scripts/build_macos.py."""
import importlib.util
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
from arabic_relay import __version__

ROOT = Path(SPECPATH).parent
HAS_MEDIAPIPE = importlib.util.find_spec('mediapipe') is not None
a = Analysis(
    [str(ROOT / 'installer/launch.py')],
    pathex=[str(ROOT / 'src')],
    datas=collect_data_files('arabic_relay', includes=['index.html', 'fonts/*', 'assets/*'])
          + collect_data_files('faster_whisper')
          + (collect_data_files('mediapipe') if HAS_MEDIAPIPE else []),
    binaries=collect_dynamic_libs('ctranslate2')
             + (collect_dynamic_libs('mediapipe') if HAS_MEDIAPIPE else []),
    hiddenimports=['webview.platforms.cocoa', 'ApplicationServices', 'Quartz', 'AVFoundation'],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Nuvra', console=False,
          argv_emulation=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name='Nuvra')
app = BUNDLE(
    coll, name='Nuvra.app', icon=str(ROOT / 'build/macos/Nuvra.icns'),
    bundle_identifier='io.github.mahmoud6901.nuvra',
    info_plist={
        'CFBundleShortVersionString': __version__,
        'CFBundleVersion': __version__,
        'LSMinimumSystemVersion': '15.0',
        'NSHighResolutionCapable': True,
        'NSMicrophoneUsageDescription': 'Nuvra records your voice to prepare and paste dictated text.',
        'NSCameraUsageDescription': 'Nuvra uses your camera locally to detect hand gestures that open or finish dictation.',
        'NSAppTransportSecurity': {'NSAllowsLocalNetworking': True},
    },
)
