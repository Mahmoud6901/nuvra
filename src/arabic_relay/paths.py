"""Where the app's files live. Read `paths.DATA` at call time so tests can patch it."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = (Path.home() / 'Library/Application Support/Nuvra' if sys.platform == 'darwin'
                else Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Arabic Relay')
DATA = Path(os.environ.get('ARABIC_RELAY_DATA_DIR') or DEFAULT_DATA)
DATA.mkdir(parents=True, exist_ok=True)


def configured_folder(setting, default):
    try:
        folder = Path(setting.read_text(encoding='utf-8-sig').strip())
    except FileNotFoundError:
        return default
    if not folder.is_absolute():
        raise ValueError(f'{setting} must contain an absolute folder path')
    return folder


def models_dir():
    return configured_folder(DATA / 'models-root.txt', DATA / 'models')


def evaluation_corpus(project):
    local = project / '.local'
    return configured_folder(local / 'evaluation-corpus-root.txt', local / 'corpus')


def self_command(*args):
    """Relaunch this program in another role: the frozen exe directly, or the package in development."""
    if getattr(sys, 'frozen', False):
        return [sys.executable, *args]
    return [sys.executable, '-I', '-m', 'arabic_relay', *args]
