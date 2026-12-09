"""Reads text aloud with the operating system's own text-to-speech (no AI model)."""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys

from . import config

_current: subprocess.Popen | None = None


def speak(text: str) -> bool:
    """Starts speaking `text` without blocking. Returns False if no TTS is available."""
    global _current
    text = text.strip()
    if not text:
        return False
    if _current is not None and _current.poll() is None:
        _current.terminate()  # a new sentence interrupts the old one

    if sys.platform == "darwin":
        cmd = ["say", text]
        if _mac_has_voice(config.MAC_VOICE):
            cmd = ["say", "-v", config.MAC_VOICE, text]
    elif sys.platform == "win32":
        safe = text.replace("'", "''")
        cmd = ["powershell", "-NoProfile", "-Command",
               "Add-Type -AssemblyName System.Speech; "
               f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"]
    elif shutil.which("espeak"):
        cmd = ["espeak", "-v", "en", text]
    else:
        return False

    try:
        _current = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


@functools.cache
def _mac_has_voice(name: str) -> bool:
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(line.split()[0] == name for line in out.splitlines() if line.strip())
