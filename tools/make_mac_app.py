"""Builds dist/dino.app: a double-clickable Mac app with Dino as its icon.

The app is a small launcher: it runs main.py from this folder with the project's
.venv, so the code is not copied and every change is picked up on the next start.
Build it again only if you move the project folder.

    python tools/make_mac_app.py

Then drag dist/dino.app to the Dock or the Applications folder.
The first start asks for camera permission for "dino".
Errors are written to ~/Library/Logs/dino.log.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "dist" / "dino.app"

LAUNCHER = """#!/bin/bash
# Starts dino from the project folder with its virtual environment.
cd "{root}" || exit 1
exec "{python}" main.py >> "$HOME/Library/Logs/dino.log" 2>&1
"""

INFO = {
    "CFBundleName": "dino",
    "CFBundleDisplayName": "dino",
    "CFBundleIdentifier": "io.github.baranokc.dino",
    "CFBundleExecutable": "dino",
    "CFBundleIconFile": "dino",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": "0.2",
    "CFBundleVersion": "0.2",
    "LSMinimumSystemVersion": "12.0",
    "NSHighResolutionCapable": True,
    # macOS shows this text when it asks for camera permission.
    "NSCameraUsageDescription": "dino looks at your hand to translate sign language.",
}


def make_icns(target: Path) -> None:
    """Draw Dino at every icon size and pack them with macOS's iconutil."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication

    from dino.ui.mascot import mascot_pixmap

    app = QApplication.instance() or QApplication([])  # noqa: F841 (needed for drawing)

    def icon(size: int) -> QPixmap:
        # Rounded dark-blue tile (like other Mac icons) with Dino on it.
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        m = size * 0.09
        tile = QRectF(m, m, size - 2 * m, size - 2 * m)
        g = QLinearGradient(0, tile.top(), 0, tile.bottom())
        g.setColorAt(0, QColor("#12305A"))
        g.setColorAt(1, QColor("#060E1A"))
        p.setPen(QColor(0, 229, 255, 150))
        p.setBrush(g)
        p.drawRoundedRect(tile, tile.width() * 0.22, tile.width() * 0.22)
        dino = mascot_pixmap(max(32, int(size * 0.78)), "happy")
        side = tile.width() * 0.86
        p.drawPixmap(QRectF(tile.center().x() - side / 2, tile.center().y() - side / 2 + size * 0.02, side, side),
                     dino, QRectF(dino.rect()))
        p.end()
        return pm

    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "dino.iconset"
        iconset.mkdir()
        for base in (16, 32, 128, 256, 512):
            icon(base).save(str(iconset / f"icon_{base}x{base}.png"))
            icon(base * 2).save(str(iconset / f"icon_{base}x{base}@2x.png"))
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(target)], check=True)


def main() -> int:
    if sys.platform != "darwin":
        print("This script builds a macOS app. On other systems run: python main.py")
        return 1
    python = ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        print(f"No virtual environment at {python}. Create it first (see README).")
        return 1

    if APP.exists():
        shutil.rmtree(APP)
    macos = APP / "Contents" / "MacOS"
    resources = APP / "Contents" / "Resources"
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)

    launcher = macos / "dino"
    launcher.write_text(LAUNCHER.format(root=ROOT, python=python))
    launcher.chmod(0o755)
    with open(APP / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(INFO, f)
    make_icns(resources / "dino.icns")

    print(f"Built {APP}")
    print("Drag it to the Dock or the Applications folder. Double-click to start dino.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
