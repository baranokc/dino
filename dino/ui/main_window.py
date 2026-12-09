"""Main window: header, tabs, status bar. Owns the camera worker."""

from __future__ import annotations

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMainWindow, QStatusBar, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import config
from ..camera import CameraWorker, FramePacket, list_cameras, preferred_camera
from .live_tab import LiveTab
from .mascot import mascot_pixmap
from .widgets import RootBackground, add_glow
from .pipeline_tab import PipelineTab


class MainWindow(QMainWindow):
    def __init__(self, source: int | str | None = None, start_camera: bool = True):
        super().__init__()
        self.settings = QSettings("dino", "dino")
        self.camera_names = list_cameras()
        if source is None:
            saved = self.settings.value("camera_index", type=int) if self.settings.contains("camera_index") else None
            source = preferred_camera(self.camera_names, saved)
        self.setWindowTitle(f"{config.APP_NAME} · sign language translator")
        self.resize(1360, 820)
        self.setMinimumSize(1100, 680)

        self.worker = CameraWorker(source)
        self.worker.packet_ready.connect(self.on_packet)
        self.worker.error.connect(self.on_error)

        root = RootBackground()
        root.setObjectName("root")
        lay = QVBoxLayout(root)
        lay.setContentsMargins(22, 16, 22, 8)
        lay.setSpacing(6)

        self.setWindowIcon(QIcon(mascot_pixmap(256)))

        header = QHBoxLayout()
        icon = QLabel()
        icon.setPixmap(mascot_pixmap(52))
        header.addWidget(icon)
        header.addSpacing(4)
        logo = QLabel(config.APP_NAME.upper())
        logo.setObjectName("logo")
        add_glow(logo)
        tagline = QLabel(config.APP_TAGLINE)
        tagline.setObjectName("tagline")
        self.pill = QLabel("● connecting")
        self.pill.setObjectName("statusPill")
        header.addWidget(logo)
        header.addSpacing(14)
        header.addWidget(tagline)
        header.addStretch(1)
        header.addWidget(self.pill)
        lay.addLayout(header)

        self.tabs = QTabWidget()
        self.live_tab = LiveTab(self.worker)
        self.pipeline_tab = PipelineTab(self.worker)
        self.tabs.addTab(self.live_tab, "TRANSLATE")
        self.tabs.addTab(self.pipeline_tab, "PIPELINE")
        self.live_tab.openPipeline.connect(lambda: self.tabs.setCurrentWidget(self.pipeline_tab))
        lay.addWidget(self.tabs, 1)

        self._fill_camera_box(source)
        self.live_tab.camera_box.currentIndexChanged.connect(self.on_camera_chosen)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self._show_source(source)

        if start_camera:
            # Opened from the main thread (needed for the macOS camera permission),
            # right after the window appears.
            QTimer.singleShot(0, self.worker.open_and_start)

    # ------------------------------------------------------------ cameras
    def _camera_label(self, index: int) -> str:
        if index < len(self.camera_names):
            return self.camera_names[index]
        return f"Camera {index}"

    def _fill_camera_box(self, source: int | str) -> None:
        box = self.live_tab.camera_box
        box.blockSignals(True)
        box.clear()
        if isinstance(source, int):
            count = max(len(self.camera_names), source + 1, 2)
            for i in range(count):
                box.addItem(self._camera_label(i), i)
            box.setCurrentIndex(source)
        else:
            box.addItem(f"Video · {source}", source)
            box.setEnabled(False)
        box.blockSignals(False)

    def _show_source(self, source: int | str) -> None:
        src = self._camera_label(source) if isinstance(source, int) else f"video {source}"
        self.statusBar().showMessage(f"source: {src}   ·   classical image processing only, no AI")

    def on_camera_chosen(self, row: int) -> None:
        index = self.live_tab.camera_box.itemData(row)
        if not isinstance(index, int):
            return
        self.settings.setValue("camera_index", index)
        self._show_source(index)
        self.live_tab.video.set_image(None)
        self.live_tab.video.set_placeholder("Switching camera…")
        if self.worker.switch_source(index):
            self.live_tab.dino.say(f"Switched to {self._camera_label(index)}.")

    def on_packet(self, pkt: FramePacket) -> None:
        current = self.tabs.currentWidget()
        if current is self.live_tab:
            self.live_tab.update_packet(pkt)
        elif current is self.pipeline_tab:
            self.pipeline_tab.update_packet(pkt)
        state = "hand found" if pkt.seg.found else "looking for hand"
        self.pill.setText(f"● live  ·  {pkt.fps:4.1f} fps  ·  {state}")

    def on_error(self, text: str) -> None:
        self.pill.setText("● error")
        self.live_tab.show_error(text)
        self.statusBar().showMessage(text)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.worker.stop()
        super().closeEvent(event)
