"""Main window: header, tabs, status bar. Owns the camera worker."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMainWindow, QStatusBar, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import config
from ..camera import (CameraWorker, FramePacket, camera_id, camera_index, default_camera, list_cameras,
                      preferred_camera)
from ..dictionary import Sign, SignDictionary
from .dictionary_tab import DictionaryTab
from .live_tab import LiveTab
from .mascot import mascot_pixmap
from .pipeline_tab import PipelineTab
from .record_dialog import RecordDialog
from .widgets import RootBackground, add_glow
from .word_picker import WordPickerDialog


class MainWindow(QMainWindow):
    def __init__(self, source: int | str | None = None, start_camera: bool = True,
                 data_dir: str | Path | None = None):
        super().__init__()
        self.dictionary = SignDictionary(data_dir or config.DATA_DIR)
        self.record_dialog: RecordDialog | None = None
        self.settings = QSettings("dino", "dino")
        self.camera_names = list_cameras()
        if source is None:
            # The choice is remembered by the camera's id, not its number: numbers change
            # when an iPhone (Continuity Camera) comes and goes.
            saved = camera_index(self.settings.value("camera_id", "", type=str))
            source = preferred_camera(self.camera_names, saved, default_camera())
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
        self.live_tab = LiveTab(self.worker, self.dictionary)
        self.dictionary_tab = DictionaryTab(self.dictionary)
        self.pipeline_tab = PipelineTab(self.worker)
        self.tabs.addTab(self.live_tab, "TRANSLATE")
        self.tabs.addTab(self.dictionary_tab, "DICTIONARY")
        self.tabs.addTab(self.pipeline_tab, "PIPELINE")
        self.live_tab.openPipeline.connect(lambda: self.tabs.setCurrentWidget(self.pipeline_tab))
        self.dictionary_tab.recordRequested.connect(self.open_recorder)
        self.live_tab.teachRequested.connect(self.teach_sign)
        self.live_tab.addWordRequested.connect(self.add_word)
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
        self.settings.setValue("camera_id", camera_id(index) or "")
        self._show_source(index)
        self.live_tab.video.set_image(None)
        self.live_tab.video.set_placeholder("Switching camera…")
        if self.worker.switch_source(index):
            self.live_tab.dino.say(f"Switched to {self._camera_label(index)}.")

    # ------------------------------------------------------------ recording
    def open_recorder(self, sign: Sign) -> None:
        """Open the "Teach Dino" window for `sign`; camera frames go there while it is open."""
        if self.record_dialog is not None:
            self.record_dialog.raise_()
            return
        dlg = RecordDialog(self.dictionary, sign, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.saved.connect(self.dictionary_tab.on_saved)
        dlg.finished.connect(self._recorder_closed)
        self.record_dialog = dlg
        dlg.open()

    def teach_sign(self) -> None:
        """Teach Dino: pick which sign it is, then record it."""
        picker = WordPickerDialog(self.dictionary, self)
        if picker.exec() and picker.sign is not None:
            self.dictionary_tab.refresh(select=picker.sign)
            self.open_recorder(picker.sign)

    def add_word(self, word: str) -> None:
        """From the text -> sign player: add an unknown word in the Dictionary tab."""
        self.tabs.setCurrentWidget(self.dictionary_tab)
        self.dictionary_tab.add_word(word)

    def _recorder_closed(self) -> None:
        self.record_dialog = None

    def on_packet(self, pkt: FramePacket) -> None:
        current = self.tabs.currentWidget()
        if self.record_dialog is not None:
            self.record_dialog.update_packet(pkt)
        elif current is self.live_tab:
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
