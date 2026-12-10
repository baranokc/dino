"""Builds the main window off-screen and feeds it one processed frame."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dino.camera import FramePacket, roi_from_frame  # noqa: E402
from dino.segmentation import HandSegmenter  # noqa: E402
from dino.ui.main_window import MainWindow  # noqa: E402
from dino.ui.theme import STYLESHEET  # noqa: E402

from .test_segmentation import make_roi  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(STYLESHEET)
    return a


def make_packet():
    frame = np.full((540, 960, 3), (70, 45, 30), np.uint8)
    x, y, w, h = roi_from_frame(frame.shape)
    frame[y:y + h, x:x + w] = make_roi(h=h, w=w)
    seg = HandSegmenter()
    res = seg.process(frame[y:y + h, x:x + w])
    return FramePacket(frame, (x, y, w, h), res, seg.params, seg.params_version, False, False, 30.0)


def test_window_shows_a_frame_in_both_tabs(app, tmp_path):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    pkt = make_packet()
    assert pkt.seg.found
    for _ in range(6):  # Dino reacts only after a few stable frames
        win.on_packet(pkt)
    assert win.live_tab.dino.base_state == "listening"
    assert "background none" in win.live_tab.status.text()
    win.tabs.setCurrentWidget(win.pipeline_tab)
    win.on_packet(pkt)
    assert win.pipeline_tab.tiles[0].title.text().startswith("1 ·")
    win.close()
