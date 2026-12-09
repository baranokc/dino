"""'Pipeline' tab: every intermediate image of the segmentation, live, with sliders."""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QScrollArea,
                               QVBoxLayout, QWidget)

from ..camera import CameraWorker, FramePacket
from ..segmentation import SegParams
from .widgets import Card, LabeledSlider, StageTile

# (SegParams field, label, min, max, step)
PRE_SLIDERS = [("blur_ksize", "Blur kernel", 1, 21, 2)]
SKIN_SLIDERS = [
    ("cr_min", "Cr min", 0, 255, 1), ("cr_max", "Cr max", 0, 255, 1),
    ("cb_min", "Cb min", 0, 255, 1), ("cb_max", "Cb max", 0, 255, 1),
]
GLOVE_SLIDERS = [
    ("h_min", "H min", 0, 179, 1), ("h_max", "H max", 0, 179, 1),
    ("s_min", "S min", 0, 255, 1), ("s_max", "S max", 0, 255, 1),
    ("v_min", "V min", 0, 255, 1), ("v_max", "V max", 0, 255, 1),
]
MORPH_SLIDERS = [("morph_ksize", "Morph kernel", 1, 25, 2)]
BG_SLIDERS = [("bg_threshold", "Diff threshold", 1, 120, 1)]


class PipelineTab(QWidget):
    def __init__(self, worker: CameraWorker, parent=None):
        super().__init__(parent)
        self.worker = worker
        self._synced_version = -1
        self.sliders: dict[str, LabeledSlider] = {}
        defaults = SegParams()

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(14)

        # ---- 3x3 grid of stages
        grid_w = QWidget()
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)
        self.tiles = [StageTile() for _ in range(9)]
        for i, tile in enumerate(self.tiles):
            grid.addWidget(tile, i // 3, i % 3)
        root.addWidget(grid_w, 1)

        # ---- parameter panel
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 6, 0)
        col.setSpacing(12)

        pre = Card("Preprocessing")
        self._add_sliders(pre, PRE_SLIDERS, defaults)
        self.clahe_cb = QCheckBox("CLAHE (Y channel)")
        self.clahe_cb.setChecked(defaults.use_clahe)
        self.clahe_cb.toggled.connect(lambda v: self.worker.set_params(use_clahe=v))
        pre.body.addWidget(self.clahe_cb)
        col.addWidget(pre)

        self.skin_card = Card("Skin threshold · YCrCb")
        self._add_sliders(self.skin_card, SKIN_SLIDERS, defaults)
        col.addWidget(self.skin_card)

        self.glove_card = Card("Glove threshold · HSV")
        self._add_sliders(self.glove_card, GLOVE_SLIDERS, defaults)
        note = QLabel("If H min > H max the range wraps around 0 (red glove).")
        note.setObjectName("hint")
        note.setWordWrap(True)
        self.glove_card.body.addWidget(note)
        col.addWidget(self.glove_card)
        self.glove_card.hide()

        morph = Card("Morphology")
        self._add_sliders(morph, MORPH_SLIDERS, defaults)
        col.addWidget(morph)

        bg = Card("Background subtraction")
        self.bg_cb = QCheckBox("Enabled")
        self.bg_cb.setChecked(defaults.use_background)
        self.bg_cb.toggled.connect(lambda v: self.worker.set_params(use_background=v))
        bg.body.addWidget(self.bg_cb)
        self._add_sliders(bg, BG_SLIDERS, defaults)
        col.addWidget(bg)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(320)
        root.addWidget(scroll)

    def _add_sliders(self, card: Card, specs, defaults: SegParams) -> None:
        for field, label, lo, hi, step in specs:
            s = LabeledSlider(label, lo, hi, getattr(defaults, field), step)
            s.valueChanged.connect(lambda v, f=field: self.worker.set_params(**{f: v}))
            card.body.addWidget(s)
            self.sliders[field] = s

    def _sync_controls(self, params: SegParams) -> None:
        """Move sliders to the values set by calibration/reset."""
        for field, slider in self.sliders.items():
            slider.set_silently(getattr(params, field))
        for cb, value in ((self.clahe_cb, params.use_clahe), (self.bg_cb, params.use_background)):
            cb.blockSignals(True)
            cb.setChecked(value)
            cb.blockSignals(False)

    def update_packet(self, pkt: FramePacket) -> None:
        if pkt.params_version != self._synced_version:
            self._synced_version = pkt.params_version
            self._sync_controls(pkt.params)

        glove = pkt.params.mode == "glove"
        self.glove_card.setVisible(glove)
        self.skin_card.setVisible(not glove)

        for tile, (title, img) in zip(self.tiles, pkt.seg.stages.items()):
            tile.show_stage(title, img)
