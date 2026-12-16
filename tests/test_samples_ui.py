"""Dictionary tab: the recorded samples of a sign, one by one, each can be deleted."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dino.dictionary import write_gif  # noqa: E402
from dino.ui.main_window import MainWindow  # noqa: E402
from dino.ui.theme import STYLESHEET  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(STYLESHEET)
    return a


def test_samples_are_shown_one_by_one_and_deleted(app, tmp_path, monkeypatch):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    tab = win.dictionary_tab
    sign = win.dictionary.get("happy")
    for k, sample_id in enumerate(("01", "02", "03")):
        path = win.dictionary.gif_path(sign, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_gif(path, [np.full((40, 40, 3), 60 * k + v, np.uint8) for v in (0, 30)], fps=10)
        sign.samples.append(sample_id)
    tab.refresh(select=sign)
    assert tab.samples.count() == 3 and tab.current_sample == "01"
    assert tab.gif.has_gif

    tab.samples.setCurrentRow(1)  # click the second take: it plays
    assert tab.current_sample == "02" and tab._gif_shown.endswith("02.gif")
    monkeypatch.setattr(tab, "_confirm", lambda text: "#2 " in text)
    tab.delete_sample()
    assert sign.samples == ["01", "03"]
    assert not win.dictionary.gif_path(sign, "02").exists()
    assert tab.samples.count() == 2 and tab.current_sample == "03"

    monkeypatch.setattr(tab, "_confirm", lambda text: True)
    tab.samples.setCurrentRow(0)
    tab.delete_sample()
    tab.delete_sample()
    assert sign.samples == [] and tab.samples.isHidden() and not tab.del_sample_btn.isEnabled()
    win.close()
