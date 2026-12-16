"""Dictionary tab and the "Teach Dino" recording window, built off-screen."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dino.ui.main_window import MainWindow  # noqa: E402
from dino.ui.theme import STYLESHEET  # noqa: E402

from .test_ui_smoke import make_packet  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyleSheet(STYLESHEET)
    return a


def test_dictionary_tab_lists_and_filters(app, tmp_path):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    tab = win.dictionary_tab
    assert tab.grid.count() == len(win.dictionary)
    assert "0 recorded" in tab.count.text()
    tab.search.setText("thank")
    assert tab.grid.count() == 1 and tab.current.word == "thank you"
    tab.search.setText("")
    tab._set_category("number")
    assert tab.grid.count() == 10
    tab.search.setText("")
    tab._set_category("letter")
    assert tab.grid.count() == 26
    tab.search.setText("zzz")
    assert tab.grid.count() == 0 and tab.current is None
    assert not tab.record_btn.isEnabled()
    win.close()


def test_recording_a_sample(app, tmp_path):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    sign = win.dictionary.get("hello")
    win.open_recorder(sign)
    dlg = win.record_dialog
    assert dlg is not None and dlg.state == "ready"

    dlg.start_countdown()  # no frame seen yet: Dino complains, nothing starts
    assert dlg.state == "ready"

    pkt = make_packet()
    win.on_packet(pkt)
    dlg.start_countdown()
    assert dlg.state == "countdown"
    for _ in range(3):
        dlg._tick()
    assert dlg.state == "recording"

    dlg.recorder.seconds = 0.0  # finish on the next frame instead of waiting 2 s
    win.on_packet(pkt)
    assert dlg.state == "review" and dlg.take.good
    assert dlg.save_btn.isEnabled()

    dlg.save_take()
    assert sign.samples == ["01"]
    assert win.dictionary.guide_gif(sign) is not None
    assert dlg.guide.has_gif  # the first sample became the guide
    assert "1 recorded" in win.dictionary_tab.count.text()
    assert (tmp_path / "dictionary.json").exists()

    dlg.close()
    app.processEvents()
    assert win.record_dialog is None
    win.close()


def test_bad_take_cannot_be_saved(app, tmp_path):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    win.open_recorder(win.dictionary.get("yes"))
    dlg = win.record_dialog
    pkt = make_packet()
    pkt.seg.found = False  # the hand was never seen
    win.on_packet(pkt)
    dlg.start_countdown()
    for _ in range(3):
        dlg._tick()
    dlg.recorder.seconds = 0.0
    win.on_packet(pkt)
    assert dlg.state == "review" and not dlg.take.good
    assert not dlg.save_btn.isEnabled()
    dlg.retry_btn.click()
    assert dlg.state == "ready"
    dlg.close()
    win.close()


def test_teach_dino_picks_a_word_or_adds_a_new_one(app, tmp_path):
    from dino.ui.word_picker import NEW_WORD, WordPickerDialog

    win = MainWindow(start_camera=False, data_dir=tmp_path)
    picker = WordPickerDialog(win.dictionary, win)
    picker.search.setText("hello")
    assert picker.list.currentItem().text().startswith("hello")
    picker._accept()
    assert picker.sign.word == "hello"

    picker = WordPickerDialog(win.dictionary, win)
    picker.search.setText("th")  # partial text: an existing word is chosen, not "th"
    assert picker.list.currentItem().data(0x0100) != NEW_WORD  # 0x0100 = Qt.UserRole
    picker.search.setText("good  night")  # no match: adding it is the only option
    assert picker.list.count() == 1 and picker.list.item(0).data(0x0100) == NEW_WORD
    picker._accept()
    assert picker.sign.word == "good night"
    assert win.dictionary.get("good night") is not None
    win.close()


def test_add_word_tells_how_to_sign_it(app, tmp_path):
    from dino.ui.dictionary_tab import AddWordDialog

    win = MainWindow(start_camera=False, data_dir=tmp_path)
    dlg = AddWordDialog(win.dictionary, "hello", win)
    assert "already in the dictionary" in dlg.how.text() and not dlg.add_btn.isEnabled()
    dlg.word.setText("shush")
    assert "Fingerspell it: S-H-U-S-H." in dlg.how.text() and dlg.add_btn.isEnabled()
    dlg._add(record=False)
    sign = win.dictionary.get("shush")
    assert sign is not None and sign.how.startswith("Fingerspell it")
    win.close()


def test_text_to_sign_player(app, tmp_path):
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    live = win.live_tab
    live.text_input.setText("")
    live.sign_text()
    assert live.dino_stack.currentWidget() is live.dino  # nothing to sign

    live.text_input.setText("thank you shush")
    live.sign_text()
    player = live.player
    assert live.dino_stack.currentWidget() is player
    assert len(player.steps) == 6 and player.counter.text() == "1 / 6"
    assert player.add_btn.isHidden()  # "thank you" is a known sign
    player.next()
    assert "fingerspell" in player.how.text() and not player.add_btn.isHidden()
    for _ in range(5):
        player.next()  # the last "next" finishes
    assert live.dino_stack.currentWidget() is live.dino
    win.close()


def test_player_moves_on_by_itself(app, tmp_path, monkeypatch):
    import numpy as np
    from PySide6.QtTest import QTest

    from dino.dictionary import write_gif
    from dino.ui import sign_player

    monkeypatch.setattr(sign_player, "HOLD_MS", 10)
    monkeypatch.setattr(sign_player, "NO_GIF_MS", {"letter": 30, "number": 30})
    monkeypatch.setattr(sign_player, "NO_GIF_WORD_MS", 60_000)  # only a GIF's end moves on
    win = MainWindow(start_camera=False, data_dir=tmp_path)
    you = win.dictionary.get("you")
    path = win.dictionary.gif_path(you, "01")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_gif(path, [np.full((40, 40, 3), v, np.uint8) for v in (0, 120, 240)], fps=10)
    you.samples.append("01")

    live = win.live_tab
    live.text_input.setText("you me")
    live.sign_text()
    player = live.player
    assert player.gif.has_gif and player.pos == 0
    QTest.qWait(800)  # the 3-frame GIF played once, then the next sign
    assert player.pos == 1
    QTest.qWait(100)  # the last sign stays until Done
    assert player.pos == 1 and live.dino_stack.currentWidget() is player

    live.text_input.setText("hi")  # not recorded: each letter stays a moment
    live.sign_text()
    assert player.pos == 0
    QTest.qWait(150)
    assert player.pos == 1
    win.close()


def test_live_recognition_says_the_sign_once(app, tmp_path):
    import cv2
    import numpy as np

    from dino.camera import FramePacket
    from dino.features import largest_contour
    from dino.segmentation import SegParams, SegResult
    from dino.ui.live_tab import MSG_NO_SIGNS

    from .shapes import HANDS, hand_mask
    from .test_recognizer import fake_recording

    def packet(fingers):
        mask = hand_mask(fingers) if fingers is not None else np.zeros((300, 300), np.uint8)
        c = largest_contour(mask)
        m = cv2.moments(mask, binaryImage=True)
        centroid = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])) if c is not None else None
        hull = cv2.convexHull(c) if c is not None else None
        seg = SegResult(c is not None, mask, c, hull, centroid, float((mask > 0).mean()))
        frame = np.zeros((400, 600, 3), np.uint8)
        return FramePacket(frame, (250, 50, 300, 300), seg, SegParams(), 0, False, False, 20.0)

    win = MainWindow(start_camera=False, data_dir=tmp_path)
    live = win.live_tab
    for _ in range(60):  # nothing recorded yet: Dino asks to be taught
        live.update_packet(packet(HANDS["V"]))
    assert live.dino.bubble.text == MSG_NO_SIGNS

    for word, hand in (("V", "V"), ("5", "five")):
        for k in range(2):
            win.dictionary.add_sample(win.dictionary.get(word), fake_recording(HANDS[hand], jitter=k))
    for _ in range(25):
        live.update_packet(packet(HANDS["V"]))
    assert live.guess is not None and live.guess.word == "V"
    assert live.sentence.words == ["V"]  # said once, not every frame
    for _ in range(8):
        live.update_packet(packet(None))  # hand leaves
    for _ in range(25):
        live.update_packet(packet(HANDS["five"]))
    assert live.sentence.words == ["V", "5"]
    win.close()
