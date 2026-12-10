"""Choosing the right camera when an iPhone (Continuity Camera) is also connected."""

from dino.camera import preferred_camera


def test_skips_iphone_listed_first():
    assert preferred_camera(["Baran's iPhone Camera", "FaceTime HD Camera"]) == 1


def test_skips_turkish_continuity_names():
    names = ["iPhone Kamerası", "iPhone Masaüstü Görünümü Kamerası", "FaceTime HD Kamera"]
    assert preferred_camera(names) == 2


def test_saved_choice_wins_if_it_still_exists():
    assert preferred_camera(["iPhone Camera", "FaceTime HD Camera"], saved=0) == 0
    assert preferred_camera(["FaceTime HD Camera"], saved=3) == 0


def test_falls_back_to_first_camera():
    assert preferred_camera([]) == 0
    assert preferred_camera(["iPhone Camera"]) == 0


def test_system_default_beats_list_order():
    # A renamed iPhone has no "iphone" in its name; the system default is the Mac camera.
    assert preferred_camera(["Baran Kamerası", "FaceTime HD Kamera"], default=1) == 1


def test_default_that_looks_like_a_phone_is_skipped():
    assert preferred_camera(["iPhone Kamerası", "FaceTime HD Kamera"], default=0) == 1


def test_qimage_to_bgr_keeps_colors_and_size():
    from PySide6.QtGui import QColor, QImage

    from dino.camera import qimage_to_bgr

    img = QImage(7, 5, QImage.Format.Format_RGB32)  # odd width: rows are padded
    img.fill(QColor(255, 0, 0))
    bgr = qimage_to_bgr(img)
    assert bgr.shape == (5, 7, 3)
    assert tuple(bgr[2, 3]) == (0, 0, 255)


class FakeSize:
    def __init__(self, w, h):
        self.w, self.h = w, h

    def width(self):
        return self.w

    def height(self):
        return self.h


class FakeFormat:
    def __init__(self, w, h, fps):
        self.size, self.fps = FakeSize(w, h), fps

    def isNull(self):
        return False

    def resolution(self):
        return self.size

    def maxFrameRate(self):
        return self.fps


def test_best_format_prefers_720p_at_full_speed():
    from dino.camera import best_format

    formats = [FakeFormat(1920, 1080, 30), FakeFormat(1280, 720, 15), FakeFormat(1280, 720, 30),
               FakeFormat(640, 480, 30)]
    best = best_format(formats)
    assert (best.resolution().width(), best.fps) == (1280, 30)
    assert best_format([]) is None
