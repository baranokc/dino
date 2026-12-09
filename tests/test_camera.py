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
