"""Tests for the sign dictionary (JSON + GIF + npz samples)."""

import io

import numpy as np
import pytest
from PIL import Image

from dino.dictionary import SignDictionary, gif_bytes, slugify
from dino.recorder import SignRecorder
from dino.segmentation import HandSegmenter, SegParams

from .test_segmentation import make_roi


def make_recording(frames=12):
    seg = HandSegmenter(SegParams(use_background=False))
    rec = SignRecorder(seconds=10)
    rec.start(now=0.0)
    for i in range(frames):
        roi = np.roll(make_roi(), 3 * i, axis=1)  # the hand moves, so the frames differ
        rec.add(roi, seg.process(roi), now=i / 20)
    return rec.finish()


def test_slugs():
    assert slugify("I love you") == "i-love-you"
    assert slugify(" Thank   you! ") == "thank-you"
    assert slugify("A", "letter") == "letter-a"
    assert slugify("5", "number") == "number-5"


def test_starter_dictionary_is_not_written_until_changed(tmp_path):
    d = SignDictionary(tmp_path)
    total, recorded = d.counts()
    assert total >= 90 and recorded == 0
    assert d.get("hello").category == "word"
    assert d.get("a").category == "letter" and d.get("A").word == "A"
    assert d.get("Thank  You").word == "thank you"
    assert d.get("5").category == "number"
    assert not (tmp_path / "dictionary.json").exists()


def test_search_lists_words_then_letters_then_numbers(tmp_path):
    d = SignDictionary(tmp_path)
    cats = [s.category for s in d.search()]
    order = {"word": 0, "letter": 1, "number": 2}
    assert cats == sorted(cats, key=order.get)
    assert [s.word for s in d.search("you")] == ["I love you", "thank you", "you", "your"]
    assert len(d.search(category="letter")) == 26
    assert [s.word for s in d.search(category="number")] == [str(i) for i in range(10)]


def test_add_word_and_reload(tmp_path):
    d = SignDictionary(tmp_path)
    d.add_sign("good morning", how="Two signs: good + morning.")
    with pytest.raises(ValueError):
        d.add_sign("Good Morning")
    with pytest.raises(ValueError):
        d.add_sign("  !!  ")
    again = SignDictionary(tmp_path)
    assert again.get("good morning").how == "Two signs: good + morning."
    assert len(again) == len(d)


def test_samples_are_saved_as_gif_and_npz(tmp_path):
    d = SignDictionary(tmp_path)
    sign = d.get("hello")
    rec = make_recording()
    assert d.add_sample(sign, rec) == "01"
    assert d.add_sample(sign, rec) == "02"
    gif = d.guide_gif(sign)
    assert gif is not None and gif.name == "01.gif"
    with Image.open(gif) as im:
        assert im.format == "GIF" and im.n_frames >= 2 and im.width == 180
    data = d.load_sample(sign, "02")
    assert data["masks"].shape == rec.masks.shape
    assert data["found"].all()

    again = SignDictionary(tmp_path)
    assert again.get("hello").samples == ["01", "02"]
    d.remove_sample(sign, "01")
    assert d.guide_gif(sign).name == "02.gif"
    assert d.add_sample(sign, rec) == "03"  # ids are never reused
    d.remove_sign(sign)
    assert d.get("hello") is None and not d.sample_dir(sign).exists()


def test_gif_in_memory():
    rec = make_recording()
    data = gif_bytes(rec.frames, rec.fps)
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "GIF" and im.n_frames >= 2


def test_gif_needs_frames():
    with pytest.raises(ValueError):
        gif_bytes([], 20.0)


def test_fps_is_resampled_for_the_gif():
    frames = [np.full((100, 100, 3), i * 10, np.uint8) for i in range(20)]
    with Image.open(io.BytesIO(gif_bytes(frames, 20.0))) as im:
        assert im.n_frames == 10  # 20 fps -> every 2nd frame -> 10 fps
        assert im.info["duration"] == 100


def test_old_dictionary_file_gets_new_starter_signs(tmp_path):
    import json

    old = {"version": 1, "signs": [{"word": "no", "category": "word", "moving": True,
                                    "how": "old text", "samples": ["01", "02"]}]}
    (tmp_path / "dictionary.json").write_text(json.dumps(old))
    d = SignDictionary(tmp_path)
    assert d.get("no").samples == ["01", "02"] and d.get("no").how == "old text"
    assert d.get("mother") is not None and d.get("7") is not None


def test_deleted_starter_sign_stays_deleted(tmp_path):
    d = SignDictionary(tmp_path)
    d.remove_sign(d.get("milk"))
    assert SignDictionary(tmp_path).get("milk") is None
