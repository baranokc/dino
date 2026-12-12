"""The sign dictionary: which words dino knows, how to make them, and the recorded samples.

On disk (inside data/):
    dictionary.json            every sign: word, category, moving or still, how to make it,
                               and the ids of its recorded samples
    signs/<slug>/<id>.gif      the sample as a GIF (shown as the "how to do it" guide)
    signs/<slug>/<id>.npz      the sample's hand masks, centroids, areas (for recognition)

Nothing is written until something changes, so the starter list stays in code.
"""

from __future__ import annotations

import io
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config
from .recorder import Recording
from .starter_signs import MOVING_LETTERS, STARTER_LETTERS, STARTER_NUMBERS, STARTER_WORDS

FILE_VERSION = 1
CATEGORY_ORDER = {"word": 0, "letter": 1, "number": 2}


@dataclass
class Sign:
    word: str
    category: str = "word"  # word | letter | number
    moving: bool = True
    how: str = ""
    samples: list[str] = field(default_factory=list)  # sample ids, oldest first

    @property
    def slug(self) -> str:
        return slugify(self.word, self.category)

    @property
    def recorded(self) -> bool:
        return bool(self.samples)


def slugify(word: str, category: str = "word") -> str:
    """'I love you' -> 'i-love-you'; letters and numbers get a prefix ('letter-a', 'number-5')."""
    s = re.sub(r"[^a-z0-9]+", "-", word.strip().lower()).strip("-")
    return s if category == "word" else f"{category}-{s}"


def clean_word(word: str) -> str:
    return " ".join(word.strip().split())


def starter_signs() -> list[Sign]:
    signs = [Sign(w, cat, moving, how) for w, cat, moving, how in STARTER_WORDS]
    signs += [Sign(ch, "letter", ch in MOVING_LETTERS, how) for ch, how in STARTER_LETTERS]
    signs += [Sign(n, "number", False, how) for n, how in STARTER_NUMBERS]
    return signs


def write_gif(target: str | Path | io.BytesIO, frames_bgr: list[np.ndarray], fps: float,
              width: int = config.GIF_WIDTH, gif_fps: float = config.GIF_FPS) -> None:
    """Save frames as a looping GIF, resized to `width` and resampled to `gif_fps`."""
    if not frames_bgr:
        raise ValueError("no frames to save")
    step = max(1, round(fps / gif_fps)) if fps > 0 else 1
    picked = frames_bgr[::step]
    h, w = picked[0].shape[:2]
    size = (width, max(1, round(h * width / w)))
    images = [Image.fromarray(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_BGR2RGB))
              for f in picked]
    images = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for im in images]
    real_fps = fps / step if fps > 0 else gif_fps
    images[0].save(target, format="GIF", save_all=True, append_images=images[1:],
                   duration=max(20, round(1000 / real_fps)), loop=0, disposal=1)


def gif_bytes(frames_bgr: list[np.ndarray], fps: float) -> bytes:
    """The GIF in memory, e.g. to preview a take before it is saved."""
    buf = io.BytesIO()
    write_gif(buf, frames_bgr, fps)
    return buf.getvalue()


class SignDictionary:
    def __init__(self, root: str | Path = config.DATA_DIR):
        self.root = Path(root)
        self.path = self.root / "dictionary.json"
        self.signs: dict[str, Sign] = {}
        self.removed: set[str] = set()  # starter signs the user deleted (not added back)
        self.version = 0  # goes up on every change, so the recognizer knows when to reload
        self.load()

    # ------------------------------------------------------------ file
    def load(self) -> None:
        signs: list[Sign] = []
        self.removed = set()
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            signs = [Sign(**entry) for entry in data.get("signs", [])]
            self.removed = set(data.get("removed", []))
        self.signs = {s.slug: s for s in signs}
        # Starter signs added in a newer version of dino appear without touching
        # the recordings that are already there.
        for sign in starter_signs():
            if sign.slug not in self.signs and sign.slug not in self.removed:
                self.signs[sign.slug] = sign

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        data = {"version": FILE_VERSION, "signs": [asdict(s) for s in self.signs.values()],
                "removed": sorted(self.removed)}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)  # never leave a half-written dictionary behind
        self.version += 1

    # ------------------------------------------------------------ lookup
    def __len__(self) -> int:
        return len(self.signs)

    def get(self, word: str) -> Sign | None:
        """Find a sign by its word. A single letter or digit finds the letter or number;
        case does not matter."""
        word = clean_word(word)
        if len(word) == 1 and word.isalpha():
            return self.signs.get(slugify(word, "letter"))
        if len(word) == 1 and word.isdigit():
            return self.signs.get(slugify(word, "number"))
        return self.signs.get(slugify(word))

    def search(self, query: str = "", category: str | None = None) -> list[Sign]:
        """Signs whose word contains `query`: words (A-Z), then letters, then numbers."""
        q = query.strip().lower()
        found = [s for s in self.signs.values()
                 if (category is None or s.category == category) and q in s.word.lower()]
        return sorted(found, key=lambda s: (CATEGORY_ORDER.get(s.category, 3), s.word.lower()))

    def counts(self) -> tuple[int, int]:
        """(number of signs, number with at least one recording)."""
        return len(self.signs), sum(s.recorded for s in self.signs.values())

    # ------------------------------------------------------------ editing
    def add_sign(self, word: str, how: str = "", moving: bool = True) -> Sign:
        word = clean_word(word)
        if not slugify(word):
            raise ValueError("The word needs at least one letter or number.")
        if self.get(word) is not None:
            raise ValueError(f'"{word}" is already in the dictionary.')
        sign = Sign(word, "word", moving, how.strip())
        self.signs[sign.slug] = sign
        self.removed.discard(sign.slug)
        self.save()
        return sign

    def remove_sign(self, sign: Sign) -> None:
        shutil.rmtree(self.sample_dir(sign), ignore_errors=True)
        self.signs.pop(sign.slug, None)
        if any(s.slug == sign.slug for s in starter_signs()):
            self.removed.add(sign.slug)
        self.save()

    def sample_dir(self, sign: Sign) -> Path:
        return self.root / "signs" / sign.slug

    def gif_path(self, sign: Sign, sample_id: str) -> Path:
        return self.sample_dir(sign) / f"{sample_id}.gif"

    def guide_gif(self, sign: Sign) -> Path | None:
        """The GIF that shows how to make the sign: its first recorded sample."""
        for sample_id in sign.samples:
            path = self.gif_path(sign, sample_id)
            if path.exists():
                return path
        return None

    def add_sample(self, sign: Sign, rec: Recording) -> str:
        """Save a recording as a new sample of `sign`. Returns the sample id."""
        folder = self.sample_dir(sign)
        folder.mkdir(parents=True, exist_ok=True)
        number = 1 + max((int(s) for s in sign.samples if s.isdigit()), default=0)
        sample_id = f"{number:02d}"
        write_gif(self.gif_path(sign, sample_id), rec.frames, rec.fps)
        np.savez_compressed(folder / f"{sample_id}.npz", masks=rec.masks, centroids=rec.centroids,
                            areas=rec.areas, found=rec.found, fps=np.float32(rec.fps))
        sign.samples.append(sample_id)
        self.save()
        return sample_id

    def remove_sample(self, sign: Sign, sample_id: str) -> None:
        for ext in (".gif", ".npz"):
            (self.sample_dir(sign) / f"{sample_id}{ext}").unlink(missing_ok=True)
        if sample_id in sign.samples:
            sign.samples.remove(sample_id)
        self.save()

    def load_sample(self, sign: Sign, sample_id: str) -> dict[str, np.ndarray]:
        with np.load(self.sample_dir(sign) / f"{sample_id}.npz") as data:
            return {k: data[k] for k in data.files}
