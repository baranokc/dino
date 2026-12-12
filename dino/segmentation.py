"""Hand segmentation with classical image processing only (no AI, no training).

Pipeline for every frame (inside the region of interest):

    1. Gaussian smoothing                 -> removes sensor noise
    2. CLAHE on the luminance channel     -> evens out uneven lighting
    3. Color space conversion             -> YCrCb (skin) or HSV (glove)
    4. Color thresholding                 -> binary mask of skin/glove pixels
    5. Background subtraction             -> removes static skin-colored objects
    6. AND of the two masks
    7. Morphological opening + closing    -> removes specks, fills holes
    8. Largest contour + convex hull      -> the hand and its outline

Every intermediate image is returned in SegResult.stages so the UI can show it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import config

CYAN_BGR = config.hex_to_bgr(config.COLOR_CYAN)
BLUE_BGR = config.hex_to_bgr(config.COLOR_BLUE)
OK_BGR = config.hex_to_bgr(config.COLOR_OK)


@dataclass(frozen=True)
class SegParams:
    """All thresholds of the segmentation pipeline. Edited live from the UI."""

    mode: str = "skin"  # "skin" (YCrCb) or "glove" (HSV)

    blur_ksize: int = 5
    use_clahe: bool = True

    # Skin range in YCrCb. Defaults follow Chai & Ngan (1999).
    cr_min: int = 133
    cr_max: int = 173
    cb_min: int = 77
    cb_max: int = 127

    # Glove range in HSV (OpenCV hue is 0..179). Defaults: a cyan glove.
    # If h_min > h_max the range wraps around 0 (useful for red gloves).
    h_min: int = 80
    h_max: int = 100
    s_min: int = 90
    s_max: int = 255
    v_min: int = 50
    v_max: int = 255

    morph_ksize: int = 5
    use_background: bool = True
    bg_threshold: int = 30

    min_area_ratio: float = config.MIN_HAND_AREA_RATIO
    max_area_ratio: float = config.MAX_HAND_AREA_RATIO


@dataclass
class SegResult:
    found: bool
    mask: np.ndarray  # clean binary mask of the hand (uint8, 0/255)
    contour: np.ndarray | None  # largest contour, ROI coordinates
    hull: np.ndarray | None  # its convex hull
    centroid: tuple[int, int] | None
    area_ratio: float  # hand area / ROI area
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def odd(n: int) -> int:
    """Kernel sizes must be odd and at least 1."""
    n = max(1, int(n))
    return n if n % 2 == 1 else n + 1


def tint_mask(mask: np.ndarray, color=CYAN_BGR) -> np.ndarray:
    """Binary mask -> BGR image with the mask drawn in the theme color."""
    out = np.zeros((*mask.shape[:2], 3), np.uint8)
    out[mask > 0] = color
    return out


def placeholder(shape: tuple[int, ...], text: str) -> np.ndarray:
    """Dark tile with a short message, for stages that are not active."""
    h, w = shape[:2]
    img = np.full((h, w, 3), (40, 22, 12), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, w / 700)
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), font, scale,
                config.hex_to_bgr(config.COLOR_MUTED), 1, cv2.LINE_AA)
    return img


def sample_box(roi_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Pixel rectangle (x, y, w, h) of the color sampling box inside the ROI."""
    h, w = roi_shape[:2]
    fx, fy, fw, fh = config.SAMPLE_RECT
    return int(fx * w), int(fy * h), max(1, int(fw * w)), max(1, int(fh * h))


def _clip(v: float) -> int:
    return int(np.clip(round(v), 0, 255))


class HandSegmenter:
    """Finds the hand inside the ROI. Holds the calibration state."""

    def __init__(self, params: SegParams | None = None):
        self.params = params or SegParams()
        # Bumped when calibration/reset changes params, so the UI can resync sliders.
        self.params_version = 0
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._background: np.ndarray | None = None  # float32 mean of empty frames
        self._bg_frames_left = 0
        self._bg_frames_seen = 0

    # ------------------------------------------------------------ parameters
    def set_params(self, **changes) -> None:
        """Change some thresholds (from sliders). Does not bump the version."""
        self.params = replace(self.params, **changes)

    def reset(self) -> None:
        self.params = SegParams(mode=self.params.mode)
        self._background = None
        self._bg_frames_left = 0
        self.params_version += 1

    # ------------------------------------------------------------ background
    @property
    def has_background(self) -> bool:
        return self._background is not None and self._bg_frames_left == 0

    @property
    def learning_background(self) -> bool:
        return self._bg_frames_left > 0

    def start_background_learning(self, frames: int = config.BACKGROUND_FRAMES) -> None:
        """Average the next `frames` frames as the empty background."""
        self._background = None
        self._bg_frames_seen = 0
        self._bg_frames_left = frames

    def _learn_background(self, blurred: np.ndarray) -> None:
        f = blurred.astype(np.float32)
        if self._background is None or self._background.shape != f.shape:
            self._background = f
            self._bg_frames_seen = 1
        else:
            # Running mean: bg = bg + (f - bg) / n
            self._bg_frames_seen += 1
            cv2.accumulateWeighted(f, self._background, 1.0 / self._bg_frames_seen)
        self._bg_frames_left -= 1

    # ------------------------------------------------------------ calibration
    def calibrate_color(self, roi_bgr: np.ndarray) -> SegParams:
        """Learn the skin/glove color from the pixels inside the sampling box.

        Uses robust percentiles (3%..97%) of the sampled channels plus a margin,
        instead of a fixed range, so the thresholds fit this person and this light.
        """
        p = self.params
        x, y, w, h = sample_box(roi_bgr.shape)
        patch = cv2.GaussianBlur(roi_bgr, (odd(p.blur_ksize),) * 2, 0)[y:y + h, x:x + w]

        if p.mode == "skin":
            ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float32)
            cr_lo, cr_hi = np.percentile(ycrcb[:, 1], [3, 97])
            cb_lo, cb_hi = np.percentile(ycrcb[:, 2], [3, 97])
            margin = 6
            self.params = replace(
                p,
                cr_min=_clip(cr_lo - margin), cr_max=_clip(cr_hi + margin),
                cb_min=_clip(cb_lo - margin), cb_max=_clip(cb_hi + margin),
            )
        else:
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
            hue = hsv[:, 0]
            # Hue is circular (0 == 180). Rotate it so the sampled color sits in
            # the middle of the scale, take percentiles, then rotate back.
            median = float(np.median(hue))
            shift = 90 - median
            rotated = (hue + shift) % 180
            h_lo, h_hi = np.percentile(rotated, [3, 97])
            margin = 6
            h_min = int(round(h_lo - margin - shift)) % 180
            h_max = int(round(h_hi + margin - shift)) % 180
            s_lo = np.percentile(hsv[:, 1], 3)
            v_lo = np.percentile(hsv[:, 2], 3)
            self.params = replace(
                p,
                h_min=h_min, h_max=h_max,
                s_min=max(40, _clip(s_lo - 35)), s_max=255,
                v_min=max(30, _clip(v_lo - 50)), v_max=255,
            )
        self.params_version += 1
        return self.params

    # ------------------------------------------------------------ main step
    def _color_mask(self, enhanced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (color-space image for display, binary color mask)."""
        p = self.params
        if p.mode == "skin":
            ycrcb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2YCrCb)
            lo = np.array([0, p.cr_min, p.cb_min], np.uint8)
            hi = np.array([255, p.cr_max, p.cb_max], np.uint8)
            return ycrcb, cv2.inRange(ycrcb, lo, hi)

        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        if p.h_min <= p.h_max:
            mask = cv2.inRange(hsv, np.array([p.h_min, p.s_min, p.v_min], np.uint8),
                               np.array([p.h_max, p.s_max, p.v_max], np.uint8))
        else:  # hue range wraps around 0
            a = cv2.inRange(hsv, np.array([p.h_min, p.s_min, p.v_min], np.uint8),
                            np.array([179, p.s_max, p.v_max], np.uint8))
            b = cv2.inRange(hsv, np.array([0, p.s_min, p.v_min], np.uint8),
                            np.array([p.h_max, p.s_max, p.v_max], np.uint8))
            mask = cv2.bitwise_or(a, b)
        return hsv, mask

    def process(self, roi_bgr: np.ndarray) -> SegResult:
        p = self.params
        stages: dict[str, np.ndarray] = {"1 · Input (ROI)": roi_bgr}

        # 1. Smoothing
        k = odd(p.blur_ksize)
        blurred = cv2.GaussianBlur(roi_bgr, (k, k), 0) if k > 1 else roi_bgr.copy()
        stages[f"2 · Gaussian blur {k}×{k}"] = blurred

        # 2. Illumination: CLAHE on the Y (luminance) channel only, so colors stay
        if p.use_clahe:
            ycc = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
            ycc[..., 0] = self._clahe.apply(ycc[..., 0])
            enhanced = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
            stages["3 · CLAHE (Y channel)"] = enhanced
        else:
            enhanced = blurred
            stages["3 · CLAHE (Y channel)"] = placeholder(roi_bgr.shape, "CLAHE off")

        # 3-4. Color space + thresholding
        space_img, color_mask = self._color_mask(enhanced)
        space_name = "YCrCb" if p.mode == "skin" else "HSV"
        stages[f"4 · Color space {space_name}"] = space_img
        stages["5 · Color threshold"] = tint_mask(color_mask)

        # 5. Background subtraction
        if self.learning_background:
            self._learn_background(blurred)
        fg_mask = None
        if p.use_background and self.has_background:
            diff = cv2.absdiff(blurred.astype(np.float32), self._background)
            diff = diff.max(axis=2).astype(np.uint8)  # strongest change over B, G, R
            _, fg_mask = cv2.threshold(diff, p.bg_threshold, 255, cv2.THRESH_BINARY)
            stages["6 · Background difference"] = tint_mask(fg_mask, BLUE_BGR)
        elif self.learning_background:
            stages["6 · Background difference"] = placeholder(roi_bgr.shape, "learning background...")
        else:
            stages["6 · Background difference"] = placeholder(roi_bgr.shape, "background not learned")

        # 6. Combine
        combined = cv2.bitwise_and(color_mask, fg_mask) if fg_mask is not None else color_mask
        stages["7 · Combined mask (AND)"] = tint_mask(combined)

        # 7. Morphology: opening removes specks, closing fills small holes
        mk = odd(p.morph_ksize)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        morph = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel)
        morph = cv2.medianBlur(morph, 5)
        stages[f"8 · Morphology open+close {mk}×{mk}"] = tint_mask(morph)

        # 8. Largest connected contour = hand
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = roi_bgr.shape[0] * roi_bgr.shape[1]
        clean = np.zeros_like(morph)
        overlay = roi_bgr.copy()
        contour = hull = centroid = None
        area_ratio = 0.0

        if contours:
            biggest = max(contours, key=cv2.contourArea)
            area_ratio = cv2.contourArea(biggest) / roi_area
            if p.min_area_ratio <= area_ratio <= p.max_area_ratio:
                contour = biggest
                hull = cv2.convexHull(contour)
                m = cv2.moments(contour)
                if m["m00"] > 0:
                    centroid = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
                cv2.drawContours(clean, [contour], -1, 255, cv2.FILLED)
                draw_hand(overlay, contour, hull, centroid)

        stages["9 · Contour + convex hull"] = overlay
        return SegResult(
            found=contour is not None,
            mask=clean,
            contour=contour,
            hull=hull,
            centroid=centroid,
            area_ratio=area_ratio,
            stages=stages,
        )


def draw_hand(img: np.ndarray, contour, hull, centroid, offset=(0, 0)) -> None:
    """Draws the hand outline (cyan), its convex hull (blue) and centroid."""
    ox, oy = offset
    if hull is not None:
        cv2.drawContours(img, [hull + (ox, oy)], -1, BLUE_BGR, 2, cv2.LINE_AA)
    if contour is not None:
        cv2.drawContours(img, [contour + (ox, oy)], -1, CYAN_BGR, 2, cv2.LINE_AA)
    if centroid is not None:
        c = (centroid[0] + ox, centroid[1] + oy)
        cv2.circle(img, c, 6, OK_BGR, -1, cv2.LINE_AA)
        cv2.circle(img, c, 11, OK_BGR, 1, cv2.LINE_AA)
