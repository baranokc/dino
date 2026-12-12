"""Synthetic hand masks for the recognition tests: a palm with spread fingers."""

import math

import cv2
import numpy as np

# finger angles in degrees (0 = straight up, negative = to the left)
HANDS = {
    "fist": [],
    "one": [0],
    "V": [-14, 14],
    "W": [-24, 0, 24],
    "five": [-60, -28, -8, 12, 34],
    "L": [-90, 0],
}


def hand_mask(fingers, size=300, scale=1.0, angle=0.0, shift=(0, 0), finger_len=1.0):
    """White hand on black. `angle` rotates the whole hand (degrees, clockwise)."""
    m = np.zeros((size, size), np.uint8)
    cx, cy = size // 2 + shift[0], size // 2 + 30 + shift[1]
    palm = (int(48 * scale), int(56 * scale))
    cv2.ellipse(m, (cx, cy), palm, 0, 0, 360, 255, -1)
    for a in fingers:
        r = math.radians(a)
        base = (cx + int(40 * scale * math.sin(r)), cy - int(40 * scale * math.cos(r)))
        length = 95 * scale * finger_len
        tip = (base[0] + int(length * math.sin(r)), base[1] - int(length * math.cos(r)))
        cv2.line(m, base, tip, 255, int(20 * scale))
        cv2.circle(m, tip, int(10 * scale), 255, -1)
    if angle:
        rot = cv2.getRotationMatrix2D((size / 2, size / 2), -angle, 1.0)
        m = cv2.warpAffine(m, rot, (size, size), flags=cv2.INTER_NEAREST)
    return m
