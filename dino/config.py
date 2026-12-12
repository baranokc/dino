"""Global settings for dino. Every tunable number lives here or in SegParams."""

from pathlib import Path

APP_NAME = "dino"
APP_TAGLINE = "Sign ⇄ Text  ·  classical image processing, no AI"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Frames are resized to this width before processing (height keeps the aspect ratio).
FRAME_WIDTH = 960

# Region of interest where the hand is searched, as fractions of the frame:
# (x, y, width, height). The camera image is mirrored, so the right side of
# the screen is where a right hand naturally sits. Keeping the face outside
# this box is the simplest way to stop it from being detected as skin.
ROI_RECT = (0.56, 0.10, 0.40, 0.72)

# Small box inside the ROI used to sample the skin or glove color,
# as fractions of the ROI: (x, y, width, height).
SAMPLE_RECT = (0.38, 0.38, 0.24, 0.24)

# Number of frames averaged when learning the empty background.
BACKGROUND_FRAMES = 30

# Countdown (seconds) shown before sampling color / learning the background.
CALIBRATION_COUNTDOWN = 3

# A blob smaller than this fraction of the ROI area is not treated as a hand.
MIN_HAND_AREA_RATIO = 0.03
# A blob larger than this is not a hand either: the whole area matched the color
# (a bad color sample or a lighting change). Real hands fill at most about a third.
MAX_HAND_AREA_RATIO = 0.6

# Recording a sign for the dictionary.
RECORD_COUNTDOWN = 3  # seconds before the recording starts
RECORD_SECONDS = 2.0  # length of one sample
MIN_SEEN_RATIO = 0.6  # the hand must be found in at least this share of the frames
SHAPE_SIZE = 64  # hand masks are stored cropped and scaled to SHAPE_SIZE x SHAPE_SIZE
GIF_WIDTH = 180  # width of the GIFs made from recordings
GIF_FPS = 10

# English voice for reading sentences aloud on macOS (`say -v '?'` lists voices).
# The sentence is English (ASL glosses), so the system voice of a Turkish Mac would
# read it with the wrong accent.
MAC_VOICE = "Samantha"

# Theme colors (also used for drawing on frames, converted to BGR there).
COLOR_BG = "#060E1A"
COLOR_PANEL = "#0B1A2E"
COLOR_PANEL_2 = "#102640"
COLOR_BORDER = "#1C3B5E"
COLOR_CYAN = "#00E5FF"
COLOR_BLUE = "#2D8CFF"
COLOR_TEXT = "#E3F6FF"
COLOR_MUTED = "#6F95BA"
COLOR_OK = "#2EF2A6"
COLOR_WARN = "#FFB547"


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R) for OpenCV drawing."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)
