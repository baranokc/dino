# dino

**Real-time ASL sign ⇄ text translator built with classical image processing (OpenCV). No AI.**

CENG376 Digital Image Processing · Istanbul Okan University
**Student:** Süleyman Baran Okçuoğlu · 230212015

Inspired by *Unfriended: Dark Web*, where the main character builds a sign language translator to talk
with his deaf girlfriend. dino finds your hand in the webcam, translates known signs into text, plays sign
GIFs for typed sentences, and lets you record new signs. Dino, the blue dinosaur mascot, does the talking.

## Processing pipeline

| # | Step | OpenCV | |
|---|------|--------|---|
| 1 | Capture, mirror, resize | `VideoCapture`, `flip`, `resize` | ✅ |
| 2 | Region of interest | slicing | ✅ |
| 3 | Gaussian smoothing | `GaussianBlur` | ✅ |
| 4 | Contrast correction (CLAHE) | `createCLAHE` | ✅ |
| 5 | Color space YCrCb / HSV | `cvtColor` | ✅ |
| 6 | Color thresholding | `inRange` | ✅ |
| 7 | Color calibration | percentiles | ✅ |
| 8 | Background subtraction | `accumulateWeighted`, `absdiff` | ✅ |
| 9 | Mask combination | `bitwise_and` | ✅ |
| 10 | Noise cleanup | `morphologyEx`, `medianBlur` | ✅ |
| 11 | Hand contour, hull, centroid | `findContours`, `convexHull`, `moments` | ✅ |
| 12 | Finger analysis | `convexityDefects` | ✅ |
| 13 | Shape features: Fourier descriptors (DFT of the outline, lowpass), silhouette | `np.fft.fft`, `resize` | ✅ |
| 14 | Motion: hand velocity + change of shape per frame | `diff`, smoothing | ✅ |
| 15 | Static sign matching: nearest template + stable vote | distances | ✅ |
| 16 | Moving sign matching | subsequence Dynamic Time Warping | ✅ |
| 17 | Sign recording, shape normalization, GIF | `boundingRect`, `resize` | ✅ |

The **Pipeline** tab shows steps 1–11 live.

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # or: --source 1 (other camera), --source demo.mp4 (video)
```

On a Mac, `python tools/make_mac_app.py` builds `dist/dino.app` (Dino icon, double-click to start).

## Usage

1. Press **Learn background** with your hand out of the box.
2. Press **Sample color** and cover the small square with your hand (or a plain glove in **Glove** mode).
3. Works best with a plain background, even light and long sleeves.
4. **Dictionary** tab: 97 signs (61 words, A–Z, 0–9), each with how to make it. Pick one and press
   **Record a sample**; the first sample becomes its "how to do it" GIF.
   **+ Add word**: Dino tells how to sign it; unknown words are fingerspelled, with a link to an online dictionary.
5. **Teach Dino a sign** (Translate tab): pick which word a sign means, then record it.
6. **Text → sign** (Translate tab): type English and press **Sign it**; Dino shows each sign in turn.
7. **Sign → text**: record 2+ samples of a few signs. Hold a still sign (letters, numbers) still in the box,
   or make a moving one (no, Z); Dino says it and adds it to the sentence. `python tools/evaluate.py` prints the accuracy per sign.

## Project structure

```text
main.py                 entry point
dino/segmentation.py    hand segmentation pipeline
dino/camera.py          camera thread
dino/recorder.py        records a sign sample (frames, normalized masks, trajectory)
dino/features.py        Fourier descriptors, silhouette, finger count
dino/recognizer.py      nearest-template recognition of still signs + stabilizer
dino/motion.py          moving signs: velocity + shape sequences, DTW
dino/dictionary.py      sign dictionary: JSON, GIF and .npz samples in data/
dino/starter_signs.py   starter words, letters and numbers with how to make them
dino/spelling.py        text -> signs, fingerspelling for unknown words
dino/speech.py          read aloud (OS text-to-speech)
dino/ui/                interface: translate, dictionary and pipeline tabs, recording window, Dino
tools/make_mac_app.py   builds a double-clickable Mac app
tools/evaluate.py       leave-one-out accuracy and confusion table
tests/                  pytest tests (run: pytest)
```

## Limitations

- Sensitive to lighting and background; calibration and glove mode help.
- Similar-looking letters (A, S, T, M, N) cannot be told apart from a silhouette.
- Text → sign uses typed input; speech recognition would need an AI model.

## References

- D. Chai, K. N. Ngan, "Face segmentation using skin-color map in videophone applications", IEEE TCSVT, 1999.
- H. Sakoe, S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition", IEEE TASSP, 1978.
