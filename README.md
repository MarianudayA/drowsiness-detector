# Drowsiness Detector

Watches your eyes, mouth and head for the signs of fatigue, and says which sign
tripped rather than just flashing a warning.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/drowsiness-detector.git
cd drowsiness-detector
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py face_landmarker.task
python p07_drowsiness/drowsiness_detector.py
```

Tests: `pip install pytest && pytest -q`

## About

    python p07_drowsiness/drowsiness_detector.py
    python p07_drowsiness/drowsiness_detector.py --quiet    # no beep

It calibrates itself on the first couple of seconds — sit normally with your
eyes open. Press `c` any time to redo it (after putting glasses on, or moving
the camera).

Keys:  q / ESC quit  |  c calibrate  |  s sound  |  r reset  |  d debug

Not a safety device. Fatigue detection from a webcam is a decent nudge and a
terrible guarantee.

## The interface

<img src="p07_drowsiness/output/ui.png" width="640" alt="Project 7 — Drowsiness Detector on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p07_drowsiness/drowsiness_detector.py
```

<details><summary>Options</summary>

```
usage: drowsiness_detector.py [-h] [--camera CAMERA] [--width WIDTH]
                              [--height HEIGHT] [--quiet]
                              [--microsleep MICROSLEEP] [--debug]
                              [--selftest N] [--shot PATH]

Detect drowsiness from the webcam

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --quiet               no beep while drowsy
  --microsleep MICROSLEEP
                        seconds of closed eyes that counts as a microsleep
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `drowsiness_detector.py` | Project 7 — Drowsiness Detector |
| `fatigue.py` | Turning eye and mouth measurements into a drowsiness assessment |

## License

MIT — see [LICENSE](LICENSE).
