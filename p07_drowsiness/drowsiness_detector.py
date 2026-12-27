"""Project 7 -- Drowsiness Detector.

Watches your eyes, mouth and head for the signs of fatigue, and says which sign
tripped rather than just flashing a warning.

    python p07_drowsiness/drowsiness_detector.py
    python p07_drowsiness/drowsiness_detector.py --quiet    # no beep

It calibrates itself on the first couple of seconds -- sit normally with your
eyes open. Press `c` any time to redo it (after putting glasses on, or moving
the camera).

Keys:  q / ESC quit  |  c calibrate  |  s sound  |  r reset  |  d debug

Not a safety device. Fatigue detection from a webcam is a decent nudge and a
terrible guarantee.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fatigue import (ALERT, CRITICAL, DROWSY, TIRED, Calibrator,  # noqa: E402
                     FatigueMonitor)

from common.camera import CameraStream  # noqa: E402
from common.face import LEFT_EYE, RIGHT_EYE, FaceTracker  # noqa: E402
from common.filters import EMA  # noqa: E402
from common.hud import (AMBER, FpsMeter, GREEN, GREY, RED, WHITE, bar, lines, panel,  # noqa: E402
                        save_shot, status_bar, text)

LEVEL_COLORS = {ALERT: GREEN, TIRED: AMBER, DROWSY: RED, CRITICAL: RED}
ALARM_LEVELS = (DROWSY, CRITICAL)


def alarm() -> None:
    try:
        import winsound

        winsound.Beep(1200, 250)
    except Exception:
        pass


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Detect drowsiness from the webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    # Beeps by default: the warning matters most when your eyes are shut.
    ap.add_argument("--quiet", action="store_true", help="no beep while drowsy")
    ap.add_argument("--microsleep", type=float, default=1.1,
                    help="seconds of closed eyes that counts as a microsleep")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def draw_eyes(frame, face, closed: bool) -> None:
    colour = RED if closed else GREEN
    for eye in (LEFT_EYE, RIGHT_EYE):
        pts = np.int32([face.pts[i] for i in eye]).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, colour, 1, cv2.LINE_AA)


def main(argv=None) -> int:
    args = parse_args(argv)
    monitor = FatigueMonitor(microsleep_seconds=args.microsleep)
    calibrator = Calibrator(seconds=2.0)
    smooth_ear = EMA(alpha=0.6)
    smooth_mar = EMA(alpha=0.6)
    fps_meter = FpsMeter()
    sound = not args.quiet
    debug = args.debug
    calibrated = False
    last_alarm = 0.0
    started = time.time()

    with CameraStream(args.camera, args.width, args.height) as cam, \
            FaceTracker(max_faces=1) as tracker:
        window = "Drowsiness Detector"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1120, 630)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            now = time.time()
            fps = fps_meter.tick()

            face = tracker.process(frame)
            if face is None:
                assessment = monitor.pause(now)
                smooth_ear.reset()
                smooth_mar.reset()
            else:
                ear = smooth_ear(face.eye_aspect_ratio())
                mar = smooth_mar(face.mouth_aspect_ratio)
                pitch, yaw, _ = face.head_angles()

                if not calibrated and not calibrator.active:
                    calibrator.start(now)

                if calibrator.active:
                    # Nothing is measured until there is a baseline to measure
                    # against -- scoring these frames with guessed thresholds
                    # poisons PERCLOS before the session has begun.
                    assessment = monitor.pause(now, reason="calibrating")
                    result = calibrator.feed(ear, mar, pitch, now, yaw)
                    if result is not None:
                        monitor.recalibrate(result)
                        calibrated = True
                else:
                    assessment = monitor.update(ear, mar, pitch, now, yaw)

                tracker.draw(frame, face, GREY)
                draw_eyes(frame, face, monitor.blinks.closed)

            level = assessment.level
            colour = LEVEL_COLORS[level]

            if level in ALARM_LEVELS and sound and now - last_alarm > 1.5:
                alarm()
                last_alarm = now

            # -- banner ----------------------------------------------------
            panel(frame, 0, 0, w, 68, alpha=0.55)
            if assessment.paused:  # not measuring, so do not claim "alert"
                colour = GREY
            text(frame, "WAITING" if assessment.paused else level.upper(),
                 (16, 46), 1.1, colour, 3)
            if assessment.reasons:
                text(frame, " · ".join(assessment.reasons), (260, 44), 0.6, colour)
            if face is None:
                s = "sit in front of the camera, eyes open"
                tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)[0][0]
                text(frame, s, ((w - tw) // 2, h // 2), 0.9, WHITE)

            if calibrator.active:
                fill = calibrator.progress(now)
                bar(frame, w // 2 - 150, h // 2, 300, 18, fill, color=WHITE)
                text(frame, "calibrating - sit normally, eyes open",
                     (w // 2 - 190, h // 2 - 14), 0.7, WHITE, 2)

            # A drowsy alarm should be impossible to miss.
            if level == CRITICAL:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 14)

            # -- gauges ----------------------------------------------------
            if face is not None and calibrated:
                closed_at = monitor.calibration.closed_threshold()
                open_at = monitor.calibration.open_threshold()
                scale = max(0.45, monitor.calibration.ear_open * 1.5)

                text(frame, "eyes", (16, 96), 0.5, GREY)
                bar(frame, 90, 84, 240, 14, assessment.ear / scale,
                    color=RED if monitor.blinks.closed else GREEN)
                for threshold, tone in ((closed_at, RED), (open_at, AMBER)):
                    x = 90 + int(240 * threshold / scale)
                    cv2.line(frame, (x, 82), (x, 100), tone, 1)
                text(frame, f"{assessment.ear:.3f}", (340, 96), 0.5, GREY)

                text(frame, "mouth", (16, 124), 0.5, GREY)
                bar(frame, 90, 112, 240, 14,
                    assessment.mar / max(0.8, monitor.calibration.yawn_threshold() * 1.4),
                    color=AMBER if monitor.yawns.open else GREY)
                text(frame, f"{assessment.mar:.3f}", (340, 124), 0.5, GREY)

                text(frame, "PERCLOS", (16, 152), 0.5, GREY)
                bar(frame, 90, 140, 240, 14,
                    min(1.0, assessment.perclos / 0.3),
                    color=RED if assessment.perclos >= FatigueMonitor.PERCLOS_DROWSY
                    else (AMBER if assessment.perclos >= FatigueMonitor.PERCLOS_TIRED
                          else GREEN))
                text(frame, f"{assessment.perclos * 100:.0f}%", (340, 152), 0.5, GREY)

                lines(frame, [
                    f"blinks/min  {assessment.blink_rate:4.0f}",
                    f"yawns (2m)  {assessment.yawns:4d}",
                    f"long shuts  {monitor.blinks.long_closures:4d}",
                ], x=16, y=190, scale=0.5, line_h=22, color=GREY)

            if debug and face is not None:
                pitch, yaw, roll = face.head_angles()
                lines(frame, [
                    f"pitch {pitch:6.1f}  (base {monitor.calibration.pitch:.1f})",
                    f"yaw   {yaw:6.1f}",
                    f"roll  {roll:6.1f}",
                    f"nod   {assessment.nod_seconds:5.1f}s",
                    f"ear open  {monitor.calibration.ear_open:.3f}",
                    f"closed <  {monitor.calibration.closed_threshold():.3f}",
                    f"yawn   >  {monitor.calibration.yawn_threshold():.3f}",
                    f"window   {monitor.perclos.seconds:4.0f}s",
                ], x=w - 280, y=96, scale=0.45, line_h=18, color=GREY)

            status_bar(frame, fps, f"{time.strftime('%M:%S', time.gmtime(now - started))}"
                                   f"   c calibrate   s sound[{'on' if sound else 'off'}]"
                                   f"   r reset")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"face={'yes' if face is not None else 'no'}, "
                          f"calibrated={calibrated}, level={level}, "
                          f"ear={assessment.ear:.3f}, mar={assessment.mar:.3f}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                calibrated = False
                calibrator.start(now)
            if key == ord("s"):
                sound = not sound
            if key == ord("r"):
                monitor = FatigueMonitor(monitor.calibration,
                                         microsleep_seconds=args.microsleep)
                started = now
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    print(monitor.summary(time.time()))
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
