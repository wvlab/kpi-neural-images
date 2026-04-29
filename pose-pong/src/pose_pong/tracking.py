from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_pong.config import HEIGHT, TRACK_HEIGHT, TRACK_WIDTH, WIDTH
from pose_pong.config import CAMERA_HEIGHT, CAMERA_WIDTH
from pose_pong.config import HANDS_EVERY_N_FRAMES, HANDS_IDLE_EVERY_N_FRAMES, MAX_TRACKED_HANDS


@dataclass
class Circle:
    x: float
    y: float
    visible: bool


@dataclass
class Pose:
    p1: Sequence[Circle]
    p2: Sequence[Circle]
    players: int


@dataclass
class Track:
    cap: cv2.VideoCapture
    hands: vision.HandLandmarker
    latest_rgba: np.ndarray | None
    frame_id: int
    cached_p1_hands: tuple[Circle, ...]
    cached_p2_hands: tuple[Circle, ...]
    has_hands: bool


def _model(path: str, url: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return str(p)


def open() -> Track:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    cache = Path(".cache") / "models"
    hand_path = _model(
        str(cache / "hand_landmarker.task"),
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    )
    hands_opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=hand_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_TRACKED_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    hands = vision.HandLandmarker.create_from_options(hands_opts)
    return Track(
        cap=cap,
        hands=hands,
        latest_rgba=None,
        frame_id=0,
        cached_p1_hands=(),
        cached_p2_hands=(),
        has_hands=False,
    )


def close(t: Track) -> None:
    t.hands.close()
    t.cap.release()


def read(t: Track) -> Pose | None:
    ok, frame = t.cap.read()
    if not ok:
        return None

    frame = cv2.flip(frame, 1)
    track_rgb = _prepare_frames(frame, t)

    t.frame_id += 1
    ts_ms = t.frame_id * 16
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=track_rgb)

    _update_hands(t, img, ts_ms)
    return _pose_from_cache(t)


def _prepare_frames(frame_bgr: np.ndarray, t: Track) -> np.ndarray:
    render_bgr = frame_bgr
    if render_bgr.shape[1] != WIDTH or render_bgr.shape[0] != HEIGHT:
        render_bgr = cv2.resize(render_bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    render_rgb = cv2.cvtColor(render_bgr, cv2.COLOR_BGR2RGB)
    t.latest_rgba = cv2.cvtColor(render_rgb, cv2.COLOR_RGB2RGBA)

    track_bgr = frame_bgr
    if track_bgr.shape[1] != TRACK_WIDTH or track_bgr.shape[0] != TRACK_HEIGHT:
        track_bgr = cv2.resize(track_bgr, (TRACK_WIDTH, TRACK_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(track_bgr, cv2.COLOR_BGR2RGB)


def _update_hands(t: Track, img: mp.Image, ts_ms: int) -> None:
    p1_hands: list[Circle] = []
    p2_hands: list[Circle] = []

    detect_interval = HANDS_EVERY_N_FRAMES if t.has_hands else HANDS_IDLE_EVERY_N_FRAMES
    if t.frame_id % detect_interval == 0:
        hand_res = t.hands.detect_for_video(img, ts_ms)
        if hand_res.hand_landmarks:
            for lm in hand_res.hand_landmarks:
                c = _wrist_to_circle(lm[0])
                if c.x < WIDTH / 2:
                    p1_hands.append(c)
                else:
                    p2_hands.append(c)

        t.cached_p1_hands = tuple(p1_hands)
        t.cached_p2_hands = tuple(p2_hands)
        t.has_hands = bool(t.cached_p1_hands or t.cached_p2_hands)


def _pose_from_cache(t: Track) -> Pose:
    p1 = [hide(), hide(), hide()]
    p2 = [hide(), hide(), hide()]
    for i, h in enumerate(t.cached_p1_hands[:2]):
        p1[i] = h
    for i, h in enumerate(t.cached_p2_hands[:2]):
        p2[i] = h

    active = 0
    if any(c.visible for c in p1):
        active = 1
    if any(c.visible for c in p2) and active == 1:
        active = 2

    return Pose(p1=tuple(p1), p2=tuple(p2), players=active)


def _wrist_to_circle(wrist: object) -> Circle:
    x = int(_clamp(wrist.x, 0.0, 1.0) * WIDTH)
    y = int(_clamp(wrist.y, 0.0, 1.0) * HEIGHT)
    return Circle(float(x), float(y), True)


def latest_frame(t: Track) -> np.ndarray | None:
    return t.latest_rgba


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def hide() -> Circle:
    return Circle(-1000.0, -1000.0, False)
