from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (5, 5, 5)
SEED = 7

CAT_TIMES = (0.04, 0.96)
BLINK_AT = (0.18, 0.62)
MEOW_AT = (0.12, 0.47, 0.82)
MEOW_SPAN = 0.075
MEOW_LEAD = 0.02

HEAD_CENTRE = np.array([0.0, 1.56, 0.18])
HEAD_RADII = np.array([1.62, 1.26, 1.24])
EYE_X, EYE_Y, EYE_R = 0.63, 1.53, 0.25
NOSE_Y, NOSE_R = 1.13, (0.16, 0.095, 0.075)
MOUTH_Y, MOUTH_R = 0.88, (0.0, 0.0)

TURN_ANGLE = 6.0
CAMERA_TILT = 4.5
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.15

SUN_SHADOW = 0.10
SUN_DRIFT = 0.30
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.24
GROW_GLOW = 0.85

PETAL_COUNT = 190
FALLING_PETALS = 30
PETAL_SIZE = (0.17, 0.30)
VORTEX_TURNS = 1.6
VORTEX_ARMS = 3
VORTEX_FLIGHT = 0.52

CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.58
BRIGHTNESS = 1.55
OUTLINE = 0.56
OCCLUSION = 0.54
TRANSLUCENCY = 0.18
PIXEL_SNAP = 36.0

FUR_WHITE, FUR_SHADE = (254, 252, 250), (222, 212, 214)
FUR_EDGE = (168, 152, 154)
INNER_EAR, BLUSH = (244, 162, 182), (250, 210, 218)
NOSE_PINK, NOSE_DARK = (242, 126, 154), (206, 102, 128)
MOUTH_DARK, MOUTH_RIM, TONGUE = (168, 152, 154), (168, 152, 154), (222, 212, 214)
IRIS_TOP, IRIS_LOW, IRIS_GLOW, IRIS_RIM, PUPIL = (24, 78, 198), (82, 158, 248), (124, 190, 255), (26, 46, 104), (12, 24, 62)
WHISKER_COLOR = (254, 252, 250)

PETAL_PINK, PETAL_DEEP, PETAL_PALE = (255, 176, 196), (220, 90, 130), (255, 236, 240)
PETAL_BASE = (255, 214, 222)
SUN_COLOR, SHADE_COLOR = (254, 252, 250), (228, 218, 220)
DUST_COLOR = (170, 215, 255)
RAY_COLOR, GLOW_COLOR = (140, 200, 255), (190, 225, 255)
MEOW_COLOR, HEART_COLOR = (255, 255, 255), (255, 150, 176)

USERNAME = "Satianpong-Ded.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_NAME = (240, 230, 220)
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


EMPTY_M, FUR_M, EYE_M, SKIN_M, WHISKER_M, PETAL_M = range(6)
PART_BODY, PART_HEAD, PART_EAR, PART_TAIL, PART_EYE, PART_MOUTH = range(6)
TOKENS = (
    (" ", " ", " "),
    (".;", "purr", "meow~"),
    ("o", "@o", "@@"),
    ("*", "o~", "<3"),
    ("-", "~-", "--"),
    ("~", "petal", "petal"),
)


TAU = math.tau
VISIBILITY_VIEWS = 20
INTRO_VIEWS = 30
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.14, 0.40, 0.91]) / np.linalg.norm([-0.14, 0.40, 0.91])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def head_surface(x, y):
    c, r = HEAD_CENTRE, HEAD_RADII
    inside = 1.0 - ((x - c[0]) / r[0]) ** 2 - ((y - c[1]) / r[1]) ** 2
    z = c[2] + r[2] * np.sqrt(np.clip(inside, 0.0, None))
    nrm = np.stack([(x - c[0]) / r[0] ** 2, (y - c[1]) / r[1] ** 2, (z - c[2]) / r[2] ** 2], axis=-1)
    return z, normalize(nrm)


def meow_window(loop: float) -> float:
    best = 0.0
    for c in MEOW_AT:
        u = ((loop - c + 0.5) % 1.0 - 0.5 + MEOW_LEAD) / MEOW_SPAN
        if 0.0 <= u <= 1.0:
            best = max(best, math.sin(math.pi * u) ** 2)
    return best


def bump(loop: float, centre: float, width: float) -> float:
    d = (loop - centre + 0.5) % 1.0 - 0.5
    return math.exp(-(d / width) ** 2)


class Cat:
    """Fluffy white pixel-style cat matching the dark-background sticker reference."""

    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        self.chunks: list[tuple[np.ndarray, ...]] = []
        self._build()
        fields = (np.concatenate(f) for f in zip(*self.chunks))
        self.local, self.nrm, self.color, self.material, self.part, self.tail_t, self.side, self.opening = fields
        self.nrm_open = self.nrm
        self.item = np.zeros(len(self.local), np.int8)
        lo, hi = self.local[:, 1].min(), self.local[:, 1].max()
        self.arrive = ((self.local[:, 1] - lo) / (hi - lo)).astype(np.float32)
        self.head_w = np.isin(self.part, (PART_HEAD, PART_EAR, PART_EYE, PART_MOUTH))

    def _add(self, pos, nrm, color, material, part, tail=0.0, side=0.0, opening=None):
        pos = np.asarray(pos, np.float32).reshape(-1, 3)
        n = len(pos)
        nrm = normalize(np.asarray(nrm, np.float32).reshape(-1, 3))
        color = np.broadcast_to(np.asarray(color, np.float32).reshape(-1, 3), (n, 3))
        opening = np.zeros((n, 3), np.float32) if opening is None else np.asarray(opening, np.float32)
        self.chunks.append((pos, nrm, color, np.full(n, material, np.int8), np.full(n, part, np.int8),
                            np.broadcast_to(np.asarray(tail, np.float32).ravel(), n).copy(),
                            np.full(n, side, np.float32), opening))

    def _fib(self, n: int) -> np.ndarray:
        i = np.arange(n) + 0.5
        phi, theta = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
        unit = np.stack([np.sin(phi) * np.cos(theta), np.cos(phi), np.sin(phi) * np.sin(theta)], axis=1)
        return normalize(unit + self.rng.normal(0, 0.36 * math.sqrt(4 * math.pi / n), (n, 3)))

    def _blob(self, centre, radii, density=1.55, fuzz=0.025, tuft=0.0, tuft_len=(0.05, 0.16), droop=0.42):
        centre, radii = np.array(centre, float), np.array(radii, float)
        q = 1.6075
        area = 4 * math.pi * (((radii[0] * radii[1]) ** q + (radii[0] * radii[2]) ** q
                               + (radii[1] * radii[2]) ** q) / 3) ** (1 / q)
        n = max(40, int(area / (0.58 * self.spacing) ** 2 * density))
        unit = self._fib(n)
        nrm = normalize(unit / radii)
        pos = centre + unit * radii * (1 + self.rng.normal(0, fuzz, (n, 1)))
        lift = np.zeros(n)
        if tuft:
            extra = self.rng.uniform(*tuft_len, n) * (self.rng.random(n) < tuft)
            pos = pos + nrm * extra[:, None] + np.array([0.0, -droop, 0.0]) * extra[:, None]
            lift = extra / tuft_len[1]
        return pos, nrm, lift

    def _blocked(self, pos: np.ndarray) -> np.ndarray:
        x, y, z = pos.T
        hit = np.zeros(len(pos), bool)
        for sx in (-1, 1):
            hit |= (x - sx * EYE_X) ** 2 + (y - EYE_Y) ** 2 < (EYE_R * 1.12) ** 2
        hit |= (x / (NOSE_R[0] * 1.30)) ** 2 + ((y - NOSE_Y) / (NOSE_R[1] * 1.30)) ** 2 < 1
        return hit & (z > 0.35)

    def _fur(self, pos: np.ndarray, nrm: np.ndarray | None = None, lift=0.0, edge_amt: float = 0.34) -> np.ndarray:
        x, y, z = pos.T
        shade_t = smoothstep(-1.2, -3.5, y) * 0.28
        color = mix(rgb(FUR_WHITE), rgb(FUR_SHADE), shade_t)
        if nrm is not None and edge_amt > 0.0:
            nrm_flat = normalize(np.asarray(nrm, np.float32).reshape(-1, 3))
            rim = 1.0 - smoothstep(0.24, 0.82, np.clip(nrm_flat[:, 2], 0.0, 1.0))
            color = mix(color, rgb(FUR_EDGE), edge_amt * rim)
        for sx in (-1, 1):
            d2 = ((x - sx * 1.06) / 0.42) ** 2 + ((y - 1.24) / 0.22) ** 2
            color = mix(color, rgb(BLUSH), 0.10 * np.exp(-d2) * (z > 0.55))
        lift_arr = np.broadcast_to(np.asarray(lift, np.float32), (len(x),))
        return np.clip(color * (1.0 + 0.02 * lift_arr)[:, None], 0, 255)

    def _fur_blob(self, centre, radii, part=PART_BODY, edge_amt=0.34, **kw):
        pos, nrm, lift = self._blob(centre, radii, **kw)
        ok = ~self._blocked(pos)
        pos, nrm, lift = pos[ok], nrm[ok], lift[ok]
        self._add(pos, nrm, self._fur(pos, nrm, lift, edge_amt), FUR_M, part)

    def _fur_tube(self, path, radius, part=PART_BODY, tail=False, fuzz=0.03, edge_amt=0.44):
        pos, nrm = tube(path, radius, 0.58 * self.spacing)
        n, m = pos.shape[:2]
        pos = pos + nrm * self.rng.normal(0, fuzz, (n, m, 1))
        t = (np.linspace(0, 1, n)[:, None] * np.ones((1, m))) if tail else 0.0
        flat = pos.reshape(-1, 3)
        flat_nrm = normalize(nrm.reshape(-1, 3))
        self._add(flat, flat_nrm, self._fur(flat, flat_nrm, 0.0, edge_amt), FUR_M, part, tail=t)

    def _ear(self, side: int) -> None:
        ns, na = max(10, int(1.4 * 1.2 / self.spacing)), max(16, int(1.4 * TAU * 0.58 / self.spacing))
        s = np.linspace(0, 1, ns)[:, None]
        a = np.linspace(0, TAU, na, endpoint=False)[None]
        w, d = 0.55 * (1 - s) ** 0.92 + 0.012, 0.21 * (1 - s) ** 0.65 + 0.032
        x, y, z = np.broadcast_arrays(w * np.cos(a), 1.12 * s + 0 * a, d * np.sin(a))
        th, al = -side * 0.20, 0.14
        x, y = x * math.cos(th) - y * math.sin(th), x * math.sin(th) + y * math.cos(th)
        y, z = y * math.cos(al) - z * math.sin(al), y * math.sin(al) + z * math.cos(al)
        grid = np.stack([x + side * 0.90, y + 2.42, z + 0.08], axis=-1)
        pos = grid.reshape(-1, 3)
        nrm = sheet_normals(grid)
        front = np.clip(np.broadcast_to(np.sin(a), s.shape[:1] + a.shape[1:]), 0, 1).ravel() * np.ones(len(pos))
        s_flat = np.broadcast_to(s, (ns, na)).ravel()
        inner = front * smoothstep(0.12, 0.30, s_flat) * (1 - smoothstep(0.58, 0.85, s_flat))
        ear_pink = mix(rgb(INNER_EAR), rgb(NOSE_DARK), 0.32 * (1.0 - smoothstep(0.25, 0.72, s_flat)))
        color = mix(self._fur(pos, nrm, 0.0, 0.55), ear_pink, 0.98 * inner)
        self._add(pos, nrm, color, FUR_M, PART_EAR, side=side)

    def _eye(self, side: int) -> None:
        n = max(14, int(2 * EYE_R * 1.3 / (0.5 * self.spacing)))
        g = np.linspace(-EYE_R, EYE_R, n)
        dx, dy = np.meshgrid(g, g)
        inside = (dx / (EYE_R * 1.20)) ** 2 + (dy / (EYE_R * 0.64)) ** 2 <= 1.0
        dx, dy = dx[inside], dy[inside]
        x, y = side * EYE_X + dx, EYE_Y + dy
        z, nrm = head_surface(x, y)
        r = np.hypot(dx / (EYE_R * 1.20), dy / (EYE_R * 0.64))
        color = mix(rgb(IRIS_TOP), rgb(IRIS_LOW), 0.5 + 0.5 * (dy / EYE_R))
        color = mix(color, rgb(IRIS_RIM), smoothstep(0.74, 0.98, r))
        color = mix(color, rgb(PUPIL), smoothstep(0.52, 0.36, r))
        color = mix(color, rgb((255, 255, 255)), smoothstep(0.30, 0.15, np.hypot(dx / EYE_R + 0.22, dy / EYE_R - 0.12)))
        opening = np.zeros((len(x), 3))
        opening[:, 1] = -dy * 0.92
        self._add(np.stack([x, y, z + 0.03], 1), nrm, color, EYE_M, PART_EYE, side=side, opening=opening)

    def _mouth(self) -> None:
        return

    def _face(self) -> None:
        for side in (-1, 1):
            self._eye(side)
        self._mouth()
        zn, _ = head_surface(np.array([0.0]), np.array([NOSE_Y]))
        pos, nrm, _ = self._blob((0.0, NOSE_Y, zn[0] + 0.02), NOSE_R, density=1.55)
        color = mix(rgb(NOSE_PINK), rgb(NOSE_DARK), smoothstep(NOSE_Y + 0.05, NOSE_Y - 0.08, pos[:, 1]))
        self._add(pos, nrm, color, SKIN_M, PART_HEAD)

    def _build(self) -> None:
        self._fur_blob((0.0, -1.25, -0.05), (1.20, 1.66, 0.96), tuft=0.28, tuft_len=(0.06, 0.16), droop=0.46, edge_amt=0.38)
        self._fur_blob((0.0, -2.76, 0.02), (1.24, 0.72, 0.98), tuft=0.20, tuft_len=(0.04, 0.12), edge_amt=0.45)
        self._fur_blob((0.0, -0.45, 0.30), (1.16, 0.74, 0.76), tuft=0.36, tuft_len=(0.06, 0.18), droop=0.52, edge_amt=0.28)
        self._fur_blob(HEAD_CENTRE, HEAD_RADII, part=PART_HEAD, tuft=0.22, tuft_len=(0.04, 0.14), droop=0.36, edge_amt=0.34)
        for s in (-1, 1):
            self._fur_blob((s * 1.26, 1.16, 0.12), (0.64, 0.60, 0.80), part=PART_HEAD, tuft=0.45, tuft_len=(0.07, 0.19), droop=0.52, edge_amt=0.44)
            self._ear(s)
            leg = bezier([(s * 0.54, -0.52, 0.60), (s * 0.57, -1.42, 0.88), (s * 0.57, -2.32, 1.02), (s * 0.57, -3.16, 1.12)], 36)
            self._fur_tube(leg, (0.39, 0.40, 0.42, 0.44), fuzz=0.03, edge_amt=0.48)
            pos, nrm, lift = self._blob((s * 0.57, -3.20, 1.18), (0.52, 0.34, 0.58), tuft=0.14, tuft_len=(0.03, 0.09))
            self._add(pos, nrm, self._fur(pos, nrm, lift, 0.58), FUR_M, PART_BODY)
        tail = bezier([(-0.98, -2.98, 0.10), (-2.44, -3.28, 0.25), (-2.28, -3.58, 0.78), (-1.16, -3.48, 0.98)], 64)
        self._fur_tube(tail, (0.38, 0.48, 0.50, 0.38), part=PART_TAIL, tail=True, fuzz=0.05, edge_amt=0.56)
        self._face()

    def positions(self, t: float, phase: float, chosen: np.ndarray):
        grow = float(smoothstep(CAT_TIMES[0], CAT_TIMES[1], t)) if t < 1 else 1.0
        ids = chosen
        if t < 1:
            ids = ids[self.arrive[ids] <= 1.25 * grow]
        part, side = self.part[ids], self.side[ids]
        loop = (phase / TAU) % 1.0 if t >= 1 else 0.5
        asleep = 1.0 - float(smoothstep(0.78, 0.98, t)) if t < 1 else 0.0
        blink = max(bump(loop, c, 0.010) for c in BLINK_AT) if t >= 1 else 0.0
        closure = np.zeros(len(ids), np.float32)
        closure[part == PART_EYE] = max(asleep, min(1.0, blink))
        pos = self.local[ids] + self.opening[ids] * closure[:, None]

        breath = math.sin(3 * phase)
        head = self.head_w[ids]
        pos[:, 1] += 0.025 * breath * head
        pos[:, 0] *= 1 + 0.008 * breath * (part == PART_BODY)
        if t >= 1:
            for sd, c in ((-1, 0.30), (1, 0.74)):
                ang = 0.12 * bump(loop, c, 0.012) * sd
                pick = (part == PART_EAR) & (side == sd)
                px, py = sd * 0.90, 2.42
                dx, dy = pos[pick, 0] - px, pos[pick, 1] - py
                pos[pick, 0] = px + dx * math.cos(ang) - dy * math.sin(ang)
                pos[pick, 1] = py + dx * math.sin(ang) + dy * math.cos(ang)
        roll = 0.025 * math.sin(2 * phase)
        dx, dy = pos[:, 0], pos[:, 1] - 0.3
        pos[:, 0] = np.where(head, dx * math.cos(roll) - dy * math.sin(roll), dx)
        pos[:, 1] = np.where(head, 0.3 + dx * math.sin(roll) + dy * math.cos(roll), pos[:, 1])
        tt = self.tail_t[ids]
        pos[:, 0] -= 0.08 * np.sin(2 * phase - 2.0 * tt) * tt ** 1.3

        fresh = np.zeros(len(ids), np.float32)
        if t < 1:
            edge = np.exp(-(1.25 * grow - self.arrive[ids]) / 0.07) * float(smoothstep(1.0, 0.8, grow))
            fresh = (GROW_GLOW * edge).astype(np.float32)
        return ids, pos.astype(np.float32), closure[:, None], fresh, grow


class Petals:
    ROWS, COLS = 13, 10

    def __init__(self):
        rng = np.random.default_rng(SEED + 3)
        n = PETAL_COUNT
        s, u = np.linspace(0, 1, self.ROWS)[:, None], np.linspace(-1, 1, self.COLS)[None]
        width = 0.40 * np.sin(math.pi * (0.10 + 0.82 * s)) ** 0.7
        grid = surface_grid(width * u, 0.16 * u ** 2 + 0.22 * (s - 0.5) ** 2, s - 0.5)
        self.shape = grid.reshape(-1, 3).astype(np.float32)
        self.normal = sheet_normals(grid).reshape(-1, 3).astype(np.float32)
        tone = mix(rgb(PETAL_BASE), rgb(PETAL_PINK), smoothstep(0.0, 0.35, s) * np.ones_like(u))
        tone = mix(tone, rgb(PETAL_PALE), 0.7 * np.abs(u) ** 2 * np.ones_like(s)).reshape(-1, 3)
        self.color = (tone[None] * rng.uniform(0.82, 1.05, (n, 1, 1))).reshape(-1, 3).astype(np.float32)
        self.size = rng.uniform(*PETAL_SIZE, n)
        self.axis = normalize(rng.normal(0, 1, (n, 3)))
        self.angle, self.drift = rng.uniform(0, TAU, (2, n))
        self.spin = rng.integers(2, 5, n)
        self.launch = np.linspace(0.0, 1.0 - VORTEX_FLIGHT, n)[rng.permutation(n)]
        self.around = TAU * (np.arange(n) % VORTEX_ARMS) / VORTEX_ARMS + rng.normal(0, 0.16, n)
        self.spread = rng.uniform(0.92, 1.14, n)
        self.start = (np.arange(n) * 0.618) % 1.0
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        self.home = side * rng.uniform(0.2, 1.0, n) ** 0.6 * VIEW_WIDTH * 0.52
        self.depth = np.where(np.arange(n) % 4 == 0, 2.7, -3.2)

    def points(self, t: float, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = PETAL_COUNT if t < 1 else FALLING_PETALS
        pick = np.arange(count)
        fall = (self.start[:count] + phase / TAU) % 1.0
        x = self.home[:count] + 0.40 * np.sin(phase + self.drift[:count]) + 0.14 * np.sin(3 * phase + self.drift[:count])
        pos = np.stack([x, 5.7 - 11.6 * fall, self.depth[:count]], axis=1)
        size = self.size[:count] * smoothstep(0.0, 0.03, fall) * smoothstep(1.0, 0.97, fall)
        angle = self.angle[:count] + self.spin[:count] * phase
        if t < 1:
            p = np.clip((t - self.launch) / VORTEX_FLIGHT, 0.0, 1.0)
            orbit = self.around + TAU * VORTEX_TURNS * p ** 0.85
            radius = self.spread * (1.30 + 2.30 * p ** 0.75)
            tilt, height, toward = math.radians(CAMERA_TILT), -5.4 + 11.6 * p ** 1.15, radius * np.cos(orbit)
            swirl = np.stack([radius * np.sin(orbit), height * math.cos(tilt) - toward * math.sin(tilt),
                              height * math.sin(tilt) + toward * math.cos(tilt)], axis=1)
            settle = smoothstep(0.50, 1.0, t) * (pick < FALLING_PETALS)
            pos = mix(swirl, pos, settle)
            size = size * settle + self.size * smoothstep(0.0, 0.08, p) * smoothstep(1.0, 0.94, p) * (1 - settle)
            size = size * np.where(pick < FALLING_PETALS, smoothstep(0.15, 0.9, np.abs(2 * settle - 1)), 1.0)
            angle = angle + 5.0 * p
        size = size * (1.0 - smoothstep(0.2, -0.5, pos[:, 0]) * smoothstep(-4.0, -4.7, pos[:, 1]))
        pick = np.flatnonzero(size > 0.01)
        axis, c, s = self.axis[pick], np.cos(angle[pick])[:, None, None], np.sin(angle[pick])[:, None, None]
        zero = np.zeros(len(pick))
        cross = np.array([[zero, -axis[:, 2], axis[:, 1]], [axis[:, 2], zero, -axis[:, 0]],
                          [-axis[:, 1], axis[:, 0], zero]]).transpose(2, 0, 1)
        spin = np.eye(3) * c + cross * s + axis[:, :, None] * axis[:, None, :] * (1 - c)
        world = (self.shape @ spin.transpose(0, 2, 1)) * size[pick][:, None, None] + pos[pick][:, None]
        normal = self.normal @ spin.transpose(0, 2, 1)
        ids = (pick[:, None] * len(self.shape) + np.arange(len(self.shape))).ravel()
        return ids, world.reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32)


class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        self.bouquet = Cat(0.97 * cell_w / self.focal * CAMERA_DISTANCE)
        self.petals = Petals()
        self.fixed = len(self.bouquet.item)
        self.color = np.concatenate([self.bouquet.color, self.petals.color])
        self.material = np.concatenate([self.bouquet.material, np.full(len(self.petals.color), PETAL_M, np.int8)])
        turns = np.linspace(0, TAU, VISIBILITY_VIEWS, endpoint=False)
        self.visible = self._find_visible([(1.0, phase) for phase in turns], 0.12)
        moments = np.linspace(0.04, 1.0, INTRO_VIEWS)
        self.forming = self._find_visible([(t, TAU * (t - 1.0) * INTRO_SECONDS / LOOP_SECONDS) for t in moments], 0.22)

    def _find_visible(self, moments: list[tuple[float, float]], slack: float) -> np.ndarray:
        seen = np.zeros(self.fixed, bool)
        for t, phase in moments:
            ids, pos, *_ = self.bouquet.positions(t, phase, np.arange(self.fixed))
            cell, depth, inside = self._cells(pos @ self.view(phase))
            near = self._nearest(cell[inside], depth[inside])
            seen[ids[inside & (depth <= near[cell] + slack)]] = True
        return np.flatnonzero(seen)

    def _cells(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, depth = self.project(pos)
        col, row = np.floor(x / self.cell_w).astype(np.int64), np.floor(y / self.cell_h).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return np.where(inside, row * self.cols + col, 0), depth, inside

    def _nearest(self, cell: np.ndarray, depth: np.ndarray) -> np.ndarray:
        near = np.full(self.rows * self.cols, np.inf, np.float32)
        np.minimum.at(near, cell, depth)
        return near

    def view(self, phase: float) -> np.ndarray:
        yaw, tilt = math.radians(TURN_ANGLE) * math.sin(phase), math.radians(CAMERA_TILT)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        pitch = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        return (pitch @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)

    def project(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[..., 2]
        scale = self.focal / depth
        return self.cx + scale * pos[..., 0], self.cy - scale * (pos[..., 1] - CENTER_HEIGHT), depth

    def render(self, phase: float, t: float):
        bouquet, turn = self.bouquet, self.view(phase)
        ids, pos, opened, fresh, bloom = bouquet.positions(t, phase, self.visible if t >= 1 else self.forming)
        loose_ids, loose_pos, loose_nrm = self.petals.points(t, phase)
        solid = len(ids)
        pos = np.concatenate([pos @ turn, loose_pos])
        ids = np.concatenate([ids, self.fixed + loose_ids])
        fresh = np.concatenate([fresh, np.full(len(loose_ids), 0.14 * (1.0 - smoothstep(0.6, 1.0, t)))])
        cell, depth, inside = self._cells(pos)
        total = self.rows * self.cols
        near = self._nearest(cell[inside], depth[inside])
        front = np.flatnonzero(inside & (depth <= near[cell] + 0.045))
        edge = np.searchsorted(front, solid)
        held, loose = front[:edge], front[edge:] - solid
        ids, pos, cell, depth, fresh = ids[front], pos[front], cell[front], depth[front], fresh[front]
        own = ids[:edge]
        nrm = (bouquet.nrm[own] + (bouquet.nrm_open[own] - bouquet.nrm[own]) * opened[held]) @ turn
        shade = self._shade(ids, pos, normalize(np.concatenate([nrm, loose_nrm[loose]])), phase)
        shade = shade + rgb(GLOW_COLOR) * fresh[:, None]
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        material = np.zeros(total, np.int64)
        first = depth == near[cell]
        material[cell[first]] = self.material[ids[first]]
        shape = (self.rows, self.cols)
        near = near.reshape(shape)
        color = color.reshape(*shape, 3) * self._contact(near, material.reshape(shape) == PETAL_M)[..., None] * BRIGHTNESS
        color *= 0.55 + 0.45 * smoothstep(0.0, 0.7, t)
        if PIXEL_SNAP > 0:
            color = np.round(color / PIXEL_SNAP) * PIXEL_SNAP
        color *= 255.0 / np.maximum(color.max(axis=2, keepdims=True), 255.0)
        return np.clip(color, 0, 255), material.reshape(shape), bloom

    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray, phase: float) -> np.ndarray:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        diffuse = np.maximum((nrm @ KEY_LIGHT + 0.50) / 1.50, 0.0)
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)
        material = self.material[ids]
        shine = np.array([0, 0.02, 0.45, 0.12, 0.20, 0.08])[material]
        ambient = np.array([0, 0.83, 0.96, 0.86, 0.90, 0.65])[material]
        across = pos[:, 0] * 0.32 + pos[:, 1] * 0.16 + SUN_DRIFT * math.sin(phase)
        sun = smoothstep(-0.4, 0.4, np.sin(across * 0.8 + 0.6) + 0.86)
        through = np.maximum(-(nrm @ KEY_LIGHT), 0.0) * np.isin(material, (FUR_M, PETAL_M))
        light = (ambient + (1.05 - ambient) * diffuse + TRANSLUCENCY * through) * (1.0 - SUN_SHADOW * (1.0 - sun))
        color = self.color[ids] * light[:, None] * mix(rgb(SHADE_COLOR), rgb(SUN_COLOR), sun) / 255.0
        return color + (255.0 * shine * sun * mirror ** 20)[:, None]

    def _contact(self, near: np.ndarray, loose: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(near) & ~loose, near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        depth = np.minimum(filled, CAMERA_DISTANCE + 3.0)
        radius = max(2, round(0.16 / VIEW_WIDTH * self.cols))
        around = box_blur(box_blur(depth, radius, 1), max(1, round(radius * self.cell_w / self.cell_h)), 0)
        soft = 1.0 - OCCLUSION * smoothstep(0.02, 0.85, depth - around)
        return np.where(loose, 1.0, soft * (1.0 - OUTLINE * smoothstep(0.06, 0.35, filled - closest)))


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.meow_font = load_font(max(16, round(78 * self.k)), True)
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)
        rng = np.random.default_rng(SEED + 1)
        self.grain = rng.random((108, 192, 1))
        x, y = np.meshgrid(np.linspace(0, 1, 108), np.linspace(0, HEIGHT / WIDTH, 192), indexing="ij")
        self.ray_map = (np.arctan2(y + 0.20, x + 0.25), smoothstep(2.0, 0.25, np.hypot(x + 0.25, y + 0.20)),
                        np.exp(-((x - 0.5) ** 2 / 0.16 + (y - 0.72) ** 2 / 0.30)),
                        np.exp(-(((x - 0.5) / 0.34) ** 2 + ((y - 1.54) / 0.05) ** 2)))
        self.dust = rng.random((DUST_COUNT, 4))
        self.dust_speed = rng.integers(1, 3, DUST_COUNT)
        dust_font = load_font(max(8, round(DUST_SIZE * self.k)))
        self.dust_glyphs = [dust_font.render(ch, True, DUST_COLOR).convert_alpha() for ch in ".+*"]

    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
            self.atlas[i] = gray * 0x010101
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    def draw(self, seconds: float) -> pygame.Surface:
        phase = TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, bloom = self.scene.render(phase, min(t, 1.0))
        rows, cols = np.indices(material.shape)
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (cols + 5 * rows) % self.token_len[token]]
        char[light < 6] = self.blank

        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self._draw_rays(phase, min(t, 1.0))
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_dust(phase, min(t, 1.0), material)
        self._draw_meow(phase, min(t, 1.0))
        self._draw_hud(bloom, int((char != self.blank).sum()))
        return self.canvas

    def _draw_rays(self, phase: float, t: float) -> None:
        angle, fade, halo, floor = self.ray_map
        shafts = 0.5 + 0.28 * np.sin(angle * 23 + 0.9 * np.sin(phase)) + 0.22 * np.sin(angle * 41 - 1.3 * np.sin(phase + 1.0))
        beams = np.clip(shafts, 0, 1) ** 2 * fade
        glow = RAY_LIGHT * float(smoothstep(0.15, 0.95, t)) * (0.75 * beams + 0.55 * halo + 1.1 * floor)
        color = np.maximum(glow[..., None] * rgb(RAY_COLOR), rgb(BACKGROUND)) + self.grain
        small = pygame.surfarray.make_surface(np.clip(color, 0, 255).astype(np.uint8)).convert(self.canvas)
        pygame.transform.smoothscale(small, self.size, self.canvas)

    def _draw_dust(self, phase: float, t: float, material: np.ndarray) -> None:
        turn = phase / TAU
        for (x, y, offset, glow), speed in zip(self.dust, self.dust_speed):
            at = (y - speed * turn) % 1.0
            px = (x + 0.02 * math.sin(phase + TAU * offset)) * self.size[0]
            py = at * self.size[1]
            row, col = int(py // self.cell_h), int(px // self.cell_w)
            if not (0 <= row < material.shape[0] and 0 <= col < material.shape[1]) or material[row, col]:
                continue
            shine = (0.5 + 0.5 * math.sin(3 * phase + TAU * glow)) ** 2 * math.sin(math.pi * at)
            glyph = self.dust_glyphs[int(glow * 3)]
            glyph.set_alpha(int(255 * shine * smoothstep(0.3, 1.0, t)))
            self.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    def _draw_hud(self, bloom: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = [(f"cats 1   purr {bloom:4.0%}", HUD_DIM), (f"letters {letters:,}", HUD_DIM)]
        if USERNAME:
            lines.insert(0, (USERNAME, HUD_NAME))
        top = self.size[1] - margin - line * len(lines)
        for i, (text, color) in enumerate(lines):
            self.canvas.blit(font.render(text, True, color), (margin, top + i * line))

    def _heart(self, centre, size: float, alpha: int) -> None:
        a = np.linspace(0, TAU, 48)
        x = 16 * np.sin(a) ** 3
        y = -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))
        side = int(size * 2.4) + 4
        layer = pygame.Surface((side, side), pygame.SRCALPHA)
        pts = [(side / 2 + px * size / 17, side / 2 + py * size / 17) for px, py in zip(x, y)]
        pygame.draw.polygon(layer, (*HEART_COLOR, 255), pts)
        layer.set_alpha(alpha)
        self.canvas.blit(layer, layer.get_rect(center=(round(centre[0]), round(centre[1]))))

    def _draw_meow(self, phase: float, t: float) -> None:
        if t < 1.0:
            return
        loop = (phase / TAU) % 1.0
        for c in MEOW_AT:
            u = ((loop - c + 0.5) % 1.0 - 0.5 + MEOW_LEAD) / MEOW_SPAN
            if not 0.0 <= u <= 1.0:
                continue
            w, h = self.size
            life = math.sin(math.pi * u)
            alpha = int(255 * min(1.0, life * 2.0))
            pop = 0.80 + 0.35 * (1 - (1 - min(1.0, u * 3.0)) ** 3)
            rise = -18 * self.k * u
            text = self.meow_font.render("MEOW", True, MEOW_COLOR)
            shade = self.meow_font.render("MEOW", True, (60, 36, 30))
            pad = max(4, round(4 * self.k))
            layer = pygame.Surface((text.get_width() + 2 * pad, text.get_height() + 2 * pad), pygame.SRCALPHA)
            for dx, dy in ((-pad, 0), (pad, 0), (0, -pad), (0, pad), (pad, pad), (-pad, -pad), (pad, -pad), (-pad, pad)):
                layer.blit(shade, (pad + dx // 2, pad + dy // 2))
            layer.blit(text, (pad, pad))
            layer = pygame.transform.rotozoom(layer, 9, pop)
            layer.set_alpha(alpha)
            self.canvas.blit(layer, layer.get_rect(center=(round(0.79 * w), round(0.205 * h + rise))))
            self._heart((0.19 * w, 0.215 * h + rise), 36 * self.k * pop, alpha)
            self._heart((0.64 * w, 0.150 * h + rise * 1.4), 20 * self.k * pop, int(alpha * 0.8))
            self._heart((0.91 * w, 0.275 * h + rise * 0.6), 15 * self.k * pop, int(alpha * 0.7))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "20", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)
        canvas = painter.draw(seconds)
        present(window, canvas, size)


def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Beyaz kedi")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()