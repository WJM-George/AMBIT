"""Angle readout from the AR planner and rotation of directional FOA channels."""

import copy
import math
import numpy as np


def select_angle(logits, *, azimuth):
    """Use the native posterior. A diffuse or contradictory bearing stays at its mode."""
    v = np.asarray(logits, dtype=np.float64)
    if v.shape != ((360,) if azimuth else (181,)) or not np.isfinite(v).all():
        raise ValueError("Invalid angle logits")
    p = np.exp(v - v.max())
    p /= p.sum()
    grid = np.arange(len(v))
    if not azimuth:
        return int(round(p @ grid))
    c = p @ np.exp(np.deg2rad(grid) * 1j)
    if abs(c) <= 0.65:
        return int(v.argmax())
    return int(round(np.rad2deg(np.angle(c)))) % 360


class AngleReadout:
    """Read angle proposals without changing the token sequence used for rendering."""

    def __init__(self, codec):
        self.fields = {
            codec.token_to_id["<azimuth_bin>"]: (list(codec.azimuth_ids), True),
            codec.token_to_id["<elevation_bin>"]: (list(codec.elevation_ids), False),
        }
        self.edits = {}

    def collect(self, tokens, legal, logits, selected):
        field = self.fields.get(tokens[-1])
        if field is None:
            return
        bins, az = field
        if list(legal) != bins:
            raise ValueError("Unexpected angle vocabulary")
        v = logits[bins].detach().float().cpu().numpy()
        if bins[int(v.argmax())] != selected:
            raise RuntimeError("Angle logits do not match the selected token")
        self.edits[len(tokens)] = (tokens[-1], selected, bins[select_angle(v, azimuth=az)])

    def apply(self, tokens):
        plan = list(tokens)
        for pos, (marker, old, new) in self.edits.items():
            if tokens[pos - 1] != marker or tokens[pos] != old:
                raise ValueError("Mismatched ScenePlan prefix")
            plan[pos] = new
        return plan


def _path(src):
    tr = src["trajectory"]
    on, off = (float(src["activity"][k]) for k in ("onset_sec", "offset_sec"))
    if tr["type"] == "static":
        return [on], [tr["position"]]
    if tr["type"] == "linear":
        return [on, off], [tr["start"], tr["end"]]
    if tr["type"] == "keyframed":
        return [x["time_sec"] for x in tr["keyframes"]], [x["position"] for x in tr["keyframes"]]
    raise ValueError("Unknown trajectory type")


def _directions(src, seconds):
    ts, pos = _path(src)
    if not len(ts) or np.any(np.diff(ts) <= 0):
        raise ValueError("Invalid keyframe times")
    az = np.deg2rad([p["azimuth_deg"] for p in pos])
    # Match the native ScenePlan compiler's shortest-path convention, including 180 deg.
    az = az[0] + np.r_[0.0, np.cumsum((np.diff(az) + np.pi) % (2 * np.pi) - np.pi)]
    el = np.deg2rad([p["elevation_deg"] for p in pos])
    a = np.interp(seconds, ts, az)
    b = np.interp(seconds, ts, el)
    return np.column_stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)))


def _without_angles(plan):
    p = copy.deepcopy(plan)
    for s in p["sources"]:
        for pos in _path(s)[1]:
            del pos["azimuth_deg"], pos["elevation_deg"]
    return p


def rotation_track(plan, proposal, samples, sample_rate=44100):
    """Minimum-angle corrections in XYZ. Overlapping sources vote for one common rotation.

    Each 20-ms knot stores the vector part of a quaternion with scalar part one.
    Interpolate the vector linearly and normalize at application. Smooth onset/offset
    changes over time. Reject large contradictory moves near an antipode.
    """
    if _without_angles(plan) != _without_angles(proposal):
        raise ValueError("Only angle tokens can differ")
    if samples < 1 or sample_rate <= 0:
        raise ValueError("Invalid sample count or rate")
    hop = max(1, round(sample_rate * 0.02))
    seconds = np.arange(math.ceil((samples - 1) / hop) + 1) * (hop / sample_rate)
    delta = np.zeros((seconds.size, 3))
    count = np.zeros(seconds.size)
    for a, b in zip(plan["sources"], proposal["sources"], strict=True):
        lo, hi = (a["activity"][k] for k in ("onset_sec", "offset_sec"))
        active = (seconds >= lo) & (seconds < hi)
        u, v = _directions(a, seconds), _directions(b, seconds)
        axis = np.cross(u, v)
        length = np.linalg.norm(axis, axis=1)
        theta = np.arctan2(length, (u * v).sum(axis=1))
        taper = np.clip((np.pi / 2 - theta) / (np.pi / 4), 0, 1)
        step = np.minimum(theta, np.deg2rad(30.0)) * taper
        delta += axis * (active * step / np.maximum(length, 1e-9))[:, None]
        count += active
    delta /= np.maximum(1, count)[:, None]
    # Identity in silence. A smooth turn at event boundaries avoids instantaneous jumps.
    window = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    window /= window.sum()
    delta = np.stack(
        [np.convolve(np.pad(col, 12, mode="edge"), window, "valid") for col in delta.T], axis=1
    )
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    q = delta * (np.tan(norm / 2) / np.maximum(norm, 1e-12))
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite trajectory")
    return hop, q


def rotate_foa(foa, track):
    """Apply a common SO(3) rotation at each sample. ACN/SN3D channel order is W,Y,Z,X."""
    audio = np.asarray(foa)
    hop, q = track
    if audio.ndim != 2 or audio.shape[0] != 4 or audio.dtype.kind != "f":
        raise ValueError("Expected float [4, samples] WYZX FOA")
    if hop < 1 or q.shape != (math.ceil((audio.shape[1] - 1) / hop) + 1, 3):
        raise ValueError("Rotation length mismatch")
    if not np.isfinite(q).all() or not np.isfinite(audio).all():
        raise ValueError("Invalid audio or rotation")
    out = audio.copy()
    if not q.any():
        return out
    knots = np.arange(len(q)) * hop
    for i in range(0, audio.shape[1], 65536):
        section = slice(i, min(i + 65536, audio.shape[1]))
        ix = np.arange(i, section.stop)
        a, b, c = [np.interp(ix, knots, col) for col in q.T]
        x, y, z = audio[3, section], audio[1, section], audio[2, section]
        k = 2.0 / (1.0 + a * a + b * b + c * c)
        dx, dy, dz = k * (b * z - c * y), k * (c * x - a * z), k * (a * y - b * x)
        out[3, section] = x + dx + b * dz - c * dy
        out[1, section] = y + dy + c * dx - a * dz
        out[2, section] = z + dz + a * dy - b * dx
    return out
