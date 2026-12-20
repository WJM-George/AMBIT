"""Use local FOA intensity to weight the AR angle proposals of overlapping sources."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import _directions, rotation_track


def _smooth(values, width):
    kernel = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    kernel /= kernel.sum()
    return np.stack(
        [np.convolve(np.pad(x, len(kernel) // 2, mode="edge"), kernel, "valid") for x in values.T],
        axis=1,
    )


def _intensity(audio, hop, n):
    # Centre windows on the rotation knots and convert ACN to Cartesian order.
    pad = hop // 2
    frames = np.pad(audio, ((0, 0), (pad, n * hop - audio.shape[1] - pad))).reshape(4, n, hop)
    w = frames[0]
    xyz = frames[[3, 1, 2]]
    cross = (xyz * w).mean(axis=2).T
    w2 = (w * w).mean(axis=1)
    xyz2 = (xyz * xyz).sum(axis=0).mean(axis=1)
    moments = _smooth(np.column_stack((cross, w2, xyz2)), 2)
    direction = moments[:, :3]
    length = np.linalg.norm(direction, axis=1)
    coherence = length / np.maximum(1e-14, np.sqrt(moments[:, 3] * moments[:, 4]))
    confidence = np.clip((coherence - 0.25) / 0.55, 0.0, 1.0)
    confidence *= moments[:, 3] > max(1e-12, 1e-4 * moments[:, 3].max())
    return direction / np.maximum(1e-14, length[:, None]), confidence


def weighted_track(audio, plan, proposal, sample_rate=44100):
    """Fit one smooth rotation. Fall back to uniform weights in diffuse or quiet windows."""
    hop, base = rotation_track(plan, proposal, audio.shape[1], sample_rate)
    if len(plan["sources"]) < 2:
        return hop, base
    sec = np.arange(len(base)) * hop / sample_rate
    times = np.array(
        [
            (sec >= s["activity"]["onset_sec"]) & (sec < s["activity"]["offset_sec"])
            for s in plan["sources"]
        ]
    ).T
    use = times.sum(1) > 1
    if not use.any():
        return hop, base

    # Use the same interleaved layout as a decoded floating-point FOA file.
    direction, confidence = _intensity(np.asfortranarray(audio), hop, len(sec))
    t, active = sec[use], times[use]
    u, v = [np.stack([_directions(s, t) for s in p["sources"]], axis=1) for p in (plan, proposal)]
    dot = np.einsum("ntj,nj->nt", u, direction[use]).clip(-1, 1)
    best = np.where(active, dot, -1).max(1)
    trust = confidence[use] * np.clip((best - 0.40) / 0.45, 0, 1)
    w = active * np.exp(5.0 * (dot - 1.0))
    count = active.sum(1, keepdims=True)
    weighted = w * count / w.sum(1, keepdims=True)
    weight = active + trust[:, None] * (weighted - active)

    # Taper contradictory proposals. A small identity prior stabilizes nearly parallel tracks.
    angle = np.arccos((u * v).sum(2).clip(-1, 1))
    reliability = np.clip((np.pi / 2 - angle) / (np.pi / 4), 0.0, 1.0)
    target = u + reliability[:, :, None] * (v - u)
    cross = np.eye(3)[None] * 0.12 + np.einsum("nti,ntj,nt->nij", target, u, weight)
    a, _, b = np.linalg.svd(cross)
    a[:, :, 2] *= np.sign(np.linalg.det(a @ b))[:, None]
    rot = Rotation.from_matrix(a @ b).as_rotvec()
    length = np.linalg.norm(rot, axis=1, keepdims=True)
    rot *= np.minimum(1, np.deg2rad(30.0) / np.maximum(length, 1e-12))

    # Smooth the additional correction across overlap boundaries and cap the total rotation.
    raw = Rotation.from_quat(np.column_stack((base, np.ones(len(base))))).as_rotvec()
    residual = np.zeros_like(raw)
    residual[use] = rot - raw[use]
    omega = raw + _smooth(residual, 4)
    mag = np.linalg.norm(omega, axis=1, keepdims=True)
    q = omega * (np.tan(np.minimum(mag, np.pi / 6) / 2) / np.maximum(mag, 1e-12))
    return hop, q
