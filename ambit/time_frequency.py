"""FOA steering by directional time-frequency evidence. No labels or task identifier."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal.windows import hann

from .geometry import _directions, rotate_foa
from .overlap import _intensity, _smooth, weighted_track

FFT_SIZE = 2048
STRIDE = FFT_SIZE // 4
LIMIT = np.pi / 6


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def _rotation(a, b):
    """Shortest arc, with a cap and soft rejection for incompatible directions."""
    v = np.cross(a, b)
    m = np.linalg.norm(v, axis=-1)
    angle = np.arctan2(m, (a * b).sum(axis=-1))
    trust = np.clip((np.pi / 2 - angle) / (np.pi / 4), 0, 1)
    scale = np.minimum(angle, LIMIT) * trust / np.maximum(m, 1e-12)
    return v * scale[..., None]


def _quaternion(rot):
    ab = np.linalg.norm(rot, axis=-1, keepdims=True)
    return rot * (np.tan(np.minimum(ab, LIMIT) * 0.5) / np.maximum(ab, 1e-12))


def _tracks(plan, proposal, time):
    active = np.array(
        [
            (time >= s["activity"]["onset_sec"]) & (time < s["activity"]["offset_sec"])
            for s in plan["sources"]
        ]
    ).T
    vectors = [
        np.stack([_directions(s, time) for s in p["sources"]], axis=1) for p in (plan, proposal)
    ]
    return active, *vectors


def _singleton(audio, hop, base, active, u, v, pull):
    # A confident single-source residual can be corrected before the overlap step.
    direction, coherence = _intensity(audio, hop, len(base))
    source = (active[:, :, None] * u).sum(axis=1)
    target = (active[:, :, None] * v).sum(axis=1)
    agree = np.clip(((source * direction).sum(axis=1) - 0.45) / 0.4, 0, 1)
    gain = (active.sum(1) == 1) * agree * coherence * pull
    local = _rotation(direction, target) - _rotation(source, target)
    residual = _smooth(local * gain[:, None], 3)
    angle = 2 * np.arctan(np.linalg.norm(base, axis=-1, keepdims=True))
    return _quaternion(_unit(base) * angle + residual)


def _bin_rotation(spec, active, u, v, common, pull):
    # Estimate direction from Re(conj(W) XYZ). Only credit bins dominated by
    # one compatible predicted source. Uncertain bins keep the broadband turn.
    w, xyz = spec[:, :1], spec[:, 1:]
    intensity = (w.conj() * xyz).real.transpose(0, 2, 1).copy()
    length = np.linalg.norm(intensity, axis=-1)
    power = (np.abs(xyz) ** 2).sum(axis=1)
    scale = np.abs(w[:, 0]) * np.sqrt(power)
    coherence = np.clip((length / np.maximum(scale, 1e-14) - 0.45) / 0.45, 0, 1)
    direction = intensity / np.maximum(length[:, :, None], 1e-14)
    score = np.einsum("tfd,tsd->tfs", direction, u)
    score = np.where(active[:, None, :], score, -2.0)
    best = score.max(axis=2)
    weights = np.exp(10 * (score - best[:, :, None]))
    weights /= weights.sum(axis=2, keepdims=True)
    gap = np.clip((weights.max(axis=-1) - 0.5) * 2, 0, 1)
    reliable = coherence * gap * np.clip((best - 0.45) / 0.40, 0, 1)
    residual = np.einsum("tfs,tsd->tfd", weights, _rotation(u, v))
    if pull:
        # Coherently rotate each source cluster. Preserve within-cluster angular spread.
        attrib = weights * reliable[:, :, None]
        center = _unit(np.einsum("tfs,tfd->tsd", attrib, intensity))
        turn = _rotation(center, v)
        residual += pull * (np.einsum("tfs,tsd->tfd", weights, turn) - residual)
    return common + reliable[:, :, None] * (_quaternion(residual) - common)


def _turn(xyz, q):
    """Rotate real and imaginary components by the same real quaternion."""
    x, y, z = xyz.transpose(1, 0, 2)
    a, b, c = q.transpose(2, 0, 1)
    k = 2 / (1 + a * a + b * b + c * c)
    dx, dy, dz = k * (b * z - c * y), k * (c * x - a * z), k * (a * y - b * x)
    return np.stack((dx + b * dz - c * dy, dy + c * dx - a * dz, dz + a * dy - b * dx), axis=1)


def steer(audio, plan, proposal, sample_rate, pull=0.65, *, spectral=True):
    hop, q = weighted_track(audio, plan, proposal, sample_rate)
    samples = audio.shape[1]
    knots = np.arange(len(q)) * hop
    active, u, v = _tracks(plan, proposal, knots / sample_rate)
    if pull:
        q = _singleton(audio, hop, q, active, u, v, pull)
    result = rotate_foa(audio, (hop, q))
    detail = {"overlap_frames": 0, "fft_size": FFT_SIZE, "stride": STRIDE, "pull": pull}
    if not spectral or not (active.sum(1) > 1).any():
        return result, detail
    centers = np.arange(0, samples, STRIDE)
    active, u, v = _tracks(plan, proposal, centers / sample_rate)
    chosen = np.flatnonzero(active.sum(axis=1) >= 2)
    detail["overlap_frames"] = len(chosen)
    if not len(chosen):
        return result, detail
    common = np.stack([np.interp(centers, knots, col) for col in q.T], axis=-1)
    # Add only the local difference to the exact sample-rate broadband output.
    # Periodic Hann, 75% overlap. Sum of squared analysis windows = 3/2.
    half = FFT_SIZE // 2
    padded = np.pad(audio[[0, 3, 1, 2]], ((0, 0), (half, half)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE, axis=1)
    window = hann(FFT_SIZE, sym=False).astype(np.float32)
    delta = np.zeros_like(padded[1:])
    for start in range(0, len(chosen), 64):
        idx = chosen[start : start + 64]
        spec = rfft(frames[:, centers[idx]].transpose(1, 0, 2) * window, axis=-1)
        base = common[idx, None].astype(np.float32)
        local = _bin_rotation(
            spec, active[idx], u[idx].astype(np.float32), v[idx].astype(np.float32), base, pull
        )
        diff = _turn(spec[:, 1:], local) - _turn(spec[:, 1:], base)
        add = irfft(diff, axis=-1) * (window / 1.5)
        for off, block in zip(centers[idx], add, strict=True):
            delta[:, off : off + FFT_SIZE] += block
    result[1:] += delta[[1, 2, 0], half : half + samples]
    return result, detail


def anchor(dry, wet, source, sample_rate, restore=0.75):
    """Protect directions supported by similar W and intensity in the input FOA."""
    if source is None:
        return wet
    if source.shape != dry.shape:
        raise ValueError("Source audio must match output shape")
    hop = round(sample_rate * 0.02)
    size = 1 + (dry.shape[1] + hop - 2) // hop
    pad = (hop // 2, size * hop - dry.shape[1] - hop // 2)
    w0, w1 = [np.pad(a[0], pad).reshape(size, hop) for a in (dry, source)]
    moments = _smooth(np.column_stack(((w0 * w1).mean(1), (w0 * w0).mean(1), (w1 * w1).mean(1))), 2)
    corr = moments[:, 0] / np.maximum(1e-14, np.sqrt(moments[:, 1] * moments[:, 2]))
    x, c = _intensity(dry, hop, size)
    y, d = _intensity(source, hop, size)
    dot = (x * y).sum(1)
    spatial = np.clip((dot - 0.82) / 0.14, 0, 1)
    shared = np.clip((corr - 0.2) / 0.4, 0, 1)
    trust = spatial * shared * np.minimum(c, d)
    phase = _rotation(x, y) * trust[:, None] * restore
    alt = rotate_foa(dry, (hop, _quaternion(_smooth(phase, 2))))
    mask = np.interp(
        np.arange(wet.shape[1]), np.arange(size) * hop, _smooth(trust[:, None], 2)[:, 0]
    ).astype(np.float32)
    result = wet.copy()
    result[1:] += (alt[1:] - wet[1:]) * mask
    return result
