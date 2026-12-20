"""Time-frequency spatial decoding shared by generation and editing."""

import numpy as np

from .audio import SAMPLE_RATE, validate_foa
from .time_frequency import anchor, steer


def decode_foa(audio, plan, proposal, *, source=None):
    """Steer directional channels and protect sounds retained from an editing input."""
    dry = validate_foa(audio)
    wet, info = steer(dry, plan, proposal, SAMPLE_RATE)
    if source is not None:
        wet = anchor(dry, wet, validate_foa(source), SAMPLE_RATE)
    if not np.array_equal(dry[0], wet[0]):
        raise RuntimeError("Unexpected W-channel modification")
    return validate_foa(wet), {
        "method": "steering",
        "angle_proposal": proposal,
        "input_available": source is not None,
        **info,
    }
