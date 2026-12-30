"""Non-executing, fail-closed thermal policy for Phase 6.4.5 planning."""
import math


def thermal_state(samples, *, cooling_confirmed=False, running=False):
    """Samples are oldest first, one every two seconds. No device access."""
    if not cooling_confirmed:return "BLOCKED"
    if not samples:return "STOP"
    for value in samples:
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<86:
            return "STOP"
    if running:
        return "STOP" if samples[-1]>=82 else "CONTINUE"
    return "ELIGIBLE" if len(samples)>=16 and max(samples[-16:])<=70 else "WAIT"
