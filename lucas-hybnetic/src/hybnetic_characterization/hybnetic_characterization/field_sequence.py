"""Deterministic field-vector step and linear-ramp experiment definitions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    """One hold or linear transition between two field vectors in mT."""

    sequence: str
    cycle: int
    label: str
    start_s: float
    end_s: float
    start_field: tuple
    end_field: tuple
    ramp: bool = False


class FieldSequence:
    """Describe 0 → level 1 → level 2 → 0 with fixed experiment timing."""

    def __init__(self, sequence, level_1, level_2, initial_hold_s=2.0,
                 step_hold_s=3.0, ramp_duration_s=3.0, final_hold_s=2.0,
                 repeats=1, ramp_hold_s=2.0):
        """Build step, ramp, or both programs from three-component mT vectors."""
        if sequence not in ('step', 'ramp', 'both'):
            raise ValueError('sequence must be step, ramp, or both')
        for vector in (level_1, level_2):
            if np.asarray(vector).shape != (3,) or not np.isfinite(vector).all():
                raise ValueError('field levels must be finite three-element vectors in mT')
        durations = [initial_hold_s, step_hold_s, ramp_duration_s, final_hold_s]
        if not all(np.isfinite(d) and d > 0 for d in durations):
            raise ValueError('all sequence durations must be finite and positive')
        if not np.isfinite(ramp_hold_s) or ramp_hold_s < 0:
            raise ValueError('ramp_hold_s must be finite and nonnegative')
        if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
            raise ValueError('repeats must be a positive integer')
        zero = (0.0, 0.0, 0.0)
        levels = (zero, tuple(level_1), tuple(level_2), zero)
        self.segments = []
        clock = 0.0

        def append(kind, cycle, label, duration, start, end, ramp=False):
            nonlocal clock
            self.segments.append(Segment(kind, cycle, label, clock, clock + duration,
                                         start, end, ramp))
            clock += duration

        kinds = ('step', 'ramp') if sequence == 'both' else (sequence,)
        for cycle in range(1, repeats + 1):
            for kind in kinds:
                append(kind, cycle, 'initial_zero', initial_hold_s, zero, zero)
                for index in range(1, 4):
                    label = ('level_1', 'level_2', 'return_zero')[index - 1]
                    if kind == 'step':
                        duration = step_hold_s if index < 3 else final_hold_s
                        append(kind, cycle, label, duration, levels[index], levels[index])
                    else:
                        append(kind, cycle, label, ramp_duration_s,
                               levels[index - 1], levels[index], ramp=True)
                        if index < 3 and ramp_hold_s > 0:
                            append(kind, cycle, label + '_hold', ramp_hold_s,
                                   levels[index], levels[index])
                if kind == 'ramp':
                    append(kind, cycle, 'final_zero', final_hold_s, zero, zero)
        self.duration_s = clock

    def sample(self, elapsed_s):
        """Return (field_mT, segment), with zero field after program completion."""
        elapsed_s = max(0.0, elapsed_s)
        for segment in self.segments:
            if elapsed_s < segment.end_s:
                start = np.asarray(segment.start_field, dtype=float)
                end = np.asarray(segment.end_field, dtype=float)
                fraction = ((elapsed_s - segment.start_s) / (segment.end_s - segment.start_s)
                            if segment.ramp else 1.0)
                return start + fraction * (end - start), segment
        return np.zeros(3), None
