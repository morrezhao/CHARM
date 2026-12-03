"""The checkpoint's Hilbert permutation and power-of-four merge schedule."""

from dataclasses import dataclass
from math import isqrt


def hilbert_order(token_count: int) -> tuple[int, ...]:
    """Map each Hilbert step to a row-major cell on a dyadic square grid."""
    side = isqrt(token_count)
    if side == 0 or side * side != token_count or side & (side - 1):
        raise ValueError("Hilbert order requires a square power-of-two grid side.")

    def raster_index(distance):
        x = y = 0
        size = 1
        while size < side:
            right = (distance // 2) & 1
            up = (distance ^ right) & 1
            if not up:
                if right:
                    x, y = size - 1 - x, size - 1 - y
                x, y = y, x
            x += size * right
            y += size * up
            distance //= 4
            size *= 2
        return y * side + x

    return tuple(raster_index(step) for step in range(token_count))


@dataclass(frozen=True)
class Summary:
    level: int
    block_index: int


@dataclass(frozen=True)
class DecodeStep:
    event_position: int  # Position of the image token in the interleaved sequence.
    stack_before: int    # Image and summary entries, not the two conditioning entries.
    summaries: tuple[Summary, ...]

    @property
    def event_count(self) -> int:
        return 1 + len(self.summaries)

    @property
    def stack_after(self) -> int:
        return self.stack_before + 1 - 3 * len(self.summaries)


def decode_schedule(token_count: int, levels: int) -> tuple[DecodeStep, ...]:
    """List the merges after each image token, excluding the whole-image merge."""
    event_position = 2  # CLS and class come first.
    stack_size = 0
    schedule = []
    for prefix_length in range(1, token_count + 1):
        summaries = []
        for level in range(1, levels + 1):
            block_size = 4**level
            if prefix_length % block_size:
                break
            summaries.append(Summary(level, prefix_length // block_size - 1))
        step = DecodeStep(event_position, stack_size, tuple(summaries))
        schedule.append(step)
        event_position += step.event_count
        stack_size = step.stack_after
    return tuple(schedule)
