"""Per-worker, optional FPNGE adapter. Build byteops_bridge.cc as in docs/byteops.md."""
from __future__ import annotations

import ctypes as ct
from operator import index
from pathlib import Path

from nytro.stdlib.byteops import rgba_box_inplace


class RGBAEncoder:
    """One private output workspace per serial worker. Use only a trusted local library."""

    def __init__(self, library):
        self.library = ct.CDLL(str(Path(library).resolve(strict=True)))
        self.encode = self.library.rgba_encode
        size = ct.c_size_t
        self.encode.argtypes = [ct.c_void_p, size, size, size, ct.c_int, ct.c_void_p, size]
        self.encode.restype = size
        self.output = bytearray()

    def write(self, path, pixels, width, height, level=4):
        """Write an RGBA8 PNG without metadata. Return bytes written."""
        w, h, level = map(index, (width, height, level))
        if not (1 <= w <= 65536 and 1 <= h <= 65536 and w*h <= 100_000_000 and 0 <= level <= 5):
            raise ValueError("unsupported dimensions or compression level")
        if type(pixels) not in (bytes, bytearray) or len(pixels) != 4*w*h:
            raise ValueError("expected a tightly packed RGBA8 bytes or bytearray")
        ptr = (ct.c_char_p(pixels) if type(pixels) is bytes else
               (ct.c_ubyte * len(pixels)).from_buffer(pixels))
        args = ptr, len(pixels), w, h, level
        cap = self.encode(*args, None, 0)
        if not 0 < cap < 2**31:
            raise OverflowError("invalid FPNGE capacity")
        if len(self.output) < cap:
            self.output = bytearray(cap)
        out = (ct.c_ubyte * cap).from_buffer(self.output)
        used = self.encode(*args, out, cap)
        if not 0 < used <= cap:
            raise ValueError("encoding failed")
        written = Path(path).write_bytes(memoryview(self.output)[:used])
        if written != used:
            raise OSError("short write")
        return written


def clear_and_write(encoder, path, pixels, width, height):
    """Mutate private pixels, then save. Caller owns the destination and buffers."""
    width, height = index(width), index(height)
    if not (1 <= width <= 65536 and 1 <= height <= 65536 and
            type(pixels) is bytearray and len(pixels) == 4*width*height):
        raise ValueError("expected matching RGBA8 geometry")
    counts = rgba_box_inplace(pixels, (0, 243, 0), (12, 255, 12))
    encoder.write(path, pixels, width, height)
    return counts
