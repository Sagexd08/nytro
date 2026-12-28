"""Strict RGBA8 reader for privately generated PNG fixtures only.

Rejects metadata/ancillary chunks, APNG, interlace and unsupported samples.
Output is borrowed from one synchronous reader until its next read. Use one
instance per worker and keep the source immutable during each call.
"""
from __future__ import annotations
import ctypes as ct
import mmap
import os
import struct
from pathlib import Path
from nytro.stdlib.byteops import RGBA8Scanlines

class StrictReader:
    """Validated generated-PNG reader with selectable input-copy strategy.

    ``read`` allocates one input bytes object per call. ``mmap`` validates and
    inflates directly from a private writable file mapping. ``reuse`` keeps a
    grow-only ``readinto`` buffer and copies multichunk IDAT into reusable
    compressed capacity. ``compact`` uses ``readinto`` and moves later IDAT
    payloads into a safe gap inside that same input buffer. Every mode passes
    one IDAT payload directly to libdeflate. ``read``/``mmap`` are controls.

    One reader is for one synchronous worker. Its returned image is borrowed
    until the next read. Keep the input file stable while calling read().
    """

    MODES = ("read", "mmap", "reuse", "compact")

    def __init__(self, mode="read"):
        if mode not in self.MODES:
            raise ValueError(f"unknown reader mode {mode!r}")
        self.lib = ct.CDLL(os.environ.get('LIBDEFLATE', 'libdeflate.so.0'))
        P, S = ct.c_void_p, ct.c_size_t
        self.lib.libdeflate_alloc_decompressor.argtypes = []
        self.lib.libdeflate_alloc_decompressor.restype = P
        self.lib.libdeflate_free_decompressor.argtypes = [P]
        self.lib.libdeflate_free_decompressor.restype = None
        self.inflate = self.lib.libdeflate_zlib_decompress_ex
        self.inflate.argtypes = [P, P, S, P, S, ct.POINTER(S), ct.POINTER(S)]
        self.inflate.restype = ct.c_int
        self.ctx = self.lib.libdeflate_alloc_decompressor()
        if not self.ctx:
            raise MemoryError()
        self.crc = self.lib.libdeflate_crc32
        self.crc.argtypes = [ct.c_uint32, P, S]
        self.crc.restype = ct.c_uint32
        self.geometry = None
        self.workspace = None
        self.raw = None
        self.mode = mode
        self.filebuf = bytearray()
        self.packed = bytearray()
        self._mmap_module = mmap
        self.key = False
        self.counts = None
        self.bytes_moved = 0
        self.compressed_copy_bytes = 0
        self.idat_chunks = 0
        self.allocation_events = 0
        self.filebuf_allocations = 0
        self.packed_allocations = 0
        self.read_allocations = 0
        self.mapping_allocations = 0
        self.metrics = {}

    def _read_owner(self, src):
        size = src.stat().st_size
        if size > 80_000_000:
            raise ValueError('Fixture too large')
        if size == 0:
            raise ValueError('Signature')
        if self.mode == "mmap":
            file = src.open('rb')
            try:
                mapping = self._mmap_module.mmap(file.fileno(), 0, access=self._mmap_module.ACCESS_COPY)
                self.mapping_allocations += 1
            finally:
                file.close()
            return mapping
        with src.open('rb', buffering=0) as file:
            if self.mode == "read":
                data = file.read(size)
                if len(data) != size:
                    raise ValueError('Short read')
                self.read_allocations += 1
                return data
            if len(self.filebuf) < size:
                self.filebuf = bytearray(size)
                self.filebuf_allocations += 1
            view = memoryview(self.filebuf)[:size]
            try:
                position = 0
                while position < size:
                    count = file.readinto(view[position:])
                    if not count:
                        raise ValueError('Short read')
                    position += count
            finally:
                view.release()
        return memoryview(self.filebuf)[:size]

    def read(self, src):
        if not self.ctx:
            raise ValueError('Closed')
        owner = self._read_owner(Path(src))
        mapping = owner if self.mode == "mmap" else None
        mv = owner if isinstance(owner, memoryview) else memoryview(owner)
        packed_ptr = base_obj = base_array = None
        moved_at_start = self.bytes_moved
        try:
            if len(mv) < 8 or mv[:8] != b'\x89PNG\r\n\x1a\n':
                raise ValueError('Signature')
            if isinstance(owner, bytes):
                base_obj = ct.c_char_p(owner)
                base_address = ct.cast(base_obj, ct.c_void_p).value
            elif self.mode == 'mmap':
                base_array = (ct.c_ubyte * len(owner)).from_buffer(owner)
                base_address = ct.addressof(base_array)
            else:
                base_array = (ct.c_ubyte * len(mv)).from_buffer(self.filebuf)
                base_address = ct.addressof(base_array)
            pos = 8
            spans = []
            w = h = None
            while True:
                if pos + 12 > len(mv):
                    raise ValueError('Missing chunk')
                size, kind = struct.unpack_from('>I4s', mv, pos)
                end = pos + 8 + size
                chunk_end = end + 4
                if end < pos + 8 or chunk_end > len(mv):
                    raise ValueError('Chunk length')
                if self.checksum(base_address, pos + 4, end) != struct.unpack_from('>I', mv, end)[0]:
                    raise ValueError('Chunk CRC')
                if pos == 8:
                    if kind != b'IHDR' or size != 13 or bytes(mv[24:29]) != bytes([8, 6, 0, 0, 0]):
                        raise ValueError('Expect our RGBA8 fixtures')
                    w, h = struct.unpack_from('>II', mv, 16)
                    if not 0 < w <= 65536 or not 0 < h <= 65536 or w*h > 16_000_000:
                        raise ValueError('Geometry')
                elif kind == b'IDAT':
                    if len(spans) >= 2048:
                        raise ValueError('Too many IDAT chunks')
                    spans.append((pos + 8, size))
                elif kind == b'IEND' and spans and size == 0 and chunk_end == len(mv):
                    break
                else:
                    raise ValueError('Unsupported chunk')
                pos = chunk_end

            self.idat_chunks = len(spans)
            copied_at_start = self.compressed_copy_bytes
            if len(spans) == 1:
                off, packed_size = spans[0]
                packed_ptr = ct.c_void_p(base_address + off) if packed_size else ct.c_void_p()
            else:
                packed_size = sum(n for _, n in spans)
                if self.mode == 'compact':
                    first, first_size = spans[0]
                    j = first + first_size
                    for offset, n in spans[1:]:
                        if n:
                            ct.memmove(base_address + j, base_address + offset, n)
                            j += n
                            self.bytes_moved += n
                    packed_ptr = ct.c_void_p(base_address + first) if packed_size else ct.c_void_p()
                else:
                    if self.mode != 'reuse':
                        self.packed = bytearray(packed_size)
                        self.packed_allocations += 1
                    elif len(self.packed) < packed_size:
                        self.packed = bytearray(packed_size)
                        self.packed_allocations += 1
                    j = 0
                    target = memoryview(self.packed)
                    try:
                        for offset, n in spans:
                            if n:
                                target[j:j+n] = mv[offset:offset+n]
                                j += n
                                self.compressed_copy_bytes += n
                    finally:
                        target.release()
                    base_array = (ct.c_ubyte * len(self.packed)).from_buffer(self.packed)
                    base_address = ct.addressof(base_array)
                    packed_ptr = ct.c_void_p(base_address) if packed_size else ct.c_void_p()

            pitch = 4*w
            output_size = (pitch + 1)*h
            self.prepare(w, h)
            used, made = ct.c_size_t(), ct.c_size_t()
            filtered = self.raw
            raw_ptr = (ct.c_ubyte * len(filtered)).from_buffer(filtered)
            if (self.inflate(self.ctx, packed_ptr, packed_size, raw_ptr, output_size,
                    ct.byref(used), ct.byref(made)) or used.value != packed_size or made.value != output_size):
                raise ValueError('Invalid compressed data')
            result = self.restore(w, h)
            self.metrics = {
                'input_capacity': len(owner),
                'compressed_capacity': len(self.packed),
                'geometry': (w, h),
                'idat_chunks': self.idat_chunks,
                'bytes_moved': self.bytes_moved - moved_at_start,
                'compressed_copy_bytes': self.compressed_copy_bytes - copied_at_start,
                'allocation_events': self.allocation_events,
                'filebuf_allocations': self.filebuf_allocations,
                'packed_allocations': self.packed_allocations,
                'read_allocations': self.read_allocations,
                'mapping_allocations': self.mapping_allocations,
            }
            return result
        finally:
            packed_ptr = None
            base_obj = None
            base_array = None
            mv.release()
            if mapping is not None:
                mapping.close()

    def checksum(self, base_address, start, end):
        return self.crc(0, ct.c_void_p(base_address + start), end-start)

    def prepare(self, w, h):
        if self.geometry != (w, h):
            self.workspace = RGBA8Scanlines(w, h)
            self.raw = self.workspace.filtered
            self.geometry = (w, h)
            self.allocation_events += 1

    def restore(self, w, h):
        key = (0, 255, 0) if self.key else None
        pixels, counts = self.workspace.restore(key, 12)
        self.counts = counts
        return pixels, (w, h)

    def close(self):
        if self.ctx:
            self.lib.libdeflate_free_decompressor(self.ctx)
            self.ctx = None
        self.filebuf.clear()
        self.packed.clear()
        self.raw = None
        self.workspace = None


def make_reader(default_factory, *, accelerated=False):
    """Return normal reader unless compact acceleration is explicitly enabled."""
    if type(accelerated) is not bool:
        raise TypeError("accelerated must be bool")
    if not callable(default_factory):
        raise TypeError("default_factory must be callable")
    if accelerated is True:
        return StrictReader("compact")
    return default_factory()
