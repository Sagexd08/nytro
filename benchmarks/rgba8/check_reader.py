#!/usr/bin/env python3
"""Conformance smoke test for the opt-in generated-PNG reader."""
import binascii
import os
import struct
import tempfile
import zlib
from pathlib import Path

from byteops_reader import StrictReader, make_reader

SIG = b"\x89PNG\r\n\x1a\n"


def chunk(kind, data=b""):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", binascii.crc32(kind + data) & 0xffffffff)


def png(w=2, h=2, pieces=1, width=None):
    pixels = bytes((0, 255, 0, 255, 255, 0, 0, 255,
                    0, 0, 255, 100, 4, 5, 6, 0))
    raw = b"".join(b"\0" + pixels[y * w * 4:(y + 1) * w * 4] for y in range(h))
    stream = zlib.compress(raw)
    parts = [stream] + [b""] * (pieces - 1)
    iw = w if width is None else width
    head = chunk(b"IHDR", struct.pack(">IIBBBBB", iw, h, 8, 6, 0, 0, 0))
    return SIG + head + b"".join(chunk(b"IDAT", p) for p in parts) + chunk(b"IEND"), pixels


def rejected(reader, path, data):
    path.write_bytes(data)
    try:
        reader.read(path)
    except ValueError:
        return
    raise AssertionError("malformed PNG was accepted")


def main():
    assert make_reader(lambda: "default") == "default"
    try:
        make_reader(lambda: None, accelerated=1)
    except TypeError:
        pass
    else:
        raise AssertionError("non-bool acceleration flag accepted")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "fixture.png"
        valid, source = png()
        expected = bytearray(source)
        expected[:4] = b"\0\0\0\0"
        expected[12:16] = b"\0\0\0\0"
        for mode in StrictReader.MODES:
            reader = make_reader(lambda: StrictReader("read"), accelerated=(mode == "compact")) if mode == "compact" else StrictReader(mode)
            try:
                reader.key = True
                path.write_bytes(valid)
                pixels, shape = reader.read(path)
                assert shape == (2, 2) and bytes(pixels) == bytes(expected), (mode, shape, pixels)
                assert reader.counts == (2, 1), (mode, reader.counts)
                # Geometry changes force workspace replacement, then recover after a bad CRC.
                larger, _ = png(1, 1)
                path.write_bytes(larger)
                assert reader.read(path)[1] == (1, 1)
                bad_crc = bytearray(valid)
                bad_crc[29] ^= 1
                rejected(reader, path, bad_crc)
                rejected(reader, path, valid + b"trailing")
                path.write_bytes(valid)
                recovered, recovered_shape = reader.read(path)
                assert recovered_shape == (2, 2) and bytes(recovered) == bytes(expected)
                for chunks, accepted in ((2048, True), (2049, False)):
                    data, _ = png(pieces=chunks)
                    if accepted:
                        path.write_bytes(data)
                        assert reader.read(path)[1] == (2, 2) and reader.idat_chunks == chunks
                    else:
                        rejected(reader, path, data)
                path.write_bytes(valid)
                recovered, recovered_shape = reader.read(path)
                assert recovered_shape == (2, 2) and bytes(recovered) == bytes(expected)
            finally:
                reader.close()
    print("reader conformance OK: factory, four modes, pixels/counts, geometry, CRC/trailing rejection, IDAT 2048/2049, recovery")


if __name__ == "__main__":
    main()
