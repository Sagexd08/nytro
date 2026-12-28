"""Differential tests on both sides of vector and dispatch boundaries."""
import importlib.util
import os
import random
import sys
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nytro.stdlib import byteops


def load_byteops_reader():
    """Load the example directly without making examples a package."""
    path = Path(__file__).resolve().parents[1] / "examples" / "byteops_reader.py"
    spec = importlib.util.spec_from_file_location("_test_byteops_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_reader_factory():
    reader = load_byteops_reader()

    # The safe default path must call only the caller's factory.
    factory = Mock(return_value=object())
    with patch.object(reader, "StrictReader") as strict:
        result = reader.make_reader(factory, accelerated=False)
        assert result is factory.return_value
        factory.assert_called_once_with()
        strict.assert_not_called()

    factory = Mock(return_value=object())
    with patch.object(reader, "StrictReader") as strict:
        result = reader.make_reader(factory)
        assert result is factory.return_value
        factory.assert_called_once_with()
        strict.assert_not_called()

    # Acceleration is explicit and always selects the compact reader.
    factory = Mock(return_value=object())
    compact_reader = object()
    with patch.object(reader, "StrictReader", return_value=compact_reader) as strict:
        assert reader.make_reader(factory, accelerated=True) is compact_reader
        strict.assert_called_once_with("compact")
        factory.assert_not_called()

    # Reject truthy/falsy lookalikes rather than silently changing the mode.
    for bad in (None, 0, 1, "true", [], object()):
        factory = Mock(return_value=object())
        with patch.object(reader, "StrictReader") as strict:
            try:
                reader.make_reader(factory, accelerated=bad)
            except TypeError:
                pass
            else:
                raise AssertionError(f"accepted non-bool accelerated={bad!r}")
            factory.assert_not_called()
            strict.assert_not_called()

    # Errors from the accelerated path propagate; there is no fallback.
    factory = Mock(return_value=object())
    failure = RuntimeError("compact reader failed")
    with patch.object(reader, "StrictReader", side_effect=failure) as strict:
        try:
            reader.make_reader(factory, accelerated=True)
        except RuntimeError as error:
            assert error is failure
        else:
            raise AssertionError("accelerated reader error was swallowed")
        strict.assert_called_once_with("compact")
        factory.assert_not_called()

    # Errors from the default factory propagate without trying acceleration.
    factory = Mock(side_effect=failure)
    with patch.object(reader, "StrictReader") as strict:
        try:
            reader.make_reader(factory, accelerated=False)
        except RuntimeError as error:
            assert error is failure
        else:
            raise AssertionError("default factory error was swallowed")
        factory.assert_called_once_with()
        strict.assert_not_called()
    print("reader factory opt-in and error-path checks passed")


def check_scanlines(rng):
    checks = 0
    for width in (1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 257):
        height = 11
        pitch = 4*width
        ws = byteops.RGBA8Scanlines(width, height)
        for trial in range(5):
            key = (0, 255, 0) if trial == 0 else tuple(rng.randrange(256) for _ in range(3))
            tol = (12, 0, 127, 200, 255)[trial]
            cutoff = (8, 0, 127, 254, 255)[trial]
            original = bytearray(rng.randbytes(height*pitch))
            original[:8] = bytes((*key, 255, *key, 8))
            raw = bytearray()
            expected = bytearray(original)
            for y in range(height):
                mode = (trial + y) % 5
                raw.append(mode)
                for i in range(pitch):
                    j = y*pitch+i
                    a = original[j-4] if i >= 4 else 0
                    b = original[j-pitch] if y else 0
                    c = original[j-pitch-4] if y and i >= 4 else 0
                    paeth = min((a, b, c), key=lambda v: abs(a+b-c-v))
                    raw.append((original[j]-(0, a, b, (a+b)//2, paeth)[mode]) & 255)
            for i in range(0, len(original), 4):
                if original[i+3] <= cutoff or max(abs(original[i+k]-key[k]) for k in range(3)) <= tol:
                    expected[i:i+4] = bytes(4)
            counts = (expected[3::4].count(0), sum(0 < a < 255 for a in expected[3::4]))
            ws.filtered[:] = raw
            assert ws.restore() == (original, None)
            ws.filtered[:] = raw
            assert ws.restore(key, tol, alpha_cutoff=cutoff) == (expected, counts)
            target = bytearray(len(original)+2)
            assert byteops.rgba_key_into(bytes(original), memoryview(target)[1:-1], key, tol,
                                         alpha_cutoff=cutoff) == counts
            assert target == bytes(1) + expected + bytes(1)
            checks += 3
        ws.filtered[:] = raw
        ws.filtered[-pitch-1] = 5
        try:
            ws.restore()
        except ValueError:
            checks += 1
        else:
            raise AssertionError("invalid filter accepted")
    for dims in ((0, 1), (1, 65537), (5000, 5000)):
        try:
            byteops.RGBA8Scanlines(*dims)
        except ValueError:
            checks += 1
        else:
            raise AssertionError("invalid dimensions accepted")
    print(checks, "scanline, source-copy and rejection cases passed")



def main():
    rng = random.Random(731)
    check_reader_factory()
    check_scanlines(random.Random(1712))
    cases = 0
    for n in (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 513, 4099):
        for cutoff in (0, 8, 127, 254, 255):
            src = rng.randbytes(4 * n)
            # Include an intentionally unaligned subview and untouched guard bytes.
            data = bytearray(b"x" + src + b"y")
            view = memoryview(data)[1:-1]
            lo = tuple(rng.randrange(128) for _ in range(3))
            hi = tuple(rng.randrange(128, 256) for _ in range(3))
            ref = bytearray(src)
            lum = bytearray()
            for j in range(0, len(src), 4):
                r, g, b, a = src[j:j+4]
                lum.append((77*r + 150*g + 29*b + 128) >> 8)
                if a <= cutoff or all(lo[k] <= src[j+k] <= hi[k] for k in range(3)):
                    ref[j:j+4] = bytes(4)
            counts = byteops.rgba_box_inplace(view, lo, hi, alpha_cutoff=cutoff)
            assert data == b"x" + ref + b"y"
            assert counts == (ref[3::4].count(0), sum(0 < v < 255 for v in ref[3::4]))
            out = bytearray(n)
            got = byteops.rgba_luma_into(src, out, cutoff)
            assert out == lum and got == (sum(v >= cutoff for v in lum), src[3::4].count(0))
            left, right = src[::4], src[1::4]
            diff = [abs(a-b) for a, b in zip(left, right)]
            got = byteops.sensor_difference_into(left, right, out, cutoff)
            assert out == bytes(255 if d > cutoff else 0 for d in diff)
            assert got == (sum(d > cutoff for d in diff), sum(diff))
            cases += 3
    from nytro.stdlib._rows import reconstruct

    rows = 0
    for size in (0, 1, 3, 4, 5, 8, 28, 31, 32, 33, 36, 44, 48, 64, 80, 260, 4096):
        for mode in range(5):
            source = rng.randbytes(size)
            above = rng.randbytes(size)
            ref = bytearray(source)
            for i in range(size):
                a = ref[i-4] if i >= 4 else 0
                b = above[i]
                c = above[i-4] if i >= 4 else 0
                paeth = min((a, b, c), key=lambda x: abs(a+b-c-x))
                ref[i] = (ref[i] + (0, a, b, (a+b)//2, paeth)[mode]) & 255
            data = bytearray(b"x" + source + b"y")
            assert reconstruct(memoryview(data)[1:-1], above, mode) == size
            assert data == b"x" + ref + b"y"
            rows += 1
    print(rows, "row parity checks passed")
    for bad in (b"1234", bytearray(3), memoryview(bytearray(16))[::2]):
        try:
            byteops.rgba_box_inplace(bad, (0,0,0), (255,255,255))
        except (TypeError, ValueError):
            continue
        raise AssertionError("accepted unsupported buffer")
    print("byteops", os.environ.get("NYTRO_BYTE_SIMD"), cases, "parity checks and 3 rejections passed")


if __name__ == "__main__":
    main()
