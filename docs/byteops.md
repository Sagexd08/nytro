# Experimental byte transforms for the C11 backend

Set `NYTRO_BYTE_SIMD=avx2` and `NYTRO_PORTABLE=1` before starting Python with the patched CLI and checker on PATH. Use an empty private `NYTRO_CACHE_DIR` for each development build. Compilation and independent checking happen on first use. Synchronous calls require private, nonoverlapping, contiguous one-dimensional unsigned byte buffers. Keep other writers away from all inputs and outputs for the duration.

```python
from nytro.stdlib import byteops
pixels = bytearray([0, 255, 0, 255, 80, 90, 100, 127])
assert byteops.rgba_box_inplace(pixels, (0, 243, 0), (12, 255, 12)) == (1, 1)
assert pixels == bytes([0, 0, 0, 0, 80, 90, 100, 127])
out = bytearray(2)
assert byteops.rgba_luma_into(pixels, out, 80) == (1, 1)
assert out == bytes([0, 88])
assert byteops.sensor_difference_into(bytes([10, 2]), bytes([15, 1]), out, 2) == (1, 6)
assert out == bytes([255, 0])
```

RGBA is straight alpha with four bytes per pixel. Clearing writes four zeros on inclusive RGB box match or alpha at most the cutoff (default 8). Counts are final transparent and partially transparent pixels. Luma is (77R + 150G + 29B + 128) >> 8, with a count at or above threshold and a count of zero alpha. Difference produces a binary mask for strictly greater than threshold, returning the number of events and total absolute difference. Each operation accepts up to 100 million items. A separate internal row function implements the five RGBA8 inverse PNG filters with a four-byte left dependency and a 262144-byte cap. Use an all-zero previous row for the first row. No full PNG reader is installed.

## Compiler options and review boundary

* Unset or `off` keeps standard C generation behavior. `NYTRO_PORTABLE=0` allows host-specific compilation.
* `clones` enables experimental GCC target clones for functions with a one-dimensional u8 slice and no secret parameter on x86-64 Linux. It leaves vectorization to GCC.
* `avx2` enables manually written intrinsics on x86-64 GCC or Clang, with a runtime CPU check, at least 32 items (bytes for rows and frames) and an exact match of a canonical typed leaf function including its contracts. The row fast path also requires a multiple of four. All other cases keep the ordinary generated function. MSVC uses the ordinary path. The mode stays fixed once a function is loaded. Portable mode is needed for a baseline binary without host-native flags.
* Pattern files in `crates/nytro-cli/src/byte_simd` normalize the module and function names only. Local renames, different comparisons or bounds can disable a match. Updating a pattern requires comparing the entire operation to its intrinsic implementation. Never update it just to silence a mismatch.
* Checking a PyVIR certificate does not establish machine-code equivalence. These opt-in translations need independent backend review. No runtime, checker, certificate rule or IR opcode changed. Run `benchmarks/test_byteops.py` in fresh processes for each mode. Inspect generated objects for the intended instructions.

## Optional FPNGE example

Use a trusted checkout of [FPNGE](https://github.com/veluca93/fpnge/tree/731e17d30e48f6cf0661e481dd5e519a775d5ab1) in `$FPNGE`. On a matching Linux x86-64 build host, from the repository root run

```bash
g++ -std=c++17 -O3 -fPIC -shared -march=native -I"$FPNGE" examples/byteops_bridge.cc "$FPNGE/fpnge.cc" -o bridge.so
export PYTHONPATH="$PWD/python:$PWD/examples"
export NYTRO_PORTABLE=1 NYTRO_BYTE_SIMD=avx2
python - <<'PY'
from byteops_fpnge import RGBAEncoder, clear_and_write
encoder = RGBAEncoder('./bridge.so')
frame = bytearray([0,255,0,255, 77,19,40,255])*64
assert clear_and_write(encoder,'sample.png',frame,16,8) == (64,0)
PY
```

This host-specific example depends on an external Apache-2.0 C++ encoder and emits one RGBA8 image at level 4, without input metadata. It mutates the frame before writing and replaces a destination file. Allocate one encoder per serial worker. Never load untrusted native libraries. Use a separate general-purpose image library for other formats, profiles, animation and high bit depth. No FPNGE code or binary is vendored into core.

## Source views and single-call scanlines

`rgba_key_into(source, destination, key, tolerance, alpha_cutoff=8)` reads from a contiguous unsigned-byte source and writes into a separate, equally sized, writable unsigned-byte buffer. Use the in-place API for shared storage. The inclusive box clamps key +/- tolerance to each channel's valid range. The example in `examples/byteops_arrow.py` retains the Pillow and Arrow owners while reading a public, immutable RGBA view. It requires optional packages. Unrecognized layouts must go through an explicit general conversion.

```python
from nytro.stdlib.byteops import RGBA8Scanlines
frame = RGBA8Scanlines(8, 2)
# A literal green row followed by Up residuals equal to zero.
frame.filtered[:] = bytes(1) + bytes([0, 255, 0, 255])*8 + bytes([2]) + bytes(32)
pixels, counts = frame.restore((0, 255, 0), 12)
assert pixels == bytes(64) and counts == (16, 0)
```

This low-level API accepts decompressed scanlines only. Use validated non-interlaced RGBA8 with filter method 0, dimensions from 1 to 65536 and at most 16 million pixels. Verify checksums, complete zlib consumption and the exact inflated byte count before calling. Fill the full view again before every call. The workspace reserves a zero top row and uses at most two neighboring rows for prediction. Whole-frame residual and output buffers remain allocated. `restore()` omits keying and returns (pixels, None). Returned storage belongs to the workspace and is reused. Keep one workspace per synchronous worker. Never resize these buffers or access them concurrently. A rejected filter can leave partial data, so discard the result and refill before retrying.

The frame matcher requires the exact two-dimensional layout, including the preceding row. Its SIMD branch runs at widths of at least eight RGBA pixels. It reconstructs each row into residual storage and writes a separate output so a cleared pixel never affects the next predictor. Rows and copy-box operations retain scalar tails. The proof covers the typed programs, with separate differential checks for the backend.

## Explicit generated-PNG reader pilot

`examples/byteops_reader.py` provides `make_reader(default_factory, *, accelerated=False)`. The default is `False` and returns `default_factory()`. Pass the literal boolean `True` to select `StrictReader("compact")`. Other values raise `TypeError`. Reader construction errors propagate. There is no automatic switch between readers.

The compact reader is for trusted generated PNG fixtures only. It accepts files up to 80,000,000 bytes and images up to 16 million pixels, with RGBA8, non-interlaced input and no ancillary chunks or animation. It verifies every chunk CRC, limits IDAT chunks to 2048, checks complete zlib consumption and requires the exact inflated size. Use a general image decoder for user-supplied files or unsupported PNG features.

The returned RGBA buffer is borrowed until the reader's next `read()`. Set `reader.key = True` to fuse the documented green-box and alpha key operation. Then `reader.counts` is the final transparent and partially transparent pixel count. With `key = False`, `counts` is `None`. Use one reader per synchronous worker, keep source files stable during calls, and call `reader.close()` in `finally`.

For optional AVX2 kernel dispatch, set `NYTRO_BYTE_SIMD=avx2` and `NYTRO_PORTABLE=1` before Python imports Nytro. This setting opts into AVX2 lowering for eligible byte kernels. The PyVIR certificate does not cover the emitted machine code, so parity tests separately exercise it. Unsupported CPUs or unmatched kernels retain the ordinary kernel path. Reader or codec initialization failures are reported to the caller.

Compare full decode, keying, and FPNGE encoding with the same FPNGE build, compression level and output validation. Stock Pillow versus this reader measures the complete pipeline. Using the same compact reader for Pillow and Nytro keying isolates the key transform. Report these scopes separately. To roll back, omit `accelerated=True` and use the existing default reader factory.
