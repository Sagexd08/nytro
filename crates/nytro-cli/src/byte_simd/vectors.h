/* Opt-in x86 C11 lowering for the exact, checked byte transforms in mod.rs.
 * All loads are unaligned, full blocks only. Calls retain the generated ABI checks.
 * x86 bytes inside each 32-bit lane are R,G,B,A in increasing address order. */
#if defined(NYTRO_ENABLE_BYTE_AVX2) && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#define NYTRO_BYTE_DISPATCH 1

__attribute__((target("avx2")))
static inline int64_t nytro_sum_lanes(__m256i counts) {
    __m128i lo = _mm256_castsi256_si128(counts);
    __m128i hi = _mm256_extracti128_si256(counts, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (int64_t)(uint32_t)_mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
static void nytro_avx_box(const uint8_t *p, uint8_t *dst, int64_t n, int r0, int r1, int g0, int g1,
                          int b0, int b1, int cutoff, int64_t *clear, int64_t *partial) {
    const __m256i low = _mm256_set1_epi32(r0 | (g0 << 8) | (b0 << 16));
    const __m256i high = _mm256_set1_epi32(r1 | (g1 << 8) | (b1 << 16) | (-16777216));
    const __m256i zero = _mm256_setzero_si256(), floor = _mm256_set1_epi32(cutoff);
    const __m256i max = _mm256_set1_epi32(255);
    __m256i cleared0 = zero, cleared1 = zero;
    __m256i trans0 = zero, trans1 = zero;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i *)(p + 4 * i));
        const __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + 4 * i + 32));
        const __m256i out0 = _mm256_or_si256(_mm256_subs_epu8(low, v0), _mm256_subs_epu8(v0, high));
        const __m256i out1 = _mm256_or_si256(_mm256_subs_epu8(low, v1), _mm256_subs_epu8(v1, high));
        const __m256i a0 = _mm256_srli_epi32(v0, 24);
        const __m256i a1 = _mm256_srli_epi32(v1, 24);
        const __m256i k0 = _mm256_andnot_si256(_mm256_cmpeq_epi32(out0, zero), _mm256_cmpgt_epi32(a0, floor));
        const __m256i k1 = _mm256_andnot_si256(_mm256_cmpeq_epi32(out1, zero), _mm256_cmpgt_epi32(a1, floor));
        cleared0 = _mm256_sub_epi32(cleared0, _mm256_cmpeq_epi32(k0, zero));
        cleared1 = _mm256_sub_epi32(cleared1, _mm256_cmpeq_epi32(k1, zero));
        trans0 = _mm256_sub_epi32(trans0, _mm256_and_si256(k0, _mm256_cmpgt_epi32(max, a0)));
        trans1 = _mm256_sub_epi32(trans1, _mm256_and_si256(k1, _mm256_cmpgt_epi32(max, a1)));
        _mm256_storeu_si256((__m256i *)(dst + 4 * i), _mm256_and_si256(k0, v0));
        _mm256_storeu_si256((__m256i *)(dst + 4 * i + 32), _mm256_and_si256(k1, v1));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(p + 4 * i));
        const __m256i outside = _mm256_or_si256(_mm256_subs_epu8(low, v), _mm256_subs_epu8(v, high));
        const __m256i alpha = _mm256_srli_epi32(v, 24);
        const __m256i keep = _mm256_andnot_si256(_mm256_cmpeq_epi32(outside, zero),
                                                 _mm256_cmpgt_epi32(alpha, floor));
        cleared0 = _mm256_sub_epi32(cleared0, _mm256_cmpeq_epi32(keep, zero));
        trans0 = _mm256_sub_epi32(trans0, _mm256_and_si256(keep, _mm256_cmpgt_epi32(max, alpha)));
        _mm256_storeu_si256((__m256i *)(dst + 4 * i), _mm256_and_si256(keep, v));
    }
    *clear = nytro_sum_lanes(_mm256_add_epi32(cleared0, cleared1));
    *partial = nytro_sum_lanes(_mm256_add_epi32(trans0, trans1));
    for (; i < n; ++i) {
        const uint8_t *x = p + 4 * i;
        if (x[3] <= cutoff || (r0 <= x[0] && x[0] <= r1 && g0 <= x[1] && x[1] <= g1 && b0 <= x[2] && x[2] <= b1)) {
            memset(dst + 4 * i, 0, 4);
            ++*clear;
        } else {
            if (p != dst) memcpy(dst + 4 * i, x, 4);
            if (x[3] < 255) ++*partial;
        }
    }
}

__attribute__((target("avx2")))
static void nytro_avx_diff(const uint8_t *left, const uint8_t *right, uint8_t *mask,
                           int64_t n, int threshold, int64_t *count, int64_t *sum) {
    const __m256i limit = _mm256_set1_epi8((char)threshold), zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i counts = zero, sums = zero;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)(left + i));
        const __m256i y = _mm256_loadu_si256((const __m256i *)(right + i));
        const __m256i d = _mm256_or_si256(_mm256_subs_epu8(x, y), _mm256_subs_epu8(y, x));
        const __m256i small = _mm256_cmpeq_epi8(_mm256_subs_epu8(d, limit), zero);
        const __m256i active = _mm256_andnot_si256(small, ones);
        counts = _mm256_add_epi64(counts, _mm256_sad_epu8(active, zero));
        sums = _mm256_add_epi64(sums, _mm256_sad_epu8(x, y));
        _mm256_storeu_si256((__m256i *)(mask + i), _mm256_sub_epi8(zero, active));
    }
    uint64_t c[4], s[4];
    _mm256_storeu_si256((__m256i *)c, counts);
    _mm256_storeu_si256((__m256i *)s, sums);
    *count = 0; *sum = 0;
    for (int j = 0; j < 4; ++j) { *count += c[j]; *sum += s[j]; }
    for (; i < n; ++i) {
        const int delta = abs((int)left[i] - (int)right[i]);
        mask[i] = delta > threshold ? 255 : 0;
        *count += delta > threshold;
        *sum += delta;
    }
}

// Split even/odd channels in-place, then multiply adjacent 16-bit lanes.
__attribute__((target("avx2")))
static void nytro_avx_luma(const uint8_t *src, uint8_t *out, int64_t n, int threshold,
                           int64_t *bright, int64_t *clear) {
    const __m256i zero = _mm256_setzero_si256(), rb = _mm256_set1_epi32(77 | (29 << 16));
    const __m256i bytes = _mm256_set1_epi32(0x00ff00ff), g = _mm256_set1_epi32(150);
    const __m256i floor = _mm256_set1_epi32(threshold - 1), bias = _mm256_set1_epi32(128);
    __m256i hot = zero, empty = zero;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(src + 4 * i));
        const __m256i x = _mm256_madd_epi16(_mm256_and_si256(v, bytes), rb);
        const __m256i y = _mm256_madd_epi16(_mm256_srli_epi16(v, 8), g);
        const __m256i lum = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(x, y), bias), 8);
        hot = _mm256_sub_epi32(hot, _mm256_cmpgt_epi32(lum, floor));
        empty = _mm256_sub_epi32(empty, _mm256_cmpeq_epi32(_mm256_srli_epi32(v, 24), zero));
        const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(lum), _mm256_extracti128_si256(lum, 1));
        _mm_storel_epi64((__m128i *)(out + i), _mm_packus_epi16(words, words));
    }
    *bright = nytro_sum_lanes(hot);
    *clear = nytro_sum_lanes(empty);
    for (; i < n; ++i) {
        const uint8_t *p = src + 4 * i;
        out[i] = (uint8_t)((77 * p[0] + 150 * p[1] + 29 * p[2] + 128) >> 8);
        *bright += out[i] >= threshold;
        *clear += p[3] == 0;
    }
}

// Inverse PNG filters for RGBA8. Caller only dispatches whole pixels.
__attribute__((target("avx2")))
static void nytro_avx_row(uint8_t *row, const uint8_t *up, size_t n, int mode) {
    size_t i = 0;
    if (mode == 2) {
        for (; i + 64 <= n; i += 64) {
            _mm256_storeu_si256((__m256i *)(row + i),
                _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(row + i)),
                                _mm256_loadu_si256((const __m256i *)(up + i))));
            _mm256_storeu_si256((__m256i *)(row + i + 32),
                _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(row + i + 32)),
                                _mm256_loadu_si256((const __m256i *)(up + i + 32))));
        }
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_si256((__m256i *)(row + i),
                _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(row + i)),
                                _mm256_loadu_si256((const __m256i *)(up + i))));
        }
        for (; i < n; ++i) row[i] += up[i];
    } else if (mode == 1) {
        __m128i prev = _mm_setzero_si128();
        for (; i + 16 <= n; i += 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)(row + i));
            v = _mm_add_epi8(v, _mm_slli_si128(v, 4));
            v = _mm_add_epi8(v, _mm_slli_si128(v, 8));
            v = _mm_add_epi8(v, prev);
            prev = _mm_shuffle_epi32(v, 255);
            _mm_storeu_si128((__m128i *)(row + i), v);
        }
        for (; i < n; ++i) row[i] += row[i - 4];
    } else if (mode == 3) {
        __m128i a = _mm_setzero_si128();
        const __m128i clip = _mm_set1_epi16(255);
        for (; i < n; i += 4) {
            const __m128i v = _mm_cvtepu8_epi16(_mm_loadu_si32(row + i));
            const __m128i b = _mm_cvtepu8_epi16(_mm_loadu_si32(up + i));
            const __m128i pred = _mm_srli_epi16(_mm_add_epi16(a, b), 1);
            a = _mm_and_si128(_mm_add_epi16(v, pred), clip);
            _mm_storeu_si32(row + i, _mm_packus_epi16(a, a));
        }
    } else if (mode == 4) {
        // Paeth's projection selects the nearer endpoint outside [lo, hi].
        // Comparing t=3*c-a-b preserves the specified endpoint tie order.
        __m128i a = _mm_setzero_si128(), c = a, three_c = a;
        const __m128i clip = _mm_set1_epi16(255);
        for (; i < n; i += 4) {
            const __m128i v = _mm_cvtepu8_epi16(_mm_loadu_si32(row + i));
            const __m128i b = _mm_cvtepu8_epi16(_mm_loadu_si32(up + i));
            const __m128i ab = _mm_add_epi16(a, b);
            const __m128i lo = _mm_min_epi16(a, b), hi = _mm_max_epi16(a, b);
            const __m128i t = _mm_sub_epi16(three_c, ab);
            __m128i pred = _mm_blendv_epi8(hi, c, _mm_cmpgt_epi16(t, lo));
            pred = _mm_blendv_epi8(lo, pred, _mm_cmpgt_epi16(hi, t));
            a = _mm_and_si128(_mm_add_epi16(v, pred), clip);
            c = b;
            three_c = _mm_add_epi16(_mm_add_epi16(b, b), b);
            _mm_storeu_si32(row + i, _mm_packus_epi16(a, a));
        }
    }
}

// data begins with a previous scanline. Keep reconstructed pixels unkeyed
// so the following row sees the original neighbors, also for Average/Paeth.
__attribute__((target("avx2")))
static void nytro_avx_scan(uint8_t *data, uint8_t *out, size_t w, size_t h,
                           int r0, int r1, int g0, int g1, int b0, int b1, int cutoff,
                           int64_t *clear, int64_t *partial) {
    const size_t pitch = 4 * w, stride = pitch + 1;
    *clear = *partial = 0;
    for (size_t y = 0; y < h; ++y) {
        uint8_t *row = data + (y + 1) * stride + 1;
        uint8_t *target = out + y * pitch;
        const int mode = row[-1];
        if (mode > 4) { *clear = *partial = -1; return; }
        if (mode) nytro_avx_row(row, row - stride, pitch, mode);
        if (cutoff < 0) {
            memcpy(target, row, pitch);
        } else {
            int64_t a, b;
            nytro_avx_box(row, target, (int64_t)w, r0, r1, g0, g1, b0, b1, cutoff, &a, &b);
            *clear += a;
            *partial += b;
        }
    }
}
#endif
