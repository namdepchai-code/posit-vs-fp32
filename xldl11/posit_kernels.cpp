#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

using Code = uint16_t;
using Wide = __int128_t;

static uint64_t bits_of(double number) {
    uint64_t bits;
    std::memcpy(&bits, &number, sizeof(bits));
    return bits;
}

static double positive_value(int code, int bits, int es) {
    int pos = bits - 2;
    const int regime_bit = (code >> pos) & 1;
    int count = 0;
    while (pos >= 0 && ((code >> pos) & 1) == regime_bit) {
        --pos;
        ++count;
    }
    const int regime = regime_bit ? count - 1 : -count;
    --pos;
    int exponent = 0;
    for (int i = 0; i < es; ++i, --pos) {
        exponent = (exponent << 1) | (pos >= 0 ? (code >> pos) & 1 : 0);
    }
    const int fraction_bits = std::max(0, pos + 1);
    const int fraction = code & ((1 << fraction_bits) - 1);
    return std::ldexp(1.0 + std::ldexp(double(fraction), -fraction_bits),
                      regime * (1 << es) + exponent);
}

struct Format {
    const int bits;
    const int size;
    const int half;
    const int mask;
    const int scale;
    const int shift;
    const uint64_t min_bits;
    const uint64_t max_bits;
    const uint64_t remainder_mask;
    std::vector<double> value;
    std::vector<int64_t> fixed;
    std::vector<uint32_t> rounding;
    std::vector<Code> add, mul;
    std::vector<double> boundaries;

    Format(int nbits, int es, int compile_tables)
        : bits(nbits), size(1 << bits), half(size / 2), mask(size - 1),
          scale((bits - 2) * (1 << es)), shift(52 - (bits - 2 - es)),
          min_bits(bits_of(std::ldexp(1.0, -scale))),
          max_bits(bits_of(std::ldexp(1.0, scale))),
          remainder_mask((uint64_t(1) << shift) - 1),
          value(size), fixed(size), rounding((max_bits - min_bits) >> shift),
          boundaries(half - 2) {
        value[half] = std::numeric_limits<double>::quiet_NaN();
        for (int code = 1; code < half; ++code) {
            const double number = positive_value(code, bits, es);
            value[code] = number;
            value[size - code] = -number;
            if (scale <= 30) {
                fixed[code] = int64_t(std::ldexp(number, scale));
                fixed[size - code] = -fixed[code];
            }
        }
        // Legacy posit rounds on the encoded bit stream. An odd code at
        // one extra bit gives its transition, including truncated exponents.
        for (int code = 1; code < half - 1; ++code) {
            boundaries[code - 1] = positive_value(2 * code + 1, bits + 1, es);
        }
        int code = 1;
        for (size_t index = 0; index < rounding.size(); ++index) {
            const uint64_t point = min_bits + (uint64_t(index) << shift);
            while (code < half - 1 && bits_of(boundaries[code - 1]) < point) {
                ++code;
            }
            const bool tie = code < half - 1 && bits_of(boundaries[code - 1]) == point;
            const int at_point = code + (tie && (code & 1));
            const int above_point = code + tie;
            rounding[index] = uint32_t(at_point) | (uint32_t(above_point) << 16);
            code = above_point;
        }
        if (compile_tables && bits <= 12) {
            mul.resize(size_t(size) * size);
            if (bits <= 10) add.resize(size_t(size) * size);
            #pragma omp parallel for schedule(static) num_threads(compile_tables) if(bits >= 10)
            for (int i = 0; i < size; ++i) {
                const size_t base = size_t(i) * size;
                for (int j = 0; j < size; ++j) {
                    mul[base + j] = encode(value[i] * value[j]);
                    if (!add.empty()) add[base + j] = encode(value[i] + value[j]);
                }
            }
        }
    }

    inline Code encode(double number) const {
        const uint64_t raw = bits_of(number);
        const uint64_t magnitude = raw & (UINT64_MAX >> 1);
        int code;
        if (magnitude - min_bits < max_bits - min_bits) {
            const uint64_t offset = magnitude - min_bits;
            const uint32_t pair = rounding[offset >> shift];
            code = (offset & remainder_mask) ? (pair >> 16) : (pair & 0xffff);
        } else if (magnitude < min_bits) {
            code = magnitude != 0;
        } else {
            code = half - 1;
            if (magnitude >= 0x7ff0000000000000ULL) return Code(half);
        }
        return Code((raw >> 63 ? -code : code) & mask);
    }

    Code encode_fixed(Wide accumulator, int fractional_bits) const {
        // If the cast lands on a rounding threshold, restore which side the
        // integer sum was on before encoding. Posit thresholds are dyadic.
        const double rounded_integer = double(accumulator);
        double number = std::ldexp(rounded_integer, -fractional_bits);
        const Wide restored = Wide(rounded_integer);
        if (restored != accumulator &&
            std::binary_search(boundaries.begin(), boundaries.end(), std::abs(number))) {
            number = std::nextafter(number, restored < accumulator
                ? std::numeric_limits<double>::infinity()
                : -std::numeric_limits<double>::infinity());
        }
        return encode(number);
    }
};

EXPORT Format* posit_create(int bits, int es, int table_threads) {
    return new Format(bits, es, table_threads);
}

EXPORT void posit_destroy(Format* format) { delete format; }

EXPORT void posit_values(const Format* format, double* dst) {
    std::copy(format->value.begin(), format->value.end(), dst);
}

EXPORT void posit_decode_dot(const Format* format, const Code* src, double* dst,
                             int64_t count, int threads, uint64_t* stats) {
    uint64_t largest = 0;
    uint64_t occupied = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(max:largest) reduction(|:occupied) if(count >= 32768)
    for (int64_t i = 0; i < count; ++i) {
        const Code code = src[i];
        dst[i] = format->value[code];
        const uint64_t magnitude = uint64_t(std::abs(format->fixed[code]));
        largest = std::max(largest, magnitude);
        occupied |= magnitude;
    }
    stats[0] = largest;
    stats[1] = occupied & (uint64_t(0) - occupied);
}

EXPORT void posit_encode(const Format* format, const double* src, Code* dst,
                         int64_t count, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 32768)
    for (int64_t i = 0; i < count; ++i) dst[i] = format->encode(src[i]);
}

template<bool TableMul, bool TableAdd, int Lanes>
static void dot_rows(const Format& format, const Code* a, const Code* b,
                     const Code* bias, Code* dst, int rows, int cols, int length,
                     int threads) {
    const auto* value = format.value.data();
    const auto* mul = format.mul.data();
    const auto* add = format.add.data();
    const int groups = (cols + Lanes - 1) / Lanes;
    const int total = rows * groups;
    #pragma omp parallel for schedule(static) num_threads(threads) if(int64_t(rows) * cols * length >= 100000)
    for (int group = 0; group < total; ++group) {
        const int row = group / groups;
        const int col = (group % groups) * Lanes;
        const int count = std::min(Lanes, cols - col);
        const Code* left = a + size_t(row) * length;
        const Code* right = b + size_t(col) * length;
        std::array<Code, Lanes> sums{};
        for (int j = 0; j < count; ++j) sums[j] = bias ? bias[col + j] : 0;
        if (count == Lanes) {
            for (int k = 0; k < length; ++k) {
                const Code x = left[k];
                if (x == 0) continue;
                for (int j = 0; j < Lanes; ++j) {
                    const Code y = right[size_t(j) * length + k];
                    const Code p = TableMul ? mul[(size_t(x) << format.bits) | y]
                                            : format.encode(value[x] * value[y]);
                    sums[j] = TableAdd ? add[(size_t(p) << format.bits) | sums[j]]
                                       : format.encode(value[sums[j]] + value[p]);
                }
            }
        } else {
            for (int j = 0; j < count; ++j) {
                Code sum = sums[j];
                for (int k = 0; k < length; ++k) {
                    const Code x = left[k], y = right[size_t(j) * length + k];
                    const Code p = TableMul ? mul[(size_t(x) << format.bits) | y]
                                            : format.encode(value[x] * value[y]);
                    sum = TableAdd ? add[(size_t(p) << format.bits) | sum]
                                   : format.encode(value[sum] + value[p]);
                }
                sums[j] = sum;
            }
        }
        std::copy_n(sums.data(), count, dst + size_t(row) * cols + col);
    }
}

EXPORT void posit_dot(const Format* format, const Code* a, const Code* b,
                      const Code* bias, Code* dst, int rows, int cols,
                      int length, int threads) {
    if (!format->add.empty()) {
        dot_rows<true, true, 4>(*format, a, b, bias, dst, rows, cols, length, threads);
    } else if (!format->mul.empty()) {
        dot_rows<true, false, 4>(*format, a, b, bias, dst, rows, cols, length, threads);
    } else {
        dot_rows<false, false, 4>(*format, a, b, bias, dst, rows, cols, length, threads);
    }
}

// The FP64 estimate is accepted only when both ends of a conservative
// error interval round to the same code. The rest use a fixed-point quire.
EXPORT int64_t posit_certify(const Format* format, const Code* a, const Code* b,
                            const Code* bias, const double* estimates, Code* dst,
                            int rows, int cols, int length, double radius, int threads) {
    int64_t exact_dots = 0;
    const int64_t count = int64_t(rows) * cols;
    const double infinity = std::numeric_limits<double>::infinity();
    const auto* fixed = format->fixed.data();
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:exact_dots) if(count >= 8192)
    for (int64_t i = 0; i < count; ++i) {
        const double estimate = estimates[i];
        if (radius == 0) {
            dst[i] = format->encode(estimate);
            continue;
        }
        const Code lo = format->encode(std::nextafter(estimate - radius, -infinity));
        const Code hi = format->encode(std::nextafter(estimate + radius, infinity));
        if (lo == hi) {
            dst[i] = lo;
            continue;
        }
        const int row = int(i / cols), col = int(i % cols);
        Wide acc = bias ? Wide(fixed[bias[col]]) * (Wide(1) << format->scale) : 0;
        const Code* left = a + size_t(row) * length;
        const Code* right = b + size_t(col) * length;
        for (int k = 0; k < length; ++k) {
            acc += Wide(fixed[left[k]]) * fixed[right[k]];
        }
        dst[i] = format->encode_fixed(acc, 2 * format->scale);
        ++exact_dots;
    }
    return exact_dots;
}

EXPORT void posit_sum(const Format* format, const Code* values, Code* dst,
                      int rows, int length, int quire, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(rows * length >= 32768)
    for (int row = 0; row < rows; ++row) {
        const Code* source = values + size_t(row) * length;
        if (quire) {
            Wide sum = 0;
            for (int i = 0; i < length; ++i) {
                sum += format->scale <= 30 ? Wide(format->fixed[source[i]])
                    : Wide(std::ldexp(format->value[source[i]], format->scale));
            }
            dst[row] = format->encode_fixed(sum, format->scale);
        } else {
            Code sum = 0;
            for (int i = 0; i < length; ++i) {
                sum = format->encode(format->value[sum] + format->value[source[i]]);
            }
            dst[row] = sum;
        }
    }
}

EXPORT void posit_affine(const Format* format, const Code* a, const Code* b,
                         Code* dst, int count, int exponent, int negative, int threads) {
    const int fractional_bits = format->scale - std::min(0, exponent);
    const int a_shift = fractional_bits + exponent;
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 32768)
    for (int i = 0; i < count; ++i) {
        const Wide product = Wide(std::ldexp(format->value[a[i]], a_shift));
        const Wide addend = Wide(std::ldexp(format->value[b[i]], fractional_bits));
        dst[i] = format->encode_fixed(addend + (negative ? -product : product), fractional_bits);
    }
}
