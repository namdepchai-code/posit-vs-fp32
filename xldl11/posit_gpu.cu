// Legacy PositNN rounding and dot products for the Fashion-MNIST configurations.
using u64 = unsigned long long;
using u32 = unsigned int;
using i64 = long long;

__device__ __forceinline__ int encode(double x, const u32* lut, const u64* fmt, bool sticky=false) {
    const u64 raw = (u64)__double_as_longlong(x);
    const u64 mag = raw & 0x7fffffffffffffffULL;
    const u64 offset = mag - fmt[0];
    int code;
    if (offset < fmt[1] - fmt[0]) {
        const u32 pair = lut[offset >> fmt[2]];
        code = (sticky || (offset & fmt[3])) ? pair >> 16 : pair & 65535U;
    } else if (mag < fmt[0]) {
        code = mag != 0 || sticky;
    } else {
        if (mag >= 0x7ff0000000000000ULL) return fmt[5];
        code = fmt[5] - 1;
    }
    return ((raw >> 63) ? -code : code) & fmt[4];
}

extern "C" __global__ void encode_array(
    const double* values, int* out, const u32* lut, const u64* fmt, int count
) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) out[i] = encode(values[i], lut, fmt);
}

constexpr int Tile = 16;

extern "C" __global__ void rounded_dot(
    const int* a, const int* b, const int* bias, int* out,
    const double* values, const u32* lut, const u64* fmt,
    int rows, int cols, int length, int use_bias
) {
    __shared__ int left[Tile][Tile + 1];
    __shared__ int right[Tile][Tile + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row = blockIdx.y * Tile + y;
    const int col = blockIdx.x * Tile + x;
    const int b_row = blockIdx.x * Tile + y;
    int sum = use_bias && col < cols ? bias[col] : 0;
    for (int step = 0; step < length; step += Tile) {
        const int k = step + x;
        left[y][x] = row < rows && k < length ? a[row * length + k] : 0;
        right[y][x] = b_row < cols && k < length ? b[b_row * length + k] : 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            const int p = left[y][j], q = right[x][j];
            if (p && q) {
                const int product = encode(__dmul_rn(values[p], values[q]), lut, fmt);
                sum = encode(__dadd_rn(values[sum], values[product]), lut, fmt);
            }
        }
        __syncthreads();
    }
    if (row < rows && col < cols) out[row * cols + col] = sum;
}

extern "C" __global__ void rounded_reduce(
    const int* data, int* out, const double* values, const u32* lut,
    const u64* fmt, int rows, int length
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int sum = 0;
    for (int k = 0; k < length; ++k) {
        const int value = data[row * length + k];
        if (value) sum = encode(__dadd_rn(values[sum], values[value]), lut, fmt);
    }
    out[row] = sum;
}

struct Wide {
    u64 hi, lo;

    __device__ __forceinline__ void add_product(i64 x, i64 y) {
        const bool neg = (x < 0) != (y < 0);
        const u64 a = x < 0 ? -(u64)x : (u64)x;
        const u64 b = y < 0 ? -(u64)y : (u64)y;
        u64 low = a * b, high = __umul64hi(a, b);
        if (neg) {
            low = -low;
            high = ~high + (low == 0);
        }
        const u64 old_lo = lo;
        lo += low;
        hi += high + (lo < old_lo);
    }

    __device__ __forceinline__ int round(const u32* lut, const u64* fmt, int fraction) const {
        const bool neg = (hi >> 63) != 0;
        const u64 low = neg ? -lo : lo, high = neg ? ~hi + (low == 0) : hi;
        if (!low && !high) return 0;
        const int top = high ? 127 - __clzll(high) : 63 - __clzll(low);
        const int shift = top - 52;
        u64 significant;
        bool sticky = false;
        if (shift <= 0) {
            significant = low << -shift;
        } else if (shift < 64) {
            significant = (high << (64 - shift)) | (low >> shift);
            sticky = (low & ((1ULL << shift) - 1)) != 0;
        } else {
            const int extra = shift - 64;
            significant = high >> extra;
            sticky = low != 0 || (high & ((1ULL << extra) - 1)) != 0;
        }
        const u64 raw = ((u64)neg << 63) | ((u64)(top - fraction + 1023) << 52)
            | (significant & 0xfffffffffffffULL);
        return encode(__longlong_as_double((i64)raw), lut, fmt, sticky);
    }
};

extern "C" __global__ void certify_dot(
    const int* a, const int* b, const int* bias, const double* estimate, const double* radius,
    int* out, const i64* fixed, const u32* lut, const u64* fmt,
    int rows, int cols, int length, int use_bias, int scale
) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= rows * cols) return;
    const double x = estimate[index], error = *radius;
    if (error == 0) {
        out[index] = encode(x, lut, fmt);
        return;
    }
    const int lower = encode(__dadd_rd(x, -error), lut, fmt);
    const int upper = encode(__dadd_ru(x, error), lut, fmt);
    if (lower == upper) {
        out[index] = lower;
        return;
    }
    const int row = index / cols, col = index % cols;
    Wide sum{0, 0};
    if (use_bias) sum.add_product(fixed[bias[col]], 1LL << scale);
    for (int k = 0; k < length; ++k) {
        sum.add_product(fixed[a[row * length + k]], fixed[b[col * length + k]]);
    }
    out[index] = sum.round(lut, fmt, 2 * scale);
}
