// The small layers between the map filters, in the memory order the filters use (channels side by side), so nothing is
// turned round in between, and with the filter's own bias added on the way.
//
// One thread per channel; a block works through PIXELS positions. Sums go to a small table, one row per block, which
// PyTorch adds up: always in the same order, so the same numbers always come out.
#define KERNEL extern "C" __global__ void

typedef unsigned short half_t;                                  // bfloat16: the top half of a float
__device__ float open(half_t v) { union { unsigned int i; float f; } u; u.i = (unsigned int)v << 16; return u.f; }
__device__ half_t shut(float f) {                               // to the nearest, ties to even, as in PyTorch
    union { float f; unsigned int i; } u; u.f = f;
    return f != f ? 0x7FC0 : (half_t)((u.i + 0x7FFF + ((u.i >> 16) & 1)) >> 16);
}
__device__ float gelu(float x) { return 0.5f * x * (1 + erff(x * 0.70710678118654752f)); }
__device__ float gelu_slope(float x) { return 0.5f * (1 + erff(x * 0.70710678118654752f)) + x * 0.3989422804014327f * expf(-0.5f * x * x); }

// A map of `map` pixels is cut into rows of PIXELS; the last may be shorter.
struct Cut { int at, many; long long from; };
__device__ Cut cut(int block, int map) {
    Cut k; const int rows = (map + PIXELS - 1) / PIXELS, row = block % rows; k.at = block / rows;
    k.from = (long long)k.at * map + row * PIXELS; k.many = min(PIXELS, map - row * PIXELS); return k;
}
#define ROW const int c = threadIdx.x, C = blockDim.x; const Cut r = cut(blockIdx.x, map); const long long p0 = r.from * C + c;
#define PIX for (int p = 0; p < r.many; p++)
#define HERE p0 + (long long)p * C

// (x + bias) -> sums for the mean and the spread
KERNEL norm_sums(const half_t *x, const float *bias, float *sums, int map) {
    ROW const float add = bias ? bias[c] : 0; float s = 0, q = 0;
    PIX { const float v = open(x[HERE]) + add; s += v; q += v * v; }
    sums[((long long)blockIdx.x * C + c) * 2] = s; sums[((long long)blockIdx.x * C + c) * 2 + 1] = q;
}
// One block per map: its mean and spread, and from them the whole step from filter to activation as x * scale + shift.
// kept: sums of x + bias per channel, then the mean and 1 / spread
KERNEL norm_plan(const float *sums, const float *bias, const float *weight, const float *level, float *scale, float *shift, double *kept, float eps, int map) {
    const int c = threadIdx.x, C = blockDim.x, m = blockIdx.x, rows = (map + PIXELS - 1) / PIXELS; double s = 0, q = 0;
    __shared__ double S[MOST], Q[MOST];
    for (int r = 0; r < rows; r++) { const float *v = sums + (((long long)m * rows + r) * C + c) * 2; s += v[0]; q += v[1]; }
    S[c] = s; Q[c] = q; double *out = kept + (long long)m * (C + 2); out[c] = s;
    __syncthreads();
    if (c == 0) {
        for (int k = 1; k < C; k++) { S[0] += S[k]; Q[0] += Q[k]; }
        const double n = (double)C * map, mean = S[0] / n, spread = Q[0] / n - mean * mean; S[0] = mean; Q[0] = 1 / sqrt((spread > 0 ? spread : 0) + eps);
        out[C] = S[0]; out[C + 1] = Q[0];
    }
    __syncthreads();
    scale[m * C + c] = (float)(Q[0] * weight[c]); shift[m * C + c] = (float)(((bias ? bias[c] : 0) - S[0]) * Q[0] * weight[c] + level[c]);
}
// The same for the gradient. grads: for the bias, the weight and the level, still per map
KERNEL norm_back_plan(const float *sums, const float *bias, const float *weight, const double *kept, float *slope, float *flat, double *grads, int map) {
    const int c = threadIdx.x, C = blockDim.x, m = blockIdx.x, rows = (map + PIXELS - 1) / PIXELS; double g = 0, gx = 0;
    __shared__ double G[MOST], Z[MOST];
    for (int r = 0; r < rows; r++) { const float *v = sums + (((long long)m * rows + r) * C + c) * 2; g += v[0]; gx += v[1]; }
    const double *in = kept + (long long)m * (C + 2), mean = in[C], rate = in[C + 1], b = bias ? bias[c] : 0, off = b - mean, gz = (gx + g * off) * rate;
    G[c] = g * weight[c]; Z[c] = gz * weight[c];
    __syncthreads();
    if (c == 0) for (int k = 1; k < C; k++) { G[0] += G[k]; Z[0] += Z[k]; }
    __syncthreads();
    // dx = rate * (weight * g - mean of that - z * mean of that times z), with z = (x + off) * rate
    const double n = (double)C * map, tilt = -Z[0] / n * rate * rate, f = -G[0] / n * rate + tilt * off;
    if (c == 0) slope[m] = (float)tilt;
    flat[m * C + c] = (float)f; double *out = grads + (long long)m * 3 * C + c;
    out[0] = g * weight[c] * rate + tilt * (in[c] - map * b) + map * f; out[C] = gz; out[2 * C] = g;
}
// scale and shift: per map and channel, everything between the filter and the activation in one go
KERNEL norm_apply(const half_t *x, const float *scale, const float *shift, half_t *y, int map, int act) {
    ROW const float a = scale[r.at * C + c], b = shift[r.at * C + c];
    PIX { const float v = open(x[HERE]) * a + b; y[HERE] = shut(act ? gelu(v) : v); }
}
// sums of the gradient d after undoing the activation, and of d times the input
KERNEL norm_back_sums(const half_t *x, const half_t *d, const float *scale, const float *shift, float *sums, int map, int act) {
    ROW const float a = scale[r.at * C + c], b = shift[r.at * C + c]; float s = 0, q = 0;
    PIX { const float v = open(x[HERE]), g = open(d[HERE]) * (act ? gelu_slope(v * a + b) : 1); s += g; q += g * v; }
    sums[((long long)blockIdx.x * C + c) * 2] = s; sums[((long long)blockIdx.x * C + c) * 2 + 1] = q;
}
// dx = g * scale + x * slope + flat
KERNEL norm_back(const half_t *x, const half_t *d, const float *scale, const float *shift, const float *slope, const float *flat, half_t *dx, int map, int act) {
    ROW const float a = scale[r.at * C + c], b = shift[r.at * C + c], m = slope[r.at], l = flat[r.at * C + c];
    PIX { const float v = open(x[HERE]), g = open(d[HERE]) * (act ? gelu_slope(v * a + b) : 1); dx[HERE] = shut(g * a + v * m + l); }
}
KERNEL gelu_apply(const half_t *x, const float *bias, half_t *y, int map) {
    ROW const float b = bias[c];
    PIX y[HERE] = shut(gelu(open(x[HERE]) + b));
}
KERNEL gelu_back(const half_t *x, const half_t *d, const float *bias, half_t *dx, float *sums, int map) {
    ROW const float b = bias[c]; float s = 0;
    PIX { const float g = open(d[HERE]) * gelu_slope(open(x[HERE]) + b); dx[HERE] = shut(g); s += g; }
    sums[(long long)blockIdx.x * C + c] = s;
}
// old + x + bias
KERNEL add_apply(const half_t *old, const half_t *x, const float *bias, half_t *y, int map) {
    ROW const float b = bias[c];
    PIX y[HERE] = shut(open(old[HERE]) + (open(x[HERE]) + b));
}
KERNEL add_back(const half_t *d, float *sums, int map) {
    ROW float s = 0;
    PIX s += open(d[HERE]);
    sums[(long long)blockIdx.x * C + c] = s;
}
