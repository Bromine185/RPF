/* The forces of sim.py, shared by gpu.cu (corridors) and gpu_station.cu (the station). */
__device__ int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* Two normal random numbers from (run, person, step): Philox 4x32-10, then Box-Muller. */
__device__ float2 noise2(unsigned key, unsigned person, unsigned step)
{
    unsigned c0 = person, c1 = step, c2 = 0, c3 = 0, k0 = key, k1 = 0x5EED;
    for (int i = 0; i < 10; i++) {
        const unsigned long long a = 0xD2511F53ull * c0, b = 0xCD9E8D57ull * c2;
        const unsigned n0 = (unsigned)(b >> 32) ^ c1 ^ k0, n2 = (unsigned)(a >> 32) ^ c3 ^ k1;
        c1 = (unsigned)b; c3 = (unsigned)a; c0 = n0; c2 = n2; k0 += 0x9E3779B9; k1 += 0xBB67AE85;
    }
    const float u = (c0 + 0.5f) * 2.3283064365386963e-10f, a = 6.283185307179586f * (c1 * 2.3283064365386963e-10f);
    const float m = sqrtf(-2 * logf(fminf(u, 0.99999994f)));
    return make_float2(m * cosf(a), m * sinf(a));
}

/* What pushes someone, and the free space to the person ahead. */
struct Push { float x, y, gap; };

/* Add the push of someone at (-dx, -dy) from me with velocity (vx, vy) relative to mine. (ex, ey) is where I want to go. */
__device__ void meet(Push &f, float dx, float dy, float d2, float vx, float vy, float ex, float ey, float both_radii, bool facing,
                     bool other_way)
{
    const float dist = sqrtf(d2) + 1e-9f, nx = dx / dist, ny = dy / dist;       /* from them to me */
    const float closing = vx * nx + vy * ny;
    const float rij = both_radii * (facing ? TURN : 1.0f);
    const float ahead = -(ex * nx + ey * ny), space = fmaxf(dist - rij, 0);     /* 1 = straight ahead */
    if (dist < rij + 8 * B) {
        const float overlap = fmaxf(rij - dist, 0);
        const float push = A * expf((rij - dist) / B) * (ANISOTROPY + (1 - ANISOTROPY) * (1 + ahead) / 2);
        f.x += push * nx + K_BODY * overlap * nx + KAPPA * overlap * (vx - closing * nx);
        f.y += push * ny + K_BODY * overlap * ny + KAPPA * overlap * (vy - closing * ny);
    }
    if (SIDESTEP > 0 && ahead > 0.5f && closing > 0) {
        float side = SIDESTEP * MASS * closing * expf(-space);
        if (ex * ny - ey * nx < 0) side = -side;
        f.x -= ey * side; f.y += ex * side;
    }
    if (ahead > 0 && (FOLLOW_ONCOMING || !other_way) && space < f.gap
        && dist * sqrtf(fmaxf(1 - ahead * ahead, 0)) < rij) f.gap = space;
}

/* Add the push of a wall from (wx, wy) to (wx + sx, wy + sy), with me at (px, py) moving at (vx, vy). */
__device__ void lean(Push &f, float px, float py, float wx, float wy, float sx, float sy, float vx, float vy, float radius)
{
    const float u = fminf(fmaxf(((px - wx) * sx + (py - wy) * sy) / (sx * sx + sy * sy), 0), 1);
    const float dx = px - (wx + u * sx), dy = py - (wy + u * sy), dist = sqrtf(dx * dx + dy * dy) + 1e-9f;
    if (dist >= 1) return;
    const float nx = dx / dist, ny = dy / dist, overlap = fmaxf(radius - dist, 0), vn = vx * nx + vy * ny;
    const float push = A * expf((radius - dist) / B) + K_BODY * overlap;
    f.x += push * nx - KAPPA * overlap * (vx - vn * nx);
    f.y += push * ny - KAPPA * overlap * (vy - vn * ny);
}

/* Velocity after one step: walk at `want` towards (ex, ey), pushed by f and pulled by (gx, gy) towards the group. */
__device__ float2 walk(const Push &f, float vx, float vy, float ex, float ey, float want, float gx, float gy, float2 shake)
{
    if (HEADWAY > 0) want = fminf(want, f.gap / HEADWAY);
    const float limit = fminf(1, COHESION_MAX / (sqrtf(gx * gx + gy * gy) + 1e-9f));
    const float ax = (want * ex - vx) / TAU + f.x / MASS + gx * limit, ay = (want * ey - vy) / TAU + f.y / MASS + gy * limit;
    vx += DT * (ax + NOISE * shake.x); vy += DT * (ay + NOISE * shake.y);
    const float slow = fminf(1, MAX_SPEED / fmaxf(sqrtf(vx * vx + vy * vy), 1e-9f));
    return make_float2(vx * slow, vy * slow);
}
