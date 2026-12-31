/* The movement rules of sim.py for many runs at once.

   People live in the slots of 1 m floor cells: slot = cell * CAP + k. Cells are refilled every
   REFILL steps, and LAG is the furthest anyone can walk in between, so searching LAG further than
   the interaction range never misses a neighbour. Each step reads one copy of the positions and
   writes the other, so everyone moves at once. Someone who has left is parked at x = GONE.
   Results do not depend on the order threads run in: cells are sorted, and sums follow that order. */
#define GONE 1e9f
#define NEAR_MAX 256
#define WINDOW 200                      /* waiting people considered per end and step, as in sim.py */

struct Run { float length, width; int periodic, gates, walls, nx, ny; unsigned key; int first; };
struct Person { float v0, off_x, off_y, radius, sign, due, y; int group, group_size, run; };

__device__ int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
__device__ int cell_of(const Run &g, int run, float x, float y)
{
    return (run * NX + clampi((int)floorf(x), 0, g.nx - 1)) * NY + clampi((int)floorf(y), 0, g.ny - 1);
}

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

/* Refill, part 1: everyone still inside notes themselves in their new cell. */
extern "C" __global__ void assign(const int *n_active, const int *active, const float4 *P, const int *who,
                                  const Person *people, const Run *runs, int *home, int *count, int *listed, int *error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *n_active) return;
    const int s = active[i], id = who[s];
    if (P[s].x >= GONE) { home[id] = -1; return; }
    const int run = people[id].run, c = cell_of(runs[run], run, P[s].x, P[s].y), k = atomicAdd(&count[c], 1);
    if (k < CAP) listed[c * CAP + k] = id; else atomicOr(error, 1);
}

/* Refill, part 2: each cell sorts its people and moves them into its slots. */
extern "C" __global__ void place(int cells, const int *count, const int *listed, const Person *people, const float4 *P,
                                 float4 *P_new, float *body, int *who_new, int *home, int *active, int *n_active)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    const int n = min(count[c], CAP);
    if (!n) return;
    int ids[CAP];
    for (int k = 0; k < n; k++) {
        const int id = listed[c * CAP + k];
        int j = k;
        for (; j > 0 && ids[j - 1] > id; j--) ids[j] = ids[j - 1];
        ids[j] = id;
    }
    const int at = atomicAdd(n_active, n);
    for (int k = 0; k < n; k++) {
        const int id = ids[k], s = c * CAP + k;
        P_new[s] = P[home[id]]; who_new[s] = id; home[id] = s; active[at + k] = s;
        body[s] = people[id].radius * people[id].sign;
    }
}

/* Let due people in where there is room; the rest wait outside. One block per run and end. */
extern "C" __global__ void enter(int step, const Run *runs, const Person *people, const int *order, const int *order_end,
                                 int *order_next, int *window, int *n_window, float4 *P, float *body, int *who, int *home,
                                 int *count, int *active, int *n_active, int *entered, int *error)
{
    __shared__ float2 near[NEAR_MAX];
    __shared__ int n_near;
    __shared__ unsigned char open[WINDOW];
    const int q = blockIdx.x, run = q >> 1, end = q & 1, i = threadIdx.x, waiting = n_window[q];
    const float now = (float)(step * (double)DT);
    int *line = window + q * WINDOW;
    if (!waiting || people[line[0]].due > now) return;
    const Run g = runs[run];
    const float edge = end ? g.length - 0.02f : 0.02f, room = (2 * RADIUS + .05f) * (2 * RADIUS + .05f);
    const float lo = RADIUS + .05f, hi = g.width - RADIUS - .05f;
    const float shift[5] = {0, .4f, -.4f, .8f, -.8f};
    if (i == 0) n_near = 0;
    __syncthreads();
    const int column = (run * NX + (end ? g.nx - 1 : 0)) * NY;
    for (int j = i; j < g.ny * CAP; j += blockDim.x) {
        const int c = column + j / CAP;
        if (j % CAP >= count[c]) continue;
        const float4 p = P[c * CAP + j % CAP];
        if (fabsf(p.x - edge) < 2 * RADIUS + 0.1f) {
            const int k = atomicAdd(&n_near, 1);
            if (k < NEAR_MAX) near[k] = make_float2(p.x, p.y); else atomicOr(error, 2);
        }
    }
    __syncthreads();
    if (i < WINDOW) {
        open[i] = 0;
        if (i < waiting && people[line[i]].due <= now)
            for (int t = 0; t < 5; t++) {
                const float y = fminf(fmaxf(people[line[i]].y + shift[t], lo), hi);
                bool ok = true;
                for (int k = 0; k < min(n_near, NEAR_MAX) && ok; k++) {
                    const float dx = edge - near[k].x, dy = y - near[k].y;
                    ok = dx * dx + dy * dy > room;
                }
                if (ok) open[i] |= 1 << t;
            }
    }
    __syncthreads();
    if (i) return;
    float at[ENTER_MAX];
    int place_in_line[ENTER_MAX], n = 0;
    for (int w = 0; w < min(waiting, WINDOW); w++)
        for (int t = 0; t < 5 && open[w]; t++) {
            if (!(open[w] >> t & 1)) continue;
            const float y = fminf(fmaxf(people[line[w]].y + shift[t], lo), hi);
            bool ok = true;
            for (int k = 0; k < n && ok; k++) ok = (y - at[k]) * (y - at[k]) > room;
            if (!ok) continue;
            if (n == ENTER_MAX) { atomicOr(error, 4); break; }
            at[n] = y; place_in_line[n++] = w;
            break;
        }
    if (!n) return;
    float speed[ENTER_MAX];
    for (int k = 0; k < n; k++) {              /* do not run into a slow crowd at full speed */
        float sum = 0; int m = 0;
        for (int cx = clampi((int)floorf(edge - 1 - LAG), 0, g.nx - 1); cx <= clampi((int)floorf(edge + 1 + LAG), 0, g.nx - 1); cx++)
            for (int cy = clampi((int)floorf(at[k] - 1 - LAG), 0, g.ny - 1); cy <= clampi((int)floorf(at[k] + 1 + LAG), 0, g.ny - 1); cy++) {
                const int c = (run * NX + cx) * NY + cy;
                for (int s = c * CAP; s < c * CAP + count[c]; s++) {
                    const float4 p = P[s];
                    if ((p.x - edge) * (p.x - edge) + (p.y - at[k]) * (p.y - at[k]) <= 1) { sum += sqrtf(p.z * p.z + p.w * p.w); m++; }
                }
            }
        const float v0 = people[line[place_in_line[k]]].v0;
        speed[k] = m ? fminf(v0, sum / m + 0.1f) : v0;
    }
    for (int k = 0; k < n; k++) {
        const int id = line[place_in_line[k]], c = cell_of(g, run, edge, at[k]);
        if (count[c] >= CAP) { atomicOr(error, 1); return; }
        const int s = c * CAP + count[c]++;
        P[s] = make_float4(edge, at[k], speed[k] * people[id].sign, 0);
        body[s] = people[id].radius * people[id].sign; who[s] = id; home[id] = s;
        active[atomicAdd(n_active, 1)] = s;
        line[place_in_line[k]] = -1;
    }
    atomicAdd(&entered[run], n);
    int kept = 0;
    for (int w = 0; w < waiting; w++) if (line[w] >= 0) line[kept++] = line[w];
    while (kept < WINDOW && order_next[q] < order_end[q]) line[kept++] = order[order_next[q]++];
    n_window[q] = kept;
}

/* Move everyone by one time step. */
extern "C" __global__ void move(int step, const int *n_active, const int *active, const Run *runs, const float4 *gates,
                                const float4 *walls, const Person *people, const int *who, const int *home, const int *count,
                                const float *body, const float4 *P, float4 *P_new)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *n_active) return;
    const int s = active[i];
    const float4 p = P[s];
    if (p.x >= GONE) { P_new[s] = p; return; }
    const int id = who[s];
    const Person me = people[id];
    const Run g = runs[me.run];

    /* Where to: slightly past the next gate, so nobody turns sideways in it. */
    float ex = me.sign, ey = 0;
    if (!g.periodic)
        for (int k = 0; k < g.gates; k++) {
            const float4 gate = gates[me.run * GATES + (me.sign > 0 ? k : g.gates - 1 - k)];
            if ((gate.x - p.x) * me.sign > 0) {
                const float r = me.radius + 0.05f, ty = fminf(fmaxf(p.y, gate.y + r), gate.z - r);
                const float dx = gate.x - p.x + 0.3f * me.sign, dy = ty - p.y, d = sqrtf(dx * dx + dy * dy);
                ex = dx / d; ey = dy / d;
                break;
            }
        }

    float fx = 0, fy = 0, gap = 1e30f;
    const float reach = CUTOFF + LAG;
    int x0 = (int)floorf(p.x - reach), x1 = (int)floorf(p.x + reach);
    if (!g.periodic) { x0 = clampi(x0, 0, g.nx - 1); x1 = clampi(x1, 0, g.nx - 1); }
    const int y0 = clampi((int)floorf(p.y - reach), 0, g.ny - 1), y1 = clampi((int)floorf(p.y + reach), 0, g.ny - 1);
    for (int cx = x0; cx <= x1; cx++)
        for (int cy = y0; cy <= y1; cy++) {
            /* Skip cells out of reach. The outermost ones also hold anyone pushed past the edge. */
            float ax = cx > p.x ? cx - p.x : p.x > cx + 1 ? p.x - cx - 1 : 0, ay = cy > p.y ? cy - p.y : p.y > cy + 1 ? p.y - cy - 1 : 0;
            if (!g.periodic && ((cx == 0 && p.x > 1) || (cx == g.nx - 1 && p.x < cx))) ax = fmaxf(ax - 1, 0);
            if ((cy == 0 && p.y > 1) || (cy == g.ny - 1 && p.y < cy)) ay = fmaxf(ay - 1, 0);
            if (ax * ax + ay * ay > reach * reach) continue;
            const int c = (me.run * NX + (g.periodic ? (cx + g.nx) % g.nx : cx)) * NY + cy, last = c * CAP + count[c];
            for (int o = c * CAP; o < last; o++) {
                const float4 b = P[o];
                float dx = p.x - b.x, dy = p.y - b.y;
                if (g.periodic) dx -= g.length * rintf(dx / g.length);
                const float d2 = dx * dx + dy * dy;
                if (d2 >= CUTOFF * CUTOFF || o == s) continue;
                const float dist = sqrtf(d2) + 1e-9f, nx = dx / dist, ny = dy / dist;       /* from them to me */
                const float vx = b.z - p.z, vy = b.w - p.w, closing = vx * nx + vy * ny;
                const bool facing = body[o] * me.sign < 0;
                const float rij = (me.radius + fabsf(body[o])) * (facing ? TURN : 1.0f);
                const float ahead = -(ex * nx + ey * ny), space = fmaxf(dist - rij, 0);     /* 1 = straight ahead */
                if (dist < rij + 8 * B) {
                    const float overlap = fmaxf(rij - dist, 0);
                    const float push = A * expf((rij - dist) / B) * (ANISOTROPY + (1 - ANISOTROPY) * (1 + ahead) / 2);
                    fx += push * nx + K_BODY * overlap * nx + KAPPA * overlap * (vx - closing * nx);
                    fy += push * ny + K_BODY * overlap * ny + KAPPA * overlap * (vy - closing * ny);
                }
                if (SIDESTEP > 0 && ahead > 0.5f && closing > 0) {
                    float side = SIDESTEP * MASS * closing * expf(-space);
                    if (ex * ny - ey * nx < 0) side = -side;
                    fx -= ey * side; fy += ex * side;
                }
                if (ahead > 0 && (FOLLOW_ONCOMING || !facing) && space < gap
                    && dist * sqrtf(fmaxf(1 - ahead * ahead, 0)) < rij) gap = space;
            }
        }

    for (int k = 0; k < g.walls; k++) {
        const float4 w = walls[me.run * WALLS + k];
        const float sx = w.z - w.x, sy = w.w - w.y;
        const float u = fminf(fmaxf(((p.x - w.x) * sx + (p.y - w.y) * sy) / (sx * sx + sy * sy), 0), 1);
        const float dx = p.x - (w.x + u * sx), dy = p.y - (w.y + u * sy), dist = sqrtf(dx * dx + dy * dy) + 1e-9f;
        if (dist >= 1) continue;
        const float nx = dx / dist, ny = dy / dist, overlap = fmaxf(me.radius - dist, 0), vn = p.z * nx + p.w * ny;
        const float push = A * expf((me.radius - dist) / B) + K_BODY * overlap;
        fx += push * nx - KAPPA * overlap * (p.z - vn * nx);
        fy += push * ny - KAPPA * overlap * (p.w - vn * ny);
    }

    const float want = HEADWAY > 0 ? fminf(me.v0, gap / HEADWAY) : me.v0;
    float acc_x = (want * ex - p.z) / TAU + fx / MASS, acc_y = (want * ey - p.w) / TAU + fy / MASS;
    if (COHESION > 0 && me.group_size > 1) {
        float mx = 0, my = 0; int n = 0;
        for (int m = me.group; m < me.group + me.group_size; m++) {
            if (home[m] < 0) continue;
            const float4 o = P[home[m]];
            if (o.x >= GONE) continue;
            mx += o.x - p.x - people[m].off_x; my += o.y - p.y - people[m].off_y; n++;
        }
        const float gx = COHESION * (mx / n + me.off_x), gy = COHESION * (my / n + me.off_y);
        const float limit = fminf(1, COHESION_MAX / (sqrtf(gx * gx + gy * gy) + 1e-9f));
        acc_x += gx * limit; acc_y += gy * limit;
    }
    const float2 shake = noise2(g.key, id - g.first, step);
    float vx = p.z + DT * (acc_x + NOISE * shake.x), vy = p.w + DT * (acc_y + NOISE * shake.y);
    const float slow = fminf(1, MAX_SPEED / fmaxf(sqrtf(vx * vx + vy * vy), 1e-9f));
    vx *= slow; vy *= slow;
    float x = p.x + DT * vx;
    if (g.periodic) x -= g.length * floorf(x / g.length);
    else if ((me.sign > 0 && x > g.length) || (me.sign < 0 && x < 0) || x < -0.3f || x > g.length + 0.3f) x = GONE;
    P_new[s] = make_float4(x, p.y + DT * vy, vx, vy);
}
