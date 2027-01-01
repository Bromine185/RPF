// One model step of the station's physics, StationWorldModel.move() STEP times, and its gradient.
//
// Every kernel only reads its neighbours and writes its own cell, so nothing is added up in a random order and the
// same numbers always come out. The states between the seconds are kept; the gradient works the rest out again.
// Arrays: (batch, 2 kinds of people, cells), with 5 or 6 ways out at the end where there is a `w`.
struct Args {
    const int *next, *back;                                     // cells x 5: the cell a way leads to, and the same border seen from there
    const float *area, *slow, *fits;                            // of the station plan
    const float *ways, *pace, *room, *through, *due;            // the network's corrections, and people due each second
    float *n, *queue;                                           // states: seconds + 1, batch, 2, cells
    float *want, *go, *share;                                   // worked out within a second
    float *dn, *dqueue, *dways, *dpace, *droom, *dthrough;      // gradients; dn and dqueue go back in time in place
    float *dspace, *dpeople, *dwant, *dboth, *dopen, *dfelt, *dfrom;
    int batch, cells;
};

#define CELLS extern "C" __global__ void
#define EACH const int e = blockIdx.x * blockDim.x + threadIdx.x; if (e >= a.batch * a.cells) return; \
    const int W = a.cells, b = e / W, i = e % W; const float *n = a.n + (size_t)t * 2 * a.batch * W, *queue = a.queue + (size_t)t * 2 * a.batch * W;
#define AT(c, j) ((b * 2 + (c)) * W + (j))                      // one kind of people in a cell
#define TO(k) (a.next[i * 5 + (k)])
#define BACK(c, k) (AT(c, 0) * 5 + a.back[i * 5 + (k)])         // the same border, seen from the other side

__device__ float people(const Args &a, const float *n, int b, int j) { const int W = a.cells; return n[AT(0, j)] + n[AT(1, j)]; }
__device__ float wide(const Args &a, int i) { return fmaxf(a.area[i], 0.5f); }
__device__ float walk(float density) { return 1.34f * (1 - expf(-1.913f * (1 / fminf(fmaxf(density, 0.05f), JAM) - 1 / JAM))); }
__device__ float walk_slope(float density) {
    return density < 0.05f || density > JAM ? 0 : -1.34f * 1.913f / (density * density) * expf(-1.913f * (1 / density - 1 / JAM));
}

// How many want to go each way.
CELLS want(Args a, int t) {
    EACH
    const float here = people(a, n, b, i) / wide(a, i);
    for (int k = 0; k < 6; k++) {
        const int j = k < 5 ? TO(k) : i;
        const float felt = k == 5 ? here : (here + (j < W ? people(a, n, b, j) / wide(a, j) : 0)) / 2, speed = walk(felt) * a.slow[i] / CELL;
        for (int c = 0; c < 2; c++)
            a.want[AT(c, i) * 6 + k] = n[AT(c, i)] * a.ways[AT(c, i) * 6 + k] * fminf(speed * a.pace[AT(c, i)], MOST);
    }
}

// The border as a whole: everyone who wants through it, both ways, and how many fit.
__device__ float crossing(const Args &a, int b, int i, int k) {
    const int W = a.cells, j = TO(k); float both = a.want[AT(0, i) * 6 + k] + a.want[AT(1, i) * 6 + k];
    if (j < W) { const int o = a.back[i * 5 + k] % 5; both += a.want[AT(0, j) * 6 + o] + a.want[AT(1, j) * 6 + o]; }
    return both + 1e-4f;
}
__device__ float opening(const Args &a, int b, int i, int k) {
    const int W = a.cells, j = TO(k); return a.fits[i * 5 + k] * (a.through[b * W + i] + (j < W ? a.through[b * W + j] : 0)) / 2;
}
CELLS limit(Args a, int t) {
    EACH
    for (int k = 0; k < 5; k++) {
        const float s = fminf(opening(a, b, i, k) / crossing(a, b, i, k), 1);
        for (int c = 0; c < 2; c++) a.go[AT(c, i) * 5 + k] = a.want[AT(c, i) * 6 + k] * s;
    }
}

// Who is offered to a cell, and the share it has room for.
__device__ float arriving(const Args &a, int b, int i, int c) {
    const int W = a.cells; float come = 0;
    for (int k = 0; k < 5; k++) if (TO(k) < W) come += a.go[BACK(c, k)];
    return come;
}
__device__ float entering(const Args &a, const float *queue, int b, int i, int c) { const int W = a.cells; return fminf(queue[AT(c, i)] + a.due[AT(c, i)], DOOR); }
__device__ float space(const Args &a, const float *n, int b, int i) { return fmaxf(FULL * a.area[i] * a.room[b * a.cells + i] - people(a, n, b, i), 0); }
__device__ float offered(const Args &a, const float *queue, int b, int i) {
    return arriving(a, b, i, 0) + arriving(a, b, i, 1) + entering(a, queue, b, i, 0) + entering(a, queue, b, i, 1) + 1e-4f;
}
CELLS fill(Args a, int t) { EACH a.share[e] = fminf(space(a, n, b, i) / offered(a, queue, b, i), 1); }

CELLS settle(Args a, int t) {
    EACH
    float *n1 = a.n + (size_t)(t + 1) * 2 * a.batch * W, *queue1 = a.queue + (size_t)(t + 1) * 2 * a.batch * W;
    for (int c = 0; c < 2; c++) {
        const float enter = entering(a, queue, b, i, c); float gone = a.want[AT(c, i) * 6 + 5];
        for (int k = 0; k < 5; k++) if (TO(k) < W) gone += a.go[AT(c, i) * 5 + k] * a.share[b * W + TO(k)];
        n1[AT(c, i)] = n[AT(c, i)] + (arriving(a, b, i, c) + enter) * a.share[e] - gone;
        queue1[AT(c, i)] = queue[AT(c, i)] + a.due[AT(c, i)] - enter * a.share[e];
    }
}

// The gradient of one second, last part first. d<name> is the gradient for <name>.
CELLS back_fill(Args a, int t) {
    EACH
    float d = 0;                                                // for share
    for (int c = 0; c < 2; c++) {
        const float enter = entering(a, queue, b, i, c);
        d += enter * (a.dn[AT(c, i)] - a.dqueue[AT(c, i)]);
        for (int k = 0; k < 5; k++) if (TO(k) < W) d += a.go[BACK(c, k)] * (a.dn[AT(c, i)] - a.dn[AT(c, TO(k))]);
    }
    const float all = offered(a, queue, b, i), free = space(a, n, b, i); const bool full = free / all <= 1;
    const float dfree = full && FULL * a.area[i] * a.room[e] > people(a, n, b, i) ? d / all : 0;
    a.dspace[e] = full ? -d * free / all / all : 0;             // for everyone offered to this cell
    a.dpeople[e] = -dfree; a.droom[e] += dfree * FULL * a.area[i];
}
CELLS back_limit(Args a, int t) {
    EACH
    for (int k = 0; k < 5; k++) {
        const int j = TO(k); const float both = crossing(a, b, i, k), s = opening(a, b, i, k) / both; const bool tight = s <= 1; float ds = 0;
        for (int c = 0; c < 2; c++) {
            const float d = j < W ? a.share[b * W + j] * (a.dn[AT(c, j)] - a.dn[AT(c, i)]) + a.dspace[b * W + j] : 0;
            ds += d * a.want[AT(c, i) * 6 + k]; a.dwant[AT(c, i) * 5 + k] = d * fminf(s, 1);
        }
        a.dboth[e * 5 + k] = tight ? -ds * s / both : 0; a.dopen[e * 5 + k] = tight ? ds / both * a.fits[i * 5 + k] / 2 : 0;
    }
}
CELLS back_want(Args a, int t) {
    EACH
    const float here = people(a, n, b, i) / wide(a, i); float dhere = 0, dthrough = 0, dfrom[2] = {0, 0};
    for (int k = 0; k < 6; k++) {
        const int j = k < 5 ? TO(k) : i; const int other = k < 5 && j < W ? b * W * 5 + a.back[i * 5 + k] : -1;
        const float felt = k == 5 ? here : (here + (j < W ? people(a, n, b, j) / wide(a, j) : 0)) / 2, speed = walk(felt) * a.slow[i] / CELL;
        float dspeed = 0, dall = 0;
        if (k < 5) { dall = a.dboth[e * 5 + k] + (other < 0 ? 0 : a.dboth[other]); dthrough += a.dopen[e * 5 + k] + (other < 0 ? 0 : a.dopen[other]); }
        for (int c = 0; c < 2; c++) {
            const int p = AT(c, i); const float d = k < 5 ? a.dwant[p * 5 + k] + dall : -a.dn[p];
            const float fast = speed * a.pace[p], m = fminf(fast, MOST), way = a.ways[p * 6 + k];
            a.dways[p * 6 + k] += d * n[p] * m; dfrom[c] += d * way * m;
            if (fast <= MOST) { a.dpace[p] += d * n[p] * way * speed; dspeed += d * n[p] * way * a.pace[p]; }
        }
        const float dfelt = dspeed * a.slow[i] / CELL * walk_slope(felt);
        if (k < 5) a.dfelt[e * 5 + k] = dfelt / 2;
        dhere += k < 5 ? dfelt / 2 : dfelt;
    }
    a.dthrough[e] += dthrough; a.dpeople[e] += dhere / wide(a, i);
    for (int c = 0; c < 2; c++) a.dfrom[AT(c, i)] = dfrom[c];
}
CELLS back_settle(Args a, int t) {
    EACH
    float d = 0;
    for (int k = 0; k < 5; k++) if (TO(k) < W) d += a.dfelt[b * W * 5 + a.back[i * 5 + k]];
    d = a.dpeople[e] + d / wide(a, i);
    for (int c = 0; c < 2; c++) {
        const int p = AT(c, i); const bool open = queue[p] + a.due[p] <= DOOR;
        const float dn = a.dn[p]; a.dn[p] = dn + a.dfrom[p] + d;
        if (open) a.dqueue[p] += a.share[e] * (dn - a.dqueue[p]) + a.dspace[e];
    }
}
