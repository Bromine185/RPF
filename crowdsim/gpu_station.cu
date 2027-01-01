/* The station rules of station.py for many runs at once. The forces are in gpu_rules.cu.

   Every step runs track, steer, aim, crew and move, in the order StationSimulation works. Once a
   second gpu_station.py counts the queues and lanes, seek updates the travel times and rethink
   lets a fifth of the people choose again.

   People are packed side by side, sorted by floor cell of 1 m, so slot numbers change at every
   refill. first[c] is where cell c starts. Positions are whole numbers of 2^-21 m: far from the
   origin a 32-bit float is too coarse for people who touch. Someone who has left has x = GONE.
   The layout is the same for every run, so there is one copy of it (Map). */
#define ONE 2097152
#define GONE (-2147483647 - 1)
#define LIST 64                         /* riders per escalator, or people waiting within 1.5 m of a lift door */
#define WINDOW 600                      /* waiting people considered per run, as in station.py */
#define FAR 1e30f
#define NONE 0xFFFFFFFFu
enum Kind { FLAT, STAIR, ESCALATOR, LIFT };

struct Body { int x, y; float vx, vy; };
struct Look { float ex, ey, radius; int levels; };                  /* what others see: heading, size, levels */
struct Person { float v0, off_x, off_y, radius, due, x, y, goal_x, goal_y; int goal_part, start, way, door_y, group, group_size, run; };
struct Part { float x0, y0, x1, y1; int levels, kind, axis, two_way, zone, belt, lift, out, out_end, in, in_end, near, near_end; };
                                                                    /* two_way: 1 = keep left inside, 2 = also at its openings */
struct Join { float x0, y0, x1, y1, mx, my; int climb, door; };     /* door: 2 * lift + (1 for the upper door), or -1 */
struct Step { int join, from, to, banned, edge, edge_end; float pace, flow; };   /* banned: one bit per way of getting about */
struct Belt { int part, off; float foot, up, y; };
struct Wall { int x0, y0, x1, y1, levels, door; };
struct Map {
    const Part *parts; const Join *joins; const Step *steps; const Belt *belts; const Wall *walls;
    const int *lists;                   /* steps out of and into each part, and the parts next to it */
    const int *rank;                    /* floor cells before each grid cell: a column's cells have consecutive numbers */
    const int *cell_walls, *wall_list;  /* walls within 1 m of each floor cell */
    const int *edge_to; const float *edge_time;         /* seconds from each step to the next at free speed, per way */
    const short *order, *place;         /* steps from nearest to furthest from each step in an empty station, and the inverse */
    const int *sees;                    /* does each zone see each part? */
};

__device__ float metres(int a) { return a * (1.0f / ONE); }
__device__ int fixed(float a) { return (int)rintf(a * ONE); }
__device__ float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
__device__ bool inside(const Part &r, float x, float y) { return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1; }
__device__ void put_back(Body &b, const Part &r)
{
    b.x = fixed(clampf(metres(b.x), r.x0 + 0.02f, r.x1 - 0.02f)); b.y = fixed(clampf(metres(b.y), r.y0 + 0.02f, r.y1 - 0.02f));
}

/* Seconds until a lift door shuts, or 0 if it is shut. */
__device__ float door_open(int step, int door)
{
    const double at = fmod(step * (double)DT + 7.0 * (door >> 1), (double)LIFT_CYCLE);
    const float left = (float)((door & 1 ? LIFT_CYCLE / 2 : 0) + LIFT_OPEN - at);
    return left > 0 && left <= LIFT_OPEN ? left : 0;
}

/* The people in row y0 to y1 of column cx: one stretch of slots. */
__device__ void column(const Map &m, const int *first, int run, int cx, float y0, float y1, int &from, int &to)
{
    const int *rank = m.rank + cx * (NY + 1), *f = first + run * CELLS;
    from = f[rank[clampi((int)floorf(y0), 0, NY - 1)]]; to = f[rank[clampi((int)floorf(y1), 0, NY - 1) + 1]];
}

/* Station.best: the quickest way on for one person. If my_step >= 0, they wait my_wait there instead of the usual wait. */
__device__ void best(const Map &m, const Person &me, float x, float y, int part, int not_by, int keep, int my_step, float my_wait,
                     const float *times, const float *wait, int &gate, int &into)
{
    gate = -1; into = part;
    if (part == me.goal_part) return;
    const Part here = m.parts[part], goal = m.parts[me.goal_part];
    float least = FAR * 10;
    for (int turn = 0; turn < 4 && gate < 0; turn++)            /* only if there is no other: go back (1, 3), or take a banned way (2, 3) */
        for (int k = here.out; k < here.out_end; k++) {
            const int s = m.lists[k];
            const Step step = m.steps[s];
            if ((turn < 2 && step.banned >> me.way & 1) || (!(turn & 1) && step.join == not_by)) continue;
            const Join j = m.joins[step.join];
            const float dx = clampf(x, j.x0, j.x1) - x, dy = clampf(y, j.y0, j.y1) - y;
            float there = sqrtf(dx * dx + dy * dy) / step.pace, rest = FAR;
            if (here.zone >= 0) there = fmaxf(there, s == my_step ? my_wait : wait[me.run * STEPS + s]);
            const float *row = times + ((size_t)me.run * 3 + me.way) * STEPS * STEPS + s * STEPS;
            for (int e = goal.in; e < goal.in_end; e++) {
                const Join last = m.joins[m.steps[m.lists[e]].join];
                const float gx = last.mx - me.goal_x, gy = last.my - me.goal_y;
                rest = fminf(rest, row[m.lists[e]] + sqrtf(gx * gx + gy * gy) / 1.3f);
            }
            const float cost = there + rest - (step.join == keep ? SWITCH : 0);
            if (cost < least) { least = cost; gate = step.join; into = step.to; }
        }
}

/* Let due people in at their doors where there is room; the rest wait outside. One block per run. */
extern "C" __global__ void enter(int step, Map m, const Person *people, const int *order, const int *order_end, int *order_next,
                                 int *window, int *n_window, const int *first, Body *P, int *part, int *gate, int *into, int *who,
                                 int *home, int *n_active, int *entered)
{
    __shared__ unsigned char open[WINDOW];
    const int run = blockIdx.x, i = threadIdx.x, waiting = n_window[run];
    const float now = (float)(step * (double)DT), room = 2 * RADIUS + .05f, shift[5] = {0, .45f, -.45f, .9f, -.9f};
    int *line = window + run * WINDOW;
    if (!waiting || people[line[0]].due > now) return;
    const auto spot = [&](const Person &a, int t) {
        const Part r = m.parts[a.start];
        return make_float2(clampf(a.x + (a.door_y ? 0 : shift[t]), r.x0 + .22f, r.x1 - .22f),
                           clampf(a.y + (a.door_y ? shift[t] : 0), r.y0 + .22f, r.y1 - .22f));
    };
    for (int w = i; w < waiting; w += blockDim.x) {
        open[w] = 0;
        const Person a = people[line[w]];
        for (int t = 0; t < 5 && a.due <= now; t++) {
            const float2 at = spot(a, t);
            const int x = fixed(at.x), y = fixed(at.y);
            const float reach = room + LAG;
            bool ok = true;
            for (int cx = clampi((int)floorf(at.x - reach), 0, NX - 1); ok && cx <= clampi((int)floorf(at.x + reach), 0, NX - 1); cx++) {
                int o, end; column(m, first, run, cx, at.y - reach, at.y + reach, o, end);
                for (; ok && o < end; o++) {
                    if (P[o].x == GONE || !(m.parts[part[o]].levels & 1)) continue;       /* everyone comes in at ground level */
                    const float dx = metres(P[o].x - x), dy = metres(P[o].y - y);
                    ok = dx * dx + dy * dy >= room * room;
                }
            }
            if (ok) open[w] |= 1 << t;
        }
    }
    __syncthreads();
    if (i) return;
    float2 taken[ENTER_MAX];
    int n = 0;
    for (int w = 0; w < waiting && n < ENTER_MAX; w++)          /* more than ENTER_MAX at once: the rest come 0.1 s later */
        for (int t = 0; t < 5 && open[w]; t++) {
            if (!(open[w] >> t & 1)) continue;
            const int id = line[w];
            const float2 at = spot(people[id], t);
            bool ok = true;
            for (int k = 0; k < n && ok; k++)
                ok = (at.x - taken[k].x) * (at.x - taken[k].x) + (at.y - taken[k].y) * (at.y - taken[k].y) >= room * room;
            if (!ok) continue;
            const int s = atomicAdd(n_active, 1);
            P[s] = {fixed(at.x), fixed(at.y), 0, 0};
            who[s] = id; home[id] = s; part[s] = into[s] = people[id].start; gate[s] = -2;     /* steer picks their way */
            taken[n++] = at; line[w] = -1;
            break;
        }
    if (!n) return;
    entered[run] += n;
    int kept = 0;
    for (int w = 0; w < waiting; w++) if (line[w] >= 0) line[kept++] = line[w];
    while (kept < WINDOW && order_next[run] < order_end[run]) line[kept++] = order[order_next[run]++];
    n_window[run] = kept;
}

/* Refill, part 1: the cell of everyone still inside, and how many each has. key sorts by cell, then person. */
extern "C" __global__ void bin(int limit, Map m, const Person *people, const int *n_active, const int *who, const Body *P, int *home,
                               long long *key, int *first)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= limit) return;
    key[i] = 0x7FFFFFFFFFFFFFFFll;
    if (i >= *n_active) return;
    if (P[i].x == GONE) { home[who[i]] = -1; return; }
    const int cell = people[who[i]].run * CELLS + m.rank[clampi(P[i].x >> 21, 0, NX - 1) * (NY + 1) + clampi(P[i].y >> 21, 0, NY - 1)];
    key[i] = (long long)cell << 24 | who[i];
    atomicAdd(&first[cell + 1], 1);
}

/* Refill, part 2: move everyone to their new slot. state is who, part, gate and into, SLOTS each. */
extern "C" __global__ void place(int n, const long long *from, const Body *P, const int *state, Body *P_new, int *state_new, int *home)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = (int)from[i];
    P_new[i] = P[s];
    for (int k = 0; k < 4; k++) state_new[k * SLOTS + i] = state[k * SLOTS + s];
    home[state[s]] = i;
}

/* Which part is each person in now? They can only change part through a join. */
extern "C" __global__ void track(int n, Map m, const Person *people, const int *who, Body *P, int *part, int *was,
                                 unsigned *last_rider, unsigned long long *next_rider)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || P[i].x == GONE) return;
    int now = part[i];
    was[i] = now;
    const float x = metres(P[i].x), y = metres(P[i].y);
    const Part here = m.parts[now];
    if (!inside(here, x, y)) {
        int k = here.near;
        while (k < here.near_end && !inside(m.parts[m.lists[k]], x, y)) k++;
        if (k < here.near_end) part[i] = now = m.lists[k];
        else put_back(P[i], here);                  /* slipped round the end of a wall */
    }
    const int b = m.parts[now].belt;
    if (b < 0) return;
    const Belt belt = m.belts[b];
    const int id = who[i], q = people[id].run * BELTS + b;
    const unsigned far = __float_as_uint(fmaxf((metres(P[i].x) - belt.foot) * belt.up, 0));
    if (now == was[i]) atomicMin(&last_rider[q], far);
    else atomicMax(&next_rider[q], (unsigned long long)far << 32 | (NONE - id));
}

/* One person at a time steps onto an escalator; whoever is in a new part picks the way on. */
extern "C" __global__ void steer(int n, Map m, const Person *people, const int *who, Body *P, int *part, const int *was, int *gate,
                                 int *into, const unsigned *last_rider, const unsigned long long *next_rider, const float *times, const float *wait)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || P[i].x == GONE || (part[i] == was[i] && gate[i] != -2)) return;
    const Person me = people[who[i]];
    const int b = m.parts[part[i]].belt;
    if (b >= 0 && part[i] != was[i]) {
        const int q = me.run * BELTS + b;
        const bool clear = last_rider[q] == NONE || __uint_as_float(last_rider[q]) >= ESCALATOR_GAP;
        if (!clear || (unsigned)next_rider[q] != NONE - who[i]) { part[i] = was[i]; put_back(P[i], m.parts[was[i]]); return; }
    }
    const int back = part[i] != was[i] && part[i] == into[i] ? gate[i] : -1;       /* do not turn round in a doorway */
    best(m, me, metres(P[i].x), metres(P[i].y), part[i], back, -1, -1, 0, times, wait, gate[i], into[i]);
}

/* Travel times from each step to all others, given the crowds seen from the zone it leaves. One thread per step and way.
   Steps are settled in their order in an empty station, which is nearly right, and again until nothing improves. */
extern "C" __global__ void seek(int total, Map m, const float *slow, const float *wait, float *times)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int s = i % STEPS, way = i / STEPS % 3, run = i / STEPS / 3, zone = m.parts[m.steps[s].from].zone;
    if (zone < 0) return;                           /* people on stairs do not look, so theirs never change */
    float *d = times + (size_t)i * STEPS;
    const short *order = m.order + (way * STEPS + s) * STEPS, *place = m.place + (way * STEPS + s) * STEPS;
    const int *sees = m.sees + zone * PARTS;
    for (int t = 0; t < STEPS; t++) d[t] = FAR;
    d[s] = 0;
    for (bool again = true; again;) {
        again = false;
        for (int k = 0; k < STEPS; k++) {
            const int u = order[k];
            const float so_far = d[u];
            if (so_far >= FAR) continue;
            const Step at = m.steps[u];
            const float keep = sees[at.to] ? slow[run * PARTS + at.to] : 1, lift = m.parts[at.to].kind == LIFT ? LIFT_WAIT : 0;
            const bool seen = m.parts[at.to].zone == zone;
            for (int e = at.edge; e < at.edge_end; e++) {
                const int t = m.edge_to[e];
                const float there = so_far + m.edge_time[way * EDGES + e] / keep + lift + (seen ? wait[run * STEPS + t] : 0);
                if (there < d[t]) { d[t] = there; again |= place[t] <= k; }
            }
        }
    }
}

/* A fifth of the people look at the queues and think again about their way. */
extern "C" __global__ void rethink(int look, int n, Map m, const Person *people, const int *firsts, const int *who, const Body *P,
                                   const int *part, int *gate, int *into, const int *my_step, const float *my_wait, const float *times,
                                   const float *wait)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || P[i].x == GONE || gate[i] < 0 || m.parts[part[i]].zone < 0) return;
    const Person me = people[who[i]];
    if ((who[i] - firsts[me.run]) % RETHINK != look % RETHINK) return;
    best(m, me, metres(P[i].x), metres(P[i].y), part[i], -1, gate[i], my_step[i], my_wait[i], times, wait, gate[i], into[i]);
}

/* Station.lane: the edges of the left-hand share of a part that people going this way use. */
__device__ float2 lane(const Part &r, bool forward, float share)
{
    const float lo = r.axis ? r.x0 : r.y0, hi = r.axis ? r.x1 : r.y1, w = (hi - lo) * share;
    return forward == (r.axis == 0) ? make_float2(lo, lo + w) : make_float2(hi - w, hi);
}

/* Station.route: the direction each person wants to go. Also lists who is on each escalator and at each lift. */
extern "C" __global__ void aim(int n, Map m, const Person *people, const int *who, const Body *P, const int *part, const int *gate,
                               const int *into, const float *share, Look *look, int *n_riders, float2 *riders, int *aboard, int *getting_off,
                               int *n_queue, float *queue)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || P[i].x == GONE) return;
    const Person me = people[who[i]];
    const Part here = m.parts[part[i]];
    const float x = metres(P[i].x), y = metres(P[i].y);
    float tx = me.goal_x, ty = me.goal_y;
    if (gate[i] >= 0) {
        const Join j = m.joins[gate[i]];
        const Part next = m.parts[into[i]];
        const bool vert = j.x0 == j.x1;                         /* opening runs along y, so people cross it in x */
        const float line = vert ? j.x0 : j.y0, r = me.radius + 0.05f, along = vert ? y : x;
        const float side = vert ? next.x0 + next.x1 - 2 * line : next.y0 + next.y1 - 2 * line;
        float lo = vert ? j.y0 : j.x0, hi = vert ? j.y1 : j.x1;
        const bool this_one = here.kind == STAIR || (next.kind != STAIR && here.two_way == 2);
        const int stair = this_one ? part[i] : into[i];
        const Part &st = this_one ? here : next;
        if (st.two_way == 2) {                                  /* go on and off stairs, and round them, by the left-hand lane */
            const bool on = st.axis ? st.y0 + st.y1 > 2 * j.my : st.x0 + st.x1 > 2 * j.mx, forward = on != (stair == part[i]);
            const float2 l = lane(st, forward, share[(me.run * PARTS + stair) * 2 + forward]);
            const float left = fmaxf(l.x, lo), right = fminf(l.y, hi);
            if (right - left > LANE_MIN - 0.01f) { lo = left; hi = right; }        /* an opening can miss the lane */
        }
        const bool lined_up = along > lo + r - 0.15f && along < hi - r + 0.15f;    /* until then aim in front of the opening */
        const float past = line + 0.3f * ((side > 0) - (side < 0)) * (lined_up ? 1 : -1), across = clampf(along, lo + r, hi - r);
        tx = vert ? past : across; ty = vert ? across : past;
        if (here.two_way) {                                     /* and stay in it until near the way out, or level with it */
            const bool ax = here.axis;
            const float at = ax ? y : x, mid = ax ? j.my : j.mx;
            if (vert != ax ? fabsf(mid - at) > 2 : along < lo - 0.1f || along > hi + 0.1f) {
                const bool forward = mid > at;
                const float mine = share[(me.run * PARTS + part[i]) * 2 + forward];
                if (mine < 0.9999f) {                           /* two streams only */
                    const float2 l = lane(here, forward, mine);
                    const float ahead = at + (forward ? 2 : -2), beside = clampf(ax ? x : y, l.x + me.radius, l.y - me.radius);
                    tx = ax ? beside : ahead; ty = ax ? ahead : beside;
                }
            }
        }
        if (j.door >= 0) {
            const int d = me.run * 2 * LIFTS + j.door;
            const float dx = x - j.mx, dy = y - j.my, away = sqrtf(dx * dx + dy * dy);
            if (here.lift >= 0) getting_off[d] = 1;
            else if (away < 1.5f) { const int k = atomicAdd(&n_queue[d], 1); if (k < LIST) queue[d * LIST + k] = away; }
        }
    }
    if (here.lift >= 0) atomicAdd(&aboard[me.run * LIFTS + here.lift], 1);
    if (here.belt >= 0) {
        const int q = me.run * BELTS + here.belt, k = atomicAdd(&n_riders[q], 1);
        if (k < LIST) riders[q * LIST + k] = make_float2((x - m.belts[here.belt].foot) * m.belts[here.belt].up, y);
    }
    const float dx = tx - x, dy = ty - y, d = fmaxf(sqrtf(dx * dx + dy * dy), 1e-9f);
    look[i] = {dx / d, dy / d, me.radius, here.levels};
}

/* Work every escalator and lift: hold[] says from where on people stand still. One block per run, one thread for each. */
extern "C" __global__ void crew(int step, Map m, const int *first, const Body *P, const int *part, unsigned *last_rider,
                                unsigned long long *next_rider, int *n_riders, const float2 *riders, int *aboard, int *getting_off, int *n_queue,
                                const float *queue, float *hold, int *error)
{
    const int run = blockIdx.x, i = threadIdx.x;
    if (i < BELTS) {                                /* riders at least this far up the escalator are held */
        const int q = run * BELTS + i, n = n_riders[q];
        const Belt belt = m.belts[i];
        const float clear = ESCALATOR_GAP * 0.7f, reach = clear + LAG;
        float from = FAR;
        if (n > LIST) atomicOr(error, 1);
        if (n) {
            float2 front = make_float2(-FAR, 0);
            for (int k = 0; k < min(n, LIST); k++) if (riders[q * LIST + k].x > front.x) front = riders[q * LIST + k];
            const float x = belt.foot + belt.up * front.x;
            bool blocked = false;
            for (int cx = clampi((int)floorf(x - reach), 0, NX - 1); cx <= clampi((int)floorf(x + reach), 0, NX - 1); cx++) {
                int o, end; column(m, first, run, cx, front.y - reach, front.y + reach, o, end);
                for (; o < end; o++) {
                    if (P[o].x == GONE || part[o] != belt.off) continue;
                    const float dx = metres(P[o].x) - x, dy = metres(P[o].y) - front.y;
                    blocked |= dx * belt.up > 0 && dx * dx + dy * dy < clear * clear;
                }
            }
            for (float ahead = front.x; blocked;) {
                from = ahead;
                float next = -FAR;
                for (int k = 0; k < min(n, LIST); k++) if (riders[q * LIST + k].x < ahead) next = fmaxf(next, riders[q * LIST + k].x);
                blocked = ahead - next < clear; ahead = next;
            }
        }
        hold[run * (BELTS + 2 * LIFTS) + i] = from;
        n_riders[q] = 0; last_rider[q] = NONE; next_rider[q] = 0;
    } else if (i < BELTS + 2 * LIFTS) {             /* people waiting at least this far from the lift door are held */
        const int door = i - BELTS, d = run * 2 * LIFTS + door, n = n_queue[d];
        int room = door_open(step, door) > 4 && !getting_off[d] ? LIFT_ROOM - aboard[run * LIFTS + (door >> 1)] : 0;
        float from = FAR;
        if (n > LIST) atomicOr(error, 2);
        if (room < n) {                             /* the nearest `room` people may get in */
            from = -1;
            for (room = max(room, 0); room >= 0; room--) {
                float next = FAR;
                for (int k = 0; k < min(n, LIST); k++) if (queue[d * LIST + k] > from) next = fminf(next, queue[d * LIST + k]);
                from = next;
            }
        }
        hold[run * (BELTS + 2 * LIFTS) + i] = from;
        n_queue[d] = getting_off[d] = 0;
    }
    __syncthreads();
    if (i < LIFTS) aboard[run * LIFTS + i] = 0;
}

/* Move everyone by one time step. */
extern "C" __global__ void move(int step, int n, Map m, const unsigned *keys, const int *firsts, const Person *people, const int *who,
                                const int *home, const int *first, const int *part, const int *gate, const Look *look, const float *hold,
                                const Body *P, Body *P_new)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Body p = P[i];
    if (p.x == GONE) { P_new[i] = p; return; }
    const int id = who[i];
    const Person me = people[id];
    const Part here = m.parts[part[i]];
    const Look mine = look[i];
    const float x = metres(p.x), y = metres(p.y);
    const float *held = hold + me.run * (BELTS + 2 * LIFTS);
    float2 v;
    if (here.belt >= 0) {                           /* an escalator carries its riders in single file, whoever pushes */
        const Belt belt = m.belts[here.belt];
        v = make_float2((x - belt.foot) * belt.up >= held[here.belt] ? 0 : belt.up * ESCALATOR_SPEED, (belt.y - y) / 0.5f);
        const float slow = fminf(1, MAX_SPEED / fmaxf(sqrtf(v.x * v.x + v.y * v.y), 1e-9f));
        v.x *= slow; v.y *= slow;
    } else {
        Push f = {0, 0, FAR};
        const float reach = CUTOFF + LAG;
        const int x1 = clampi((int)floorf(x + reach), 0, NX - 1);
        for (int cx = clampi((int)floorf(x - reach), 0, NX - 1); cx <= x1; cx++) {
            const float ax = cx > x ? cx - x : x > cx + 1 ? x - cx - 1 : 0, h = sqrtf(fmaxf(reach * reach - ax * ax, 0));
            int o, end; column(m, first, me.run, cx, y - h, y + h, o, end);
            for (; o < end; o++) {
                const Body b = P[o];
                const float dx = metres(p.x - b.x), dy = metres(p.y - b.y), d2 = dx * dx + dy * dy;
                if (d2 >= CUTOFF * CUTOFF || o == i || b.x == GONE) continue;
                const Look other = look[o];
                if (!(other.levels & mine.levels)) continue;
                const float alike = mine.ex * other.ex + mine.ey * other.ey;
                meet(f, dx, dy, d2, b.vx - p.vx, b.vy - p.vy, mine.ex, mine.ey, me.radius + other.radius, alike < 0, alike < SAME_WAY);
            }
        }
        const int cell = m.rank[clampi(p.x >> 21, 0, NX - 1) * (NY + 1) + clampi(p.y >> 21, 0, NY - 1)];
        for (int k = m.cell_walls[cell]; k < m.cell_walls[cell + 1]; k++) {
            const Wall w = m.walls[m.wall_list[k]];
            if (!(w.levels & mine.levels) || (w.door >= 0 && door_open(step, w.door) > 0)) continue;
            lean(f, metres(p.x - w.x0), metres(p.y - w.y0), 0, 0, metres(w.x1 - w.x0), metres(w.y1 - w.y0), p.vx, p.vy, me.radius);
        }

        float want = me.v0;
        if (here.kind == STAIR) want *= m.joins[gate[i]].climb == part[i] ? STAIR_UP : STAIR_DOWN;
        const int door = gate[i] >= 0 ? m.joins[gate[i]].door : -1;
        if (door >= 0) {
            const float dx = x - m.joins[gate[i]].mx, dy = y - m.joins[gate[i]].my, away = sqrtf(dx * dx + dy * dy);
            if (here.lift >= 0 ? door_open(step, door) == 0 : away < 1.5f && away >= held[BELTS + door]) want = 0;
        }
        float gx = 0, gy = 0;
        if (COHESION > 0 && me.group_size > 1) {
            int k = 0;
            for (int q = me.group; q < me.group + me.group_size; q++) {
                if (home[q] < 0 || P[home[q]].x == GONE) continue;
                gx += metres(P[home[q]].x - p.x) - people[q].off_x; gy += metres(P[home[q]].y - p.y) - people[q].off_y; k++;
            }
            gx = COHESION * (gx / k + me.off_x); gy = COHESION * (gy / k + me.off_y);
        }
        v = walk(f, p.vx, p.vy, mine.ex, mine.ey, want, gx, gy, noise2(keys[me.run], id - firsts[me.run], step));
    }
    Body q = {p.x + fixed(DT * v.x), p.y + fixed(DT * v.y), v.x, v.y};
    const float gx = me.goal_x - metres(q.x), gy = me.goal_y - metres(q.y);
    if (part[i] == me.goal_part && gx * gx + gy * gy < 0.8f * 0.8f) q.x = GONE;
    P_new[i] = q;
}
