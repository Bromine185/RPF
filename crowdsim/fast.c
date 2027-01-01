/* Same pair forces as the numpy code in sim.py, which stays as the reference. */
#include <math.h>
#include <stdint.h>

/* P: cutoff A B k kappa anisotropy sidestep mass turn follow_oncoming loop_length(0 = none) by_heading same_way */
double pair_forces(int64_t n_pairs, const int64_t *pairs, const double *pos, const double *vel,
                   const double *e, const double *dir, const double *r, const double *P,
                   double *f, double *gap)
{
    const double cutoff = P[0], A = P[1], B = P[2], k = P[3], kappa = P[4], lam = P[5];
    const double sidestep = P[6], mass = P[7], turn = P[8], loop = P[10];
    const int follow = P[9] != 0, by_heading = P[11] != 0;
    double worst = 0;
    for (int64_t q = 0; q < n_pairs; q++) {
        const int64_t i = pairs[2 * q], j = pairs[2 * q + 1];
        double dx = pos[2 * i] - pos[2 * j], dy = pos[2 * i + 1] - pos[2 * j + 1];
        if (loop > 0) dx -= loop * nearbyint(dx / loop);
        const double dist = sqrt(dx * dx + dy * dy) + 1e-9;
        if (dist >= cutoff) continue;
        const double nx = dx / dist, ny = dy / dist;
        const double vx = vel[2 * j] - vel[2 * i], vy = vel[2 * j + 1] - vel[2 * i + 1];
        const double alike = e[2 * i] * e[2 * j] + e[2 * i + 1] * e[2 * j + 1];
        const int facing = by_heading ? alike < 0 : dir[i] != dir[j], other_way = by_heading ? alike < P[12] : facing;
        const double rij = (r[i] + r[j]) * (facing ? turn : 1.0), closing = vx * nx + vy * ny;
        const double c[2] = {-(e[2 * i] * nx + e[2 * i + 1] * ny), e[2 * j] * nx + e[2 * j + 1] * ny};
        const int64_t who[2] = {i, j};
        if (dist < rij + 8 * B) {
            const double rep = A * exp((rij - dist) / B), ov = rij > dist ? rij - dist : 0;
            const double bx = k * ov * nx + kappa * ov * (vx - closing * nx);
            const double by = k * ov * ny + kappa * ov * (vy - closing * ny);
            const double wi = rep * (lam + (1 - lam) * (1 + c[0]) / 2), wj = rep * (lam + (1 - lam) * (1 + c[1]) / 2);
            if (ov > worst) worst = ov;
            f[2 * i] += wi * nx + bx; f[2 * i + 1] += wi * ny + by;
            f[2 * j] -= wj * nx + bx; f[2 * j + 1] -= wj * ny + by;
        }
        const double space = dist > rij ? dist - rij : 0;
        for (int s = 0; s < 2; s++) {
            const int64_t a = who[s];
            const double ex = e[2 * a], ey = e[2 * a + 1], sgn = s ? -1.0 : 1.0;
            if (sidestep > 0 && c[s] > 0.5 && closing > 0) {
                double push = sidestep * mass * closing * exp(-space);
                if (ex * ny * sgn - ey * nx * sgn < 0) push = -push;
                f[2 * a] -= ey * push; f[2 * a + 1] += ex * push;
            }
            if (c[s] > 0 && (follow || !other_way) && space < gap[a]) {
                const double t = 1 - c[s] * c[s];
                if (dist * sqrt(t > 0 ? t : 0) < rij) gap[a] = space;
            }
        }
    }
    return worst;
}
