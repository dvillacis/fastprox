// Anisotropic TV of 2D and 3D images: the prox of
//   gamma sum_a w_a TV_a(z),
// TV_a the sum of |z_{p + e_a} - z_p| along image axis a, or since 0.3, with
// edge weights beta >= 0 for one image shape, of beta_{a,p} |z_{p + e_a} -
// z_p| (beta_{a,p} at the last entry along a unused). The weights enter as
// per-edge bounds lam_e = gamma w_a beta_e wherever lam_a = gamma w_a did:
// the 1D steps are weighted 1D TV proxes (src/ops/tv1d.cpp, prox_edges), the
// gap, the dual's feasibility, the polish and the structure read lam_e, and
// the derivatives below take the weight of each boundary edge. By dual methods
// whose steps are exact 1D TV proxes along one axis (src/ops/tv1d.cpp) on
// every fiber of the image.
//
//  * Two active axes: the accelerated dual block proximal gradient method
//    (ADBPG) of A. Beck, First-Order Methods in Optimization, SIAM 2017,
//    Section 12.5.4 and Theorem 12.19, a form of the accelerated alternating
//    minimisation of A. Chambolle and T. Pock, "A remark on accelerated block
//    coordinate descent for computing the proximity operators of a sum of
//    convex functions", SMAI J. Comput. Math. 1 (2015) 29-54. With
//    f = |z - d|^2 / 2, g1 and g2 the two axis terms and a dual y:
//        u    = prox_{g1}(d + w)
//        y+   = w - u + prox_{g2}(u - w)
//        w    = y+ + (t_k - 1) / t_{k+1} (y+ - y),   t_{k+1} = (1 + sqrt(1 + 4 t_k^2)) / 2
//    and the primal z = prox_{g1}(d + y), with |z - z*|^2 <= 4 |y0 - y*|^2 / (k+1)^2.
//    The point certified and returned is instead the second block step of
//    the iteration, whose gap needs no further 1D pass (see adbpg).
//  * Three active axes: the fast dual proximal gradient method for a sum of
//    p = 3 terms, Beck (2017) Algorithm 9 (Section 12.5.1): with u = d + sum w_i,
//        y_i+ = w_i - u / p + prox_{p g_i}(u - p w_i) / p,
//    then the same extrapolation. The primal returned is the block step
//    z = prox_{g_c}(d - sum_{i != c} q_i) on the contiguous axis c.
//
// Certificate. Every iterate carries duals q_a, each feasible for the
// conjugate of its axis term (q_a = D_a^T p_a with |p_a| <= gamma w_a, the
// exact 1D solves guarantee it), with d - z = sum_a q_a. The duality gap of
// the prox problem at (z, q) is then
//     gap = sum_a gamma w_a TV_a(z) - <z, d - z>   (>= 0),
// and |z - z*|^2 <= 2 gap (Beck, Lemma 12.7). An image stops when its gap is at
// most tol |d|^2 / 2. The dual returned is (q_0, ..., q_{k-1}).
//
// Restarts. Both methods are FISTA on a dual problem, a convex quadratic
// over a polyhedron, which grows quadratically away from its solution set
// (Hoffman's bound); restarted accelerated gradient methods then converge
// linearly. The restart is the gradient scheme of B. O'Donoghue and
// E. Candes, "Adaptive restart for accelerated gradient schemes", Found.
// Comput. Math. 15 (2015) 715-732, as in tv_iso.cpp. In 3D (32^3) it takes
// 3x fewer iterations to a gap of 1e-10 and 6x fewer to 1e-12.
//
// Polish. The primal z(y) of a dual iterate converges much more slowly than
// the dual: small errors in y leave many tiny jumps in z, each costing
// lam_a |jump| in the gap. The flat regions can instead be read off the dual
// (an edge whose 1D dual is strictly inside its bound has no jump at the
// solution), and the solution on given regions has a closed form (see
// try_polish). Its gap is checked against the same dual, so the
// certificate is unchanged; once the regions are right it is the exact
// solution and the gap is the dual's suboptimality alone, often orders of
// magnitude below the gap of z(y). The polish runs at the gap checks on a
// schedule (PolishSchedule) and ends the solve when its gap meets the target
// and is at most kPolishRatio of the iterate's. That test accepts a
// candidate; whether its regions are the solution's, which the derivative
// needs, is settled by a max-flow in each region (certify).
//
// SPDX-License-Identifier: MIT
#include "core/op.hpp"
#include "core/parallel.hpp"
#include "core/workspace.hpp"
#include "maxflow/eibfs.hpp"
#include "ops/image_util.hpp"
#include "ops/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

namespace fp {
namespace {

// Iterations between restart tests, and between gap checks (in 2D, at most).
constexpr int kCheck = 4;
// A polish is retried once the gap of the iterate has fallen by this factor.
constexpr double kPolishDrop = 0.1;
// Edges whose 1D dual is within this relative distance of its bound count as
// boundary edges in the polish.
constexpr double kPolishEta = 1e-9;
// A polished point is taken only when its gap is at most this fraction of the
// iterate's. A larger gap means wrong regions: at loose tolerances such
// points met the target with 2-4x the iterate's error (gap ratios 0.03-0.4),
// while right regions give ratios below 4e-3.
constexpr double kPolishRatio = 0.01;
constexpr int64_t kEdgeChunk = 64;  // fibers per polish chunk along a strided axis

// Arcs as maxflow::Graph keeps them, in memory of the caller.
struct FlatGraph {
    maxflow::Index n = 0, m = 0;
    maxflow::Index *first = nullptr, *head = nullptr, *sister = nullptr, *arc = nullptr;
};

struct TVAniso final : ImageOp<TVAniso> {
    int k;
    double w[3];
    std::unique_ptr<fp_op> tv;  // 1D TV with unit weight; gamma carries the radius
    Vec beta;                   // edge weights beta[a * N + p] for one image shape, or empty
    double betamax_ = vmax(beta);  // its largest entry, for step_scale: once, not per call (it scanned every weight on each prox call)
    int64_t eshape[3] = {1, 1, 1};
    double bmax_[3] = {0.0, 0.0, 0.0};  // the largest weight along each axis (jump_bound)

    TVAniso(int kk, const double *ww, std::unique_ptr<fp_op> t, Vec b = {}, const int64_t *shape = nullptr)
        : k(kk), tv(std::move(t)), beta(std::move(b)) {
        for (int a = 0; a < 3; ++a) w[a] = a < k ? ww[a] : 0.0;
        if (shape)
            for (int a = 0; a < k; ++a) eshape[a] = shape[a];
        const size_t N = beta.size() / static_cast<size_t>(k);
        for (int a = 0; a < k && N; ++a)
            for (size_t i = 0; i < N; ++i) bmax_[a] = std::max(bmax_[a], beta[a * N + i]);
    }

    const char *name() const noexcept override { return "tv_aniso"; }
    double step_scale() const noexcept override { return std::max({w[0], w[1], w[2]}) * (beta.empty() ? 1.0 : betamax_); }
    bool conj_homogeneous() const noexcept override { return true; }
    int64_t nparams() const noexcept override { return k + static_cast<int64_t>(beta.size()); }
    int image_ndim() const noexcept override { return k; }
    bool splits_image() const noexcept override { return true; }
    bool splits_rows() const noexcept override { return true; }  // fibres in parallel
    // Component labels are 32-bit.
    fp_status check_image(const int64_t *shape) const noexcept override {
        double n = 1.0;
        for (int a = 0; a < k; ++a) n *= static_cast<double>(shape[a]);
        if (!beta.empty())
            for (int a = 0; a < k; ++a)
                if (shape[a] != eshape[a]) return FP_ESHAPE;
        return n < 2147483647.0 ? FP_OK : FP_ESHAPE;
    }
    // The edge weights along axis a (N entries), or null.
    const double *bw(int a, int64_t N) const noexcept { return beta.empty() ? nullptr : beta.data() + a * N; }
    // lam_e of the edge (i, i + e_a).
    double le(const double *lam, int a, int64_t i, int64_t N) const noexcept {
        return beta.empty() ? lam[a] : lam[a] * beta[static_cast<size_t>(a * N + i)];
    }

    // Working set: d, z, u, y_0..2, w_0..2, the polish scratch (3N doubles),
    // and partial sums per row or fiber block.
    size_t image_bytes(const int64_t *shape) const noexcept override { return work_doubles(Geom(k, shape)) * sizeof(double); }
    size_t work_doubles(const Geom &g) const noexcept {
        return (beta.empty() ? 12 : 13) * static_cast<size_t>(g.N) + tail_doubles(g);
    }
    size_t tail_doubles(const Geom &g) const noexcept {
        int64_t P = g.rows();
        for (int a = 0; a < k; ++a) P = std::max(P, fiber_blocks(g, a));
        return static_cast<size_t>(P) + 8;
    }
    // With edge weights, the last N doubles of the working set seen from u
    // (the prox's, 10 N + tail before it, and branch_image's whole set): the
    // bound of the edges with a jump at each entry (structure, local_tau).
    double *jump_degrees(const Geom &g, double *u) const noexcept {
        return beta.empty() ? nullptr : u + 10 * g.N + tail_doubles(g);
    }
    // After it, in a workspace that keeps the point: the graph of the edges
    // inside the saved regions and the max-flow engine's memory (certify).
    using MF = maxflow::EIBFS<double, struct FlatGraph>;
    bool cert_fits(const Geom &g) const noexcept { return 2.0 * k * static_cast<double>(g.N) < 2147483647.0; }
    size_t image_keep_bytes(const int64_t *shape) const noexcept override {
        const Geom g(k, shape);
        if (!cert_fits(g)) return 0;  // arcs are 32-bit: such an image is never certified
        const size_t N = static_cast<size_t>(g.N), M = static_cast<size_t>(k) * N;
        return round16((N + 1 + 5 * M) * sizeof(maxflow::Index)) + MF::bytes(g.N, static_cast<int64_t>(M)) + 16;
    }
    static size_t round16(size_t b) noexcept { return (b + 15) / 16 * 16; }
    // Saved structure: the number of components and the gap of the saved
    // point (for branch_image), a component label per entry, and per
    // component 1/|C| and the boundary sign sums S_{C,a} (k of them; with
    // edge weights, sums of beta_e sign_e); with edge weights also the sign
    // of every edge (k N bytes).
    size_t struct_bytes(const int64_t *shape) const noexcept override {
        const Geom g(k, shape);
        const size_t N = static_cast<size_t>(g.N), K = static_cast<size_t>(k);
        return 16 + round8(4 * N) + (1 + K) * N * 8 + (beta.empty() ? 0 : K * N);
    }
    static size_t round8(size_t b) noexcept { return (b + 7) / 8 * 8; }
    struct View {
        int64_t *ncomp;
        double *gap;
        int32_t *label;
        double *inv, *S;  // S[a * N + C]
        int8_t *sign;     // sign[a * N + i] of the edge (i, i + e_a), with edge weights
    };
    View view(char *save, int64_t N) const noexcept {
        View v;
        v.ncomp = reinterpret_cast<int64_t *>(save);
        v.gap = reinterpret_cast<double *>(save + 8);
        v.label = reinterpret_cast<int32_t *>(save + 16);
        v.inv = reinterpret_cast<double *>(save + 16 + round8(4 * static_cast<size_t>(N)));
        v.S = v.inv + N;
        v.sign = beta.empty() ? nullptr : reinterpret_cast<int8_t *>(v.S + k * N);
        return v;
    }

    size_t image_thread_bytes(const int64_t *shape) const noexcept override {
        const Geom g(k, shape);
        return fiber_thread_bytes(*tv, g);
    }

    // Structure (since 1.0.2): the saved components, over which the jvp
    // averages.
    int struct_kind() const noexcept override { return FP_STRUCT_PROJECTOR; }
    const int32_t *image_labels(const char *save, const int64_t *shape, int64_t *nreg) const noexcept override {
        const View v = view(const_cast<char *>(save), Geom(k, shape).N);
        *nreg = *v.ncomp;
        return v.label;
    }

    // ---- fiber passes (image_util.hpp) ----------------------------------------

    template <class In, class Out>
    void pass(const Geom &g, int a, double lam, const ImageCall &c, In &&in, Out &&out) const {
        fiber_pass(*tv, g, a, lam, c, in, out, bw(a, g.N));
    }

    // sum_a lam_a TV_a(z) - <z, d - z>.
    double gap(const Geom &g, const ImageCall &c, const double *lam, const double *d, const double *z,
               double *part) const {
        return row_sum(g, c, part, [&](int64_t r) {
            double s = tv_row(g, lam, z, r);
            const int64_t n = g.L[g.k - 1], base = r * n;
            for (int64_t j = 0; j < n; ++j) s -= z[base + j] * (d[base + j] - z[base + j]);
            return s;
        });
    }
    // sum of lam_e |z_j - z_i| over the edges (i, j) leaving row r.
    double tv_row(const Geom &g, const double *lam, const double *z, int64_t r) const {
        const int64_t n = g.L[g.k - 1], base = r * n, N = g.N;
        double s = 0.0;
        const int l = g.k - 1;
        const double ll = lam[l];
        const double *bl = bw(l, N);
        if (ll > 0.0) {
            if (bl)
                for (int64_t j = 0; j + 1 < n; ++j) s += ll * bl[base + j] * std::fabs(z[base + j + 1] - z[base + j]);
            else
                for (int64_t j = 0; j + 1 < n; ++j) s += ll * std::fabs(z[base + j + 1] - z[base + j]);
        }
        for (int a = 0; a + 1 < g.k; ++a) {
            if (lam[a] == 0.0 || (base / g.S[a]) % g.L[a] == g.L[a] - 1) continue;
            const double *z1 = z + base + g.S[a];
            const double *ba = bw(a, N);
            double t = 0.0;
            if (ba)
                for (int64_t j = 0; j < n; ++j) t += ba[base + j] * std::fabs(z1[j] - z[base + j]);
            else
                for (int64_t j = 0; j < n; ++j) t += std::fabs(z1[j] - z[base + j]);
            s += lam[a] * t;
        }
        return s;
    }

    // ---- prox --------------------------------------------------------------

    // Scratch of the polish: the candidate, per-component sums, and labels,
    // component sizes and union-find parents (32-bit); parent has room for
    // 2N entries (it is u), the second N holding the roots.
    struct PolishBuf {
        double *zp, *sum;
        int32_t *label, *cnt, *parent;
    };

    // sum_a w_a sum_p beta_{a,p} |x_{p+e_a} - x_p| over the forward neighbours.
    bool has_value() const noexcept override { return true; }
    double value_image(const double *x, const int64_t *shape, double) const noexcept override {
        int64_t stride[3], N = 1;
        for (int a = k - 1; a >= 0; --a) {
            stride[a] = N;
            N *= shape[a];
        }
        double s = 0.0;
        for (int a = 0; a < k; ++a) {
            double sa = 0.0;
            for (int64_t p = 0; p < N; ++p) {
                if ((p / stride[a]) % shape[a] == shape[a] - 1) continue;  // last along a
                const double d = std::fabs(x[p + stride[a]] - x[p]);
                sa += beta.empty() ? d : beta[static_cast<size_t>(a * N + p)] * d;
            }
            s += w[a] * sa;
        }
        return s;
    }

    template <class T>
    int prox_img(const T *x, T *z, ImageCall &c) const noexcept {
        const Geom g(k, c.shape);
        const int64_t N = g.N;
        double *base = reinterpret_cast<double *>(c.work);
        double *d = base, *zz = d + N, *u = zz + N, *y = u + N, *wv = y + 3 * N;
        PolishBuf pb;
        pb.zp = wv + 3 * N;
        pb.sum = pb.zp + N;
        pb.label = reinterpret_cast<int32_t *>(pb.sum + N);
        pb.cnt = pb.label + N;
        pb.parent = reinterpret_cast<int32_t *>(u);  // u is free whenever the polish runs
        double *part = pb.sum + 2 * N;
        c.gap = 0.0;
        c.iters = 0;
        c.converged = true;

        bool nan = false;
        for (int64_t i = 0; i < N; ++i) {
            const double v = static_cast<double>(x[i]);
            if (std::isinf(v)) return kRowNonFinite;
            nan = nan || std::isnan(v);
            d[i] = v;
        }
        double *q = c.dual;
        if (nan) {  // NaN anywhere in the image: the whole image is NaN
            for (int64_t i = 0; i < N; ++i) z[i] = std::numeric_limits<T>::quiet_NaN();
            std::fill(q, q + k * N, std::numeric_limits<double>::quiet_NaN());
            if (c.save) {  // singleton components, so that jvp/vjp stay defined
                const double none[3] = {0.0, 0.0, 0.0};
                structure(g, c, none, d, u);
            }
            c.gap = std::numeric_limits<double>::quiet_NaN();  // not solved (audit A8)
            return kRowOk;
        }

        double lam[3] = {0.0, 0.0, 0.0};
        int act[3], na = 0;
        for (int a = 0; a < k; ++a) {
            lam[a] = c.gamma * w[a];
            if (lam[a] > 0.0 && g.L[a] > 1) act[na++] = a;
            else lam[a] = 0.0;
        }
        // Far from unit scale, solve at a power-of-two scale (image_util.hpp),
        // unless an active step would underflow there.
        const double gamma0 = c.gamma;
        int e = na ? rescale_exponent(d, N, c.gamma, c.gamma * step_scale()) : 0;
        for (int a = 0; a < k && e; ++a)
            if (lam[a] > 0.0 && !(std::ldexp(lam[a], -e) > 0.0)) e = 0;
        if (e) {
            scale2(d, N, -e);
            if (c.warm) scale2(q, k * N, -e);
            c.gamma = std::ldexp(gamma0, -e);
            for (int a = 0; a < k; ++a) lam[a] = std::ldexp(lam[a], -e);
        }
        // Inactive axes carry a zero dual (the warm start reads the active ones).
        for (int a = 0; a < k; ++a)
            if (lam[a] == 0.0 || na < 2) std::fill(q + a * N, q + (a + 1) * N, 0.0);
        // The certificate needs a feasible dual, so a given one is made so.
        if (c.warm && na >= 2)
            for (int a = 0; a < k; ++a)
                if (lam[a] > 0.0) feasible_dual(g, c, a, lam[a], bw(a, N), q + a * N);

        if (na == 0) {
            for (int64_t i = 0; i < N; ++i) z[i] = x[i];
            if (c.save) structure(g, c, lam, d, u);
            return kRowOk;
        }
        if (na == 1) {  // exact
            const int a = act[0];
            double *qa = q + a * N;
            pass(g, a, lam[a], c, [&](int64_t o) { return d[o]; },
                 [&](int64_t o, double zo, double v) { zz[o] = zo; qa[o] = v - zo; });
        } else {
            const double dn2 = row_sum(g, c, part, [&](int64_t r) {
                const int64_t n = g.L[k - 1];
                double s = 0.0;
                for (int64_t j = 0; j < n; ++j) s += d[r * n + j] * d[r * n + j];
                return s;
            });
            const double target = c.tol * 0.5 * dn2;
            if (na == 2) adbpg(g, c, act, lam, d, zz, u, y, wv, pb, part, target);
            else fdpg3(g, c, lam, d, zz, u, y, wv, pb, part, target);
        }
        if (c.save) {
            const Bounds tb = structure(g, c, lam, zz, u);
            // A polish accepted by its gap is a candidate: exact once the
            // saved regions are certified.
            if (na >= 2 && c.exact) c.exact = certify(g, c, lam, d, zz, u, tb, reinterpret_cast<char *>(base + work_doubles(g)));
        }
        if (e) {  // back to the input's scale; the saved structure is scale-free but its gap
            scale2(zz, N, e);
            scale2(q, k * N, e);
            c.scale_exp = e;
            c.scaled_gap = c.gap;
            c.gap = std::ldexp(c.gap, 2 * e);
            c.gamma = gamma0;
            if (c.save) *view(c.save, N).gap = c.gap;
        }
        for (int64_t i = 0; i < N; ++i) z[i] = static_cast<T>(zz[i]);
        return kRowOk;
    }

    // Gradient restarts (O'Donoghue and Candes): every kCheck-th iteration the
    // update also returns <w - y+, y+ - y>; when it is positive the momentum
    // points uphill and the method restarts from y+ with t = 1, but never
    // sooner after the last restart than that one came after its predecessor.
    struct Restart {
        int since = 0, last = 0;
        bool operator()(bool test, double up) {
            ++since;
            if (!(test && up > 0.0 && since >= last)) return false;
            last = since;
            since = 0;
            return true;
        }
    };

    // When to polish: at the first gap check, then after each failed attempt
    // (iterate gap gp, candidate gap pz) once the iterate's gap has fallen by
    // kPolishDrop, or sooner if the ratio pz / gp of that attempt predicts
    // that the candidate meets the target. Where a polish costs more than an
    // iteration (2D: about 1.2 on one thread, against a third in 3D), only
    // ratios of at most kPolishRatio predict: larger ones are not taken, and
    // at lambda = 0.5 they stayed at 0.1-0.4 for 50-90 iterations. In 3D the
    // eager retries reach 1e-4 error 20% sooner, and in 2D the restricted ones
    // 2-16% sooner at 1e-3 and 1e-4. A last attempt at the end keeps the
    // candidate if its gap is at most kPolishRatio of the iterate's.
    struct PolishSchedule {
        bool eager;
        double next = std::numeric_limits<double>::infinity();
        explicit PolishSchedule(bool e) : eager(e) {}
        bool due(double gp) const { return gp <= next; }
        void done(double gp, double pz, double target) {
            next = gp * kPolishDrop;
            if (pz > 0.0 && pz < (eager ? 1.0 : kPolishRatio) * gp) next = std::max(next, target * gp / pz);
        }
    };

    // When to check the gap (ADBPG, where a check is one sweep over z):
    // after the first two iterations, then when the gap's rate of fall
    // between the last two checks predicts that it meets the target, and at
    // least every kCheck iterations.
    struct CheckSchedule {
        int next = 1, prev_it = -1;
        double prev = 0.0;
        void done(int it, double gp, double target) {
            int step = 1;
            if (prev_it >= 0) {
                step = kCheck;
                if (gp < prev && gp > target) {
                    const double n = std::log(target / gp) / std::log(gp / prev) * (it - prev_it);
                    if (n < kCheck) step = std::max(1, static_cast<int>(n));
                }
            }
            prev_it = it;
            prev = gp;
            next = it + step;
        }
    };

    // Two active axes a1 (the one with the smaller stride) and a2.
    //
    // The iterate checked is the second block step of an iteration,
    // r = prox_{g2}(u - w) with u = prox_{g1}(d + w), not z(y+) =
    // prox_{g1}(d + y+): with q1 = d + w - u (the residual of the first
    // step) and q2 = -y+ = u - w - r (of the second), both feasible and
    // d - r = q1 + q2, the gap of r is a certificate, and it costs one sweep
    // over r instead of another 1D pass. On the 2D benchmark images its gap
    // is 0.2-1.7 times that of z(y+), mostly below 1 at lambda = 0.5. In
    // terms of y+, q1 = d + y+ - r.
    //
    // The z returned unpolished is d - q1 - q2 for the dual returned, which
    // is r up to rounding, so that a warm start from that dual rebuilds it
    // bit for bit; the polish depends on (d, q) alone as well.
    void adbpg(const Geom &g, ImageCall &c, const int *act, const double *lam, const double *d, double *z,
              double *u, double *y, double *wv, const PolishBuf &pb, double *part, double target) const {
        const int64_t N = g.N;
        const int a1 = g.S[act[0]] < g.S[act[1]] ? act[0] : act[1];
        const int a2 = a1 == act[0] ? act[1] : act[0];
        double *q1 = c.dual + a1 * N, *q2 = c.dual + a2 * N;
        // Dual of the a2 term: y = -q2.
        if (c.warm)
            for (int64_t i = 0; i < N; ++i) y[i] = -q2[i];
        else
            std::fill(y, y + N, 0.0);
        std::memcpy(wv, y, static_cast<size_t>(N) * sizeof(double));

        // The dual of (y, z), and zo = d - q1 - q2 from it.
        auto dual = [&](double *zo) {
            for (int64_t i = 0; i < N; ++i) {
                q1[i] = d[i] + y[i] - z[i];
                q2[i] = -y[i];
                zo[i] = d[i] - q1[i] - q2[i];
            }
        };
        double t = 1.0;
        int it = 0;
        Restart restart;
        PolishSchedule sched(false);
        CheckSchedule checks;
        bool polished = false;
        // A polish from the dual of (y, z). Not at the first checks of a cold
        // start, whose candidates never had the right regions (a warm start's
        // often have them from the start), and always at max_iter.
        auto polish = [&](double gz) {
            const bool last = it == c.max_iter;
            if (gz <= target || !(last || ((c.warm || it >= kCheck) && sched.due(gz)))) return gz;
            if (it > 0) dual(z);  // at it = 0 it is already the dual of z
            double pz;
            if (try_polish(g, c, lam, d, z, pb, part, last ? gz : target, gz, pz)) polished = true;
            else sched.done(gz, pz, target);
            return gz;
        };
        // A warm start first tries d - q1 - q2 for the dual given and its
        // polish, which give the z of a solve of the same d from its dual. If
        // neither certifies, it continues as from z(y) = prox_{g1}(d + y) and
        // its dual (with y = 0 when max_iter is 0): for a nearby d, q1 is then
        // fitted to the new data, which certifies more often.
        double gp = std::numeric_limits<double>::infinity();
        if (c.warm) {
            for (int64_t i = 0; i < N; ++i) z[i] = d[i] - q1[i] - q2[i];
            gp = polish(gap(g, c, lam, d, z, part));
        }
        // Also when the target overflowed (|d|^2 = inf, e.g. a conjugate prox
        // at a tiny sigma): every gap meets it, so the loop would not run and
        // z would never be written.
        if ((!(gp <= target) && (c.warm || c.max_iter == 0)) || !(target < std::numeric_limits<double>::infinity())) {
            pass(g, a1, lam[a1], c, [&](int64_t o) { return d[o] + y[o]; },
                 [&](int64_t o, double zo, double) { z[o] = zo; });
            dual(z);
            gp = polish(gap(g, c, lam, d, z, part));
        }
        while (!(gp <= target) && it < c.max_iter) {
            pass(g, a1, lam[a1], c, [&](int64_t o) { return d[o] + wv[o]; },
                 [&](int64_t o, double zo, double) { u[o] = zo; });
            const double tn = fista_t(t);
            const double beta = (t - 1.0) / tn;
            t = tn;
            auto upd = [&](int64_t o, double zo, double v) {
                const double yn = zo - v;
                const double r = (wv[o] - yn) * (yn - y[o]);
                wv[o] = yn + beta * (yn - y[o]);
                y[o] = yn;
                z[o] = zo;
                return r;
            };
            auto in = [&](int64_t o) { return u[o] - wv[o]; };
            const bool test = it % kCheck == 0;
            double up = 0.0;
            if (test) up = fiber_pass_sum(*tv, g, a2, lam[a2], c, part, in, upd, bw(a2, N));
            else pass(g, a2, lam[a2], c, in, [&](int64_t o, double zo, double v) { upd(o, zo, v); });
            if (restart(test, up)) {
                std::memcpy(wv, y, static_cast<size_t>(N) * sizeof(double));
                t = 1.0;
            }
            ++it;
            if (it == checks.next || it == c.max_iter) {
                gp = polish(gap(g, c, lam, d, z, part));
                checks.done(it, gp, target);
            }
        }
        if (!polished && it > 0) {
            // d - q1 - q2 in place of r, unless rounding alone takes its gap
            // over the target.
            dual(pb.zp);
            const double gw = gap(g, c, lam, d, pb.zp, part);
            if (gw <= target || !(gp <= target)) {
                std::memcpy(z, pb.zp, static_cast<size_t>(N) * sizeof(double));
                gp = gw;
            }
        }
        c.gap = std::max(gp, 0.0);
        c.iters = it;
        c.converged = gp <= target;
        c.exact = polished;  // a candidate for certify(); an unpolished z's regions are approximate
    }

    // Three active axes (k == 3). y holds y_0..2 (y_i = -q_i), wv the
    // extrapolated w_0..2.
    void fdpg3(const Geom &g, ImageCall &c, const double *lam, const double *d, double *z, double *u,
               double *y, double *wv, const PolishBuf &pb, double *part, double target) const {
        const int64_t N = g.N;
        constexpr double p = 3.0;
        const int ac = 2;  // contiguous axis, used for the primal block step
        if (c.warm)
            for (int64_t i = 0; i < 3 * N; ++i) y[i] = -c.dual[i];
        else
            std::fill(y, y + 3 * N, 0.0);
        std::memcpy(wv, y, static_cast<size_t>(3 * N) * sizeof(double));

        // z = prox_{g_c}(d - q_a - q_b) = prox_{g_c}(d + y_a + y_b) for the
        // other two axes, then the gap.
        auto primal = [&]() {
            const double *ya = y, *yb = y + N;
            pass(g, ac, lam[ac], c, [&](int64_t o) { return d[o] + ya[o] + yb[o]; },
                 [&](int64_t o, double zo, double) { z[o] = zo; });
            return gap(g, c, lam, d, z, part);
        };
        auto dual = [&]() {
            double *q = c.dual;
            for (int64_t i = 0; i < N; ++i) {
                q[i] = -y[i];
                q[N + i] = -y[N + i];
                q[2 * N + i] = d[i] + y[i] + y[N + i] - z[i];
            }
        };
        double t = 1.0;
        int it = 0;
        Restart restart;
        PolishSchedule sched(true);
        bool polished = false;
        // At a gap check: the gap of z(y), and a polish when one is due.
        auto check = [&]() {
            double gz = primal();
            if (!(gz <= target) && sched.due(gz)) {
                dual();
                double pz;
                if (try_polish(g, c, lam, d, z, pb, part, target, gz, pz)) polished = true;
                else sched.done(gz, pz, target);
            }
            return gz;
        };
        double gp = c.warm ? check() : std::numeric_limits<double>::infinity();
        while (!(gp <= target) && it < c.max_iter) {
            for (int64_t i = 0; i < N; ++i) u[i] = d[i] + wv[i] + wv[N + i] + wv[2 * N + i];
            const double tn = fista_t(t);
            const double beta = (t - 1.0) / tn;
            t = tn;
            const bool test = it % kCheck == 0;
            double up = 0.0;
            for (int a = 0; a < 3; ++a) {
                double *ya = y + a * N, *wa = wv + a * N;
                auto upd = [&](int64_t o, double zo, double v) {
                    // y+ = w - u/p + zo/p with v = u - p w, i.e. (zo - v) / p.
                    const double yn = (zo - v) / p;
                    const double r = (wa[o] - yn) * (yn - ya[o]);
                    wa[o] = yn + beta * (yn - ya[o]);
                    ya[o] = yn;
                    return r;
                };
                auto in = [&](int64_t o) { return u[o] - p * wa[o]; };
                if (test) up += fiber_pass_sum(*tv, g, a, p * lam[a], c, part, in, upd, bw(a, N));
                else pass(g, a, p * lam[a], c, in, [&](int64_t o, double zo, double v) { upd(o, zo, v); });
            }
            if (restart(test, up)) {
                std::memcpy(wv, y, static_cast<size_t>(3 * N) * sizeof(double));
                t = 1.0;
            }
            ++it;
            if (it % kCheck == 0 || it == c.max_iter) gp = check();
        }
        if (!std::isfinite(gp)) gp = primal();
        if (!polished) {
            dual();
            double pz;
            if (!(gp <= target)) polished = try_polish(g, c, lam, d, z, pb, part, gp, gp, pz);
        }
        c.gap = std::max(gp, 0.0);
        c.iters = it;
        c.converged = gp <= target;
        c.exact = polished;
    }

    // ---- warm starts -----------------------------------------------------------

    // Makes q_a, a warm-start dual for axis a, feasible: q_a = D_a^T p_a with
    // |p_e| <= lam on every edge, that is, along each fiber the running sums
    // -p_e of q_a stay within lam and the full sum is 0. A fiber that already
    // satisfies this up to rounding (tolerance 1e-10 lam + 16 eps sum|q_a|)
    // is left as it is, so the dual of an earlier solve restarts it bit for
    // bit; any other is rebuilt from its running sums clipped to [-lam, lam]
    // (non-finite ones set to 0). Without this, an infeasible dual could
    // certify a wrong point: q_1 = 0, q_2 = x - mean(x) gives z = mean(x)
    // with gap 0 in 2D. Fibers are independent, so chunks run in parallel.
    // With edge weights wt, the bound of the edge (i, i + e_a) is lam wt[i].
    static void feasible_dual(const Geom &g, const ImageCall &c, int a, double lam, const double *wt,
                              double *__restrict qa) {
        constexpr int64_t W = kEdgeChunk;
        const int64_t s = g.S[a], L = g.L[a], outer = g.N / (L * s);
        const int64_t per = s == 1 ? 1 : (s + W - 1) / W;
        parallel_for(c.nt, outer * per, std::max<int64_t>(1, kChunk / (L * std::min(s, W))),
                     [&](int, int64_t u0, int64_t u1) {
            double acc[kEdgeChunk], mass[kEdgeChunk], peak[kEdgeChunk];
            for (int64_t u = u0; u < u1; ++u) {
                const int64_t oo = u / per, r0 = (u % per) * W;
                const int64_t w = std::min(W, s - r0);
                const int64_t b = oo * L * s + r0;
                for (int64_t r = 0; r < w; ++r) {
                    acc[r] = mass[r] = 0.0;
                    peak[r] = -lam;
                }
                for (int64_t l = 0; l < L; ++l) {
                    const int64_t o = b + l * s;
                    for (int64_t r = 0; r < w; ++r) {
                        acc[r] += qa[o + r];
                        mass[r] += std::fabs(qa[o + r]);
                        // NaN in a fiber makes peak NaN and Inf makes mass Inf,
                        // and either fails the test below. With edge weights,
                        // peak is the largest excess over the edge's bound.
                        const double e = l + 1 < L ? std::fabs(acc[r]) - (wt ? lam * wt[o + r] : lam) : -lam;
                        peak[r] = e > peak[r] || e != e ? e : peak[r];
                    }
                }
                for (int64_t r = 0; r < w; ++r) {
                    const double tau = 1e-10 * lam + 16.0 * std::numeric_limits<double>::epsilon() * mass[r];
                    if (std::isfinite(mass[r]) && peak[r] <= tau && std::fabs(acc[r]) <= tau) continue;
                    // q_i = p_{i-1} - p_i, p_e = clip(-(running sum)).
                    double run = 0.0, prev = 0.0;
                    for (int64_t l = 0; l < L; ++l) {
                        double &qi = qa[b + l * s + r];
                        run += qi;
                        double pe = 0.0;
                        const double lb = l + 1 < L && wt ? lam * wt[b + l * s + r] : lam;
                        if (l + 1 < L && std::isfinite(run)) pe = std::clamp(-run, -lb, lb);
                        qi = prev - pe;
                        prev = pe;
                    }
                }
            }
        });
    }

    // ---- polish -------------------------------------------------------------

    // For every edge e = (i, j = i + S[a]) along axis a: the 1D dual on it,
    // recovered from q_a = D_a^T p_a as p_e = -(sum of q_a along the fiber up
    // to i); bit a of flag[i] when |p_e| < lam (1 - eta), and otherwise
    // lam sign(p_e) added to v[i] and taken from v[j]. Each
    // entry is touched only by the edges of its own fiber, so the fixed chunks
    // of fibers run in parallel.
    static void mark_edges(const Geom &g, const ImageCall &c, int a, double lam, const double *wt, double eta,
                           const double *qa, uint8_t *flag, double *v) {
        constexpr int64_t W = kEdgeChunk;
        const int64_t s = g.S[a], L = g.L[a], outer = g.N / (L * s);
        const uint8_t bit = static_cast<uint8_t>(1u << a);
        const int64_t per = s == 1 ? 1 : (s + W - 1) / W;
        parallel_for(c.nt, outer * per, std::max<int64_t>(1, kChunk / (L * std::min(s, W))),
                     [&](int, int64_t u0, int64_t u1) {
            for (int64_t u = u0; u < u1; ++u) {
                const int64_t oo = u / per, r0 = (u % per) * W;
                const int64_t b = oo * L * s + r0;
                if (wt) mark_chunk<true>(qa + b, wt + b, flag + b, v + b, std::min(W, s - r0), L, s, lam, eta, bit);
                else mark_chunk<false>(qa + b, nullptr, flag + b, v + b, std::min(W, s - r0), L, s, lam, eta, bit);
            }
        });
    }
    // One chunk of w fibers of length L and stride s starting at q, flag, v.
    // A separate function, so that the pointers are restrict here: through a
    // lambda's captures they are not, and the loop did not vectorise (5.6x
    // slower).
    // With Wt, the edge at o has the bound lam wt[o].
    template <bool Wt>
    static void mark_chunk(const double *__restrict q, const double *__restrict wt, uint8_t *__restrict flag,
                           double *__restrict v, int64_t w, int64_t L, int64_t s, double lam, double eta,
                           uint8_t bit) {
        double acc[kEdgeChunk];
        for (int64_t r = 0; r < w; ++r) acc[r] = 0.0;
        for (int64_t l = 0; l + 1 < L; ++l) {
            const int64_t o = l * s;
            for (int64_t r = 0; r < w; ++r) {
                acc[r] += q[o + r];
                const double pe = -acc[r];
                double lb = lam;
                if constexpr (Wt) lb = lam * wt[o + r];
                const bool inside = std::fabs(pe) < lb * (1.0 - eta);
                const double ls = inside ? 0.0 : std::copysign(lb, pe);
                flag[o + r] |= inside ? bit : uint8_t{0};
                v[o + r] += ls;
                v[o + r + s] -= ls;
            }
        }
    }

    // Slabs of whole units of S[0] (planes in 3D, rows in 2D), fixed by the
    // shape: at most 64 of at least 4 units, so that at most a quarter of
    // the axis-0 edges cross. Threads take about kChunk entries of them at
    // least (grain slabs).
    struct Slabs {
        int64_t unit, units, per, count, grain;
        int64_t lo(int64_t t) const noexcept { return std::min(units, t * per) * unit; }
    };
    static Slabs slabs(const Geom &g) noexcept {
        Slabs sl;
        sl.unit = g.S[0];
        sl.units = g.L[0];
        sl.per = std::max<int64_t>(4, (sl.units + 63) / 64);
        sl.count = (sl.units + sl.per - 1) / sl.per;
        sl.grain = std::max<int64_t>(1, kChunk / (sl.per * sl.unit));
        return sl;
    }

    // The connected components of the edges flagged inside: bit a of flag[i]
    // for the edge (i, i + S[a]) (only axes with lam_a > 0 are read). Labels
    // them 0..nc-1 in index order of their roots, the smallest index of each,
    // and returns nc. Leaves root[i] = parent[N + i], the root of i, as ~r for
    // a component that crosses slabs (bit 7 of flag at r), and roots_in[t],
    // the number of roots before slab t (sl.count + 1 entries). parent has
    // room for 2N entries and run for N; flag may share label's memory.
    static int64_t components(const Geom &g, const ImageCall &c, const double *lam, const Slabs &sl, uint8_t *flag,
                              int32_t *parent, int32_t *run, int32_t *label, int64_t *roots_in) {
        const int64_t N = g.N;
        // Components by union-find with union by the smaller root, so every
        // root is the smallest index of its component and every parent
        // pointer points backwards. Along the contiguous axis the components
        // are runs, linked directly; run[i] (in cnt) is the start of i's run,
        // and an edge along another axis is redundant when the edge before it
        // in the row joins the same two runs.
        //
        // In parallel: the image is cut into slabs of whole units of S[0]
        // (planes in 3D, rows in 2D), fixed by the shape, so only axis-0
        // edges cross slabs. Each slab's edges are joined by its own thread
        // (finds stay inside the slab, since pointers point backwards), then
        // the crossing edges in one serial pass. The components, and so the
        // labels and sums below, are those of the serial order.
        const int last = g.k - 1;
        const int64_t n = g.L[last];
        const uint8_t bl = static_cast<uint8_t>(1u << last);
        int32_t *root = parent + N;
        row_for(g, c, [&](int64_t r) {
            const int64_t b = r * n;
            int32_t start = static_cast<int32_t>(b);  // of the run, in a register
            parent[b] = start;
            for (int64_t j = 1; j < n; ++j) {
                start = (flag[b + j - 1] & bl) ? start : static_cast<int32_t>(b + j);
                parent[b + j] = start;
            }
        });
        std::memcpy(run, parent, static_cast<size_t>(N) * sizeof(int32_t));
        auto find = [&](int64_t i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        // The edge (i, i + s) along axis a, unless the skip rule applies.
        auto join = [&](int64_t i, int64_t j, int64_t s, uint8_t bit) {
            if (j > 0 && (flag[i - 1] & bit) && run[i] == run[i - 1] && run[i + s] == run[i + s - 1]) return;
            const int64_t ri = find(i), rj = find(i + s);
            if (ri == rj) return;
            if (ri < rj) parent[rj] = static_cast<int32_t>(ri);
            else parent[ri] = static_cast<int32_t>(rj);
        };
        const int64_t unit = sl.unit, nslab = sl.count;
        auto slab_lo = [&](int64_t t) { return sl.lo(t); };
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t lo = slab_lo(t), hi = slab_lo(t + 1);
                for (int a = 0; a < last; ++a) {
                    if (lam[a] == 0.0) continue;
                    const uint8_t bit = static_cast<uint8_t>(1u << a);
                    const int64_t s = g.S[a];
                    for (int64_t b = lo; b + s < hi; b += n)  // by rows: i = b + j
                        for (int64_t j = 0; j < n; ++j)
                            if (flag[b + j] & bit) join(b + j, j, s, bit);
                }
            }
        });
        // Crossing edges: axis 0 from the last unit of each slab. Their
        // components are marked crossing (bit 7 of flag at the final root).
        constexpr uint8_t kCross = 0x80;
        if (lam[0] > 0.0 && nslab > 1) {
            for (int64_t t = 0; t + 1 < nslab; ++t)
                for (int64_t i = slab_lo(t + 1) - unit; i < slab_lo(t + 1); ++i)
                    if (flag[i] & 1u) join(i, i % n, unit, 1u);
            for (int64_t t = 0; t + 1 < nslab; ++t)
                for (int64_t i = slab_lo(t + 1) - unit; i < slab_lo(t + 1); ++i)
                    if (flag[i] & 1u) flag[find(i)] |= kCross;
        }
        // root[i], as ~r for crossing components (reads parent only), and
        // the number of roots before each slab. In index order, so that an
        // entry whose parent is in the slab takes the parent's root.
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t lo = slab_lo(t);
                int64_t m = 0;
                for (int64_t i = lo; i < slab_lo(t + 1); ++i) {
                    const int64_t p = parent[i];
                    if (p >= lo && p != i) {
                        root[i] = root[p];
                        continue;
                    }
                    int64_t r = i;
                    while (parent[r] != r) r = parent[r];
                    m += r == i;
                    root[i] = (flag[r] & kCross) ? ~static_cast<int32_t>(r) : static_cast<int32_t>(r);
                }
                roots_in[t + 1] = m;
            }
        });
        roots_in[0] = 0;
        for (int64_t t = 0; t < nslab; ++t) roots_in[t + 1] += roots_in[t];
        const int64_t nc = roots_in[nslab];
        // Labels in index order of the roots (flag is no longer needed, and
        // shares label's memory): roots first, then the others, which read
        // their root's label.
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                int64_t m = roots_in[t];
                for (int64_t i = slab_lo(t); i < slab_lo(t + 1); ++i) {
                    const int32_t r = root[i] < 0 ? ~root[i] : root[i];
                    if (r == i) label[i] = static_cast<int32_t>(m++);
                }
            }
        });
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t)
                for (int64_t i = slab_lo(t); i < slab_lo(t + 1); ++i) {
                    const int32_t r = root[i] < 0 ? ~root[i] : root[i];
                    if (r != i) label[i] = label[r];
                }
        });
        return nc;
    }

    // A candidate from the dual q = c.dual. An edge whose 1D dual lies
    // strictly inside its bound, |p_e| < lam_a (1 - eta), is flat at the
    // solution (complementary slackness: a jump forces p_e = lam_a
    // sign(jump)), so the solution is constant on the connected components C
    // of those edges. With p_e replaced by lam_a sign(p_e) on the other edges,
    // the optimality condition z - d + sum_a D_a^T p_a = 0 summed over C
    // gives (the edges inside C cancel)
    //     zp_C = (sum_C d + sum_{e=(i,j): i in C} lam_e sign(p_e) - sum_{e=(i,j): j in C} lam_e sign(p_e)) / |C|,
    // which is the exact solution once the components are right. Its gap
    // with the same dual,
    //     P(zp) - D(q),   D(q) = <d, s> - |s|^2 / 2,  s = sum_a q_a,
    // still bounds |zp - z*|^2 / 2. pz is that gap; when it is at most accept
    // and at most kPolishRatio gp, z and gp take the candidate and it returns
    // true. The candidate and pz depend on d and q alone, so a warm start
    // from the dual of a polished solve polishes to the same bits. Uses u
    // (the union-find parents) and the polish scratch.
    bool try_polish(const Geom &g, const ImageCall &c, const double *lam, const double *d, double *z,
                    const PolishBuf &pb, double *part, double accept, double &gp, double &pz) const {
        const int64_t N = g.N;
        int32_t *parent = pb.parent, *label = pb.label, *cnt = pb.cnt;
        double *zp = pb.zp, *sum = pb.sum;
        // Inside edges as bit a of flag[i] for the edge (i, i + S[a]), and in
        // zp, d plus the lam_e sign(p_e) of the other edges at each entry (+ at
        // i, - at j).
        uint8_t *flag = reinterpret_cast<uint8_t *>(label);
        std::memset(flag, 0, static_cast<size_t>(N));
        std::memcpy(zp, d, static_cast<size_t>(N) * sizeof(double));
        for (int a = 0; a < g.k; ++a)
            if (lam[a] > 0.0) mark_edges(g, c, a, lam[a], bw(a, N), kPolishEta, c.dual + a * N, flag, zp);
        const Slabs sl = slabs(g);
        int32_t *root = parent + N;  // second half of u
        int64_t *roots_in = reinterpret_cast<int64_t *>(part);
        const int64_t nc = components(g, c, lam, sl, flag, parent, cnt, label, roots_in);
        const int64_t nslab = sl.count, n = g.L[g.k - 1];
        auto slab_lo = [&](int64_t t) { return sl.lo(t); };
        // Region sums in index order: a component that does not cross lies in
        // one slab and is summed by its thread; the crossing ones serially.
        std::fill(sum, sum + nc, 0.0);
        std::fill(cnt, cnt + nc, 0);
        // The crossing entries of slab t are listed from parent[slab_lo(t)]
        // on (parent is no longer needed), their number in xin[t].
        int64_t *xin = roots_in + nslab + 1;
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                int32_t *list = parent + slab_lo(t);
                int64_t m = 0;
                for (int64_t i = slab_lo(t); i < slab_lo(t + 1); ++i) {
                    if (root[i] < 0) {
                        list[m++] = static_cast<int32_t>(i);
                        continue;
                    }
                    sum[label[i]] += zp[i];
                    ++cnt[label[i]];
                }
                xin[t] = m;
            }
        });
        for (int64_t t = 0; t < nslab; ++t)
            for (int64_t m = 0; m < xin[t]; ++m) {
                const int64_t i = parent[slab_lo(t) + m];
                sum[label[i]] += zp[i];
                ++cnt[label[i]];
            }
        row_for(g, c, [&](int64_t r) {
            for (int64_t i = r * n; i < (r + 1) * n; ++i) zp[i] = sum[label[i]] / cnt[label[i]];
        });

        const double *q = c.dual;
        pz = row_sum(g, c, part, [&](int64_t r) {
            const int64_t b = r * n;
            double acc = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                const double e = zp[b + j] - d[b + j];
                double sj = q[b + j];
                for (int a = 1; a < g.k; ++a) sj += q[a * N + b + j];
                acc += 0.5 * e * e - (d[b + j] * sj - 0.5 * sj * sj);
            }
            return acc + tv_row(g, lam, zp, r);
        });
        if (!(pz <= accept && pz <= kPolishRatio * gp)) return false;
        std::memcpy(z, zp, static_cast<size_t>(N) * sizeof(double));
        gp = pz;
        return true;
    }

    // ---- structure ----------------------------------------------------------

    // The thresholds on the jumps of z (jump_bound).
    struct Bounds {
        double tau, tau0;
        double base = 0.0;           // local_tau: 64 eps max |d|
        const double *dg = nullptr;  // and the bound of the edges with a jump at each entry
    };
    // The rounding allowance at entry i. With edge weights (audit of
    // 2026-12-06), tau0 with the bounds of the edges that have a jump at i,
    // the boundary terms in z_i, in place of twice the image's largest: with
    // that, one heavy edge joined real jumps anywhere in the image (beta =
    // 1e12 on one edge of a 2 x 3 image: a Jacobian 0.75 off finite
    // differences). An edge without a jump enters neither end's value.
    static constexpr double kG2 = 128.0 * 2.220446049250313e-16;
    double local_tau(const Bounds &tb, int64_t i) const noexcept { return tb.dg ? tb.base + kG2 * tb.dg[i] : tb.tau0; }

    // Saved for jvp/vjp: the components of the graph of flat edges and the
    // boundary sign sums S_{C,a} on every axis. Along an active axis an edge
    // is flat when its 1D dual is strictly inside its bound, |p_e| <
    // lam_a (1 - kPolishEta), as in the polish, or (since 1.0.3, SCD review S3)
    // when its bound is positive and its jump in z is within tau0 below,
    // whatever its dual; a boundary edge takes the
    // sign of its jump at the solution, sign(z_i - z_j) = -sign(p_e) for
    // p_e = lam_a sign(z_j - z_i); the derivatives are
    // those of the polish's closed form on these components.
    //
    // Why the jump test: in 2D and 3D the dual is not unique (only sum_a q_a
    // is fixed), and the dual a solve returns can saturate every edge between
    // two parts of one flat region, which the dual test alone then split (on
    // a tied 6 x 6 image of the review, 13 components against graph TV's 12
    // and a jvp 0.54 off central differences). The polish's z is the closed
    // form on the dual's components, so parts with equal values agree to
    // rounding and the jump test joins them: graph TV's rule (edge_tv.hpp),
    // with the same allowance. For an exact solution with exactly zero jumps
    // the joined piece is a B-Jacobian: x' = x - t gamma D^T p_J (0 < t < 1)
    // has the same z with every joined edge strictly inside its bound, so the
    // prox is affine near x', and x' -> x (docs/scd-review-2026-10.md, "What
    // holds"). A rounding-level merge of parts that differ by a few ulps is a
    // selection convention, not such a proof; edges without a bound never
    // join, as zero weights impose no equality. A threshold on
    // the jumps of z instead (8 times the rms error that the gap certifies)
    // gave errors of 0.07-0.19 against the exact derivative on 128^2 images
    // at a gap tolerance of 1e-8. Along other axes the components do not
    // join and the signs are those of z's jumps. In parallel (audit T8), with
    // the same components and labels as one thread, and scratch from u on in
    // the working set: 2N int32 union-find parents, N int32 runs and N bytes of
    // sign codes in 3N doubles, then 4 rows() doubles for jump_bound, or the
    // slab counts and k + 1 sums per entry (at most 7.5 N + 4 doubles in all).
    //
    // The dual test fails where lam_e is near the rounding of p_e, about eps
    // max |d| (so at tiny gamma or edge weights: errors of 0.6-0.97 against
    // the exact derivative). An edge whose jump is certified comes first: the
    // gap bounds |z - z*|_inf <= |z - z*|_2 <= rho = sqrt(2 gap) (Beck, Lemma
    // 12.7), so |z_j - z_i| > 2 rho means a jump at the solution as well,
    // with the same sign, and every optimal dual on the bound there. In
    // floating point the threshold is tau = 2 sqrt(2 gap+) + tau0, with gap+
    // = gap + (M + 4) eps A, the error bound of a recursive sum of M = (k + 1) N
    // terms of total size A = sum_e lam_e |z_j - z_i| + sum_p |z_p| |d_p - z_p|
    // (N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    // SIAM 2002, Section 4.2), and tau0 = 64 eps (max |d| + 2 sum_a max_e
    // lam_e) for the rounding of z and of d - z = sum_a q_a, the allowance of
    // graph TV's regions (edge_tv.hpp). d is z + sum_a q_a.
    // With side (since 0.3; C order, from fp_workspace_set_branch), an edge
    // (i, j) at a kink within stol, its jump within stol of 0 and its 1D dual
    // within stol of its bound, is joined for side[i] = -1 and kept apart
    // (with the sign of its dual) for +1, whatever the rule above says.
    Bounds structure(const Geom &g, ImageCall &c, const double *lam, const double *z, double *u,
                     const int8_t *side = nullptr, double stol = 0.0) const {
        const int64_t N = g.N;
        const View v = view(c.save, N);
        int32_t *label = v.label;
        double *inv = v.inv, *S = v.S;
        int32_t *parent = reinterpret_cast<int32_t *>(u), *root = parent + N;
        int32_t *run = reinterpret_cast<int32_t *>(u + N);
        uint8_t *code = reinterpret_cast<uint8_t *>(u + 2 * N);
        double *part = u + 3 * N;
        // No jump exceeds tau when tau is above the range of z (the usual case
        // but at tiny lam_e), and then the test is skipped.
        Bounds tb = jump_bound(g, c, lam, z, part);
        if (double *dg = jump_degrees(g, u); dg && tb.tau0 == tb.tau0) {
            std::fill(dg, dg + N, 0.0);
            for (int a = 0; a < g.k; ++a) {
                if (!(lam[a] > 0.0)) continue;
                const int64_t s = g.S[a];
                for (int64_t i = 0; i < N; ++i) {
                    if (!g.has_next(i, a) || z[i] == z[i + s]) continue;
                    const double l = le(lam, a, i, N);
                    dg[i] += l;
                    dg[i + s] += l;
                }
            }
            tb.dg = dg;
        }
        // The flat edges as bit a of flag[i] (in label's memory, as in the
        // polish), and the signs of the others in code[i].
        uint8_t *flag = reinterpret_cast<uint8_t *>(label);
        std::memset(flag, 0, static_cast<size_t>(N));
        std::memset(code, 0, static_cast<size_t>(N));
        for (int a = 0; a < g.k; ++a)
            if (g.L[a] > 1) edge_codes(g, c, a, lam, z, tb, side, stol, flag, code);
        // Union-find, roots at the smallest index (deterministic labels).
        const Slabs sl = slabs(g);
        const int64_t nslab = sl.count;
        int64_t *roots_in = reinterpret_cast<int64_t *>(part), *xin = roots_in + nslab + 1;
        const int64_t nc = components(g, c, lam, sl, flag, parent, run, label, roots_in);

        // |C| and the boundary sums S_{C,a}, gathered at C's own entries: at i,
        // 1 and, along every axis a, the term of the edge (i, i + S[a]) minus
        // that of (i - S[a], i), for the edges between different components.
        // The components of slab t have the labels roots_in[t] ..
        // roots_in[t + 1] - 1 (their roots are in it), so its thread clears
        // them; one that does not cross lies in the slab and its thread adds
        // to it. For the crossing ones each thread sums the runs of their
        // entries with the same label, in index order, as records (the label
        // in parent[lo + m], parent being no longer needed, and the k + 1 sums
        // in rec; xin[t] of them), and the records are added serially in slab
        // order, as are the axis-0 edges into each slab. The order is fixed by
        // the shape and the components. Without edge weights the terms are
        // +-1 and the sums exact; with them, S sums beta_e sign_e and sign
        // keeps sign_e.
        auto term = [&](int a, int64_t i, int ca) {  // the signed term of the edge (i, i + S[a])
            const double sg = ca == 1 ? 1.0 : -1.0;
            const double *ba = bw(a, N);
            return ba ? sg * ba[i] : sg;
        };
        const int K = g.k + 1;
        double *rec = part + 2 * nslab + 2;
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const int64_t lo = sl.lo(t), hi = sl.lo(t + 1);
                std::fill(inv + roots_in[t], inv + roots_in[t + 1], 0.0);
                for (int a = 0; a < g.k; ++a) std::fill(S + a * N + roots_in[t], S + a * N + roots_in[t + 1], 0.0);
                const Gather gt{g.k, N, {g.S[0], g.S[1], g.S[2]}, code, label, root, beta.data(), inv, S, v.sign,
                                parent, rec};
                if (g.k == 2) xin[t] = v.sign ? gather<true, 2>(gt, lo, hi) : gather<false, 2>(gt, lo, hi);
                else xin[t] = v.sign ? gather<true, 3>(gt, lo, hi) : gather<false, 3>(gt, lo, hi);
            }
        });
        for (int64_t t = 0; t < nslab; ++t) {
            const int64_t lo = sl.lo(t);
            for (int64_t m = 0; m < xin[t]; ++m) {
                const int32_t C = parent[lo + m];
                inv[C] += rec[(lo + m) * K];
                for (int a = 0; a < g.k; ++a) S[a * N + C] += rec[(lo + m) * K + a + 1];
            }
            if (t > 0)
                for (int64_t i = lo; i < lo + sl.unit; ++i) {  // the edges (i - S[0], i) into the slab
                    const int cb = code[i - sl.unit] & 3;
                    if (cb && label[i - sl.unit] != label[i]) S[label[i]] -= term(0, i - sl.unit, cb);
                }
        }
        parallel_for(c.nt, nslab, sl.grain, [&](int, int64_t t0, int64_t t1) {
            for (int64_t C = roots_in[t0]; C < roots_in[t1]; ++C) inv[C] = 1.0 / inv[C];
        });
        *v.ncomp = nc;
        *v.gap = c.gap;
        return tb;
    }

    // Whether the saved regions are the solution's (audit of
    // 2026-12-06): z, constant on each region up to the allowance tau0, is the
    // prox when some dual p has z = d - sum_a D_a^T p_a with p_e = -sigma_e
    // lam_e on the edges between regions (sigma_e the saved sign of z_i - z_j,
    // which z's jump must not contradict beyond tau0) and |p_e| <= lam_e on
    // the edges inside them. The second is a flow problem in each region: the
    // entry i must send t_i = d_i - z_i + (the boundary terms at i) through
    // inside edges of capacity lam_e both ways. It starts from the solver's
    // dual on those edges, so only what the polish moved is routed: first
    // along a spanning tree of each region, then by EIBFS on all regions at
    // once. A region is certified when what
    // is left unrouted is rounding (at most the sum over C of the allowance,
    // of excess and of deficit) and the entries its remaining excess reaches in the residual
    // graph are none or all of it: graph TV's trivial cut (graph_tv.cpp); a
    // proper subset is a part that the solution lifts off the region. The
    // polish's own test, a gap at most kPolishRatio of the iterate's, took
    // regions merged across a jump of the size of the certified error: 7 of
    // 26 polished solves of 32 x 32 noise at tol 1e-6 had a wrong Jacobian
    // while reported exact. At a kink (a cut inside a region exactly tight)
    // the answer depends on rounding and may be no. Serial, in index order.
    // Scratch: u from 3N on, after structure()'s sign codes at u + 2N (6.5 N
    // doubles for k = 3), and mem, image_keep_bytes of it.
    bool certify(const Geom &g, const ImageCall &c, const double *lam, const double *d, const double *z, double *u,
                 const Bounds &tb, char *mem) const {
        using maxflow::Index;
        const int64_t N = g.N;
        if (!cert_fits(g) || !(tb.tau0 == tb.tau0)) return false;
        const View v = view(c.save, N);
        const int32_t *label = v.label;
        const int64_t nc = *v.ncomp;
        const uint8_t *code = reinterpret_cast<const uint8_t *>(u + 2 * N);
        double *pe = u + 3 * N;  // p_e = -(sum of q_a along the fiber up to i), at i
        int32_t *cnt = reinterpret_cast<int32_t *>(pe + g.k * N), *up = cnt + N, *pos = up + N;
        double *ex = pe + g.k * N + (3 * N + 1) / 2, *de = ex + N;
        for (int a = 0; a < g.k; ++a) {
            if (!(lam[a] > 0.0)) continue;
            const double *qa = c.dual + a * N;
            double *pa = pe + a * N;
            const int64_t s = g.S[a];
            for (int64_t i = 0; i < N; ++i) pa[i] = (g.coord(i, a) ? pa[i - s] : 0.0) - qa[i];
        }
        // in(a, i, j, lam_e) for the edges inside a region, out(...) for those between two.
        auto edges = [&](auto &&in, auto &&out) {
            for (int a = 0; a < g.k; ++a) {
                if (!(lam[a] > 0.0)) continue;
                const int64_t s = g.S[a];
                for (int64_t i = 0; i < N; ++i) {
                    if (!g.has_next(i, a)) continue;
                    const double l = le(lam, a, i, N);
                    if (!(l > 0.0)) continue;
                    if (label[i] == label[i + s]) in(a, i, i + s, l);
                    else out(a, i, i + s, l);
                }
            }
        };
        FlatGraph fg;
        fg.first = reinterpret_cast<Index *>(mem);
        std::fill(fg.first, fg.first + N + 1, Index{0});
        int64_t m = 0;
        edges([&](int, int64_t i, int64_t j, double) {
            ++fg.first[i + 1];
            ++fg.first[j + 1];
            ++m;
        }, [](int, int64_t, int64_t, double) {});
        for (int64_t i = 0; i < N; ++i) {
            pos[i] = fg.first[i];
            fg.first[i + 1] += fg.first[i];
        }
        fg.n = static_cast<Index>(N);
        fg.m = static_cast<Index>(m);
        fg.head = fg.first + N + 1;
        fg.sister = fg.head + 2 * m;
        fg.arc = fg.sister + 2 * m;
        Index e = 0;
        edges([&](int, int64_t i, int64_t j, double) {
            const Index ab = pos[i]++, ba = pos[j]++;
            fg.head[ab] = static_cast<Index>(j);
            fg.head[ba] = static_cast<Index>(i);
            fg.sister[ab] = ba;
            fg.sister[ba] = ab;
            fg.arc[e++] = ab;
        }, [](int, int64_t, int64_t, double) {});
        char *em = reinterpret_cast<char *>(fg.arc + m);
        em += (16 - reinterpret_cast<uintptr_t>(em) % 16) % 16;
        MF mf(fg, em);
        for (int64_t i = 0; i < N; ++i) mf.init_terminal(static_cast<Index>(i), d[i] - z[i]);
        bool ok = true;
        e = 0;
        edges([&](int a, int64_t i, int64_t j, double l) {
            const double p0 = std::clamp(pe[a * N + i], -l, l);  // the flow j -> i
            mf.init_edge(e++, l + p0, l - p0);
            mf.add_terminal(static_cast<Index>(i), p0);
            mf.add_terminal(static_cast<Index>(j), -p0);
        }, [&](int a, int64_t i, int64_t j, double l) {
            const int cf = (code[i] >> (2 * a)) & 3;
            const double sg = cf == 1 ? 1.0 : -1.0;
            ok = ok && cf != 0 && sg * (z[i] - z[j]) >= -std::max(local_tau(tb, i), local_tau(tb, j));
            mf.add_terminal(static_cast<Index>(i), -sg * l);
            mf.add_terminal(static_cast<Index>(j), sg * l);
        });
        if (!ok) return false;
        // Most of it in one sweep: a breadth-first spanning tree of every
        // region (order in pos, the arc to the parent in cnt), then each
        // entry, leaves first, sends what it holds to its parent, as far as
        // the arc allows. The polish moves z by the solver's error at every
        // entry, so that without this the engine routed N small terminals
        // across the regions (512 x 512: 100 ms after a solve of 67).
        Index *order = pos, *par = cnt;
        constexpr Index kNone = -1, kTop = -2;
        std::fill(par, par + N, kNone);
        int64_t qt = 0;
        for (int64_t i0 = 0; i0 < N; ++i0) {
            if (par[i0] != kNone) continue;
            par[i0] = kTop;
            int64_t qh = qt;
            order[qt++] = static_cast<Index>(i0);
            while (qh < qt) {
                const Index q = order[qh++];
                for (Index a = fg.first[q]; a < fg.first[q + 1]; ++a) {
                    const Index t = fg.head[a];
                    if (par[t] != kNone) continue;
                    par[t] = fg.sister[a];
                    order[qt++] = t;
                }
            }
        }
        for (int64_t j = N - 1; j >= 0; --j) {
            const Index q = order[j], a = par[q];
            if (a == kTop) continue;
            const double t = mf.terminal(q);
            const double f = t > 0.0 ? std::min(t, mf.residual(a)) : -std::min(-t, mf.residual(fg.sister[a]));
            if (f != 0.0) mf.push_arc(a, f);
        }
        mf.solve();
        for (int64_t C = 0; C < nc; ++C) {
            cnt[C] = up[C] = 0;
            ex[C] = de[C] = 0.0;
        }
        for (int64_t i = 0; i < N; ++i) {
            const int32_t C = label[i];
            const double t = mf.terminal(static_cast<Index>(i));
            ++cnt[C];
            up[C] += mf.tree(static_cast<Index>(i)) == MF::kSource;
            const double tl = local_tau(tb, i);  // each entry's share of the region's allowance
            ex[C] += (t > 0.0 ? t : 0.0) - tl;
            de[C] += (t < 0.0 ? -t : 0.0) - tl;
        }
        for (int64_t C = 0; C < nc; ++C)
            if ((up[C] != 0 && up[C] != cnt[C]) || !(ex[C] <= 0.0) || !(de[C] <= 0.0)) return false;
        return true;
    }

    struct CodeRule {
        double lam, tau, tau0, stol;
        uint8_t bit;  // of flag
        int shift;    // of the sign in code
        double base = 0.0;           // with edge weights: tau0 by edge, base + kG2 max(dg_i, dg_j)
        const double *dg = nullptr;  // the jump degrees at the chunk
    };
    // structure()'s rule on the edges (i, i + S[a]) along axis a: bit a of
    // flag[i] when the edge is flat, and otherwise its sign in bits 2a and
    // 2a + 1 of code[i] (1 for +1, 2 for -1; 0 for 0, as for a flat edge or
    // none). In the fixed chunks of fibers of mark_edges.
    void edge_codes(const Geom &g, const ImageCall &c, int a, const double *lam, const double *z, Bounds tb,
                    const int8_t *side, double stol, uint8_t *flag, uint8_t *code) const {
        constexpr int64_t W = kEdgeChunk;
        const int64_t N = g.N, s = g.S[a], L = g.L[a], outer = N / (L * s);
        const int64_t per = s == 1 ? 1 : (s + W - 1) / W;
        const double la = lam[a], *ba = bw(a, N), *qa = c.dual + a * N;
        const CodeRule rule{la, tb.tau, tb.tau0, stol, static_cast<uint8_t>(1u << a), 2 * a};
        parallel_for(c.nt, outer * per, std::max<int64_t>(1, kChunk / (L * std::min(s, W))),
                     [&](int, int64_t u0, int64_t u1) {
            for (int64_t u = u0; u < u1; ++u) {
                const int64_t oo = u / per, r0 = (u % per) * W, w = std::min(W, s - r0);
                const int64_t b = oo * L * s + r0;
                const double *wb = ba ? ba + b : nullptr;
                const int8_t *sb = side ? side + b : nullptr;
                CodeRule rb = rule;
                rb.base = tb.base;
                rb.dg = tb.dg ? tb.dg + b : nullptr;
                auto call = [&](auto chunk) { chunk(qa + b, z + b, wb, sb, flag + b, code + b, w, L, s, rb); };
                if (!(la > 0.0)) call(code_chunk<false, false, false>);
                else if (side) call(ba ? code_chunk<true, true, true> : code_chunk<true, false, true>);
                else call(ba ? code_chunk<true, true, false> : code_chunk<true, false, false>);
            }
        });
    }
    // One chunk of w fibers of length L and stride s, with restrict pointers
    // (as mark_chunk; through the lambda's captures every byte store reloaded
    // them) and without branches on the data (on a 16 x 32 x 32 random walk
    // half the edges are flat, and the branches cost 5-9 ns an edge). Active:
    // lam_a > 0; Wt: edge weights; Side: a side per entry.
    template <bool Active, bool Wt, bool Side>
    static void code_chunk(const double *__restrict q, const double *__restrict z, const double *__restrict wt,
                           const int8_t *__restrict side, uint8_t *__restrict flag, uint8_t *__restrict code,
                           int64_t w, int64_t L, int64_t s, CodeRule rule) {
        const double lam = rule.lam, tau = rule.tau, stol = rule.stol;
        const double *__restrict dg = rule.dg;
        const bool cert = tau == tau;
        const int sh = rule.shift;
        const uint8_t bit = rule.bit;
        // The code of a sign: 1 for +, 2 for -, 0 for 0 or NaN (as arithmetic,
        // not branches).
        auto sgn = [sh](double v) {
            return static_cast<uint8_t>((static_cast<unsigned>(v > 0.0) | static_cast<unsigned>(v < 0.0) << 1) << sh);
        };
        double acc[kEdgeChunk];
        for (int64_t r = 0; r < w; ++r) acc[r] = 0.0;
        for (int64_t l = 0; l + 1 < L; ++l) {
            const int64_t o = l * s;
            for (int64_t r = 0; r < w; ++r) {
                const int64_t i = o + r;
                const uint8_t zc = sgn(z[i] - z[i + s]);  // of z's jump
                if constexpr (!Active) {
                    code[i] |= zc;
                } else {
                    // p_e = -(sum of q_a along the fiber up to i).
                    acc[r] += q[i];
                    const double pe = -acc[r];
                    double le = lam, tau0 = rule.tau0;
                    if constexpr (Wt) {
                        le = lam * wt[i];
                        if (dg) tau0 = rule.base + kG2 * std::max(dg[i], dg[i + s]);
                    }
                    const double jump = std::fabs(z[i + s] - z[i]);
                    const bool certified = cert & (le > 0.0) & (jump > tau);  // a jump at the solution too
                    // Flat: the dual strictly inside its bound, or (since 1.0.3,
                    // SCD review S3) a jump of z within the rounding allowance
                    // tau0, whatever the dual; only edges with a bound (le > 0).
                    // tau0 <= tau, so a certified jump is never within it.
                    bool flat = ((std::fabs(pe) < le * (1.0 - kPolishEta)) & !certified) | ((le > 0.0) & (jump <= tau0));
                    if constexpr (Side) {  // the side at a kink, else 0
                        const bool kink = (side[i] != 0) & (le > 0.0) & (jump <= stol) & (std::fabs(pe) >= le - stol);
                        flat = kink ? side[i] < 0 : flat;
                    }
                    // An edge without weight has p_e = 0 up to rounding, so its sign
                    // comes from z (as the one-sided derivative in beta_e needs).
                    bool from_z = certified;
                    if constexpr (Wt) from_z = from_z | (wt[i] == 0.0);
                    const uint8_t c = from_z ? zc : sgn(-pe);
                    flag[i] |= flat ? bit : uint8_t{0};
                    code[i] |= flat ? uint8_t{0} : c;
                }
            }
        }
    }

    struct Gather {
        int k;
        int64_t N, s[3];
        const uint8_t *code;
        const int32_t *label, *root;
        const double *beta;
        double *inv, *S;
        int8_t *sign;
        int32_t *rl;  // record labels
        double *rec;  // k + 1 sums per record
    };
    // structure()'s sums over the entries lo .. hi - 1 of a slab, by runs of
    // entries with the same label (in registers): added to a component that
    // does not cross, and as a record for one that does (returns their
    // number). Writes sign for every entry (Wt). Without branches on the
    // edges, as code_chunk.
    template <bool Wt, int k>
    static int64_t gather(const Gather &gt, int64_t lo, int64_t hi) noexcept {
        constexpr int K = k + 1;
        const int64_t N = gt.N;
        const uint8_t *__restrict code = gt.code;
        const int32_t *__restrict label = gt.label, *__restrict root = gt.root;
        const double *__restrict beta = gt.beta;
        double *__restrict inv = gt.inv, *__restrict S = gt.S, *__restrict rec = gt.rec;
        int8_t *__restrict sign = gt.sign;
        int32_t *__restrict rl = gt.rl;
        int64_t st[k];
        for (int a = 0; a < k; ++a) st[a] = gt.s[a];
        double run[K] = {};
        int32_t C = -1;  // the run's label
        int64_t m = 0;
        bool cross = false;
        auto flush = [&] {  // the run, once it ends
            if (C < 0) return;
            if (!cross) {
                inv[C] += run[0];
                for (int a = 0; a < k; ++a) S[a * N + C] += run[a + 1];
                return;
            }
            rl[lo + m] = C;
            for (int q = 0; q < K; ++q) rec[(lo + m) * K + q] = run[q];
            ++m;
        };
        for (int64_t i = lo; i < hi; ++i) {
            const int32_t Ci = label[i];
            double acc[K];
            acc[0] = 1.0;
            for (int a = 0; a < k; ++a) {
                const int64_t s = st[a];
                // The edge (i, i + s), when it joins another component.
                const int cf = (code[i] >> (2 * a)) & 3;
                const bool bf = cf != 0 && label[cf ? i + s : i] != Ci;
                double tf = cf == 1 ? 1.0 : -1.0;
                if constexpr (Wt) {
                    sign[a * N + i] = static_cast<int8_t>(bf ? (cf == 1 ? 1 : -1) : 0);
                    tf *= beta[a * N + i];
                }
                // The edge (i - s, i), likewise; i - s is in the slab.
                const int64_t ib = i - s >= lo ? i - s : i;
                const int cb = ib != i ? (code[ib] >> (2 * a)) & 3 : 0;
                const bool bb = cb != 0 && label[ib] != Ci;
                double tb = cb == 1 ? 1.0 : -1.0;
                if constexpr (Wt) tb *= beta[a * N + ib];
                double e = 0.0;
                e += bf ? tf : 0.0;
                e -= bb ? tb : 0.0;
                acc[a + 1] = e;
            }
            if (Ci == C) {
                for (int q = 0; q < K; ++q) run[q] += acc[q];
                continue;
            }
            flush();
            C = Ci;
            cross = root[i] < 0;
            for (int q = 0; q < K; ++q) run[q] = acc[q];
        }
        flush();
        return m;
    }

    // The thresholds of structure() on the jumps of z: above tau a jump of z
    // is a jump of the solution, and at most tau0 (the rounding allowance,
    // tau0 <= tau) it is flat. In rows, summed in a fixed order (part: 4
    // rows() doubles). Both NaN without an active axis; tau NaN, so that no
    // edge is certified, when it is above the range of z.
    Bounds jump_bound(const Geom &g, const ImageCall &c, const double *lam, const double *z, double *part) const {
        const int64_t N = g.N, R = g.rows(), n = g.L[g.k - 1];
        double lmax = 0.0;
        for (int a = 0; a < g.k; ++a)
            if (lam[a] != 0.0 && g.L[a] > 1) lmax += lam[a] * (beta.empty() ? 1.0 : bmax_[a]);
        const double none = std::numeric_limits<double>::quiet_NaN();
        if (!(lmax > 0.0)) return {none, none};
        // Per row: the terms of A, and the range of z and max |d| in lo, hi, dm.
        double *lo = part + R, *hi = lo + R, *dm = hi + R;
        const double A = row_sum(g, c, part, [&](int64_t r) {
            const int64_t b = r * n;
            double acc = tv_row(g, lam, z, r), zlo = z[b], zhi = z[b], dmax = 0.0;
            for (int64_t p = b; p < b + n; ++p) {
                double res = 0.0;  // d_p - z_p
                for (int a = 0; a < g.k; ++a) res += c.dual[a * N + p];
                acc += std::fabs(z[p]) * std::fabs(res);
                dmax = std::max(dmax, std::fabs(z[p] + res));
                zlo = std::min(zlo, z[p]);
                zhi = std::max(zhi, z[p]);
            }
            lo[r] = zlo;
            hi[r] = zhi;
            dm[r] = dmax;
            return acc;
        });
        double zlo = lo[0], zhi = hi[0], dmax = 0.0;
        for (int64_t r = 0; r < R; ++r) {
            zlo = std::min(zlo, lo[r]);
            zhi = std::max(zhi, hi[r]);
            dmax = std::max(dmax, dm[r]);
        }
        const double range = zhi - zlo;
        const double eps = std::numeric_limits<double>::epsilon();
        const double tau0 = 64.0 * eps * (dmax + 2.0 * lmax);
        const double base = 64.0 * eps * dmax;
        if (!(2.0 * std::sqrt(2.0 * std::max(c.gap, 0.0)) < range)) return {none, tau0, base};  // tau is larger
        const double M = static_cast<double>((g.k + 1) * N);
        const double gp = std::max(c.gap, 0.0) + (M + 4.0) * eps * A;
        const double tau = 2.0 * std::sqrt(2.0 * gp) + tau0;
        return {tau < range ? tau : none, tau0, base};
    }

    // ---- kinks (since 0.3) ----------------------------------------------------

    // Bit a of the code at p when the edge (p, p + e_a) is biactive: its jump
    // within tol of 0 and its 1D dual p_e = -(sum of q_a along the fiber up to
    // p) within tol of its bound lam_e = gamma w_a beta_e (edges without a
    // bound are free, never kinks).
    bool has_kinks() const noexcept override { return true; }
    int64_t kink_image(const char *, const double *, const double *z, const double *q, const int64_t *shape, double gamma,
                       double tol, int8_t *mask, const int64_t *ms, char *) const noexcept override {
        const Geom g(k, shape);
        const int64_t N = g.N;
        int64_t count = 0;
        auto at = [&](int64_t p) {
            int64_t o = 0;
            for (int a = 0; a < k; ++a) o += g.coord(p, a) * ms[a];
            return o;
        };
        for (int64_t p = 0; p < N; ++p) mask[at(p)] = 0;
        for (int a = 0; a < k; ++a) {
            const double lam = gamma * w[a];
            if (!(lam > 0.0) || g.L[a] == 1) continue;
            const int64_t s = g.S[a], L = g.L[a];
            const double *qa = q + a * N, *ba = bw(a, N);
            for (int64_t st = 0; st < N; ++st) {
                if (g.coord(st, a) != 0) continue;
                double acc = 0.0;
                for (int64_t l = 0; l + 1 < L; ++l) {
                    const int64_t i = st + l * s;
                    acc += qa[i];
                    const double r = ba ? lam * ba[i] : lam;
                    if (!(r > 0.0) || !(std::fabs(z[i + s] - z[i]) <= tol) || !(std::fabs(acc) >= r - tol)) continue;
                    int8_t &m = mask[at(i)];
                    count += m == 0;  // entries, not edges
                    m = static_cast<int8_t>(m | (1 << a));
                }
            }
        }
        return count;
    }

    // Branch overrides (since 0.3): the saved structure rebuilt from the
    // call's z and dual with side applied (null: the default rule).
    bool has_branches() const noexcept override { return true; }
    void branch_image(char *save, const double *, const double *z, const double *dual, const int64_t *shape,
                      double gamma, double tol, const int8_t *side, char *work) const noexcept override {
        const Geom g(k, shape);
        double lam[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < k; ++a) lam[a] = (g.L[a] > 1 && gamma * w[a] > 0.0) ? gamma * w[a] : 0.0;
        ImageCall c;
        c.shape = shape;
        c.numel = g.N;
        c.gamma = gamma;
        c.save = save;
        c.dual = const_cast<double *>(dual);
        c.gap = *view(save, g.N).gap;  // of the saved point
        structure(g, c, lam, z, reinterpret_cast<double *>(work), side, tol);
    }

    // ---- derivatives (structure saved by prox_img) --------------------------

    // dz_C = mean_C(dx) - (1/|C|) sum_a (dgamma w_a + gamma dw_a) S_{C,a}, and
    // with edge weights - (1/|C|) gamma w_a dbeta_e sign_e for every boundary
    // edge e of C along a (+ for C the tail of e, - for its head).
    template <class T>
    void jvp_img(const char *save, const T *dx, T *dz, const int64_t *shape, double gamma, double dgamma,
                 const double *dparams, char *work, DerivCtl &) const noexcept {
        const Geom g(k, shape);
        const int64_t N = g.N;
        const View v = view(const_cast<char *>(save), N);
        const int64_t nc = *v.ncomp;
        double *accc = reinterpret_cast<double *>(work);
        std::fill(accc, accc + nc, 0.0);
        for (int64_t i = 0; i < N; ++i) accc[v.label[i]] += static_cast<double>(dx[i]);
        for (int64_t C = 0; C < nc; ++C) {
            double t = 0.0;
            for (int a = 0; a < k; ++a)
                t += (dgamma * w[a] + (dparams ? gamma * dparams[a] : 0.0)) * v.S[a * N + C];
            accc[C] -= t;
        }
        if (v.sign && dparams)
            for (int a = 0; a < k; ++a) {
                const double *db = dparams + k + a * N;
                const int64_t s = g.S[a];
                for (int64_t i = 0; i < N; ++i) {
                    if (v.sign[a * N + i] == 0 || db[i] == 0.0) continue;
                    const double t = gamma * w[a] * db[i] * v.sign[a * N + i];
                    accc[v.label[i]] -= t;
                    accc[v.label[i + s]] += t;
                }
            }
        for (int64_t C = 0; C < nc; ++C) accc[C] *= v.inv[C];
        for (int64_t i = 0; i < N; ++i) dz[i] = static_cast<T>(accc[v.label[i]]);
    }

    template <class T>
    void vjp_img(const char *save, const T *gin, T *gx, const int64_t *shape, double gamma, double *acc,
                 char *work, DerivCtl &) const noexcept {
        const Geom g(k, shape);
        const int64_t N = g.N;
        const View v = view(const_cast<char *>(save), N);
        const int64_t nc = *v.ncomp;
        double *G = reinterpret_cast<double *>(work);
        std::fill(G, G + nc, 0.0);
        for (int64_t i = 0; i < N; ++i) G[v.label[i]] += static_cast<double>(gin[i]);
        const int64_t P = nparams();
        for (int64_t C = 0; C < nc; ++C) {
            const double gc = G[C] * v.inv[C];
            for (int a = 0; a < k; ++a) {
                acc[a] -= gamma * v.S[a * N + C] * gc;
                acc[P] -= w[a] * v.S[a * N + C] * gc;
            }
            G[C] = gc;
        }
        // d/dbeta_e = -gamma w_a sign_e (g_C(i) - g_C(j)) for e = (i, j), with
        // g_C the cotangent averaged over each component.
        if (v.sign)
            for (int a = 0; a < k; ++a) {
                double *gb = acc + k + a * N;
                const int64_t s = g.S[a];
                for (int64_t i = 0; i < N; ++i)
                    if (v.sign[a * N + i] != 0)
                        gb[i] -= gamma * w[a] * v.sign[a * N + i] * (G[v.label[i]] - G[v.label[i + s]]);
            }
        for (int64_t i = 0; i < N; ++i) gx[i] = static_cast<T>(G[v.label[i]]);
    }
};

}  // namespace

fp_status make_tv_aniso(int ndim, Vec w, fp_op **out, Vec beta, const int64_t *shape) {
    if (ndim != 2 && ndim != 3) return FP_EPARAM;
    double ww[3] = {1.0, 1.0, 1.0};
    if (w.size() == 1) {
        for (int a = 0; a < ndim; ++a) ww[a] = w[0];
    } else if (!w.empty()) {
        if (static_cast<int>(w.size()) != ndim) return FP_ESHAPE;
        for (int a = 0; a < ndim; ++a) ww[a] = w[static_cast<size_t>(a)];
    }
    for (int a = 0; a < ndim; ++a)
        if (!finite_nonneg(ww[a])) return FP_EPARAM;
    if (!beta.empty()) {
        double n = 1.0;
        for (int a = 0; a < ndim; ++a) n *= static_cast<double>(shape[a]);
        if (!(n < 2147483647.0)) return FP_ESHAPE;  // 32-bit component labels
        // The weights at the last entry along each axis belong to no edge.
        const Geom g(ndim, shape);
        for (int a = 0; a < ndim; ++a)
            for (int64_t i = 0; i < g.N; ++i) {
                double &b = beta[static_cast<size_t>(a * g.N + i)];
                if (!finite_nonneg(b)) return FP_EPARAM;
                if (!g.has_next(i, a)) b = 0.0;
            }
    }
    fp_op *t = nullptr;
    if (fp_status s = make_tv1d(Vec{1.0}, FP_TV1D_AUTO, &t)) return s;
    std::unique_ptr<fp_op> tv(t);
    *out = new TVAniso(ndim, ww, std::move(tv), std::move(beta), shape);
    return FP_OK;
}

}  // namespace fp
