"""Nonconvex pointwise maps (l0, lq, SCAD, MCP, log): global minimisers on a
dense grid with refinement, tie rules and counts exact at thresholds, the
closed forms for q = 1/2 and 2/3, the step conditions of SCAD and MCP, their
per-entry weights, and errors (the 0.2 gate in ROADMAP.md). Derivatives, threads and strides run in
test_operators.py through CASES."""

import numpy as np
import pytest

import fastprox as fp

import reference as ref

MAPS = {
    "l0": (lambda: fp.L0(0.7), lambda z: 0.7 * (z != 0)),
    "lq_half": (lambda: fp.Lq(0.6, 0.5), lambda z: 0.6 * np.abs(z) ** 0.5),
    "lq_two_thirds": (lambda: fp.Lq(0.6, 2 / 3), lambda z: 0.6 * np.abs(z) ** (2 / 3)),
    "lq_0.2": (lambda: fp.Lq(0.6, 0.2), lambda z: 0.6 * np.abs(z) ** 0.2),
    "lq_0.95": (lambda: fp.Lq(0.6, 0.95), lambda z: 0.6 * np.abs(z) ** 0.95),
    "scad": (lambda: fp.SCAD(0.8, 3.7), ref.scad_psi(0.8, 3.7)),
    "mcp": (lambda: fp.MCP(0.8, 3.0), ref.mcp_psi(0.8, 3.0)),
    "log_nonconvex": (lambda: fp.LogPenalty(1.0, 0.3), lambda z: np.log1p(np.abs(z) / 0.3)),
    "log_convex": (lambda: fp.LogPenalty(0.05, 0.5), lambda z: 0.05 * np.log1p(np.abs(z) / 0.5)),
}


def threshold(op, gamma, hi=20.0, tie="nonzero"):
    """Smallest positive double where the map is nonzero with this tie rule."""
    lo = 0.0
    while np.nextafter(lo, hi) < hi:
        mid = 0.5 * (lo + hi)
        if op.prox(np.array([mid]), gamma, tie=tie)[0] == 0.0:
            lo = mid
        else:
            hi = mid
    return hi


@pytest.mark.parametrize("name", sorted(MAPS))
@pytest.mark.parametrize("gamma", [0.3, 1.0, 2.0])
def test_global_minimiser_on_a_refined_grid(name, gamma):
    make, psi = MAPS[name]
    op = make()
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(scale=2.0, size=60), [0.0, 1e-9, -1e-300, 25.0]])
    t = threshold(op, gamma)
    x = np.concatenate([x, [t, np.nextafter(t, 0), -t, 1.0001 * t, 0.9999 * t]])  # around the jump
    z = op.prox(x, gamma)
    zg = ref.grid_prox(x, gamma, psi)
    fz = ref.nonconvex_objective(z, x, gamma, psi)
    fg = ref.nonconvex_objective(zg, x, gamma, psi)
    assert np.all(fz <= fg + 1e-13 * (1 + x ** 2))
    # Away from the jump the minimiser is unique and both agree; at a tie the
    # grid may pick the other minimiser.
    far = np.abs(np.abs(x) - t) > 1e-6 * t
    assert np.all(np.abs(z - zg)[far] <= 1e-7 * (1 + np.abs(x[far])))
    assert np.all(np.sign(z) * np.sign(x) >= 0) and np.all(np.abs(z) <= np.abs(x) + 1e-15)


@pytest.mark.parametrize("name", ["l0", "lq_half", "lq_two_thirds", "lq_0.2"])
def test_ties_exact_at_thresholds(name):
    op = MAPS[name][0]()
    gamma = 0.9
    t = threshold(op, gamma)
    below = np.nextafter(t, 0)
    x = np.array([below, t, -t, 2 * t])
    zn, cn = op.prox(x, gamma, keep=True, tie="nonzero")
    zz, cz = op.prox(x, gamma, keep=True, tie="zero")
    assert zn[0] == zz[0] == 0.0 and zn[3] == zz[3] != 0.0
    if cn.info.ties:  # the threshold is representable: t sits on the tie
        assert cn.info.ties == cz.info.ties == 2
        assert zn[1] != 0.0 and zz[1] == 0.0 and zn[2] == -zn[1] and zz[2] == 0.0
    else:  # it falls between doubles: no tie, both rules agree
        assert cz.info.ties == 0 and np.array_equal(zn, zz)
    if name == "l0":  # sqrt(2 gamma lam) is exact: always a tie, z = x there
        assert t == np.sqrt(2 * gamma * 0.7) and cn.info.ties == 2 and zn[1] == t
    # Derivatives follow the branch the rule picked.
    jn = op.jvp(cn, np.ones(4))
    jz = op.jvp(cz, np.ones(4))
    if cn.info.ties:
        assert jn[1] > 0 and jz[1] == 0
    # A map without ties never reports one.
    _, c = fp.SCAD(0.8, 3.7).prox(x, 1.0, keep=True)
    assert c.info.ties == 0


def test_closed_forms_match_newton():
    # q = 1/2 and 2/3 use closed forms; a q one ulp away takes the Newton path.
    x = np.random.default_rng(4).normal(scale=3.0, size=2000)
    for q in (0.5, 2 / 3):
        z = fp.lq(x, 0.7, q, 1.3)
        zn = fp.lq(x, 0.7, np.nextafter(q, 1.0), 1.3)
        on = (z != 0) & (zn != 0)
        assert on.sum() > 500
        np.testing.assert_allclose(z[on], zn[on], rtol=1e-12, atol=0)


def test_lq_near_threshold():
    # Just above tau the root is far below x and h's rounding floor exceeds
    # Newton's relative stopping test; the iterates stop at that floor.
    rng = np.random.default_rng(7)
    lam, gamma = 0.7, 1.3
    lt = lam * gamma
    eps = np.finfo(float).eps
    for q in (0.3, 0.9, 0.99, 0.999):
        beta = (2 * lt * (1 - q)) ** (1 / (2 - q))
        tau = beta + lt * q * beta ** (q - 1)
        a = tau * (1 + 10.0 ** rng.uniform(-12, -3, 4000))
        x = np.where(rng.random(a.size) < 0.5, -a, a)
        z = fp.lq(x, lam, q, gamma)
        assert np.all(np.sign(z) == np.sign(x))
        y = np.abs(z)
        assert np.all(y >= beta)
        h = y + lt * q * y ** (q - 1) - a
        assert np.all(np.abs(h) <= 8 * eps * a), (q, np.abs(h / a).max() / eps)


def test_step_conditions_and_known_values():
    x = np.array([-3.0, -1.0, -0.2, 0.0, 0.5, 1.2, 4.0])
    # Fan and Li's rule with gamma = 1 (a = 3.7, lambda = 1).
    lam, a = 1.0, 3.7
    expect = np.where(np.abs(x) <= 2 * lam, np.sign(x) * np.maximum(np.abs(x) - lam, 0),
                      np.where(np.abs(x) <= a * lam, ((a - 1) * x - np.sign(x) * a * lam) / (a - 2), x))
    np.testing.assert_allclose(fp.scad(x, lam, a, 1.0), expect, rtol=1e-15, atol=1e-15)
    # Zhang's firm rule with gamma = 1 (b = 3, lambda = 1).
    b = 3.0
    expect = np.where(np.abs(x) <= lam, 0.0,
                      np.where(np.abs(x) <= b * lam, np.sign(x) * (np.abs(x) - lam) / (1 - 1 / b), x))
    np.testing.assert_allclose(fp.mcp(x, lam, b, 1.0), expect, rtol=1e-15, atol=1e-15)
    with pytest.raises(ValueError):
        fp.scad(x, 1.0, 3.7, 2.7)  # needs a > 1 + gamma
    with pytest.raises(ValueError):
        fp.mcp(x, 1.0, 3.0, 3.0)  # needs b > gamma
    with pytest.raises(ValueError):
        fp.SCAD(1.0, 3.7).prox_conj(x, 1.0 / 2.7)  # the kernel's step is 1/sigma
    # l0 keeps x above sqrt(2 gamma lam) = 1, and on it with the default tie
    # rule (x = -1 sits on the tie); gamma = 0 is the identity for all.
    np.testing.assert_array_equal(fp.hard_threshold(x, 0.5, 1.0), np.where(np.abs(x) >= 1.0, x, 0.0))
    np.testing.assert_array_equal(fp.hard_threshold(x, 0.5, 1.0, tie="zero"),
                                  np.where(np.abs(x) > 1.0, x, 0.0))
    for f in (lambda v: fp.lq(v, 1.0, 0.5, 0.0), lambda v: fp.prox_log(v, 1.0, 0.1, 0.0),
              lambda v: fp.hard_threshold(v, 1.0, 0.0)):
        np.testing.assert_array_equal(f(x), x)


def test_weights_and_errors():
    x = np.linspace(-3, 3, 7)
    w = np.array([0.0, 1.0, 2.0, 1.0, 0.5, 1.0, 0.0])
    z = fp.lq(x, 0.6, 0.5, 1.0, weights=w)
    assert z[0] == x[0] and z[-1] == x[-1]  # zero weight: identity
    np.testing.assert_allclose(z[1], fp.lq(x[1:2], 0.6, 0.5, 1.0)[0])
    for bad in (lambda: fp.Lq(1.0, 0.0), lambda: fp.Lq(1.0, 1.0), lambda: fp.SCAD(1.0, 1.0),
                lambda: fp.MCP(1.0, 0.0), lambda: fp.LogPenalty(1.0, 0.0), lambda: fp.L0(-1.0)):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(ValueError):
        fp.lq(x, tie="maybe")
    v = np.array([1.0, np.nan, 3.0])
    for f in (fp.hard_threshold, fp.lq, fp.scad, fp.mcp, fp.prox_log):
        r = f(v)
        assert np.isnan(r[1]) and not np.isnan(r[[0, 2]]).any()


@pytest.mark.parametrize("kind", ["scad", "mcp"])
def test_weighted_scad_mcp(kind):
    """sum_i w_i phi(z_i): entry i is the unweighted map at the step gamma w_i
    (bit for bit), MCP also satisfies w MCP(lam, b) = MCP(w lam, b / w), a
    zero weight is the identity, the step condition uses max(w), and theta
    gains the weights only when they are given."""
    cls, f, p = (fp.SCAD, fp.scad, 3.7) if kind == "scad" else (fp.MCP, fp.mcp, 3.0)
    rng = np.random.default_rng(9)
    x = rng.normal(scale=2.0, size=(4, 12))
    w = rng.uniform(0.2, 1.6, 12)
    w[3] = 0.0
    gamma, lam = 0.9, 0.6
    z = f(x, lam, p, gamma, weights=w)
    for j in range(12):
        np.testing.assert_array_equal(z[:, j], f(x[:, j], lam, p, gamma * w[j]))
    assert np.array_equal(z[:, 3], x[:, 3])
    np.testing.assert_array_equal(f(x, lam, p, 0.0), x)  # gamma = 0 too
    if kind == "mcp":
        for j in np.flatnonzero(w):
            np.testing.assert_allclose(z[:, j], f(x[:, j], w[j] * lam, p / w[j], gamma), rtol=1e-14,
                                       atol=1e-15)
    # Along another axis, and a scalar weight.
    np.testing.assert_array_equal(f(x.T, lam, p, gamma, weights=w, axis=0), z.T)
    np.testing.assert_array_equal(f(x, lam, p, gamma, weights=0.5), f(x, lam, p, 0.5 * gamma))
    # The step condition: a > 1 + gamma max(w), b > gamma max(w).
    gmax = ((p - 1.0) if kind == "scad" else p) / w.max()
    f(x, lam, p, 0.999 * gmax, weights=w)
    with pytest.raises(ValueError):
        f(x, lam, p, 1.001 * gmax, weights=w)
    # theta: (lam, a or b) unweighted, plus the weights when given.
    op = cls(lam, p)
    _, ctx = op.prox(x, gamma, keep=True)
    _, grads = op.vjp(ctx, np.ones_like(x))
    assert not hasattr(grads, "weights")
    op = cls(lam, p, w)
    _, ctx = op.prox(x, gamma, keep=True)
    _, grads = op.vjp(ctx, np.ones_like(x))
    assert grads.weights.shape == (12,)
    h = 1e-7
    for j in (0, 5):
        wp, wm = w.copy(), w.copy()
        wp[j] += h
        wm[j] -= h
        fd = (f(x, lam, p, gamma, weights=wp).sum() - f(x, lam, p, gamma, weights=wm).sum()) / (2 * h)
        assert grads.weights[j] == pytest.approx(fd, rel=1e-6, abs=1e-9)
    # At w_j = 0 the map is the identity, but raising the weight shrinks the
    # entry: the derivative is the one-sided one from w_j >= 0.
    wp = w.copy()
    wp[3] = h
    fd = (f(x, lam, p, gamma, weights=wp).sum() - z.sum()) / h
    assert grads.weights[3] != 0.0 and grads.weights[3] == pytest.approx(fd, rel=1e-5)
    for bad in (lambda: cls(lam, p, -w), lambda: cls(lam, p, [1.0, np.inf])):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(ValueError):
        f(x, lam, p, gamma, weights=w[:5])


def test_lq_lam_gradient():
    x = np.random.default_rng(8).normal(scale=2.0, size=40)
    op = fp.Lq(0.4, 0.5)
    _, ctx = op.prox(x, 1.0, keep=True)
    _, grads = op.vjp(ctx, np.ones_like(x))
    h = 1e-7
    fd = (fp.lq(x, 0.4 + h, 0.5).sum() - fp.lq(x, 0.4 - h, 0.5).sum()) / (2 * h)
    assert grads.lam == pytest.approx(fd, rel=1e-6)


def _log_root_exact(a, lam, eps):
    """The positive root of z^2 + (eps - a) z + (lam - a eps) = 0 in 80 digits."""
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    a, lam, eps = Decimal(a), Decimal(lam), Decimal(eps)
    D = (a + eps) ** 2 - 4 * lam
    if D < 0:
        return 0.0
    r = ((a - eps) + D.sqrt()) / 2
    return float(r) if r > 0 else 0.0


def test_log_root_accuracy():
    """The root without cancellation for |x| < eps and without (|x| + eps)^2
    overflowing (audit K3)."""
    for lam, eps, x in [(1e-20, 1, 3e-20), (1e-14, 1, 1.1e-14), (1e-10, 1, 1e-9), (1e-6, 1e3, 2e-9)]:
        z = fp.LogPenalty(lam, eps).prox(np.array([x]))[0]
        assert z == pytest.approx(_log_root_exact(x, lam, eps), rel=4 * 2.0 ** -52)
    # The convex regime lam = rho eps^2 across scales; the map is the root
    # beyond the breakpoint lam / eps.
    for eps in (1e-150, 1e-50, 1.0, 1e50, 1e140):
        for rho in (1e-12, 0.5, 1.0):
            lam = rho * eps * eps
            for ratio in (1e-6, 0.5, 2.0, 1e6):
                x = ratio * eps
                if x <= lam / eps * (1 + 1e-12):
                    continue
                z = fp.LogPenalty(lam, eps).prox(np.array([x]))[0]
                assert z == pytest.approx(_log_root_exact(x, lam, eps), rel=4 * 2.0 ** -52), (eps, rho, ratio)
    np.testing.assert_allclose(fp.LogPenalty(1, 1).prox(np.array([1e200, 1e154, 1e155])), [1e200, 1e154, 1e155],
                               rtol=2.0 ** -52)


def test_log_derivative_at_tiny_eps():
    # lam / u^2 lost its digits with u = eps + r ~ 1e-159, u^2 subnormal (audit K3).
    op = fp.LogPenalty(1e-320, 1e-160)
    x = np.array([1e-159])
    _, ctx = op.prox(x, keep=True)
    h = 1e-165  # 1e-6 relative: the spacing of z near 1e-159 is ~1e-175
    fd = (op.prox(x + h) - op.prox(x - h)) / (2 * h)
    np.testing.assert_allclose(op.jvp(ctx, np.ones(1)), fd, rtol=1e-6)


# ---------------------------------------------------------------- extreme parameters (math audit)

def _fr(v):
    from fractions import Fraction
    return Fraction(float(v))


@pytest.mark.parametrize("p", [3.5, 10.0, 1e10, 1e300, 1e308])
@pytest.mark.parametrize("gamma,lam,x", [(1.0, 1.0, 3.0), (0.5, 2.0, 3.5), (0.25, 1e-3, 2e-3)])
def test_scad_mcp_far_concavity(p, gamma, lam, x):
    """SCAD's and MCP's middle pieces multiplied x by a or b before dividing:
    at a = b = 1e308 both returned inf where (2a - 3) / (a - 2) and
    2b / (b - 1) round to 2, with the gap 0, and so did their group forms
    (math audit M6). Against the formulas in exact rational arithmetic, with
    the derivatives in x, gamma, lambda and a or b."""
    g, l, X, P = _fr(gamma), _fr(lam), _fr(x), _fr(p)
    D = P - 1 - g  # SCAD, on (1 + gamma) lambda < x <= a lambda
    assert (1 + g) * l < X <= P * l
    z = ((P - 1) * X - g * P * l) / D
    scad = {"z": z, "j": (P - 1) / D, "gamma": (z - P * l) / D, "lam": -g * P / D,
            "a": -g * (X - (1 + g) * l) / D**2}
    D = P - g  # MCP, on gamma lambda < x <= b lambda
    z = P * (X - g * l) / D
    mcp = {"z": z, "j": P / D, "gamma": (z - P * l) / D, "lam": -g * P / D, "b": -g * (X - g * l) / D**2}
    for op, ref_, name in ((fp.SCAD(lam, p), scad, "a"), (fp.MCP(lam, p), mcp, "b")):
        z, ctx = op.prox(np.array([x]), gamma, keep=True)
        gx, grads = op.vjp(ctx, np.array([1.0]))
        np.testing.assert_allclose(z, [float(ref_["z"])], rtol=4e-16)
        np.testing.assert_allclose(gx, [float(ref_["j"])], rtol=4e-16)
        assert grads.gamma == pytest.approx(float(ref_["gamma"]), rel=1e-14, abs=1e-300)
        assert grads.lam == pytest.approx(float(ref_["lam"]), rel=1e-14, abs=1e-300)
        assert getattr(grads, name) == pytest.approx(float(ref_[name]), rel=1e-14, abs=1e-300)
    for op, ref_ in ((fp.GroupSCAD(lam, p), scad), (fp.GroupMCP(lam, p), mcp)):
        np.testing.assert_allclose(op.prox(np.array([x]), gamma), [float(ref_["z"])], rtol=4e-16)


@pytest.mark.parametrize("gamma,lam,a", [(32.501960784313724, 32.501960784313724, 33.501960784315543),
                                         (1.0, 1.0, 2.0 + 1e-9), (0.5, 2.0, 1.5 + 1e-12),
                                         (1.0, 1.0, float(np.nextafter(2.0, 3.0)))])
@pytest.mark.parametrize("t", [0.3, 0.999, 1.0])
def test_scad_near_degenerate_concavity(gamma, lam, a, t):
    """SCAD's linear piece as x + gamma (x / D - lambda a / D), D = a - 1 - gamma,
    cancelled two terms of size x / D, the second computed with relative
    error eps a / D: at D = 1.8e-12 it returned -1.8e12 for x = -1089 (the
    2026-11-04 nightly fuzz), and at D = 1e-9 it returned 2 for x = 1.3. Now
    within eps x j of the exact rational answer (j = (a - 1) / D, the map's
    conditioning), with j itself to rounding, for SCAD and group SCAD."""
    g, l, A = _fr(gamma), _fr(lam), _fr(a)
    D = A - 1 - g
    x = float((1 + g) * l + _fr(t) * D * l)
    if not (1 + gamma) * lam < x <= a * lam:
        pytest.skip("x rounded off the linear piece")
    X = _fr(x)
    z_ref, j_ref = float(((A - 1) * X - g * A * l) / D), float((A - 1) / D)
    tol = 4 * np.finfo(float).eps * x * j_ref
    op = fp.SCAD(lam, a)
    z, ctx = op.prox(np.array([-x, x]), gamma, keep=True)
    np.testing.assert_allclose(z, [-z_ref, z_ref], rtol=0, atol=tol)
    assert 0 < z[1] <= x
    gx, grads = op.vjp(ctx, np.array([0.0, 1.0]))
    np.testing.assert_allclose(gx, [0.0, j_ref], rtol=4e-16)
    assert grads.lam == pytest.approx(float(-g * A / D), rel=1e-14)
    np.testing.assert_allclose(fp.GroupSCAD(lam, a).prox(np.array([x]), gamma), [z_ref], rtol=0, atol=tol)


@pytest.mark.parametrize("k,j", [(1010, 20), (600, -300), (-1000, -23), (-600, 300), (0, 0)])
def test_reciprocal_scaling(k, j):
    """prox(x; gamma 2^k, lambda 2^j, w 2^-(k+j)) is prox(x; gamma, lambda, w):
    the scaled penalty gamma lambda w is the same. Formed as (gamma lambda) w,
    its first product overflowed (k + j = 1030) or became subnormal (-1023):
    l0 at gamma = 1e308, lambda = 1e-308 zeroed an entry whose minimiser is
    itself (math audit M3). The products are now rounded as written from the
    mantissas, so the results are identical, ties included. The weights have
    short mantissas, so that w 2^-(k+j) is exact even where subnormal."""
    rng = np.random.default_rng(k + 2000)
    w = rng.integers(2, 8, 40) / 4.0  # 0.5 to 1.75
    x = rng.normal(scale=2.0, size=40)
    gamma, lam = 0.7, 0.9
    tg, tl, tw = 2.0**k, 2.0**j, 2.0 ** -(k + j)
    for build in (lambda l, v: fp.L0(l, v), lambda l, v: fp.Lq(l, 0.5, v), lambda l, v: fp.Lq(l, 2.0 / 3.0, v),
                  lambda l, v: fp.Lq(l, 0.3, v), lambda l, v: fp.Lq(l, 0.8, v)):
        base, scaled = build(lam, w), build(lam * tl, w * tw)
        z1, c1 = base.prox(x, gamma, keep=True)
        zt, ct = scaled.prox(x, gamma * tg, keep=True)
        np.testing.assert_array_equal(zt, z1)
        assert ct.info.ties == c1.info.ties
        np.testing.assert_array_equal(scaled.vjp(ct, np.ones(40))[0], base.vjp(c1, np.ones(40))[0])
    # The log penalty forms gamma lambda only.
    if abs(k) <= 1000:
        z1 = fp.LogPenalty(lam, 0.5).prox(x, gamma)
        np.testing.assert_array_equal(fp.LogPenalty(lam / tg, 0.5).prox(x, gamma * tg), z1)
    # The audit's case, and its l0 threshold sqrt(2) against the objective:
    # F(0) = 2 > F(2) = 1 (gamma lambda = 1).
    np.testing.assert_array_equal(fp.L0(1e-308).prox(np.array([2.0, 1.4, -1.5]), 1e308), [2.0, 0.0, -1.5])


def test_l0_threshold_below_the_normal_range():
    """sqrt(2 gamma lambda w) = 1.4e-160 has gamma lambda w = 1e-320,
    subnormal: the threshold is taken from the mantissas, not from that
    rounded product."""
    t = np.sqrt(2.0) * 1e-160
    x = np.array([1.0001 * t, 0.9999 * t])
    np.testing.assert_array_equal(fp.L0(1e-160).prox(x, 1e-160), [x[0], 0.0])


def test_shrinkage_at_any_scale():
    """Every penalty here is even and nondecreasing in |z|, so its prox keeps
    |z_i| <= |x_i| with x's sign. The log penalty's root rounded an ulp above
    |x| where lambda << |x| eps (fuzz, 2026-10-25: x = 8.2e-60 came back
    8.2e-60 (1 + 2^-52)); it is now taken as at most |x|."""
    rng = np.random.default_rng(5)
    for _ in range(400):
        eps, lam, gamma = 10.0 ** rng.uniform(-300, 300), 10.0 ** rng.uniform(-300, 300), 10.0 ** rng.uniform(-5, 5)
        if gamma * lam > 2.0**950:
            continue
        x = 10.0 ** rng.uniform(-300, 300, 60) * rng.choice([-1.0, 1.0], 60)
        z = fp.LogPenalty(lam, eps).prox(x, gamma)
        assert np.all(np.abs(z) <= np.abs(x)) and np.all(np.sign(z) * np.sign(x) >= 0)
    # The fuzz case's regime: lambda gamma / eps far below |x|.
    x = 8.1655919073597091e-60 * (1 + np.arange(200) / 7)
    for eps in (1e-40, 1e-20, 1.0, 1e20, 1e200):
        for lam in (1e-200, 1e-150, 1e-120):
            z = fp.LogPenalty(lam, eps).prox(x, 3.578125)
            assert np.all(z <= x)


@pytest.mark.parametrize("make", [lambda lam, p, w: fp.MCP(lam, p, w), lambda lam, p, w: fp.SCAD(lam, 1.0 + p, w)])
def test_linear_piece_at_most_x(make):
    """SCAD's and MCP's linear piece is at most |x| where it applies, but
    rounded an ulp above near its end (MCP at x = -2.98828125, gamma =
    1.296875; fuzz, 2026-10-25). Since 1.0.1 it is taken as at most |x|."""
    rng = np.random.default_rng(8)
    for _ in range(300):
        lam, gamma = 10.0 ** rng.uniform(-3, 3), rng.uniform(0.1, 2.0)
        p = gamma * rng.uniform(1.01, 3.0)
        w = rng.uniform(0.0, 1.0, 64)
        op = make(lam, p, w)
        hi = (1.0 + p) * lam  # past the end of either linear piece
        x = rng.uniform(0.0, hi, 64) * rng.choice([-1.0, 1.0], 64)
        x[:8] = np.nextafter(p * lam, 0) * np.sign(x[:8] + 0.5)  # MCP's end, b lambda
        z = op.prox(x, gamma)
        assert np.all(np.abs(z) <= np.abs(x)) and np.all(np.sign(z) * np.sign(x) >= 0)


def test_log_penalty_has_no_tie_when_convex():
    """For lam <= eps^2 the objective is convex: one minimiser and no tie,
    though the two objective values round equal just above the threshold
    lam / eps (audit of 2026-12-06)."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        eps = 10 ** rng.uniform(-3, 3)
        lam = eps * eps * rng.uniform(0.01, 1.0)
        x = np.nextafter(lam / eps, np.inf) * (1 + 2.2e-16 * np.arange(1, 6))
        op = fp.LogPenalty(lam, eps)
        zn, cn = op.prox(x, keep=True)
        zz, cz = op.prox(x, keep=True, tie="zero")
        assert cn.info.ties == cz.info.ties == 0
        np.testing.assert_array_equal(zn, zz)
