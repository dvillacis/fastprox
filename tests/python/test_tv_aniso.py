"""Anisotropic TV of 2D and 3D images (fp.TVAniso, fp.tv_aniso): certified
gaps recomputed independently, determinism, batching and strides, derivatives,
warm starts and errors. Agreement with CVXPY is in test_fixtures.py."""

import hashlib

import numpy as np
import pytest

import fastprox as fp

SHAPES = [((24, 31), 2), ((3, 17, 20), 2), ((9, 10, 11), 3), ((2, 6, 7, 8), 3)]


def image(shape, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.3 * rng.normal(size=shape)
    return x + (np.indices(shape)[-1] // 5 % 2)


def diffs(z, axis):
    return np.diff(z, axis=axis)


def certificate(x, z, dual, gamma, w, k):
    """Independent gap P(z) - D(q) per image, and the dual's infeasibility:
    q_a must be D_a^T p_a with |p_a| <= gamma w_a (running sums along the axis
    stay within the radius and end at 0)."""
    w = np.broadcast_to(np.asarray(w, float), (k,))
    axes = range(x.ndim - k, x.ndim)
    feas = 0.0
    P = 0.5 * ((z - x) ** 2)
    s = dual.sum(axis=0)
    D = x * s - 0.5 * s * s
    img = tuple(axes)
    P = P.sum(axis=img)
    D = D.sum(axis=img)
    for a, ax in enumerate(axes):
        lam = gamma * w[a]
        P = P + lam * np.abs(diffs(z, ax)).sum(axis=img)
        p = np.cumsum(dual[a], axis=ax)
        inner = np.take(p, range(p.shape[ax] - 1), axis=ax)
        last = np.take(p, [p.shape[ax] - 1], axis=ax)
        feas = max(feas, (np.abs(inner) - lam).max(initial=0.0), np.abs(last).max())
    return P - D, feas


@pytest.mark.parametrize("shape,k", SHAPES)
@pytest.mark.parametrize("gamma", [0.1, 0.7])
def test_certified_gap(shape, k, gamma):
    x = image(shape)
    w = np.linspace(0.5, 1.5, k)
    z, info = fp.tv_aniso(x, gamma, weights=w, ndim=k, tol=1e-10, max_iter=100000)
    assert info.converged and info.dual.shape == (k, *shape)
    gap, feas = certificate(x, z, info.dual, gamma, w, k)
    half = 0.5 * (x.reshape(-1, *shape[-k:]) ** 2).reshape(gap.shape + (-1,)).sum(axis=-1) \
        if gap.ndim else 0.5 * (x ** 2).sum()
    assert feas <= 1e-12 * (1 + np.abs(x).max())
    assert np.all(gap <= 1e-10 * half * (1 + 1e-6) + 1e-13 * half)
    assert np.all(gap >= -1e-12 * half)
    assert info.gap <= 1e-10 * 0.5 * (x ** 2).sum()


@pytest.mark.parametrize("shape,k", SHAPES)
def test_threads_bitwise_and_batching(shape, k):
    x = image(shape, 1)
    op = fp.TVAniso(k, 1.3)
    outs = [op.prox(x, 0.4, threads=t, tol=1e-9) for t in (1, 2, 8)]
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    if len(shape) > k:
        for b in range(shape[0]):
            assert np.array_equal(op.prox(x[b], 0.4, tol=1e-9), outs[0][b])


def test_strided_and_float32():
    op = fp.TVAniso(2)
    big = image((40, 100), 2)
    view = big[:, ::2]
    assert np.array_equal(op.prox(view, 0.5), op.prox(np.ascontiguousarray(view), 0.5))
    rev = big[::-1, ::-3]
    assert np.array_equal(op.prox(rev, 0.5), op.prox(np.ascontiguousarray(rev), 0.5))
    z64 = op.prox(view, 0.5, tol=1e-10)
    z32 = op.prox(view.astype(np.float32), 0.5, tol=1e-8)
    assert z32.dtype == np.float32
    assert np.abs(z32 - z64).max() <= 1e-4 * (1 + np.abs(view).max())


def test_special_cases():
    x = image((7, 30), 3)
    z, info = fp.tv_aniso(x, 0.6, weights=[0.0, 1.0])
    assert np.array_equal(z, fp.tv1d(x, 0.6)) and info.gap == 0 and info.iters == 0
    assert np.array_equal(fp.tv_aniso(x, 0.0)[0], x)
    xb = image((3, 10, 12), 4)
    xb[1, 4, 5] = np.nan
    zb, _ = fp.tv_aniso(xb, 0.5)
    assert np.isnan(zb[1]).all() and not np.isnan(zb[[0, 2]]).any()
    xb[1, 4, 5] = np.inf
    with pytest.raises(ValueError):
        fp.tv_aniso(xb, 0.5)


@pytest.mark.parametrize("shape,k,w", [((20, 24, 40), 3, 0.8), ((96, 120), 2, 0.8), ((37, 21, 30), 3, 0.8),
                                       ((131, 77), 2, 0.8), ((37, 21, 30), 3, [0.0, 0.8, 0.8])])
def test_tight_solves_threads_and_warm(shape, k, w):
    """Tight solves on images large enough that the passes and the polish
    split over threads (and its slabs along axis 0 over several, uneven or
    with no axis-0 edges): the same bits for any thread count, an
    independent certificate, and a warm start from the dual returned stops
    at once."""
    x = image(shape, 10)
    op = fp.TVAniso(k, w)
    runs = [op.solve(x, 0.3, tol=1e-12, max_iter=100000, threads=t) for t in (1, 3, 8)]
    z, info = runs[0]
    assert info.converged
    for zt, it in runs[1:]:
        assert np.array_equal(z, zt) and np.array_equal(info.dual, it.dual) and it.iters == info.iters
    gap, feas = certificate(x, z, info.dual, 0.3, w, k)
    half = 0.5 * (x ** 2).sum()
    assert feas <= 1e-12 * (1 + np.abs(x).max())
    assert -1e-12 * half <= gap <= 1e-12 * half * (1 + 1e-6)
    z2, info2 = op.solve(x, 0.3, tol=1e-12, warm_start=info.dual)
    assert info2.iters == 0 and np.array_equal(z, z2)


@pytest.mark.parametrize("gamma", [0.1, 0.5])
def test_loose_tolerances(gamma):
    """In 2D the gap is checked on the second block step of an iteration,
    which costs one sweep, at iterations 1 and 2 and then when its rate
    predicts the target: loose solves stop before the 4th iteration (the
    first check before), certified like tight ones. The z returned is
    rebuilt from the dual returned, so a warm start from it stops at once
    with the same bits."""
    x = image((64, 80), 5)
    half = 0.5 * (x ** 2).sum()
    iters = []
    for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        z, info = fp.tv_aniso(x, gamma, tol=tol, max_iter=1000)
        assert info.converged
        gap, feas = certificate(x, z, info.dual, gamma, 1.0, 2)
        assert feas <= 1e-12 * (1 + np.abs(x).max())
        assert -1e-12 * half <= gap <= tol * half * (1 + 1e-6)
        z2, info2 = fp.tv_aniso(x, gamma, tol=tol, warm_start=info.dual)
        assert info2.iters == 0 and np.array_equal(z, z2)
        iters.append(info.iters)
    assert iters[0] < 4 and iters == sorted(iters)


def disk_and_band(n, seed):
    """A disk and a band plus noise 0.1, the images of bench/compare_deepinv.py."""
    rng = np.random.default_rng(seed)
    a, b = np.mgrid[0:n, 0:n] / n
    return (((a - 0.5) ** 2 + (b - 0.45) ** 2 < 0.08) + 0.5 * (b > 0.7)) + 0.1 * rng.normal(size=(n, n))


@pytest.mark.parametrize("n,gamma", [(40, 0.05), (32, 0.1)])
def test_derivatives_at_loose_tolerances(n, gamma):
    """The regions of the derivative are those of the polish, read off the
    dual (edges strictly inside their bound), so once the polish has found
    them a loose solve has the exact derivative."""
    x = disk_and_band(n, 0)
    c = np.random.default_rng(9).normal(size=x.shape)
    op = fp.TVAniso(2)
    _, ctx = op.prox(x, gamma, keep=True, tol=1e-15, max_iter=10 ** 7)
    gref, rref = op.vjp(ctx, c)
    for tol in (1e-6, 1e-8):
        _, cx = op.prox(x, gamma, keep=True, tol=tol, max_iter=10 ** 6)
        g, r = op.vjp(cx, c)
        np.testing.assert_allclose(g, gref, rtol=0, atol=1e-12)
        assert r.gamma == pytest.approx(rref.gamma, rel=1e-12)

def _fd_case(shape, k, conj, seed):
    rng = np.random.default_rng(seed)
    x = image(shape, seed)
    w = rng.uniform(0.5, 1.5, k)
    return x, w, rng


@pytest.mark.parametrize("shape,k", SHAPES)
@pytest.mark.parametrize("conj", [False, True])
def test_derivatives(shape, k, conj):
    x, w, rng = _fd_case(shape, k, conj, 5)
    step = 2.0 if conj else 0.4
    op = fp.TVAniso(k, w)
    run = (lambda o, v, s, **kw: o.prox_conj(v, s, **kw)) if conj else \
        (lambda o, v, s, **kw: o.prox(v, s, **kw))
    z, ctx = run(op, x, step, keep=True, tol=1e-14, max_iter=200000)
    dx, dw, dg = rng.normal(size=shape), rng.normal(size=k), 0.3
    g = rng.normal(size=shape)
    jv = op.jvp(ctx, dx, dg, dw)
    gx, grads = op.vjp(ctx, g)
    lhs = float((g * jv).sum())
    rhs = float((gx * dx).sum() + grads.gamma * dg + grads.weights @ dw)
    assert abs(lhs - rhs) <= 1e-10 * (1 + abs(lhs))
    h = 1e-6
    zp = run(fp.TVAniso(k, w + h * dw), x + h * dx, step + h * dg, tol=1e-14, max_iter=200000)
    zm = run(fp.TVAniso(k, w - h * dw), x - h * dx, step - h * dg, tol=1e-14, max_iter=200000)
    fd = (zp - zm) / (2 * h)
    assert np.abs(fd - jv).max() <= 1e-6 * max(1.0, np.abs(fd).max())


@pytest.mark.parametrize("shape,k", SHAPES[:3])
def test_firmly_nonexpansive(shape, k):
    op = fp.TVAniso(k)
    x, y = image(shape, 6), image(shape, 7)
    px, py = op.prox(x, 0.5, tol=1e-12), op.prox(y, 0.5, tol=1e-12)
    d = px - py
    assert (d * d).sum() <= (d * (x - y)).sum() + 1e-9 * (x * x).sum()


def test_warm_starts():
    op = fp.TVAniso(2)
    x = image((40, 50), 8)
    z, info = op.solve(x, 0.5, tol=1e-10)
    z2, info2 = op.solve(x, 0.5, tol=1e-10, warm_start=info.dual)
    assert info2.iters == 0 and np.array_equal(z, z2)
    x2 = x + 1e-3 * np.sin(7 * x)
    _, cold = op.solve(x2, 0.5, tol=1e-10)
    _, warm = op.solve(x2, 0.5, tol=1e-10, warm_start=info.dual)
    assert warm.iters < cold.iters
    # A context reuses its workspace; warm=True starts from its last dual.
    z3, ctx = op.prox(x, 0.5, keep=True, tol=1e-10)
    z4, ctx = op.prox(x, 0.5, keep=True, ctx=ctx, warm=True, tol=1e-10)
    assert ctx.info.iters == 0 and np.array_equal(z3, z4)
    with pytest.raises(ValueError):
        op.solve(x, 0.5, warm_start=np.zeros((3, 40, 50)))


@pytest.mark.parametrize("shape,k", [((30, 40), 2), ((10, 12, 14), 3)])
def test_infeasible_warm_start(shape, k):
    """A warm dual is made feasible before use. Unchecked, q = (x - mean(x),
    0, ...) gives z = mean(x) with gap 0, a wrong point certified at once. Random and huge duals must not break the result either, nor the NaN
    dual a NaN image leaves for the next warm call. A NaN seed entry is
    stored as 0 (since 1.0, audit A8); an infinite one is rejected."""
    x = image(shape, 11)
    op = fp.TVAniso(k)
    z0, _ = op.solve(x, 0.4, tol=1e-12, max_iter=100000)
    half = 0.5 * (x ** 2).sum()
    rng = np.random.default_rng(12)

    def check(z, info):
        assert info.converged and np.isfinite(z).all()
        gap, feas = certificate(x, z, info.dual, 0.4, 1.0, k)
        assert feas <= 1e-12 * (1 + np.abs(x).max())
        assert -1e-12 * half <= gap <= 1e-12 * half * (1 + 1e-6)
        assert np.linalg.norm(z - z0) <= 2e-6 * np.linalg.norm(x)

    bad = np.zeros((k, *shape))
    bad[0] = x - x.mean()
    for warm in (bad, 50.0 * rng.normal(size=(k, *shape))):
        z, info = op.solve(x, 0.4, tol=1e-12, max_iter=100000, warm_start=warm)
        assert info.iters > 0
        check(z, info)
    nonfinite = rng.normal(size=(k, *shape))
    nonfinite[0, 2, 3] = np.nan
    check(*op.solve(x, 0.4, tol=1e-12, max_iter=100000, warm_start=nonfinite))
    nonfinite[0, 2, 3] = np.inf
    with pytest.raises(ValueError):
        op.solve(x, 0.4, warm_start=nonfinite)
    xn = x.copy()
    xn[2, 3] = np.nan
    _, ctx = op.prox(xn, 0.4, keep=True, tol=1e-12, max_iter=100000)
    z, ctx = op.prox(x, 0.4, keep=True, ctx=ctx, warm=True, tol=1e-12, max_iter=100000)
    check(z, ctx.info)


def test_not_converged_is_reported():
    with pytest.warns(fp.ConvergenceWarning):
        z, info = fp.tv_aniso(image((40, 50), 9), 0.5, tol=1e-14, max_iter=2)
    assert not info.converged and info.iters == 2 and np.isfinite(z).all() and info.gap > 0


def test_errors():
    with pytest.raises(ValueError):
        fp.TVAniso(4)
    with pytest.raises(ValueError):
        fp.TVAniso(2, [1.0, -1.0])
    with pytest.raises(ValueError):
        fp.TVAniso(2, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        fp.TVAniso(3).prox(np.zeros((4, 5)))
    with pytest.raises(ValueError):
        fp.tv_aniso(np.zeros((4, 5)), 0.5, tol=-1.0)
    with pytest.raises(TypeError):
        fp.tv_aniso(np.zeros((4, 5), dtype=np.int64))


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("shape", [(32, 32), (4, 8, 8)])
@pytest.mark.parametrize("gamma", [1e-12, 1e-8])
def test_derivatives_at_tiny_bounds(shape, gamma):
    """Every jump of a randn image is far above 2 gamma, so J = I. The dual
    test alone read most edges as flat (errors of 0.79-0.97), its rounding
    being above lam_e; edges whose jump the gap certifies now come first.
    branch rebuilds the structure from the stored gap."""
    x = np.random.default_rng(9).standard_normal(shape)
    dx = np.random.default_rng(1).standard_normal(shape)
    op = fp.TVAniso(len(shape))
    _, ctx = op.prox(x, gamma, keep=True, tol=1e-15, max_iter=200000)
    assert _rel(op.jvp(ctx, dx), dx) <= 1e-12
    assert _rel(op.vjp(ctx, dx)[0], dx) <= 1e-12
    assert _rel(op.jvp(ctx, dx, branch=1), dx) <= 1e-12


@pytest.mark.parametrize("small", [1e-6, 1e-8])
def test_derivatives_at_tiny_edge_weights(small):
    """Half of the edge weights tiny (lam_e = 0.01 small): the jvp against
    central differences was off by 0.59-0.66."""
    x = np.random.default_rng(10).standard_normal((32, 32))
    dx = np.random.default_rng(1).standard_normal(x.shape)
    beta = np.ones((2, 32, 32))
    beta[np.random.default_rng(10).random((2, 32, 32)) < 0.5] = small
    op = fp.TVAniso(2, edge_weights=beta)
    kw = dict(tol=1e-14, max_iter=200000)
    _, ctx = op.prox(x, 0.01, keep=True, **kw)

    def fd(h):
        return (op.prox(x + h * dx, 0.01, **kw) - op.prox(x - h * dx, 0.01, **kw)) / (2 * h)

    assert _rel(fd(1e-7), fd(1e-9)) <= 1e-6
    assert _rel(op.jvp(ctx, dx), fd(1e-7)) <= 1e-6


def _bits(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()[:24]


def _test_image(n, seed):
    # The test image D(n, seed) of the audit (docs/audit-2026-10.md, section T).
    yy, xx = np.mgrid[0:n, 0:n] / n
    x = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.1) + 0.5 * (xx > 0.7)
    return x + 0.1 * np.random.default_rng(seed).standard_normal((n, n))


def _derivatives(op, ctx, rng):
    """The bits of everything read from the saved structure: jvp in x, gamma
    and the parameters, vjp, kinks and a branch."""
    dx, g = rng.standard_normal(ctx.shape), rng.standard_normal(ctx.shape)
    dz = op.jvp(ctx, dx, 0.3, rng.standard_normal(op.nparams))
    gx, gr = op.vjp(ctx, g)
    db = op.jvp(ctx, dx, branch=1, kink_tol=1e-6)
    return _bits(dz), _bits(gx, gr.gamma, gr.params), _bits(ctx.kinks(1e-6)), _bits(db)


@pytest.mark.filterwarnings("ignore::fastprox.AccuracyWarning")  # a loose solve, for speed
@pytest.mark.parametrize("shape", [(1024, 1024), (64, 64, 64)])
@pytest.mark.parametrize("weighted", [False, True])
def test_structure_threads(shape, weighted):
    """The saved structure is built in parallel (audit T8): fiber chunks for
    the edges, slabs along axis 0 for the components and the sums, with the
    components that cross slabs summed in a fixed order. Images large enough
    for every slab to be a thread's piece: the same bits for any thread
    count."""
    k = len(shape)
    x = _test_image(shape[-1], 3) if k == 2 else np.cumsum(np.random.default_rng(3).standard_normal(shape), 0)
    beta = np.random.default_rng(4).uniform(0.5, 1.5, (k, *shape)) if weighted else None
    op = fp.TVAniso(k, edge_weights=beta)
    got = []
    for t in (1, 2, 5, 15):
        _, ctx = op.prox(x, 0.1, keep=True, tol=1e-4, max_iter=10**5, threads=t)
        got.append(_derivatives(op, ctx, np.random.default_rng(5)))
    assert got[0] == got[1] == got[2] == got[3]


# Recorded with the serial structure() before audit T8; without edge
# weights the boundary sums are of +-1 and exact, so the parallel one gives
# the same bits. The solve uses only IEEE-exact operations.
DERIVATIVE_BITS = {
    "2d": ("612316e1834ef1c5d231e941", "886c2cb00afc347087d32287", "12aa41bbf2508caebe0faac4",
           "b652907b8d6998a5fcc1fe93"),
    "3d": ("f9a5d87307c5049912ed65b3", "4d224816d1d40c32c1154c61", "f6e28ad1753237d42be72be1",
           "de3d0ee9e45e10d49f808a8c"),
}


@pytest.mark.parametrize("name", ["2d", "3d"])
def test_derivative_bits(name):
    if name == "2d":
        x = _test_image(64, 0)
    else:
        x = np.cumsum(np.random.default_rng(6).standard_normal((8, 12, 10)), 1)
    op = fp.TVAniso(x.ndim)
    _, ctx = op.prox(x, 0.2, keep=True, tol=1e-9, max_iter=10**5)
    assert _derivatives(op, ctx, np.random.default_rng(7)) == DERIVATIVE_BITS[name]


# ---- flat regions at the rounding level (since 1.0.3, SCD review S3) ----------
#
# An edge with a positive bound is flat when its dual is strictly inside the
# bound or when its jump in the saved z is within the rounding allowance
# tau0 = 64 eps (max |x| + 2 sum_a max_e lam_e), graph TV's rule. Before, a
# flat edge whose (non-unique) dual saturated split its region.

# The review's counterexample: graph TV on the same grid has 12 regions, and
# the prox has one Jacobian at every sampled nearby point.
S3_X = np.array([[2, 2, 2, 2, 1, 0], [2, -1, 1, 0, 1, 0], [0, 1, 2, 1, 1, 1],
                 [1, 0, 1, 1, 1, 0], [1, 2, 0, 2, 1, 2], [2, 1, 1, 2, 0, 0]], dtype=float)
TIGHT = dict(tol=1e-20, max_iter=100000)


def _grid_edges(shape):
    """The edges (p, p + e_a) of a grid in C order, axis by axis."""
    i = np.arange(int(np.prod(shape))).reshape(shape)
    out = []
    for a in range(len(shape)):
        lo = tuple(slice(None, -1) if b == a else slice(None) for b in range(len(shape)))
        hi = tuple(slice(1, None) if b == a else slice(None) for b in range(len(shape)))
        out.append(np.c_[i[lo].ravel(), i[hi].ravel()])
    return np.concatenate(out)


def _jac(op, ctx, shape):
    n = int(np.prod(shape))
    return np.column_stack([np.ravel(op.jvp(ctx, e.reshape(shape))) for e in np.eye(n)])


def _nreg(ctx):
    return int(np.ravel(ctx.structure().nregions)[0])


@pytest.mark.filterwarnings("ignore::fastprox.ConvergenceWarning")  # tol 1e-20 is below the gap's rounding
def test_counterexample_joins_flat_regions():
    aniso, graph = fp.TVAniso(), fp.GraphTV(36, _grid_edges((6, 6)))
    za, ca = aniso.prox(S3_X, 0.3, keep=True, **TIGHT)
    zg, cg = graph.prox(S3_X.ravel(), 0.3, keep=True)
    np.testing.assert_allclose(za.ravel(), zg, atol=1e-15)
    assert _nreg(ca) == _nreg(cg) == 12
    np.testing.assert_allclose(_jac(aniso, ca, (6, 6)), _jac(graph, cg, (36,)), atol=1e-14)
    rng = np.random.default_rng(0)
    h = 1e-6
    for _ in range(10):
        d = rng.normal(size=(6, 6))
        fd = (aniso.prox(S3_X + h * d, 0.3, **TIGHT) - aniso.prox(S3_X - h * d, 0.3, **TIGHT)) / (2 * h)
        np.testing.assert_allclose(aniso.jvp(ca, d), fd, atol=1e-8)
        dg = (aniso.prox(S3_X, 0.3 + h, **TIGHT) - aniso.prox(S3_X, 0.3 - h, **TIGHT)) / (2 * h)
        np.testing.assert_allclose(aniso.jvp(ca, None, 1.0), dg, atol=1e-8)
    assert ca.deriv.exact


def _ambiguous(z, edges, scale):
    """Jumps of a solution neither at the rounding level (below 1e3 times the
    allowance) nor clearly apart: none on integer data at tol 1e-20."""
    j = np.abs(z[edges[:, 0]] - z[edges[:, 1]])
    tau0 = 64 * np.finfo(float).eps * scale
    return int(((j > tau0) & (j < 1e3 * tau0)).sum())


@pytest.mark.filterwarnings("ignore::fastprox.ConvergenceWarning")  # tol 1e-20 is below the gap's rounding
@pytest.mark.parametrize("shape,levels,count", [((6, 6), 3, 200), ((16, 16), 3, 50), ((16, 16), 8, 50),
                                                ((5, 5, 5), 3, 30), ((4, 6, 7), 4, 30)])
def test_tied_images_agree_with_graph_tv(shape, levels, count):
    """Same grid and penalties, tight solves: the same piece on every image,
    certified by the polish (deriv.exact) or not (about a third at tol 1e-20,
    whose target is below the rounding of the gap). Before 1.0.3
    the Jacobians differed on 101 of 200 tied 6 x 6 images and on 21 of 30
    5 x 5 x 5 volumes (most of them other valid pieces at kinks)."""
    rng = np.random.default_rng(len(shape) * 100 + levels)
    E = _grid_edges(shape)
    aniso, graph = fp.TVAniso(len(shape)), fp.GraphTV(int(np.prod(shape)), E)
    for _ in range(count):
        x = rng.integers(0, levels, size=shape).astype(float)
        gamma = float(rng.choice([0.1, 0.3, 0.7]))
        za, ca = aniso.prox(x, gamma, keep=True, **TIGHT)
        zg, cg = graph.prox(x.ravel(), gamma, keep=True)
        assert _ambiguous(zg, E, np.abs(x).max() + 4 * len(shape) * gamma) == 0
        d, r = rng.normal(size=shape), rng.normal(size=shape)
        np.testing.assert_allclose(aniso.jvp(ca, d, 0.7).ravel(), graph.jvp(cg, d.ravel(), 0.7), atol=1e-10)
        gxa, gra = aniso.vjp(ca, r)
        gxg, grg = graph.vjp(cg, r.ravel())
        np.testing.assert_allclose(gxa.ravel(), gxg, atol=1e-10)
        assert gra.gamma == pytest.approx(grg.gamma, abs=1e-10)
        assert _nreg(ca) == _nreg(cg)


def _pair(delta, k=2, w=None):
    """Rows (0, 1 + delta) at gamma = 1/2 along the last axis, (2 rows in
    2D): z = (1/2, 1/2 + delta) with the dual on its bound."""
    x = np.array([0.0, 1.0 + delta])
    return np.tile(x, (2, 1)) if k == 2 else np.tile(x, (2, 2, 1))


@pytest.mark.filterwarnings("ignore::fastprox.ConvergenceWarning")  # tol 1e-20 is below the gap's rounding
@pytest.mark.parametrize("k", [2, 3])
def test_rounding_allowance(k):
    """Jumps of z below, near and above tau0 = 64 eps (max |x| + 2 sum_a
    max_e lam_e): joined below, apart above; a jump measured on the
    returned z, at the solver's scale."""
    op = fp.TVAniso(k)
    eps = np.finfo(float).eps
    for f, joined in ((0.0, True), (0.25, True), (0.9, True), (1.5, False), (4.0, False)):
        tau0 = 64 * eps * (1.0 + 2 * 0.5 * k)  # max |x| ~ 1 (1 + delta)
        z, ctx = op.prox(_pair(f * tau0, k), 0.5, keep=True, **TIGHT)
        jump = float(np.abs(np.diff(z, axis=-1)).max())
        if 0.8 * tau0 < jump < 1.2 * tau0:
            continue  # the measured jump rounds onto the threshold
        assert (jump <= tau0) == joined, (f, jump, tau0)
        n = int(np.prod(z.shape))
        assert _nreg(ctx) == (1 if joined else 2)
        J = _jac(op, ctx, z.shape)
        np.testing.assert_allclose(J, np.full((n, n), 1 / n) if joined else J, atol=1e-15)
        if joined:
            np.testing.assert_allclose(op.jvp(ctx, None, 1.0), 0 * z, atol=1e-15)  # the mean does not move


@pytest.mark.filterwarnings("ignore::fastprox.ConvergenceWarning")  # tol 1e-20 is below the gap's rounding
def test_rounding_allowance_is_scale_free():
    """Positive rescalings of (x, gamma): the same regions and Jacobian,
    powers of two or not."""
    rng = np.random.default_rng(1)
    op = fp.TVAniso()
    x = rng.integers(0, 3, size=(8, 8)).astype(float)
    _, c0 = op.prox(x, 0.3, keep=True, **TIGHT)
    J0, l0 = _jac(op, c0, x.shape), c0.structure().labels
    for s in (2.0 ** -40, 2.0 ** 30, 3.7e5, 1e-6, 1 / 3):
        _, c = op.prox(s * x, 0.3 * s, keep=True, **TIGHT)
        np.testing.assert_array_equal(c.structure().labels, l0)
        np.testing.assert_allclose(_jac(op, c, x.shape), J0, atol=1e-13)


@pytest.mark.filterwarnings("ignore::fastprox.ConvergenceWarning")  # tol 1e-20 is below the gap's rounding
def test_no_join_without_a_penalty():
    """Equal values join only across edges with a positive bound: zero edge
    weights, a zero axis weight and gamma = 0 keep them apart."""
    x = np.zeros((3, 4))
    beta = np.ones((2, 3, 4))
    beta[1, 1, 1] = 0.0  # the edge (1,1)-(1,2)
    beta[0, :, 2] = 0.0  # the edges (r,2)-(r+1,2)
    _, ctx = fp.TVAniso(2, edge_weights=beta).prox(x, 0.5, keep=True, **TIGHT)
    assert _nreg(ctx) == 1  # still connected around the cut edges
    beta[1, :, 1] = 0.0  # the column of edges (r,1)-(r,2) as well
    beta[0, :, :] = 0.0
    _, ctx = fp.TVAniso(2, edge_weights=beta).prox(x, 0.5, keep=True, **TIGHT)
    assert _nreg(ctx) == 2 * 3  # rows split at column 1 | 2, axis 0 cut
    _, ctx = fp.TVAniso(2, [1.0, 0.0]).prox(x, 0.5, keep=True, **TIGHT)
    assert _nreg(ctx) == 4  # one region per column
    for k in (2, 3):
        xx, op = np.zeros((3,) * k), fp.TVAniso(k)
        _, ctx = op.prox(xx, 0.0, keep=True)
        assert _nreg(ctx) == xx.size
        np.testing.assert_array_equal(_jac(op, ctx, xx.shape), np.eye(xx.size))



@pytest.mark.filterwarnings("ignore::fastprox.AccuracyWarning")
@pytest.mark.parametrize("shape,tol", [((32, 32), 1e-6), ((8, 8, 8), 1e-6), ((32, 32), 1e-8)])
def test_exact_means_the_regions_of_the_solution(shape, tol):
    """deriv.exact is a certificate (audit of 2026-12-06): where it is set,
    the vjp is graph TV's on the same grid. It was the polish's acceptance,
    which took regions merged across a small jump: 7 of the 26 solves
    reported exact here at (32, 32) and tol 1e-6 had a wrong Jacobian."""
    rng = np.random.default_rng(3)
    aniso, graph = fp.TVAniso(len(shape)), fp.GraphTV(int(np.prod(shape)), _grid_edges(shape))
    exact = 0
    for _ in range(40):
        x = rng.standard_normal(shape)
        gamma = 10 ** rng.uniform(-1.5, 0)
        g = rng.standard_normal(shape)
        _, ca = aniso.prox(x, gamma, keep=True, tol=tol)
        va, _ = aniso.vjp(ca, g)
        if not ca.deriv.exact:
            continue
        exact += 1
        _, cg = graph.prox(x.ravel(), gamma, keep=True, tol=0)
        np.testing.assert_allclose(va.ravel(), graph.vjp(cg, g.ravel())[0], atol=1e-9)
    assert exact >= 10  # the certificate still passes right regions


def test_heavy_edge_does_not_join_far_jumps():
    """The rounding allowance of an edge follows the weights at its two ends
    (audit of 2026-12-06): from the image's largest bound, one edge weight of
    1e15 joined a real jump of 0.009 elsewhere, a Jacobian 0.83 off."""
    x = np.array([[0.0, 5.0, 9.0], [1.0, 0.0, 0.01]])
    beta = np.ones((2, 2, 3))
    beta[1, 0, 0] = 1e15
    op = fp.TVAniso(2, edge_weights=beta)
    kw = dict(tol=1e-14, max_iter=100000)
    z, ctx = op.prox(x, 0.3, keep=True, **kw)
    h = 1e-6
    for e in np.eye(6).reshape(6, 2, 3):
        fd = (op.prox(x + h * e, 0.3, **kw) - op.prox(x - h * e, 0.3, **kw)) / (2 * h)
        np.testing.assert_allclose(op.jvp(ctx, e), fd, atol=1e-6)
