"""Isotropic TV of 2D and 3D images (fp.TVIso, fp.tv_iso): certified gaps
recomputed independently, determinism, strides, derivatives by conjugate
gradients, warm starts and errors. Agreement with CVXPY is in
test_fixtures.py."""

import hashlib

import numpy as np
import pytest

import fastprox as fp

SHAPES = [((18, 23), 2), ((3, 11, 13), 2), ((6, 7, 8), 3), ((2, 5, 6, 7), 3)]


def image(shape, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.3 * rng.normal(size=shape)
    return x + (np.indices(shape)[-1] // 4 % 2)


def certificate(x, z, u, gamma, w, k):
    """Gap per image and the dual's infeasibility: |u_p| <= gamma, u_a = 0 at
    the last entry along a, and z = x - sum_a w_a D_a^T u_a."""
    w = np.broadcast_to(np.asarray(w, float), (k,))
    axes = list(range(x.ndim - k, x.ndim))
    img = tuple(axes)
    zz = x.copy()
    grads, feas = [], 0.0
    for a, ax in enumerate(axes):
        ua = u[a]
        last = np.take(ua, [ua.shape[ax] - 1], axis=ax)
        feas = max(feas, np.abs(last).max())
        shifted = np.concatenate([np.zeros_like(last), np.take(ua, range(ua.shape[ax] - 1), axis=ax)],
                                 axis=ax)
        zz = zz + w[a] * (ua - shifted)
        d = np.diff(z, axis=ax)
        grads.append(w[a] * np.concatenate([d, np.zeros_like(np.take(z, [0], axis=ax))], axis=ax))
    g = np.stack(grads)
    feas = max(feas, (np.sqrt((u ** 2).sum(axis=0)) - gamma).max())
    gap = (gamma * np.sqrt((g ** 2).sum(axis=0)) - (g * u).sum(axis=0)).sum(axis=img)
    return gap, feas, np.abs(zz - z).max()


@pytest.mark.parametrize("shape,k", SHAPES)
@pytest.mark.parametrize("gamma", [0.1, 0.6])
def test_certified_gap(shape, k, gamma):
    x = image(shape)
    w = np.linspace(0.7, 1.3, k)
    z, info = fp.tv_iso(x, gamma, weights=w, ndim=k, tol=1e-9, max_iter=200000)
    assert info.converged and info.dual.shape == (k, *shape)
    gap, feas, resid = certificate(x, z, info.dual, gamma, w, k)
    half = 0.5 * (x ** 2).reshape(*gap.shape, -1).sum(axis=-1) if gap.ndim else 0.5 * (x ** 2).sum()
    assert feas <= 1e-12 and resid <= 1e-12 * (1 + np.abs(x).max())
    assert np.all(gap <= 1e-9 * half * (1 + 1e-6) + 1e-13 * half)
    assert np.all(gap >= -1e-12 * half)


@pytest.mark.parametrize("shape,k", SHAPES)
def test_threads_bitwise_and_batching(shape, k):
    x = image(shape, 1)
    op = fp.TVIso(k, 1.2)
    outs = [op.prox(x, 0.4, threads=t, tol=1e-8, max_iter=100000) for t in (1, 2, 8)]
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    if len(shape) > k:
        for b in range(shape[0]):
            assert np.array_equal(op.prox(x[b], 0.4, tol=1e-8, max_iter=100000), outs[0][b])


def test_restarts_tight_tolerance():
    # Noise at a large step: plain FISTA took 25 600-28 500 iterations to 1e-10
    # here, with restarts 1 480-1 850. Restarts fire, so check that they keep
    # the result bitwise across threads and the gap certified.
    x = np.random.default_rng(1).normal(size=(64, 64))
    runs = [fp.tv_iso(x, 3.0, tol=1e-10, max_iter=50000, threads=t) for t in (1, 3, 8)]
    z, info = runs[0]
    assert info.converged and info.iters <= 4000
    assert all(np.array_equal(z, zt) and it.iters == info.iters for zt, it in runs[1:])
    gap, feas, resid = certificate(x, z, info.dual, 3.0, 1.0, 2)
    assert feas <= 1e-12 and resid <= 1e-12 * (1 + np.abs(x).max())
    assert 0 <= gap + 1e-14 and gap <= 1e-10 * 0.5 * (x ** 2).sum() * (1 + 1e-6)


def test_strided_float32_and_special_cases():
    op = fp.TVIso(2)
    big = image((30, 80), 2)
    view = big[:, ::2]
    assert np.array_equal(op.prox(view, 0.5), op.prox(np.ascontiguousarray(view), 0.5))
    z64 = op.prox(view, 0.5, tol=1e-10, max_iter=100000)
    z32 = op.prox(view.astype(np.float32), 0.5, tol=1e-8, max_iter=100000)
    assert z32.dtype == np.float32 and np.abs(z32 - z64).max() <= 1e-3 * (1 + np.abs(view).max())
    x = image((1, 40), 3)  # one active axis: exactly 1D TV
    z, info = fp.tv_iso(x, 0.6)
    assert np.allclose(z, fp.tv1d(x, 0.6), rtol=0, atol=1e-13) and info.gap == 0
    assert np.array_equal(fp.tv_iso(x, 0.0)[0], x)


def test_isotropic_differs_from_anisotropic():
    x = image((20, 20), 4)
    zi, _ = fp.tv_iso(x, 0.5, tol=1e-10, max_iter=100000)
    za, _ = fp.tv_aniso(x, 0.5, tol=1e-10)
    assert np.abs(zi - za).max() > 1e-3


@pytest.mark.parametrize("shape,k", [((8, 9), 2), ((2, 6, 7), 2), ((4, 4, 5), 3)])
@pytest.mark.parametrize("conj", [False, True])
def test_derivatives(shape, k, conj):
    rng = np.random.default_rng(5)
    x = image(shape, 5)
    w = rng.uniform(0.6, 1.4, k)
    step = 2.0 if conj else 0.4
    op = fp.TVIso(k, w)
    run = (lambda o, v, s, **kw: o.prox_conj(v, s, **kw)) if conj else \
        (lambda o, v, s, **kw: o.prox(v, s, **kw))
    tight = dict(tol=1e-13, max_iter=3000000)
    z, ctx = run(op, x, step, keep=True, **tight)
    dx, dw, dg = rng.normal(size=shape), rng.normal(size=k), 0.2
    g = rng.normal(size=shape)
    jv = op.jvp(ctx, dx, dg, dw, tol=1e-10)
    res, its = ctx.deriv.residual, ctx.deriv.iters
    assert res <= 1e-10 and its > 0
    gx, grads = op.vjp(ctx, g, tol=1e-10)
    lhs = float((g * jv).sum())
    rhs = float((gx * dx).sum() + grads.gamma * dg + grads.weights @ dw)
    assert abs(lhs - rhs) <= 1e-8 * (1 + abs(lhs))
    h = 1e-5  # the solve error bounds the finite-difference accuracy
    zp = run(fp.TVIso(k, w + h * dw), x + h * dx, step + h * dg, **tight)
    zm = run(fp.TVIso(k, w - h * dw), x - h * dx, step - h * dg, **tight)
    fd = (zp - zm) / (2 * h)
    assert np.abs(fd - jv).max() <= 3e-3 * max(1.0, np.abs(fd).max())


def disk_and_band(n, seed):
    """A disk and a band plus noise 0.1, the images of bench/compare_deepinv.py."""
    rng = np.random.default_rng(seed)
    a, b = np.mgrid[0:n, 0:n] / n
    return (((a - 0.5) ** 2 + (b - 0.45) ** 2 < 0.08) + 0.5 * (b > 0.7)) + 0.1 * rng.normal(size=(n, n))


@pytest.mark.parametrize("n,gamma,bounds", [(40, 0.05, (0.05, 5e-3)), (32, 0.1, (0.08, 1e-2))])
def test_derivatives_at_loose_tolerances(n, gamma, bounds):
    """Flat pixels are read off the dual (strictly inside the ball), so a
    loose solve's derivative is close to the exact one: errors 0.016-0.024 at
    a gap tolerance of 1e-6 and 0.001-0.003 at 1e-8. A threshold on |D z|
    from the gap gave 0.24-0.49 and 0.06-0.15 on these images."""
    x = disk_and_band(n, 0)
    c = np.random.default_rng(9).normal(size=x.shape)
    op = fp.TVIso(2)
    _, ctx = op.prox(x, gamma, keep=True, tol=1e-15, max_iter=10 ** 7)
    gref, _ = op.vjp(ctx, c, tol=1e-10, max_iter=10 ** 5)
    for tol, bound in zip((1e-6, 1e-8), bounds):
        _, cx = op.prox(x, gamma, keep=True, tol=tol, max_iter=10 ** 6)
        g, _ = op.vjp(cx, c, max_iter=10 ** 5)
        assert np.linalg.norm(g - gref) <= bound * np.linalg.norm(gref)

def test_derivative_tolerance_controls():
    op = fp.TVIso(2)
    z, ctx = op.prox(image((20, 25), 6), 0.5, keep=True, tol=1e-10, max_iter=100000)
    op.vjp(ctx, np.ones_like(z), tol=1e-3, max_iter=3)
    assert ctx.deriv[1] <= 3
    with pytest.raises(ValueError):
        op.vjp(ctx, np.ones_like(z), tol=0.0)
    # By default the solve stops at the relative error of z that the gap
    # certifies, which is below the derivative's own error at that gap.
    x = disk_and_band(48, 1)
    c = np.random.default_rng(2).normal(size=x.shape)
    for tol in (1e-4, 1e-6, 1e-8):
        _, ctx = op.prox(x, 0.1, keep=True, tol=tol, max_iter=10 ** 6)
        g, _ = op.vjp(ctx, c)
        res, its = ctx.deriv.residual, ctx.deriv.iters
        assert 1e-10 < res <= np.sqrt(2 * ctx.info.gap) / np.linalg.norm(x)
        g10, _ = op.vjp(ctx, c, tol=1e-10)
        assert ctx.deriv[1] > its
        assert np.linalg.norm(g - g10) <= 3 * np.sqrt(tol) * np.linalg.norm(g10)


def _bits(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
    return h.hexdigest()[:24]


# Recorded before the derivative loops ran by rows (audit T3); the solve and
# the derivatives use only IEEE-exact operations (sqrt and division, no
# contraction), so the bits are the same on every platform.
DERIVATIVE_BITS = {
    "plain": ("5f753c866c11012cf8709f03", "a6f34516ead98a535fd3df17"),
    "weighted": ("4d081384f400a82aa2a80afd", "5af54739eee4d4b2f74f2471"),
}


@pytest.mark.parametrize("name", sorted(DERIVATIVE_BITS))
def test_derivative_bits(name):
    # The test image D(64, 0) of the audit (docs/audit-2026-10.md, section T).
    yy, xx = np.mgrid[0:64, 0:64] / 64
    x = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.1) + 0.5 * (xx > 0.7)
    x = x + 0.1 * np.random.default_rng(0).standard_normal((64, 64))
    dx = np.random.default_rng(1).standard_normal(x.shape)
    if name == "plain":
        op = fp.TVIso(2)
    else:
        op = fp.TVIso(2, weights=[1.0, 0.6], pixel_weights=np.random.default_rng(2).uniform(0.5, 1.5, x.shape))
    _, ctx = op.prox(x, 0.2, keep=True, tol=1e-9, max_iter=10**5)
    P = 2 + (x.size if name == "weighted" else 0)
    dz = op.jvp(ctx, dx, 0.3, np.random.default_rng(3).standard_normal(P))
    dj = ctx.deriv
    gx, gr = op.vjp(ctx, dx)
    dv = ctx.deriv
    got = (_bits(dz, [dj.residual, dj.iters]), _bits(gx, gr.gamma, gr.params, [dv.residual, dv.iters]))
    assert got == DERIVATIVE_BITS[name]


@pytest.mark.filterwarnings("ignore::fastprox.AccuracyWarning")  # smoothing at tol 1e-8
@pytest.mark.parametrize("shape,k,weighted,gamma", [((2, 256, 256), 2, False, 0.03), ((256, 256), 2, False, 0.03),
                                                    ((256, 256), 2, False, 0.3), ((256, 256), 2, True, 0.03),
                                                    ((12, 48, 64), 3, False, 0.03)])
def test_derivative_threads(shape, k, weighted, gamma):
    """The derivative solves run on all the threads inside an image (audit
    T2): rows, region chunks and region blocks fixed by the image and its
    regions, so jvp, vjp, their gradients and the solve's report have the
    same bits for any thread count. The batch of 2 runs its images in
    parallel on 2 and 3 threads and one at a time on 7 and 15."""
    x = image(shape, 11)
    pw = np.random.default_rng(12).uniform(0.5, 1.5, shape[-k:]) if weighted else None
    op = fp.TVIso(k, pixel_weights=pw)
    rng = np.random.default_rng(13)
    dx, g = rng.standard_normal(shape), rng.standard_normal(shape)
    dp = rng.standard_normal(op.nparams)
    got = []
    for t in (1, 2, 3, 7, 15):
        _, ctx = op.prox(x, gamma, keep=True, tol=1e-8, max_iter=10**5, threads=t)
        dz = op.jvp(ctx, dx, 0.2, dp)
        dj = ctx.deriv
        gx, gr = op.vjp(ctx, g)
        dv = ctx.deriv
        got.append((_bits(dz, [dj.residual, dj.iters]), _bits(gx, gr.gamma, gr.params, [dv.residual, dv.iters])))
    assert all(got_t == got[0] for got_t in got[1:])


def test_warm_starts():
    op = fp.TVIso(2)
    x = image((30, 40), 7)
    z, info = op.solve(x, 0.5, tol=1e-8, max_iter=100000)
    z2, info2 = op.solve(x, 0.5, tol=1e-8, max_iter=100000, warm_start=info.dual)
    # The seed is projected onto the ball again, which may move a dual on its
    # boundary by an ulp.
    assert info2.iters == 0 and np.allclose(z, z2, rtol=0, atol=1e-12)
    _, cold = op.solve(x + 0.01 * np.sin(7 * x), 0.5, tol=1e-8, max_iter=100000)
    _, warm = op.solve(x + 0.01 * np.sin(7 * x), 0.5, tol=1e-8, max_iter=100000,
                       warm_start=info.dual)
    assert warm.iters < cold.iters
    # A dual for a larger gamma is projected onto the smaller ball.
    z3, info3 = op.solve(x, 0.2, tol=1e-8, max_iter=100000, warm_start=info.dual)
    gap, feas, _ = certificate(x, z3, info3.dual, 0.2, 1.0, 2)
    assert feas <= 1e-12 and gap <= 1e-8 * 0.5 * (x ** 2).sum() * (1 + 1e-6)


def test_not_converged_and_errors():
    with pytest.warns(fp.ConvergenceWarning):
        z, info = fp.tv_iso(image((30, 40), 8), 0.5, tol=1e-14, max_iter=3)
    assert not info.converged and info.iters == 3 and np.isfinite(z).all()
    with pytest.raises(ValueError):
        fp.TVIso(1)
    with pytest.raises(ValueError):
        fp.TVIso(2, [1.0, -1.0])
    with pytest.raises(ValueError):
        fp.TVIso(3).prox(np.zeros((4, 5)))
    xb = image((3, 10, 12), 9)
    xb[1, 2, 3] = np.nan
    zb, _ = fp.tv_iso(xb, 0.5)
    assert np.isnan(zb[1]).all() and not np.isnan(zb[[0, 2]]).any()


def test_nan_image_certificate_and_dual():
    """An image holding a NaN is not solved: a NaN gap, converged still True,
    and its NaN dual is accepted back by warm_start= (audit A8)."""
    xb = image((2, 10, 12), 9)
    xb[1, 2, 3] = np.nan
    zb, info = fp.tv_iso(xb, 0.5)
    assert np.isnan(info.gap) and info.converged
    assert np.isnan(info.dual[:, 1]).all() and np.isfinite(info.dual[:, 0]).all()
    xc = image((2, 10, 12), 9)
    z1, _ = fp.tv_iso(xc, 0.5, warm_start=info.dual)
    z2, _ = fp.tv_iso(xc, 0.5, warm_start=np.nan_to_num(info.dual, nan=0.0))
    assert np.array_equal(z1, z2) and np.isfinite(z1).all()


@pytest.mark.parametrize("shape,weights", [((1, 5), None), ((5, 1), None), ((3, 5), [0.0, 1.0])])
def test_one_active_axis_with_pixel_weights(shape, weights):
    """One active axis with pixel weights is solved iteratively, and its flat
    set comes from the dual (audit of 2026-12-06): it was read off exact
    zero jumps of z, which an iterative solve does not have, so the Jacobian
    was the identity and reported exact. Against 1D TV with the same weights
    along the active axis."""
    rng = np.random.default_rng(2)
    ax = 1 if shape[1] > 1 else 0
    x = np.cumsum(rng.normal(size=shape), axis=ax)
    pw = rng.uniform(0.5, 1.5, size=shape)
    op = fp.TVIso(2, weights=weights, pixel_weights=pw)
    _, ctx = op.prox(x, 0.8, keep=True, tol=1e-15, max_iter=300000)
    rows, wr = np.moveaxis(x, ax, 1), np.moveaxis(pw, ax, 1)  # the fibers as rows
    for r in range(rows.shape[0]):
        tv = fp.TV1D(wr[r, :-1])
        _, cr = tv.prox(rows[r], 0.8, keep=True)
        for j in range(rows.shape[1]):
            dx = np.zeros(rows.shape)
            dx[r, j] = 1.0
            dz = np.moveaxis(op.jvp(ctx, np.moveaxis(dx, 1, ax)), ax, 1)
            np.testing.assert_allclose(dz[r], tv.jvp(cr, dx[r]), atol=1e-6)
            np.testing.assert_allclose(np.delete(dz, r, 0), 0.0, atol=1e-6)
    assert not ctx.deriv.exact
