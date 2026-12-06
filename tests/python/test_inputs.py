# Array-likes at the Python boundary (audit P5): float32 is kept for
# non-NumPy inputs, other real types become float64, complex raises.
#
# SPDX-License-Identifier: MIT
import array

import numpy as np
import pytest

import fastprox as fp

X32 = np.random.default_rng(0).normal(size=50).astype(np.float32)


def _check(like):
    z = fp.tv1d(like, 0.5)
    assert z.dtype == np.float32
    assert np.array_equal(z, fp.tv1d(X32, 0.5))


def test_buffers_keep_float32():
    _check(memoryview(X32))
    _check(array.array("f", X32.tolist()))


def test_torch_keeps_float32():
    torch = pytest.importorskip("torch")
    _check(torch.from_numpy(X32.copy()))


def test_jax_keeps_float32():
    jnp = pytest.importorskip("jax.numpy")
    _check(jnp.asarray(X32))


def test_lists_and_complex():
    assert fp.tv1d([1, 2, 3], 0.5).dtype == np.float64
    assert fp.tv1d([True, False, True], 0.5).dtype == np.float64
    with pytest.raises(TypeError, match="complex"):
        fp.tv1d([1 + 1j, 2.0], 0.5)


def test_pyproximal_inputs():
    pytest.importorskip("pyproximal")
    from fastprox.pyproximal import ProxOp
    op = ProxOp(fp.TV1D(0.5))
    assert op.prox(np.arange(5, dtype=np.float16), 1.0).dtype == np.float64
    with pytest.raises(TypeError, match="complex"):
        op.prox(np.ones(5, complex), 1.0)


def test_weights_are_copied():
    """The operator keeps its own weights (audit of 2026-12-06): the Python
    side aliased the caller's array, so an in-place update changed the
    parameter gradients while the prox kept the old weights."""
    x, g = np.array([3.0, -4.0, 2.0, 0.1]), np.ones(4)
    w = np.array([1.0, 2.0, 0.5, 1.0])
    for op in (fp.Soft(0.5, weights=w), fp.L1Box(0.5, -5.0, 5.0, weights=w), fp.Lq(0.5, 0.5, weights=w)):
        z, ctx = op.prox(x, keep=True)
        before = op.vjp(ctx, g)[1].lam
        w[:] = 10.0
        assert op.vjp(ctx, g)[1].lam == before
        np.testing.assert_array_equal(op.prox(x), z)
        w[:] = [1.0, 2.0, 0.5, 1.0]
    iso = fp.Isotonic(weights=w)
    zi, ci = iso.prox(x, keep=True)
    before = ci.structure().project(g)
    w[:] = 10.0
    np.testing.assert_array_equal(iso.prox(x, keep=True)[1].structure().project(g), before)
