r"""fastprox: exact proximal operators and projections with derivatives.

Every operator computes

$$\operatorname{prox}_{\gamma g}(x) = \operatorname*{argmin}_z \, g(z) + \frac{\lVert z - x \rVert_2^2}{2\gamma}$$

along one axis of a float32 or float64 array, batched over the other axes.
Projections ignore ``gamma``. Image operators (``TVAniso``) act on the last
two or three axes instead and are iterative: they report a duality gap.
One-shot functions (``tv1d``, ``project_simplex``,
...) return the result; operator classes (``TV1D``, ``Simplex``, ...) also give
Jacobian-vector and vector-Jacobian products for bilevel and implicit
differentiation::

    op = fastprox.TV1D(weights=w)
    z, ctx = op.prox(x, gamma, keep=True)
    dz = op.jvp(ctx, dx)
    gx, grads = op.vjp(ctx, g)     # grads.gamma, grads.weights
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import operator
import threading
import warnings
from typing import NamedTuple

import numpy as np

from . import _fastprox as _C

__version__ = _C.version()

__all__ = [
    "Info", "IterInfo", "DerivInfo", "Grads", "Context", "Structure", "Operator",
    "Soft", "ElasticNet", "Huber", "GroupL2", "Box", "NonNeg", "L2Ball", "Simplex",
    "L1Ball", "LInf", "Isotonic", "TV1D", "TVAniso", "TVIso", "tv_aniso", "tv_iso", "GraphTV", "graph_tv", "TreeTV", "tree_tv",
    "L0", "Lq", "SCAD", "MCP", "LogPenalty", "hard_threshold", "lq", "scad", "mcp", "prox_log",
    "soft_threshold", "elastic_net", "huber", "group_soft_threshold", "prox_l2",
    "project_box", "project_nonneg", "project_l2_ball", "project_simplex",
    "project_l1_ball", "prox_linf", "isotonic", "tv1d", "default_threads",
    "Max", "SumLargest", "Hyperplane", "HalfSpace", "prox_max", "prox_sum_largest",
    "project_hyperplane", "project_halfspace",
    "LogBarrier", "L1Box", "SOC", "GroupHuber", "GroupSCAD", "GroupMCP", "prox_log_barrier",
    "prox_l1_box", "project_soc", "group_huber", "group_scad", "group_mcp",
    "TreeL2", "tree_soft_threshold", "sparse_group_soft_threshold", "TV1DBall",
    "project_tv1d_ball", "TV1DL2", "tv1d_l2",
    "Spectral", "SpectralContext", "NuclearNorm", "SpectralNormBall", "PSD",
    "SortedL1", "WeightedNuclearNorm",
    "AccuracyWarning", "ConvergenceWarning", "inner_accuracy",
]

_TV1D_METHODS = {"auto": 0, "condat": 1, "taut_string": 2}
_TIES = {"nonzero": 0, "zero": 1}


def _tie(tie):
    if tie not in _TIES:
        raise ValueError(f"tie must be one of {sorted(_TIES)}")
    return _TIES[tie]


def default_threads() -> int:
    """Threads used when ``threads=0``: the environment variable
    ``FASTPROX_NUM_THREADS``, else the first number in ``OMP_NUM_THREADS``, else
    the CPUs this process may run on (read once). 1 for a serial build."""
    return _C.default_threads()


class Info(NamedTuple):
    """Certificate of a prox call: duality gap (0 for exact operators),
    iterations, and number of entries that sat on a tie."""

    gap: float
    iters: int
    ties: int


def _check_floor(tol, ztol, eps, dtype, warn, stacklevel):
    """AccuracyWarning when the ztol asked for (the call's, or inner_accuracy's
    without tol), if positive, is below the unit roundoff eps / 2 of the output dtype:
    zerr counts the rounding of the returned array (math audit M7), so no
    solve certifies it."""
    if not warn:
        return
    need = ztol if ztol is not None else (_ACCURACY.get() if tol is None else None)
    floor = 0.5 * float(eps)
    if need is not None and 0.0 < float(need) < floor:  # 0 asks for no tolerance: max_iter
        warnings.warn(f"ztol={float(need):g} is below the unit roundoff {floor:.3g} of {dtype}: "
                      f"rounding the result to {dtype} alone can exceed it, so info.zerr cannot "
                      f"certify it", AccuracyWarning, stacklevel=stacklevel)


class IterInfo(NamedTuple):
    r"""Certificate of an iterative operator: the duality gap of the prox
    problem at the returned point (summed over the batch;
    $\lVert z - z^* \rVert_2^2 \le 2\,\mathrm{gap}$ per image), the iterations
    (the maximum over the batch), whether every image reached the tolerance,
    the dual of shape (ndim, *x.shape), which
    ``warm_start=`` accepts back, and (since 1.0) ``zerr``, the certified
    relative error of the worst image,
    $\max_i r_i + u(1 + r_i) \ge \lVert z_i - z_i^* \rVert_2 / \lVert x_i \rVert_2$ with
    $r_i = \sqrt{2\,\mathrm{gap}_i} / \lVert x_i \rVert_2$ and $u$ the unit roundoff of
    the output dtype, for the rounding of the array returned (since 1.0.1;
    $2u$ after ``prox_conj``), in the units ``ztol=`` takes (0 for an image
    of zeros). It holds to working precision: the gap is evaluated in
    floating point. ``gap`` and ``zerr``
    are NaN when an image contains a NaN;
    ``converged`` says whether no image stopped at ``max_iter`` (an image with
    a NaN is not iterated and counts as finished)."""

    gap: float
    iters: int
    ties: int
    converged: bool
    dual: np.ndarray | None
    zerr: float = float("nan")


class DerivInfo(NamedTuple):
    r"""Report of the last derivative on a context (``ctx.deriv``; since 1.0
    with four fields): the residual and iterations of an iterative solve
    (isotropic TV's conjugate gradients; 0 for derivatives in closed form),
    whether the derivative is exact at the saved point, and the smoothing
    used where it is not. Anisotropic TV is exact once a max-flow certified
    the regions of its polished point (the polish's own gap test accepted
    wrong regions before), graph TV when no part was stopped by ``tol``, tree TV and
    the operators in closed form always; isotropic TV caps its curvature at
    $\gamma / \mu$ with $\mu$ = ``smoothing`` (in the units of $x$), which
    vanishes with the gap. ``ctx.refine`` or ``refine=`` make it exact or
    nearly so. Exact means that the saved regions are those of the solution,
    as certified at the saved point; it is not a bound in terms of the gap,
    which alone does not certify a derivative (since 1.0.1: near a switch, a
    tiny gap can come with wrong regions)."""

    residual: float
    iters: int
    exact: bool = True
    smoothing: float = 0.0


class Grads:
    r"""Parameter gradients returned by :meth:`Operator.vjp`.

    ``gamma`` is the gradient with respect to the step (with respect to $\sigma$
    after ``prox_conj``), ``params`` the flat gradient with respect to the
    operator's parameter vector, and each named parameter is an attribute.
    """

    def __init__(self, gamma: float, params: np.ndarray, fields: dict):
        self.gamma = gamma
        self.params = params
        self._fields = fields
        self.__dict__.update(fields)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in {"gamma": self.gamma, **self._fields}.items())
        return f"Grads({items})"


class Context:
    """Structure saved by ``prox(..., keep=True)``: the input to ``jvp`` and
    ``vjp``. Pass it back as ``ctx=`` to reuse its memory in the next call.
    Calls on one context are serialised (since 1.0): for parallel derivatives
    use one context per thread."""

    __slots__ = ("op", "ws", "shape", "dtype", "axis", "threads", "conj", "step", "info", "deriv",
                 "lock", "warned")
    # info is an Info, or an IterInfo for iterative operators

    def __init__(self, op, ws, shape, dtype, axis, threads):
        self.op = op
        self.ws = ws
        self.shape = shape
        self.dtype = dtype
        self.axis = axis
        self.threads = threads
        self.conj = False
        self.step = None
        self.info = None
        self.deriv = None  # a DerivInfo after a derivative
        # Its workspace's scratch, branch override and derivative tolerance are
        # shared state; re-entrant, as refine= calls refine under it.
        self.lock = threading.RLock()
        self.warned = False  # the inexact-derivative warning, once per point

    def refine(self, ztol=None, *, tol=None, max_iter=100000, warn=True):
        r"""Solves the kept call again, from its saved input and its dual as a
        warm start, to ``ztol`` (or the gap tolerance ``tol``; inside
        :func:`inner_accuracy` its ztol by default), and returns the refined
        $z$ (since 1.0; iterative image operators). The derivatives then read
        the refined point, which is what makes them exact or nearly so at a
        loose first solve (``ctx.deriv.exact``, which then says whether the
        refined point's regions are certified: near a switch between regions,
        refining identifies them only once the margin of the switch exceeds
        the remaining error), and ``ctx.info`` is the
        refined call's. The $z$ returned by the first call is not changed: use
        the one returned here. Graph TV refines to ``tol=0``, the exact
        solution, for any ``ztol``. A refine that stops at ``max_iter`` raises
        :class:`ConvergenceWarning` unless ``warn=False``."""
        op = self.op
        if not isinstance(op, _ImageOperator):
            raise TypeError(f"{type(op).__name__} is not iterative: there is nothing to refine")
        if tol is None and ztol is None:
            ztol = _ACCURACY.get()
            if ztol is None:
                raise ValueError("refine needs ztol or tol (or an inner_accuracy block)")
        t = op._refine_tol(tol, ztol)
        _check_floor(tol, ztol, np.finfo(self.dtype).eps, np.dtype(self.dtype).name, warn, stacklevel=3)
        z = np.empty(self.shape, self.dtype)
        with self.lock:
            gap, iters, conv = _C.refine(op._op, self.ws, t, _deriv_iters(max_iter), z)
            self.info = op._iter_info(self.ws, self.shape, gap, iters, 0, conv)
            self.warned = False
        if warn and not conv:
            _warn_unconverged(f"{type(op).__name__} refine", self.info.zerr, max_iter, stacklevel=3)
        return z

    def jacobian_diag(self, branch=None, kink_tol=0.0):
        r"""Diagonal of the Jacobian $\partial z / \partial x$ at the saved point, for elementwise
        operators (since 0.2): ``jvp(ctx, dx=ones)``, with ``branch`` and
        ``kink_tol`` as in :meth:`Operator.jvp`, so at a kink it is the
        chosen piece's slope. For the nonconvex maps an entry reads off its
        SCD subspace: 0 where the entry is fixed at zero, 1 on a piece
        without curvature (the identity, or soft's shift), and otherwise
        the slope of the concave branch, $b / (b - \gamma w)$ for MCP. After
        ``prox_conj`` it is the diagonal of the conjugate prox's Jacobian.
        Other operators raise ValueError: their Jacobian is not diagonal."""
        if not self.op._elementwise:
            raise ValueError(f"{type(self.op).__name__} is not elementwise: its Jacobian is not "
                             "diagonal; use jvp or vjp")
        return self.op.jvp(self, np.ones(self.shape, self.dtype), branch=branch,
                           kink_tol=kink_tol)

    def kinks(self, tol=0.0):
        r"""Kink codes of the saved point, an int8 array of its shape (since
        0.2; soft thresholding, l1 over a box, SCAD and MCP, and since 0.3 the
        ties of l0, lq and the log penalty): 0 away from a kink, $k \ge 1$ within
        ``tol`` (absolute, in the units of the input) of the operator's
        breakpoint $k$, the nearest one (see ``fp_workspace_kinks`` in
        fastprox.h for the numbering). Pass the entries to keep and the side
        to ``jvp``/``vjp`` as ``branch``. Since 0.3 also 1D TV (1 at the tail
        of an edge whose dual is on its bound with no jump), anisotropic TV
        (bit $a$ for such an edge along axis $a$) and isotropic TV (1 at a pixel
        with no gradient whose dual is on its sphere; no branch overrides).
        Since 0.4 the box, the orthant, the simplex, the l1 ball, group l2
        and graph and tree TV, whose kinks are their edges: their masks and
        branches have the shape of x with the last axis of length
        ``len(edges)`` (1 at an edge with no jump whose flow is on its
        bound)."""
        mask = np.empty(_kink_shape(self), np.int8)
        with self.lock:
            _C.kinks(self.ws, float(tol), mask)
        return mask

    def structure(self, branch=None, kink_tol=0.0) -> Structure:
        r"""The structure of the derivative at the saved point (since 1.0.2): a
        :class:`Structure` with the subspace $L = \operatorname{range} J$ of
        the Jacobian in $x$ that :meth:`Operator.jvp` applies, read under
        the context's lock. ``branch`` and ``kink_tol`` as in ``jvp``: the
        structure of that piece. Every operator except :class:`Spectral`
        has one (``op.struct_kind``)."""
        op = self.op
        kind = op.struct_kind
        if kind is None:
            raise TypeError(f"{type(op).__name__} has no structure query")
        side = _branch(self, branch, kink_tol) if branch is not None else _no_branch
        if kink_tol and branch is None:
            _kink_tol(kink_tol)  # still checked without a branch
        state = np.empty(self.shape, np.int8)
        sign = np.empty(self.shape, np.int8)
        coef = active = None
        with self.lock, side:
            count, size = _C.ws_units(self.ws)
            labels = np.empty(self.shape, np.int64 if size > 2**31 - 1 else np.int32)
            nreg = np.empty(count, np.int64)
            try:
                nfixed = _C.ws_states(self.ws, state)
            except ValueError as e:  # FP_EINVAL: a point without a descriptor (group l2)
                refused = getattr(op, "_struct_refused", None)
                if refused and "invalid argument" in str(e):
                    raise ValueError(refused) from None
                raise
            _C.ws_regions(self.ws, labels, sign, nreg)
            if op._constraint:
                coef = np.empty(self.shape, self.dtype)
                active = np.empty(count, np.int8)
                _C.ws_constraint(self.ws, coef, active)
        if op._elementwise:  # one unit (none for an empty array), never a constraint
            axis = None
            nregions = np.array(nreg[0] if count else 0, np.int64)
        else:
            batch = op._batch_shape(self.shape, self.axis)
            axis = None if isinstance(op, _ImageOperator) else self.axis % len(self.shape)
            nregions = nreg.reshape(batch)
            if active is not None:
                active = active.astype(bool).reshape(batch)
        w = None
        if kind == "weighted":
            n = self.shape[axis]
            w = np.broadcast_to(op._weights.reshape([n if d == axis else 1 for d in range(len(self.shape))]),
                                self.shape)
        return Structure(kind, state, labels, sign, nregions, coef, active, int(nfixed), self.conj, axis,
                         int(count), int(size), w)


_STRUCT_KINDS = {0: None, 1: "projector", 2: "weighted", 3: "curved"}


class Structure:
    r"""The structure of the derivative at a kept point (since 1.0.2), from
    :meth:`Context.structure`: the subspace $L = \operatorname{range} J$ of
    the Jacobian $J = \partial z / \partial x$ that ``jvp`` and ``vjp``
    apply there, per unit (the whole array for elementwise operators, each
    row along the axis, each image or graph instance),

    $$L = \{ d : d_i = 0 \text{ where not free},\ d_i = \sigma_i c_{\ell_i},\
    a^\top d = 0 \text{ under an active constraint} \},$$

    and what $J$ is on it (``kind``): ``"projector"``, $J = P_L$;
    ``"weighted"``, the projector onto $L$ orthogonal in $\operatorname{diag}(w)$
    (isotonic regression with unequal weights); ``"curved"``, $J$ maps onto
    $L$ and is positive definite there (or a positive diagonal, for the
    nonconvex maps). After ``prox_conj`` (``conj``) it describes the inner
    prox at $y / \sigma$, whose Jacobian is $I - J$.

    Fields, NumPy arrays: ``state`` (int8, x's shape: 0 free, 1 held at 0,
    2 at a lower bound, 3 at an upper bound), ``labels`` (int32, or int64
    when a unit has more than $2^{31} - 1$ entries; x's shape; regions numbered
    0, 1, ... within each unit in the order of their first entries, -1
    where not free, and -1 throughout a unit whose input holds a NaN),
    ``sign`` (int8, x's shape; $\sigma_i = \pm 1$, 0 where not free),
    ``nregions`` (int64, the batch shape, ``()`` for elementwise operators;
    -1 for a unit holding a NaN), ``coef`` and ``active`` (the constraint
    $a$, x's dtype and shape, scaled so that each unit's largest $|a_i|$
    is 1, and a bool per unit; ``None`` for operators that never have one), ``nfixed`` (the entries not free) and ``conj``.
    See docs/spec.md, Section 7, "Structure of the derivative"."""

    __slots__ = ("kind", "state", "labels", "sign", "nregions", "coef", "active", "nfixed", "conj",
                 "_axis", "_count", "_size", "_w", "_gl")

    def __init__(self, kind, state, labels, sign, nregions, coef, active, nfixed, conj, axis, count,
                 size, w):
        self.kind, self.state, self.labels, self.sign = kind, state, labels, sign
        self.nregions, self.coef, self.active = nregions, coef, active
        self.nfixed, self.conj = nfixed, conj
        self._axis, self._count, self._size, self._w = axis, count, size, w
        self._gl = None

    def __repr__(self) -> str:
        return (f"Structure(kind={self.kind!r}, units={self._count}, size={self._size}, "
                f"regions={int(self.offsets[-1])}, nfixed={self.nfixed}, conj={self.conj})")

    # -- units: (count, size) views in each unit's own order ----------------
    def _units(self, a):
        if self._axis is not None:
            a = np.moveaxis(a, self._axis, -1)
        return a.reshape(self._count, self._size)

    def _back(self, u):
        shape, a = self.state.shape, self._axis
        if a is None:
            return u.reshape(shape)
        return np.moveaxis(u.reshape(shape[:a] + shape[a + 1:] + (shape[a],)), -1, a)

    @property
    def offsets(self) -> np.ndarray:
        """int64, count + 1: where each unit's regions start in the global
        numbering (a unit holding a NaN has none)."""
        # count units: an empty elementwise array has none, with nregions 0
        k = np.maximum(np.asarray(self.nregions, np.int64).reshape(-1)[:self._count], 0)
        out = np.zeros(k.size + 1, np.int64)
        np.cumsum(k, out=out[1:])
        return out

    def global_labels(self) -> np.ndarray:
        """int64, x's shape: ``offsets[unit] + label``, -1 where not free."""
        if self._gl is None:
            lab = self._units(self.labels).astype(np.int64)
            gl = np.where(lab >= 0, lab + self.offsets[:-1, None], -1)
            self._gl = self._back(gl)
        return self._gl

    def _free(self):
        gl = self.global_labels()
        free = gl >= 0
        return gl, free

    def reduce(self, v) -> np.ndarray:
        r"""$M^\top v$: the signed sum of $v$ over each region, of length
        ``offsets[-1]`` (float64)."""
        v = np.asarray(v)
        gl, free = self._free()
        return np.bincount(gl[free], weights=(self.sign[free] * v[free]).astype(np.float64),
                           minlength=int(self.offsets[-1]))

    def expand(self, c) -> np.ndarray:
        r"""$M c$: x's shape, $\sigma_i c_{\ell_i}$ on the free entries and 0
        elsewhere (float64)."""
        c = np.asarray(c, np.float64)
        gl, free = self._free()
        out = np.zeros(self.state.shape, np.float64)
        out[free] = self.sign[free] * c[gl[free]]
        return out

    def project(self, v) -> np.ndarray:
        r"""$P_L v$ (float64, x's shape), the orthogonal projector onto $L$, in
        the metric $\operatorname{diag}(w)$ for ``"weighted"``: the signed
        (weighted) region means, then, under an active constraint, the
        component along $b = Q a$ removed, $Q v - (\langle b, Q v \rangle /
        \langle b, b \rangle)\, b$ with $Q$ the projector onto
        $\operatorname{span} M$. For a ``"projector"`` it is ``jvp`` itself.
        For ``"weighted"`` it is not symmetric, so it is not the $P$ of an SCD
        pair; that is the Euclidean ``expand(reduce(v) / reduce(sign))``, with
        $W = I - P$ (docs/api.md, "SCD subspaces"; since 1.0.3)."""
        v = np.asarray(v, np.float64)
        gl, free = self._free()
        K = int(self.offsets[-1])
        w = np.ones(self.state.shape) if self._w is None else self._w
        cnt = np.bincount(gl[free], weights=w[free], minlength=K)
        cnt[cnt == 0] = 1.0
        q = self.expand(self.reduce(w * v) / cnt)
        if self.active is None or not np.any(self.active):
            return q
        b = self._units(self.expand(self.reduce(self.coef) / cnt))
        qu = self._units(q)
        bb = np.einsum("ij,ij->i", b, b)
        on = self.active.reshape(-1) & (bb > 0)
        t = np.where(on, np.einsum("ij,ij->i", b, qu) / np.where(bb > 0, bb, 1.0), 0.0)
        return self._back(qu - t[:, None] * b)

    @property
    def dim(self) -> np.ndarray:
        r"""$\dim L$ per unit (int64, the batch shape): $K - 1$ under an
        active constraint with $M^\top a \ne 0$, $K$ otherwise; -1 for a unit
        holding a NaN."""
        k = np.asarray(self.nregions, np.int64).copy()
        if self.active is not None and np.any(self.active):
            ma = self.reduce(self.coef)
            off = self.offsets
            nz = np.array([np.any(ma[off[u]:off[u + 1]] != 0) for u in range(self._count)])
            k.reshape(-1)[self.active.reshape(-1) & nz] -= 1
        return k

    def matrix(self, unit=0) -> np.ndarray:
        r"""$M$ of one unit (a flat index over the batch, in C order): dense,
        size x K, $M_{i, \ell_i} = \sigma_i$ with the unit's entries in its
        own order (along the axis for rows); for small problems and tests."""
        unit = operator.index(unit)
        if not -self._count <= unit < self._count:
            raise IndexError(f"unit {unit} out of range for {self._count} units")
        unit %= self._count
        lab = self._units(self.labels)[unit]
        sg = self._units(self.sign)[unit]
        K = max(int(np.asarray(self.nregions).reshape(-1)[unit]), 0)
        M = np.zeros((self._size, K))
        i = np.nonzero(lab >= 0)[0]
        M[i, lab[i]] = sg[i]
        return M


class _branch:
    """Sets a branch override on the context's workspace for one call."""

    def __init__(self, ctx, branch, tol):
        self.ws = ctx.ws
        self.refused = getattr(ctx.op, "_branch_refused", None)
        self.side = None
        if branch is not None:
            side = np.asarray(branch)
            if not np.isin(side, (-1, 0, 1)).all():
                raise ValueError("branch entries must be -1, 0 or 1")
            shape = _kink_shape(ctx)
            if side.shape != shape:
                side = np.broadcast_to(side, shape)
            self.side = np.ascontiguousarray(side, dtype=np.int8)
            if not np.array_equal(self.side, side):
                raise ValueError("branch entries must be -1, 0 or 1")
        self.tol = _kink_tol(tol)

    def __enter__(self):
        if self.side is not None:
            try:
                _C.set_branch(self.ws, self.side, self.tol)
            except ValueError as e:  # FP_EINVAL: a side the operator refuses
                if self.refused and "invalid argument" in str(e):
                    raise ValueError(self.refused) from None
                raise

    def __exit__(self, *exc):
        if self.side is not None:
            _C.set_branch(self.ws, None, 0.0)
        return False


# Without a branch: a no-op context, cheaper than _branch's, which kept the
# lock of audit P3 within its 0.1 us budget on tiny calls.
_no_branch = contextlib.nullcontext()


def _kink_shape(ctx):
    """Shape of the kink masks and branches: x's, or for tree TV with the
    last axis over the edges."""
    sites = getattr(ctx.op, "_kink_sites", None)
    return ctx.shape if sites is None else tuple(ctx.shape[:-1]) + (sites,)


def _kink_tol(tol):
    tol = float(tol)
    if not tol >= 0.0:
        raise ValueError("kink_tol must be >= 0")
    return tol


def _input(x, copy: bool) -> np.ndarray:
    if isinstance(x, np.ndarray):
        if x.dtype == np.float64 or x.dtype == np.float32:
            return x
        if copy:
            return x.astype(np.float64)
        raise TypeError(
            f"fastprox operates on float32 and float64 arrays, got {x.dtype}; "
            "pass copy=True to convert"
        )
    # Other array-likes (torch and JAX arrays, memoryviews, array.array):
    # zero-copy where they export a buffer, float32 kept (audit P5).
    x = np.asarray(x)
    if x.dtype == np.float64 or x.dtype == np.float32:
        return x
    if np.iscomplexobj(x):
        raise TypeError("fastprox operates on real float32 and float64 arrays, got complex input")
    return x.astype(np.float64)


def _output(x: np.ndarray, out, shape=None, dtype=None) -> np.ndarray:
    shape = x.shape if shape is None else shape
    dtype = x.dtype if dtype is None else dtype
    if out is None:
        return np.empty(shape, dtype=dtype)
    if not isinstance(out, np.ndarray) or out.shape != shape or out.dtype != dtype \
            or not out.flags.writeable:
        raise ValueError("out must be a writeable ndarray with the shape and dtype of the input")
    return out


def _axis_threads(axis, threads):
    """axis and threads as ints (audit P7): a float or a negative thread
    count is an error here, not a signature dump from the binding."""
    try:
        axis, threads = operator.index(axis), operator.index(threads)
    except TypeError:
        raise TypeError("axis and threads must be integers") from None
    if threads < 0:
        raise ValueError("threads must be >= 0 (0: the default)")
    return axis, threads


def _restage(out, *inputs):
    """Called when the C library rejected a call: copies of the inputs when
    the caller's out may share memory with one of them, for a retry (the
    library takes an out that is exactly its input and, since 1.0, rejects any
    other overlap before any work); a clear error for an out it cannot write;
    else the original error. Only failures pay for these checks."""
    if out is not None:
        if not out.flags.writeable:
            raise ValueError("out must be a writeable ndarray with the shape and dtype of the input") from None
        if any(st == 0 and n > 1 for st, n in zip(out.strides, out.shape)):
            raise ValueError("out must not have zero strides") from None
        if any(a is not None and np.may_share_memory(a, out) for a in inputs):
            return tuple(None if a is None else a.copy() for a in inputs)
    raise  # noqa: PLE0704 - the error being handled


def _steps(step, conj, op, shape, axis):
    """A scalar step as (step, None), or one step per row or image (since 1.0)
    as (1.0, an array broadcast to op's batch shape for x's shape and axis).
    The batch shape is computed for an array step only: on the scalar path the
    library checks the axis (audit P11)."""
    if type(step) is float or type(step) is int:  # before np.ndim, which costs 0.25 us
        return float(step), None
    if np.ndim(step) == 0:
        return float(step), None
    if conj:
        raise ValueError("prox_conj takes a scalar sigma")
    s = np.asarray(step, dtype=np.float64)
    batch_shape = op._batch_shape(shape, axis)
    try:
        return 1.0, np.broadcast_to(s, batch_shape)
    except ValueError:
        raise ValueError(f"gamma of shape {s.shape} does not broadcast to the batch shape "
                         f"{tuple(batch_shape)}") from None


def _vec(v):
    if v is None:
        return None
    return np.array(v, dtype=np.float64).reshape(-1)  # a copy: the caller may change v later


class AccuracyWarning(UserWarning):
    """An iterative prox certified less accuracy than asked for (since 1.0):
    inside :func:`inner_accuracy`, a call whose own ``tol`` or ``ztol`` is
    looser than the block's, or one that stopped before it."""


class ConvergenceWarning(AccuracyWarning):
    """An iterative prox stopped at ``max_iter`` before its tolerance (since
    1.0). The message gives ``zerr``, the relative error of $z$ that was
    certified. ``solve(..., warn=False)`` silences one call; the standard
    warning filters the rest."""


# The ztol that inner_accuracy asks for, or None outside it (feedback U2).
_ACCURACY = contextvars.ContextVar("fastprox_inner_accuracy", default=None)


@contextlib.contextmanager
def inner_accuracy(target, factor=0.1):
    r"""Inner accuracy for the iterative operators of a block (since 1.0):
    ``target`` is the accuracy the outer solver needs on $z$, relative to the
    prox's input, and every iterative call in the block that sets neither
    ``tol`` nor ``ztol`` uses ``ztol = factor * target``, so that the inner
    error never decides the outer test.

        with fp.inner_accuracy(1e-5):        # ztol = 1e-6 for the calls below
            z = op.prox(x, gamma)

    A call whose own ``tol`` or ``ztol`` certifies less raises
    :class:`AccuracyWarning`, and one that stops at ``max_iter``
    :class:`ConvergenceWarning`. Blocks nest, and the state is a context
    variable: each thread and asyncio task has its own. Under ``jax.jit`` the
    block in force when the function is traced applies. Yields the ztol."""
    target, factor = float(target), float(factor)
    if not (0.0 < target < float("inf") and 0.0 < factor < float("inf")):
        raise ValueError(f"target and factor must be finite and > 0, got {target} and {factor}")
    ztol = factor * target
    _gap_tol(None, ztol, 0.0)  # its square must not underflow
    token = _ACCURACY.set(ztol)
    try:
        yield ztol
    finally:
        _ACCURACY.reset(token)


@contextlib.contextmanager
def _accuracy(ztol):
    """Sets the inner_accuracy state captured elsewhere (a framework call's
    callback may run on another thread)."""
    token = _ACCURACY.set(ztol)
    try:
        yield
    finally:
        _ACCURACY.reset(token)


def _sq_tol(ztol):
    """The gap tolerance that certifies ztol for the TV operators: ztol^2."""
    return _gap_tol(None, ztol, 0.0)


def _call_tol(tol, ztol, default, from_ztol, warn=True, stacklevel=4):
    """The gap tolerance of an iterative call: its own tol or ztol, else the
    inner_accuracy block's ztol, else the default. from_ztol maps a ztol to
    the operator's tol. An own tolerance looser than the block's warns."""
    if tol is not None and ztol is not None:
        raise ValueError("pass tol or ztol, not both")
    need = _ACCURACY.get()
    if tol is None and ztol is None:
        return default if need is None else from_ztol(need)
    t = float(tol) if ztol is None else from_ztol(ztol)
    if need is not None and warn and t > from_ztol(need):
        own = f"tol={float(tol):g}" if ztol is None else f"ztol={float(ztol):g}"
        warnings.warn(f"{own} certifies less than inner_accuracy's ztol={need:g}, which needs "
                      f"tol={from_ztol(need):g} or below", AccuracyWarning, stacklevel=stacklevel)
    return t


_CONTEXT = object()


def _warn_unconverged(who, zerr, max_iter, stacklevel, need=_CONTEXT):
    """A ConvergenceWarning; need is inner_accuracy's ztol, by default the
    context's (a JAX callback passes the one captured when tracing)."""
    if need is _CONTEXT:
        need = _ACCURACY.get()
    want = "" if need is None else f" (inner_accuracy asks for {need:g})"
    warnings.warn(f"{who} stopped at max_iter={max_iter} before its tolerance; the certified "
                  f"relative error of z is {zerr:.3g}{want}", ConvergenceWarning,
                  stacklevel=stacklevel)


def _gap_tol(tol, ztol, default):
    """The gap tolerance of a call from ``tol=`` or ``ztol=`` (feedback U1):
    the gap tol * |x|^2 / 2 certifies |z - z*| <= sqrt(tol) |x|, so ztol
    asks for tol = ztol^2."""
    if ztol is None:
        return default if tol is None else float(tol)
    if tol is not None:
        raise ValueError("pass tol or ztol, not both")
    ztol = float(ztol)
    if not 0.0 <= ztol < float("inf"):
        raise ValueError(f"ztol must be finite and >= 0, got {ztol}")
    if ztol > 0.0 and ztol * ztol < np.finfo(np.float64).tiny:
        raise ValueError(f"ztol={ztol} is below 1e-154: its square, the gap tolerance, underflows")
    return ztol * ztol


def _zerr(gaps, xx, eps, tiny, n):
    """max_i of r_i + u (1 + r_i) + eta sqrt(n) / |x_i|, r_i = sqrt(2 gap_i) / |x_i|,
    from the per-image gaps and squared norms, with u = eps / 2 the unit
    roundoff and eta = tiny eps / 2 half the smallest subnormal of the output
    dtype (eps and tiny as finfo gives them), for n entries per image: the C
    library's bound (math audit M7). 0 for an image of zeros and for no
    images, NaN when an image holds a NaN (its gap is NaN)."""
    if gaps.size == 0:
        return 0.0
    u, eta = 0.5 * float(eps), 0.5 * float(tiny) * float(eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        nx = np.sqrt(xx)
        r = np.sqrt(2.0 * np.maximum(gaps, 0.0)) / np.where(nx > 0, nx, 1.0)
        b = np.where(nx > 0, r + u * (1.0 + r) + eta * np.sqrt(n) / np.where(nx > 0, nx, 1.0), r)
    return float(np.max(b))


def _deriv_tol(tol):
    """A derivative solve's tolerance for the C API: None is 0, the default."""
    if tol is None:
        return 0.0
    if not float(tol) > 0:
        raise ValueError("tol must be > 0 or None")
    return float(tol)


_MAX_ITER = 10000  # the derivatives' default max_iter, compared by identity below
_NO_SOLVE = DerivInfo(0.0, 0, True, 0.0)  # ctx.deriv of a closed-form derivative


def _deriv_iters(max_iter):
    """An iteration cap: an integer >= 1."""
    if isinstance(max_iter, bool) or int(max_iter) != max_iter or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}")
    return int(max_iter)


def _deriv_ctl(tol, max_iter):
    """Checks a derivative's tol and max_iter (feedback U3: every operator
    takes them); returns the C tolerance."""
    if tol is None and max_iter is _MAX_ITER:  # the defaults: nothing to check
        return 0.0
    _deriv_iters(max_iter)
    return _deriv_tol(tol)


class Operator:
    """Base class: a compiled operator with fixed parameters.

    Subclasses set ``_layout``, a list of ``(name, length, scalar)`` entries
    that split the flat parameter vector into named fields.
    """

    _layout: list = []
    _elementwise = False  # the C operator acts entry by entry (diagonal Jacobian)
    _iterative_deriv = False  # derivatives solve a linear system (isotropic TV)
    _image = False  # an iterative image operator: refine, and the exactness of its derivative
    _constraint = False  # its structure can have a linear constraint (coef and active)

    def __init__(self, handle):
        self._op = handle

    @property
    def struct_kind(self):
        """The kind of the structure of its derivative (since 1.0.2):
        ``"projector"``, ``"weighted"`` or ``"curved"``; see :class:`Structure`."""
        return _STRUCT_KINDS[_C.struct_kind(self._op)]

    @property
    def name(self) -> str:
        return self._op.name

    @property
    def nparams(self) -> int:
        r"""Length of the parameter vector $\theta$."""
        return self._op.nparams

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"

    # -- forward -----------------------------------------------------------
    def prox(self, x, gamma=1.0, *, axis=-1, out=None, threads=0, keep=False, ctx=None,
             copy=False):
        r"""$\operatorname{prox}_{\gamma g}(x)$. With ``keep=True`` returns ``(z, ctx)``.

        ``gamma`` is a scalar, or (since 1.0) an array that broadcasts to the
        batch shape (the shape of ``x`` without ``axis``): one step per row.
        Then ``jvp``'s ``dgamma`` moves every step, and ``vjp``'s
        ``grads.gamma`` is the sum over rows of each row's gradient.

        ``out`` may be ``x`` itself or any array that shares memory with it;
        an overlapping input is copied first (since 1.0; the same for the
        ``out`` of ``jvp`` and ``vjp``). It must be writeable, without zero
        strides."""
        return self._run(x, gamma, axis, out, threads, keep, ctx, copy, conj=False)

    def value(self, x, *, axis=-1, tol=1e-6):
        r"""The value $g(x)$ (since 0.5): one per row along ``axis`` (per image
        for the image operators), a float for a single row or else an array
        of the batch shape. The indicator of a set is 0 when $x$ lies in it,
        each constraint violated by at most
        $\mathrm{tol} \cdot \max(1, \max_i \lvert x_i \rvert)$, and ``inf``
        otherwise; a row with a NaN gives NaN."""
        x = _input(x, True)
        out = np.empty(self._batch_shape(x.shape, axis), np.float64)
        _C.value(self._op, x, out, axis, float(tol))
        return float(out) if out.ndim == 0 else out

    def _batch_shape(self, shape, axis):
        if not shape:
            return ()
        a = operator.index(axis)
        if not -len(shape) <= a < len(shape):
            raise ValueError(f"axis {axis} out of range for {len(shape)} dimensions")
        a %= len(shape)
        return shape[:a] + shape[a + 1:]

    def prox_conj(self, y, sigma=1.0, *, axis=-1, out=None, threads=0, keep=False, ctx=None,
                  copy=False):
        r"""$\operatorname{prox}_{\sigma g^*}(y) = y - \sigma \operatorname{prox}_{g/\sigma}(y/\sigma)$
        (Moreau) for a convex $g$. For the nonconvex penalties the call
        returns the same formula, the Moreau residual, which is not the prox
        of $g^*$ (their $g^*$ is the indicator of $\{0\}$)."""
        return self._run(y, sigma, axis, out, threads, keep, ctx, copy, conj=True)

    def _check_conj(self):
        """Raises when the operator has no Euclidean conjugate (the framework
        wrappers call it before tracing)."""

    def _run(self, x, step, axis, out, threads, keep, ctx, copy, conj):
        axis, threads = _axis_threads(axis, threads)
        x = _input(x, copy)
        z = _output(x, out)
        step, steps = _steps(step, conj, self, x.shape, axis)
        if not keep:
            try:
                _C.prox(self._op, step, x, z, axis, threads, False, None, conj, steps=steps)
            except (TypeError, ValueError):
                x, steps = _restage(out, x, steps)
                _C.prox(self._op, step, x, z, axis, threads, False, None, conj, steps=steps)
            return z
        ctx = self._context(x, axis, threads, ctx)
        with ctx.lock:
            try:
                res = _C.prox(self._op, step, x, z, axis, threads, True, ctx.ws, conj, steps=steps)
            except (TypeError, ValueError):
                x, steps = _restage(out, x, steps)
                res = _C.prox(self._op, step, x, z, axis, threads, True, ctx.ws, conj, steps=steps)
            ctx.info = Info(*res[:3])
            ctx.conj = conj
            ctx.step = step if steps is None else steps
        return z, ctx

    def _context(self, x, axis, threads, ctx):
        if ctx is None or ctx.op is not self or ctx.shape != x.shape or ctx.dtype != x.dtype \
                or ctx.axis != axis or ctx.threads != threads:
            ctx = Context(self, _C.workspace(self._op, x, axis, threads, True), x.shape,
                          x.dtype, axis, threads)
        return ctx

    # -- derivatives -------------------------------------------------------
    def jvp(self, ctx: Context, dx=None, dgamma=0.0, dparams=None, *, out=None, tol=None,
            max_iter=_MAX_ITER, refine=None, branch=None, kink_tol=0.0):
        r"""$J_x \, dx + (\partial z / \partial \gamma) \, d\gamma + (\partial z / \partial \theta) \, d\theta$
        at the saved point.

        ``tol`` and ``max_iter`` (on every operator since 1.0) control iterative
        derivative solves (isotropic TV: see :class:`TVIso`) and are accepted
        and ignored by every other operator, whose derivatives are in closed
        form. ``ctx.deriv`` is then a :class:`DerivInfo`: the solve's residual
        and iterations, and whether the derivative is exact.

        ``refine=ztol`` (since 1.0; iterative image operators, ignored by the
        others) first calls ``ctx.refine(ztol)``: the derivative is then that
        at the refined point. A derivative that is not exact, at a certified
        error of $z$ above 1e-4 (inside :func:`inner_accuracy`, above its
        ztol), raises :class:`AccuracyWarning` once per point.

        ``branch`` (soft thresholding, l1 over a box, SCAD and MCP; since 0.2):
        -1, 0 or +1 per entry. At the entries within ``kink_tol`` of a
        breakpoint (``ctx.kinks(kink_tol)`` nonzero), -1 and +1 take the
        piece on the $x - \varepsilon$ and the $x + \varepsilon$ side of it, so +1
        matches the one-sided difference
        $(\operatorname{prox}(x + h e_i) - \operatorname{prox}(x)) / h$; 0 and all
        other entries keep the default rule."""
        self._check_ctx(ctx)
        if dx is not None:
            dx = _input(dx, True).astype(ctx.dtype, copy=False)
        dout = _output(None, out, ctx.shape, ctx.dtype)
        if dparams is not None:
            dparams = self._flatten(dparams)
        dtol = _deriv_ctl(tol, max_iter)
        if refine is not None and self._image:
            ctx.refine(refine)
        side = _branch(ctx, branch, kink_tol) if branch is not None else _no_branch
        if kink_tol and branch is None:
            _kink_tol(kink_tol)  # still checked without a branch
        it = self._iterative_deriv
        with ctx.lock, side:
            if it:  # the tolerance, the solve and its report as one
                _C.set_deriv_tol(ctx.ws, dtol, int(max_iter))
            try:
                _C.jvp(self._op, ctx.ws, dx, float(dgamma), dparams, dout)
            except (TypeError, ValueError):
                dx, = _restage(out, dx)
                _C.jvp(self._op, ctx.ws, dx, float(dgamma), dparams, dout)
            ctx.deriv = self._deriv_info(ctx) if self._image else _NO_SOLVE
        return dout

    def vjp(self, ctx: Context, g, *, out=None, tol=None, max_iter=_MAX_ITER, refine=None,
            branch=None, kink_tol=0.0):
        r"""($J_x^\top g$, Grads) at the saved point; ``tol``, ``max_iter``,
        ``refine`` and ``branch`` as in :meth:`jvp`."""
        return self._vjp(ctx, g, out, tol, max_iter, refine, branch, kink_tol, True, True, level=4)

    def _vjp(self, ctx, g, out, tol, max_iter, refine, branch, kink_tol, want_gamma, want_params, level=3):
        """vjp; the PyTorch and JAX backwards ask the library for the step's
        and the parameters' sums only when they need them (audit P11), which
        for an elementwise map leaves the gx-only loop. Grads then holds 0.0
        for the step and zeros for the parameters, without their fields."""
        self._check_ctx(ctx)
        g = _input(g, True).astype(ctx.dtype, copy=False)
        gx = _output(None, out, ctx.shape, ctx.dtype)
        gp = np.zeros(self.nparams, np.float64)
        pbuf = gp if want_params and self.nparams else None
        side = _branch(ctx, branch, kink_tol) if branch is not None else _no_branch
        if kink_tol and branch is None:
            _kink_tol(kink_tol)  # still checked without a branch
        dtol = _deriv_ctl(tol, max_iter)
        if refine is not None and self._image:
            ctx.refine(refine)
        it = self._iterative_deriv
        with ctx.lock, side:
            if it:
                _C.set_deriv_tol(ctx.ws, dtol, int(max_iter))
            try:
                gg = _C.vjp(self._op, ctx.ws, g, gx, pbuf, want_gamma)
            except (TypeError, ValueError):
                g, = _restage(out, g)
                gg = _C.vjp(self._op, ctx.ws, g, gx, pbuf, want_gamma)
            ctx.deriv = self._deriv_info(ctx, level) if self._image else _NO_SOLVE
        return gx, Grads(gg, gp, self._fields(gp) if want_params else {})

    def _deriv_info(self, ctx, level=3):
        """ctx.deriv of an image operator, under ctx.lock, and the warning
        for an inexact derivative at a loose point (feedback U4); level is the
        caller's frame for the warning (3: under jvp or _vjp)."""
        res, its = _C.deriv_info(ctx.ws) if self._iterative_deriv else (0.0, 0)
        exact, mu = _C.deriv_exact(ctx.ws)
        if not exact and not ctx.warned:
            need = _ACCURACY.get()
            limit = 1e-4 if need is None else need
            zerr = getattr(ctx.info, "zerr", float("nan"))
            # zerr includes the output's rounding (math audit M7), which a
            # solve to ztol = limit adds on top of it.
            if zerr > limit + 0.5 * float(np.finfo(ctx.dtype).eps) * (1.0 + limit):
                ctx.warned = True
                warnings.warn(f"{type(self).__name__}: the derivative at this point is not exact "
                              f"(certified error of z {zerr:.2g} > {limit:g}"
                              + (f", smoothing {mu:.2g}" if mu > 0 else "") +
                              "); pass refine=ztol to jvp or vjp, or solve to a tighter ztol",
                              AccuracyWarning, stacklevel=level)
        return DerivInfo(res, its, exact, mu)

    def _check_ctx(self, ctx):
        if not isinstance(ctx, Context) or ctx.op is not self:
            raise ValueError("ctx must come from prox(..., keep=True) on this operator")

    def _fields(self, gp: np.ndarray) -> dict:
        fields, k = {}, 0
        for name, length, scalar in self._layout:
            fields[name] = float(gp[k]) if scalar else gp[k:k + length]  # no slice for a scalar
            k += length
        return fields

    def _derived_dparams(self, name, value):
        """Tangents of a derived parameter (``lam``, ``radius``) as tangents
        of the operator's own parameters, a dict; None when name is not one."""
        return None

    def _flatten(self, dparams) -> np.ndarray:
        if isinstance(dparams, dict):
            names = [name for name, _, _ in self._layout]
            lengths = {name: length for name, length, _ in self._layout}
            own = {}
            for name, v in dparams.items():
                if name in lengths:
                    v = np.asarray(v, np.float64)
                    if v.size not in (1, lengths[name]):
                        raise ValueError(f"dparams[{name!r}] has {v.size} entries, {name} has "
                                         f"{lengths[name]}")
                    v = v.reshape(-1) if v.size == lengths[name] else np.broadcast_to(v.reshape(-1), (lengths[name],))
                    own[name] = own.get(name, 0.0) + v
                    continue
                d = self._derived_dparams(name, v)
                if d is None:
                    raise ValueError(f"{type(self).__name__} has no parameter {name!r}; its "
                                     f"parameters are {names}")
                for k, dv in d.items():
                    own[k] = own.get(k, 0.0) + np.broadcast_to(np.asarray(dv, np.float64).reshape(-1),
                                                               (lengths[k],))
            parts = [np.broadcast_to(np.asarray(own.get(name, 0.0), np.float64), (length,))
                     for name, length, _ in self._layout]
            return np.concatenate(parts) if parts else np.zeros(0)
        v = _vec(dparams)
        if v.size != self.nparams:
            raise ValueError(f"dparams has {v.size} entries, {type(self).__name__} has "
                             f"nparams={self.nparams}")
        return v


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


class Soft(Operator):
    r"""$g(z) = \lambda \sum_i w_i \lvert z_i \rvert$ (soft thresholding).
    Parameters: weights (scalar when not given); ``grads.lam`` is also provided."""

    _elementwise = True

    def __init__(self, lam=1.0, weights=None):
        w = _vec(weights)
        super().__init__(_C.soft(float(lam), w))
        self.lam = float(lam)
        self._w = np.ones(1) if w is None else w
        self._w0 = float(self._w[0]) if self._w.size == 1 else None  # _fields without a matmul
        self._layout = [("weights", self._w.size, w is None)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if not self.lam > 0:
            f["lam"] = float("nan")
        else:  # w0 g0 is the one-entry product exactly
            f["lam"] = (self._w0 * float(gp[0]) if self._w0 is not None else float(self._w @ gp)) / self.lam
        return f

    def _derived_dparams(self, name, value):
        if name != "lam":
            return None
        if not self.lam > 0:
            raise ValueError("dparams['lam'] needs lam > 0")
        return {"weights": self._w * (float(value) / self.lam)}


class ElasticNet(Operator):
    r"""$g(z) = \ell_1 \lVert z \rVert_1 + \tfrac{\ell_2}{2} \lVert z \rVert_2^2$.
    Parameters: l1, l2."""

    _elementwise = True

    _layout = [("l1", 1, True), ("l2", 1, True)]

    def __init__(self, l1=1.0, l2=1.0):
        super().__init__(_C.elastic_net(float(l1), float(l2)))


class Huber(Operator):
    r"""$g(z) = \lambda \sum_i h_\delta(z_i)$, $h_\delta(t) = t^2 / (2\delta)$ for
    $\lvert t \rvert \le \delta$ and $\lvert t \rvert - \delta/2$ otherwise.
    Parameters: lam, delta."""

    _elementwise = True

    _layout = [("lam", 1, True), ("delta", 1, True)]

    def __init__(self, lam=1.0, delta=1.0):
        super().__init__(_C.huber(float(lam), float(delta)))


class GroupL2(Operator):
    r"""$g(z) = \lambda \sum_g c_g \lVert z_g \rVert_2$ along the axis. ``groups`` gives a
    group id per entry (None: one group, the l2 norm). Parameters:
    group_weights.

    A group at its kink, $\lVert x_g \rVert_2 = \tau_g = \gamma \lambda c_g$ (within
    ``kink_tol``), kept live with ``branch`` +1 takes the live piece's Jacobian
    at the kink, $u u^T$ with $u = x_g / \lVert x_g \rVert_2$. Its range
    $\operatorname{span}(x_g)$ has no structure descriptor, so
    ``ctx.structure`` raises ValueError there; a group with $x_g = 0$ cannot be
    kept live (ValueError)."""

    _struct_refused = ("a group kept live (branch +1) at or below its threshold has the derivative "
                       "u u^T, u = x_g / ||x_g||, whose range span(x_g) on the group has no structure "
                       "descriptor; pass branch -1 there, or no branch")
    _branch_refused = ("a group with x_g = 0 cannot be kept live (branch +1) at its kink: it has no "
                       "direction x_g / ||x_g||")

    def __init__(self, lam=1.0, groups=None, group_weights=None):
        if groups is not None:
            groups = np.ascontiguousarray(groups, dtype=np.int64).reshape(-1)
            ngroups = int(groups.max()) + 1 if groups.size else 0
        else:
            ngroups = 1
        c = _vec(group_weights)
        super().__init__(_C.group_l2(float(lam), groups, ngroups, c))
        self._layout = [("group_weights", 1 if c is None else c.size, c is None)]


class TreeL2(Operator):
    r"""$g(z) = \ell_1 \lVert z \rVert_1 + \sum_g \eta_g \lVert z_g \rVert_2$ along the
    axis, for groups that are pairwise nested or disjoint (a tree; Bach et al.
    2012, (3.8)). ``groups`` is a sequence of index arrays, in any order; ValueError when two groups
    overlap without nesting. ``group_weights``: None ($\eta = 1$), a scalar, or one
    per group. Parameters: l1, group_weights ($\eta$)."""

    def __init__(self, groups=(), group_weights=None, l1=0.0):
        parts = [np.asarray(g, np.int64).reshape(-1) for g in groups]
        ptr = np.zeros(len(parts) + 1, np.int64)
        ptr[1:] = np.cumsum([p.size for p in parts], dtype=np.int64)
        idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        eta = None if group_weights is None else np.atleast_1d(np.asarray(group_weights,
                                                                          np.float64))
        super().__init__(_C.tree_l2(float(l1), ptr, np.ascontiguousarray(idx), _vec(eta)))
        self._layout = [("l1", 1, True),
                        ("group_weights", 1 if eta is None else eta.size,
                         eta is None or np.ndim(group_weights) == 0)]

    @classmethod
    def sparse_group(cls, l1=1.0, lam=1.0, groups=None, group_weights=None):
        r"""The sparse group lasso
        $\ell_1 \lVert z \rVert_1 + \lambda \sum_g c_g \lVert z_g \rVert_2$ for a
        group id per entry (as in GroupL2); $\eta = \lambda c$."""
        groups = np.asarray(groups, np.int64).reshape(-1)
        ng = int(groups.max()) + 1 if groups.size else 0
        members = [np.flatnonzero(groups == g) for g in range(ng)]
        c = np.ones(1) if group_weights is None else np.atleast_1d(
            np.asarray(group_weights, np.float64))
        return cls(members, lam * c if c.size > 1 else float(lam * c[0]), l1)


class Box(Operator):
    r"""Projection onto $\mathrm{lower} \le z \le \mathrm{upper}$ (scalars or per-entry along the
    axis; infinities allowed). Parameters: lower, upper."""

    _elementwise = True

    def __init__(self, lower=-np.inf, upper=np.inf):
        lo = np.atleast_1d(np.asarray(lower, np.float64))
        hi = np.atleast_1d(np.asarray(upper, np.float64))
        super().__init__(_C.box(0.0, 0.0, _vec(lo), _vec(hi)))
        self._layout = [("lower", lo.size, np.ndim(lower) == 0),
                        ("upper", hi.size, np.ndim(upper) == 0)]


class NonNeg(Operator):
    """Projection onto the nonnegative orthant."""

    _elementwise = True

    def __init__(self):
        super().__init__(_C.nonneg())


class LogBarrier(Operator):
    r"""$g(z) = -\lambda \sum_i \log z_i$, $\lambda > 0$:
    $z = (x + \sqrt{x^2 + 4 \gamma \lambda}) / 2$ (Beck, Lemma 6.5). Parameters: lam."""

    _elementwise = True

    _layout = [("lam", 1, True)]

    def __init__(self, lam=1.0):
        super().__init__(_C.log_barrier(float(lam)))


class L1Box(Operator):
    r"""$g(z) = \lambda \sum_i w_i \lvert z_i \rvert$ restricted to
    $\mathrm{lower} \le z \le \mathrm{upper}$:
    $z = \operatorname{clip}(\operatorname{soft}(x, \gamma \lambda w), \mathrm{lower}, \mathrm{upper})$
    (Beck, Example 6.23). The
    weights and bounds are scalars or one entry per element along the axis.
    Parameters: weights, lower, upper; ``grads.lam`` is also provided."""

    _elementwise = True

    def __init__(self, lam=1.0, lower=-np.inf, upper=np.inf, weights=None):
        w = _vec(weights)
        lo = np.atleast_1d(np.asarray(lower, np.float64))
        hi = np.atleast_1d(np.asarray(upper, np.float64))
        super().__init__(_C.l1_box(float(lam), w, _vec(lo), _vec(hi)))
        self.lam = float(lam)
        self._w = np.ones(1) if w is None else w
        self._w0 = float(self._w[0]) if self._w.size == 1 else None  # _fields without a matmul
        self._layout = [("weights", self._w.size, w is None),
                        ("lower", lo.size, np.ndim(lower) == 0),
                        ("upper", hi.size, np.ndim(upper) == 0)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if not self.lam > 0:
            f["lam"] = float("nan")
        else:
            f["lam"] = (self._w0 * float(gp[0]) if self._w0 is not None
                        else float(self._w @ gp[:self._w.size])) / self.lam
        return f

    def _derived_dparams(self, name, value):
        if name != "lam":
            return None
        if not self.lam > 0:
            raise ValueError("dparams['lam'] needs lam > 0")
        return {"weights": self._w * (float(value) / self.lam)}


class SOC(Operator):
    r"""Projection onto the second-order cone
    $\{(t, y) : \lVert y \rVert_2 \le t\}$ along the axis, with $t$ the first entry
    (Beck, Example 6.37)."""

    _constraint = True

    def __init__(self):
        super().__init__(_C.soc())


class _GroupRadial(Operator):
    """g(z) = sum_g c_g h(||z_g||_2) along the axis for a scalar penalty h:
    each group is scaled by prox_{gamma c_g h}(||x_g||) / ||x_g|| (norm
    composition, Beck, Theorem 6.18). ``groups`` and ``group_weights`` as in
    GroupL2."""

    _kind = 0
    _pname = ""

    def __init__(self, lam, p, groups, group_weights):
        if groups is not None:
            groups = np.ascontiguousarray(groups, dtype=np.int64).reshape(-1)
            ngroups = int(groups.max()) + 1 if groups.size else 0
        else:
            ngroups = 1
        c = _vec(group_weights)
        super().__init__(_C.group_radial(self._kind, float(lam), float(p), groups, ngroups, c))
        self._layout = [("lam", 1, True), (self._pname, 1, True),
                        ("group_weights", 1 if c is None else c.size, c is None)]


class GroupHuber(_GroupRadial):
    r"""$g(z) = \lambda \sum_g c_g H_\delta(\lVert z_g \rVert_2)$, with $H_\delta$ the
    Huber function of Huber:
    $z_g = (1 - \gamma c_g \lambda / \max(\lVert x_g \rVert_2, \delta + \gamma c_g \lambda)) \, x_g$
    (Beck, Example 6.66). Parameters: lam, delta, group_weights."""

    _kind, _pname = 0, "delta"

    def __init__(self, lam=1.0, delta=1.0, groups=None, group_weights=None):
        super().__init__(lam, delta, groups, group_weights)


class GroupSCAD(_GroupRadial):
    r"""Group SCAD: $\sum_g c_g \operatorname{SCAD}(\lVert z_g \rVert_2)$ with
    threshold $\lambda$ and concavity $a > 1$; the prox needs
    $a > 1 + \gamma \max c$ (ValueError otherwise).
    Parameters: lam, a, group_weights."""

    _kind, _pname = 1, "a"

    def __init__(self, lam=1.0, a=3.7, groups=None, group_weights=None):
        super().__init__(lam, a, groups, group_weights)


class GroupMCP(_GroupRadial):
    r"""Group MCP: $\sum_g c_g \operatorname{MCP}(\lVert z_g \rVert_2)$ with
    threshold $\lambda$ and concavity $b > 0$; the prox needs $b > \gamma \max c$
    (ValueError otherwise).
    Parameters: lam, b, group_weights."""

    _kind, _pname = 2, "b"

    def __init__(self, lam=1.0, b=3.0, groups=None, group_weights=None):
        super().__init__(lam, b, groups, group_weights)


class L2Ball(Operator):
    r"""Projection onto $\lVert z \rVert_2 \le \mathrm{radius}$ along the axis.

    ``radius`` is a number, the same for every row, or (since 1.0.3) an array of
    the batch shape, ``x``'s shape without the axis, with one radius per row,
    as in the dual step of TV with a weight per pixel. The operator is then
    built for that batch shape: a call with another raises ValueError
    (:func:`project_l2_ball` broadcasts instead). Its parameter ``radius`` has
    the batch shape, with one gradient per row (``grads.radius``), and equal
    radii give the bits of the single radius.
    Parameters: radius."""

    _constraint = True

    _layout = [("radius", 1, True)]

    def __init__(self, radius=1.0):
        if np.ndim(radius) == 0:
            super().__init__(_C.l2_ball(float(radius)))
            return
        r = np.asarray(radius, np.float64)
        super().__init__(_C.l2_ball_radii(r))
        self.batch_shape = r.shape
        self._layout = [("radius", r.size, False)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if hasattr(self, "batch_shape"):
            f["radius"] = f["radius"].reshape(self.batch_shape)
        return f


class Simplex(Operator):
    r"""Projection onto $\{z \ge 0, \sum_i z_i = \mathrm{radius}\}$ along the axis
    (Condat 2016).
    Parameters: radius."""

    _constraint = True

    _layout = [("radius", 1, True)]

    def __init__(self, radius=1.0):
        super().__init__(_C.simplex(float(radius)))


class L1Ball(Operator):
    r"""Projection onto $\sum_i w_i \lvert z_i \rvert \le \mathrm{radius}$ along the
    axis. Parameters: radius."""

    _constraint = True

    _layout = [("radius", 1, True)]

    def __init__(self, radius=1.0, weights=None):
        super().__init__(_C.l1_ball(float(radius), _vec(weights)))


class LInf(Operator):
    r"""$g(z) = \lambda \lVert z \rVert_\infty$ along the axis. Parameters: lam."""

    _layout = [("lam", 1, True)]

    def __init__(self, lam=1.0):
        super().__init__(_C.linf(float(lam)))


class Max(Operator):
    r"""$g(z) = \lambda \max_i z_i$ along the axis: $z = \min(x, \tau)$ by the
    Moreau identity with the simplex. Parameters: lam."""

    _layout = [("lam", 1, True)]

    def __init__(self, lam=1.0):
        super().__init__(_C.max(float(lam)))


class SumLargest(Operator):
    r"""$g(z) = \lambda$ (sum of the $k$ largest $z_i$) along the axis, $k$ at
    most the axis length; with absolute=True the $k$ largest $\lvert z_i \rvert$
    (any $k$; $k \ge n$ is $\lambda \lVert z \rVert_1$). Parameters: lam."""

    _layout = [("lam", 1, True)]

    def __init__(self, lam=1.0, k=1, absolute=False):
        super().__init__(_C.sum_largest(float(lam), operator.index(k), bool(absolute)))


class Hyperplane(Operator):
    r"""Projection onto $\{a^\top z = b, \ \mathrm{lower} \le z \le \mathrm{upper}\}$
    along the axis (Beck, Theorem 6.27): $a$ is a scalar or one entry per element (None: all ones),
    the box as in Box (unbounded by default). Raises ValueError when the set
    is empty for the axis length. Parameters: b, a, lower, upper."""

    _constraint = True

    _inequality = False

    def __init__(self, a=None, b=0.0, lower=-np.inf, upper=np.inf):
        av = None if a is None else np.atleast_1d(np.asarray(a, np.float64))
        lo = np.atleast_1d(np.asarray(lower, np.float64))
        hi = np.atleast_1d(np.asarray(upper, np.float64))
        super().__init__(_C.hyperplane(_vec(av), float(b), _vec(lo), _vec(hi), self._inequality))
        self._layout = [("b", 1, True),
                        ("a", 1 if av is None else av.size, a is None or np.ndim(a) == 0),
                        ("lower", lo.size, np.ndim(lower) == 0),
                        ("upper", hi.size, np.ndim(upper) == 0)]


class HalfSpace(Hyperplane):
    r"""Projection onto $\{a^\top z \le b, \ \mathrm{lower} \le z \le \mathrm{upper}\}$
    along the axis; the box projection when it satisfies the constraint, else as Hyperplane.
    Parameters: b, a, lower, upper."""

    _inequality = True


class Isotonic(Operator):
    r"""Projection onto the monotone cone along the axis (pool-adjacent-
    violators), minimising $\sum_i w_i (z_i - x_i)^2$. Parameters: weights,
    all > 0 with min/max >= 1e-100 (since 1.0).

    With unequal weights the fit is the projection in the metric $W$, and
    :meth:`prox_conj` raises ``ValueError`` (since 1.0.1): $y - P(y)$ is not
    the prox of the Euclidean conjugate, though $W(y - P(y))$ lies in the
    polar cone. Equal weights keep the conjugate."""

    def __init__(self, weights=None, increasing=True):
        w = _vec(weights)
        super().__init__(_C.isotonic(w, bool(increasing)))
        self._layout = [] if w is None else [("weights", w.size, False)]
        self._metric = w is not None and bool(np.any(w != w.flat[0]))
        self._weights = w  # the metric of its structure ("weighted")

    def prox_conj(self, y, sigma=1.0, **kwargs):
        self._check_conj()
        return super().prox_conj(y, sigma, **kwargs)

    def _check_conj(self):
        if self._metric:
            raise ValueError("Isotonic with unequal weights projects in the weighted metric and "
                             "has no Euclidean conjugate; W (y - prox(y)) is its polar-cone part")


class SortedL1(Operator):
    r"""The sorted $\ell_1$ norm (OWL, SLOPE; since 1.0) along the axis:

    $$g(z) = \sum_k w_k \lvert z \rvert_{(k)}, \qquad \lvert z \rvert_{(1)} \ge \lvert z \rvert_{(2)} \ge \dots$$

    the magnitudes in decreasing order, with ``weights`` $w_1 \ge w_2 \ge
    \dots \ge 0$: one per entry of the axis, or a scalar (then it is
    soft thresholding, bit for bit). By a sort and pool-adjacent-violators
    (Bogdan et al., 2015), $O(n \log n)$. On singular values it is the
    weighted nuclear norm: :class:`WeightedNuclearNorm`. Parameters:
    weights."""

    def __init__(self, weights):
        w = _vec(weights)
        if w is None or w.size == 0:
            raise ValueError("SortedL1 needs weights")
        super().__init__(_C.sorted_l1(w))
        self._layout = [("weights", w.size, w.size == 1)]


class TV1D(Operator):
    r"""$g(z) = \sum_i w_i \lvert z_{i+1} - z_i \rvert$ along the axis (1D total
    variation).
    ``weights``: scalar or one per edge (axis length - 1). ``method``: "auto"
    (Condat's algorithm, taut string when it backtracks too much), "condat"
    or "taut_string". Parameters: weights."""

    def __init__(self, weights=None, method="auto"):
        w = _vec(weights)
        if method not in _TV1D_METHODS:
            raise ValueError(f"method must be one of {sorted(_TV1D_METHODS)}")
        super().__init__(_C.tv1d(w, _TV1D_METHODS[method]))
        self._layout = [("weights", 1 if w is None else w.size,
                         weights is None or np.ndim(weights) == 0)]


class TV1DBall(Operator):
    r"""Projection onto $\{z : \sum_i w_i \lvert z_{i+1} - z_i \rvert \le \alpha\}$
    along the axis (Beck, Theorem 6.30): $x$ when inside, else the 1D TV prox at
    the step where the TV equals $\alpha$. Weights as in TV1D. Parameters: alpha, weights."""

    _constraint = True

    def __init__(self, alpha=1.0, weights=None):
        w = _vec(weights)
        super().__init__(_C.tv1d_ball(float(alpha), w))
        self._layout = [("alpha", 1, True),
                        ("weights", 1 if w is None else w.size, w is None or w.size == 1)]


class TV1DL2(Operator):
    r"""$g(z) = \lVert W D z \rVert_2 = \sqrt{\sum_i w_i^2 (z_{i+1} - z_i)^2}$ along
    the axis:
    1D TV with the l2 norm of the differences (Newton on the dual trust-region
    problem, to rounding). Weights as in TV1D; a positive weight below
    2^-511 times the largest raises ValueError (since 1.0.1). Parameters:
    weights."""

    def __init__(self, weights=None):
        w = _vec(weights)
        super().__init__(_C.tv1d_l2(w))
        self._layout = [("weights", 1 if w is None else w.size,
                         weights is None or np.ndim(weights) == 0)]


class _ImageOperator(Operator):
    """Iterative operator on the last ``ndim`` axes (see :class:`TVAniso`)."""

    _image = True

    def __init__(self, handle, ndim):
        super().__init__(handle)
        self.ndim = int(ndim)
        self._layout = [("weights", self.ndim, False)]  # one gradient per axis

    def _batch_shape(self, shape, axis):
        if len(shape) < self.ndim:
            raise ValueError(f"{type(self).__name__} needs at least {self.ndim} axes")
        return shape[:len(shape) - self.ndim]

    _default_tol = 1e-6

    def prox(self, x, gamma=1.0, *, out=None, threads=0, keep=False, ctx=None, copy=False,
             tol=None, ztol=None, max_iter=1000, warm_start=None, warm=False):
        r"""$\operatorname{prox}_{\gamma g}(x)$; see the class docstring. ``gamma``
        may be (since 1.0) an array that broadcasts to the batch shape: one
        step per image. ``tol`` (default 1e-6) or ``ztol`` (since 1.0; not
        both) sets the accuracy: ``ztol`` is the relative error of $z$ to
        certify, $\lVert z - z^* \rVert_2 \le \mathrm{ztol}\,\lVert x \rVert_2$ per image, for the
        solver's iterate; the array returned adds its rounding to the dtype
        (``info.zerr``), and a positive ``ztol`` below the dtype's unit roundoff
        raises :class:`AccuracyWarning` (since 1.0.1)."""
        z, ctx, _ = self._iter(x, gamma, out, threads, keep, ctx, copy, False, tol, ztol,
                               max_iter, warm_start, warm, keep or ctx is not None)
        return (z, ctx) if keep else z

    def prox_conj(self, y, sigma=1.0, *, out=None, threads=0, keep=False, ctx=None, copy=False,
                  tol=None, ztol=None, max_iter=1000, warm_start=None, warm=False):
        r"""$\operatorname{prox}_{\sigma g^*}(y) = y - \sigma \operatorname{prox}_{g/\sigma}(y/\sigma)$
        (Moreau); ``tol`` and ``ztol`` as in :meth:`prox`, relative to $y$."""
        z, ctx, _ = self._iter(y, sigma, out, threads, keep, ctx, copy, True, tol, ztol,
                               max_iter, warm_start, warm, keep or ctx is not None)
        return (z, ctx) if keep else z

    def solve(self, x, gamma=1.0, *, out=None, threads=0, copy=False, tol=None, ztol=None,
              max_iter=1000, warm_start=None, ctx=None, warm=False, warn=True):
        """``(z, info)`` with ``info`` an :class:`IterInfo` (gap, certified
        error and dual); ``tol`` and ``ztol`` as in :meth:`prox`.
        ``warn=False`` (since 1.0) silences this call's
        :class:`ConvergenceWarning` and :class:`AccuracyWarning`, since
        ``info.converged`` and ``info.zerr`` report the same."""
        z, _, info = self._iter(x, gamma, out, threads, False, ctx, copy, False, tol, ztol,
                                max_iter, warm_start, warm, True, warn)
        return z, info

    def _from_ztol(self, x, ztol):
        """The C tolerance that certifies ztol: ztol^2."""
        return _gap_tol(None, ztol, 0.0)

    def _refine_tol(self, tol, ztol):
        """The C tolerance of a refine, from tol or ztol (the input is not at hand)."""
        return _gap_tol(tol, ztol, self._default_tol)

    def _iter_info(self, ws, shape, gap, iters, ties, conv):
        """The IterInfo of the last call on ws: the dual and the certified error."""
        dual = np.empty((self.ndim, *shape), np.float64)
        _C.get_dual(ws, dual)
        zerrs = np.empty(math.prod(shape[:len(shape) - self.ndim]), np.float64)
        _C.image_info(ws, None, None, zerrs, zerrs.size)
        return IterInfo(gap, iters, ties, conv, dual, float(zerrs.max()) if zerrs.size else 0.0)

    def _tol(self, x, tol, ztol, warn=True):
        """The C tolerance for tol=, ztol= or inner_accuracy."""
        return _call_tol(tol, ztol, self._default_tol, lambda z: self._from_ztol(x, z), warn,
                         stacklevel=5)  # _call_tol, _tol, _iter, prox: the caller

    def _iter(self, x, step, out, threads, keep, ctx, copy, conj, tol, ztol, max_iter,
              warm_start, warm, want_info, warn=True):
        _, threads = _axis_threads(-1, threads)
        x = _input(x, copy)
        if x.ndim < self.ndim:
            raise ValueError(f"{type(self).__name__}(ndim={self.ndim}) needs arrays with at "
                             f"least {self.ndim} dimensions")
        z = _output(x, out)
        step, steps = _steps(step, conj, self, x.shape, -1)
        t = self._tol(x, tol, ztol, warn)  # validates first
        _check_floor(tol, ztol, np.finfo(x.dtype).eps, x.dtype.name, warn, stacklevel=4)
        tol = t

        def call(ws):
            nonlocal x, steps
            _C.set_warm(ws, bool(warm))
            if warm_start is not None:
                _C.set_dual(ws, np.asarray(warm_start, np.float64))
            try:
                res = _C.prox(self._op, step, x, z, -1, threads, keep, ws, conj, float(tol),
                              int(max_iter), steps=steps)
            except (TypeError, ValueError):
                x, steps = _restage(out, x, steps)
                res = _C.prox(self._op, step, x, z, -1, threads, keep, ws, conj, float(tol),
                              int(max_iter), steps=steps)
            gap, iters, ties, conv = res
            info = self._iter_info(ws, x.shape, gap, iters, ties, conv) if want_info else None
            if warn and not conv:
                if info is None:
                    zerrs = np.empty(math.prod(x.shape[:x.ndim - self.ndim]), np.float64)
                    _C.image_info(ws, None, None, zerrs, zerrs.size)
                    zerr = float(zerrs.max()) if zerrs.size else 0.0
                else:
                    zerr = info.zerr
                _warn_unconverged(type(self).__name__, zerr, max_iter, stacklevel=5)
            return info

        if keep or ctx is not None:
            ctx = self._context(x, -1, threads, ctx)
            with ctx.lock:  # warm state, the dual and the info belong to one call
                info = call(ctx.ws)
                ctx.info = info
                ctx.warned = False  # a new point
                ctx.conj = conj
                ctx.step = step if steps is None else steps
            return z, ctx, info
        return z, None, call(_C.workspace(self._op, x, -1, threads, False))


class TVAniso(_ImageOperator):
    r"""Anisotropic total variation of 2D or 3D images, on the last ``ndim``
    axes and batched over the others:

    $$g(z) = \sum_a w_a \sum_p \beta_{a,p} \lvert z_{p + e_a} - z_p \rvert$$

    with optional edge weights $\beta \ge 0$ (since 0.3; 1 without them) of shape
    (ndim, *image shape), ``beta[a, p]`` weighting the edge from $p$ to its
    forward neighbour along $a$ (the last entries along $a$ are unused), for spatially
    varying regularisation; the operator then takes only images of that
    shape.
    Iterative (accelerated dual block methods with exact 1D TV steps): each
    image stops when its duality gap is at most $\mathrm{tol} \cdot \lVert x \rVert_2^2 / 2$,
    which certifies $\lVert z - z^* \rVert_2 \le \sqrt{\mathrm{tol}}\,\lVert x \rVert_2$:
    the default 1e-6 gives $z$ to 1e-3 relative, ``tol=1e-10`` to 1e-5.
    ``ztol=`` (since 1.0) asks for that relative error directly, and
    ``info.zerr`` reports the one certified for the array returned, its
    rounding to the dtype included (since 1.0.1; see "Inexact proxes inside
    outer solvers" in the API docs).
    ``prox`` returns ``z`` (or ``(z, ctx)`` with ``keep=True``, where
    ``ctx.info`` is an :class:`IterInfo`). ``warm_start=dual`` starts from a
    dual (``IterInfo.dual``); with ``ctx=`` and ``warm=True`` a call starts from
    the dual of the previous call on that context. Parameters: weights (one
    per axis, or a scalar for all), and edge_weights when given (a gradient of
    their shape, zero at the unused entries)."""

    def __init__(self, ndim=2, weights=None, edge_weights=None):
        if ndim not in (2, 3):
            raise ValueError("ndim must be 2 or 3")
        if edge_weights is None:
            super().__init__(_C.tv_aniso(int(ndim), _vec(weights)), ndim)
            return
        b = np.asarray(edge_weights, np.float64)
        if b.ndim != ndim + 1 or b.shape[0] != ndim:
            raise ValueError(f"edge_weights must have shape (ndim, *image shape) with ndim = {ndim}")
        super().__init__(_C.tv_aniso_weighted(int(ndim), _vec(weights), b), ndim)
        self.image_shape = b.shape[1:]
        self._layout = [("weights", self.ndim, False), ("edge_weights", b.size, False)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if "edge_weights" in f:
            f["edge_weights"] = f["edge_weights"].reshape((self.ndim, *self.image_shape))
        return f


class GraphTV(_ImageOperator):
    r"""Total variation on a graph, on the last axis (length ``n``) and batched
    over the others:

    $$g(z) = \sum_e w_e \lvert z_u - z_v \rvert \quad \text{over the edges } e = (u, v)$$

    ``edges`` is an array of shape (m, 2) of node indices, $u \ne v$ (repeated
    edges add); ``weights`` a scalar or one per edge, all $\ge 0$. By parametric
    max-flow (Chambolle and Darbon; Hochbaum), each part of the graph cut at
    its mean value: exact up to rounding where a part ends at a trivial cut,
    else within $\mathrm{tol} \cdot (\max x - \min x)$ at every node, so ``tol=0`` (the
    default) asks for the solution to rounding. ``ztol=`` (since 1.0) asks for
    $\lVert z - z^* \rVert_2 \le \mathrm{ztol}\,\lVert x \rVert_2$ per signal instead,
    through that bound, and ``info.zerr`` is the error the gap certifies, as
    for :class:`TVAniso`. ``info.gap`` is the duality
    gap with the flow as the dual, ``info.iters`` the number of max-flow
    solves; ``info.dual`` (shape (1, *x.shape)) is $q$ with $z = x - q$. Warm
    starts have no effect. With ``tol=0`` ``jvp`` and ``vjp`` are exact:
    averages over the regions where $z$ is constant. With ``tol > 0`` the
    solver may stop a part at its mean before it is split, and the
    derivatives are those of the regions it stopped at, accurate only as far
    as those regions are the solution's; use ``tol=0`` when derivatives
    matter. Parameters: weights.

    Kinks (since 0.4) are edges: ``ctx.kinks`` and ``branch`` have the
    shape of x with the last axis over the edges, in the order of
    ``edges``. An edge is at a kink when its ends are equal and the
    solver's flow on it is on its bound (on a graph with cycles the flow is
    not unique; this is the one behind ``info.gap``). The mask is then the
    edges biactive in that flow: on a graph with cycles it can flag edges
    where the prox is smooth, and a branch override there may select no
    piece the prox has (since 1.0.1). -1 joins its ends (the
    default), +1 keeps them apart; a region splits only where every edge
    across the split is kept apart."""


    _make = staticmethod(_C.graph_tv)

    @property
    def _kink_sites(self):
        return len(self.edges)

    def __init__(self, n, edges, weights=None):
        e = np.ascontiguousarray(edges, dtype=np.int64)
        if e.size and (e.ndim != 2 or e.shape[1] != 2):
            raise ValueError("edges must have shape (m, 2)")
        w = _vec(weights)
        if w is not None and w.size == 0 and e.size == 0:
            w = None  # no edges: nothing to weigh
        super().__init__(self._make(int(n), e.reshape(-1), w), 1)
        self.n = int(n)
        self.edges = e.reshape(-1, 2)
        self._w = np.ones(1) if w is None else w
        self._layout = [("weights", self._w.size, w is None)]

    _default_tol = 0.0

    def _refine_tol(self, tol, ztol):
        """A refine without the input at hand: the exact solve, tol = 0, which
        meets every ztol (or the tol given)."""
        _gap_tol(tol, ztol, 0.0)  # validates
        return 0.0 if tol is None else float(tol)

    def _from_ztol(self, x, ztol):
        """``tol`` bounds each node's error by tol (max x - min x), so
        |z - z*| <= sqrt(n) tol (max x - min x), and ztol asks for
        tol = ztol min_i |x_i| / (sqrt(n) (max x_i - min x_i))."""
        _gap_tol(None, ztol, 0.0)  # validates ztol
        ztol = float(ztol)
        xs = x.reshape(-1, x.shape[-1]) if x.size else np.zeros((0, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            span = np.max(xs, axis=1, initial=-np.inf) - np.min(xs, axis=1, initial=np.inf)
            norm = np.sqrt(np.sum(np.square(xs, dtype=np.float64), axis=1))
            t = ztol * norm / (np.sqrt(xs.shape[1]) * span)
        t = t[np.isfinite(t)]  # constant signals (exact at any tol) and NaN ones
        return float(np.min(t)) if t.size else 0.0


class TreeTV(GraphTV):
    r"""Total variation on a tree or forest, on the last axis (length ``n``)
    and batched over the others: :class:`GraphTV`'s penalty for ``edges``
    that form a forest (no cycles or repeated edges, any order and
    orientation; a chain is a tree). By dynamic programming (Kolmogorov, Pock
    and Rolinek), $O(n \log n)$ and exact up to rounding; ``tol`` and
    ``max_iter`` are ignored and ``info.iters`` is 1. ``info.gap``,
    ``info.dual``, the derivatives and the kinks are those of
    :class:`GraphTV`, with the flow unique on a forest. Parameters: weights."""

    _make = staticmethod(_C.tree_tv)

    def _tol(self, x, tol, ztol, warn=True):
        """Exact: every tolerance is met, inside inner_accuracy too."""
        if tol is not None and ztol is not None:
            raise ValueError("pass tol or ztol, not both")
        if ztol is not None:
            _gap_tol(None, ztol, 0.0)
        return 0.0


class TVIso(_ImageOperator):
    r"""Isotropic total variation of 2D or 3D images, on the last ``ndim`` axes
    and batched over the others:

    $$g(z) = \sum_p \alpha_p \lVert (w_0 D_0 z, \dots, w_{\mathrm{ndim}-1} D_{\mathrm{ndim}-1} z)_p \rVert_2$$

    with forward differences (zero past the last entry); the weights scale
    each axis inside the norm (e.g. voxel spacing), and the optional pixel
    weights $\alpha \ge 0$ (since 0.3; 1 without them) each pixel's term, for
    spatially varying regularisation. With pixel weights the operator takes
    only images of their shape. Iterative (fast gradient
    projection on the dual), with the gap, warm starts and ``keep`` as in
    :class:`TVAniso`; the dual ``u`` (``IterInfo.dual``) has
    $\lVert u_p \rVert_2 \le \gamma \alpha_p$ and $z = x - \sum_a w_a D_a^\top u_a$.
    ``jvp`` and ``vjp`` solve a linear system by conjugate gradients to relative residual ``tol`` and record the residual
    and iterations reached in ``ctx.deriv``; by default (``tol=None``) they
    stop at the relative error of $z$ that the prox's gap certifies,
    $\sqrt{2\,\mathrm{gap}} / \lVert x \rVert_2$, and at $10^{-10}$ at the tightest.
    Parameters: weights, and pixel_weights when given (a gradient of their
    shape)."""

    _iterative_deriv = True

    def __init__(self, ndim=2, weights=None, pixel_weights=None):
        if ndim not in (2, 3):
            raise ValueError("ndim must be 2 or 3")
        if pixel_weights is None:
            super().__init__(_C.tv_iso(int(ndim), _vec(weights)), ndim)
            return
        a = np.asarray(pixel_weights, np.float64)
        if a.ndim != ndim:
            raise ValueError(f"pixel_weights must have ndim = {ndim} axes, the image shape")
        super().__init__(_C.tv_iso_weighted(int(ndim), _vec(weights), a), ndim)
        self.image_shape = a.shape
        self._layout = [("weights", self.ndim, False), ("pixel_weights", a.size, False)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if "pixel_weights" in f:
            f["pixel_weights"] = f["pixel_weights"].reshape(self.image_shape)
        return f



class _Pointwise(Operator):
    """Nonconvex pointwise map: ``prox`` and ``prox_conj`` take ``tie`` ("nonzero",
    the default, or "zero"), the minimiser returned where the prox is
    set-valued; with ``keep=True``, ``ctx.info.ties`` counts the entries that
    sat on a tie. ``prox_conj`` is the Moreau formula y - sigma prox(y/sigma),
    not the prox of the conjugate, for these nonconvex functions."""

    _elementwise = True

    def prox(self, x, gamma=1.0, *, axis=-1, out=None, threads=0, keep=False, ctx=None,
             copy=False, tie="nonzero"):
        return self._run_tie(x, gamma, axis, out, threads, keep, ctx, copy, False, tie)

    def prox_conj(self, y, sigma=1.0, *, axis=-1, out=None, threads=0, keep=False, ctx=None,
                  copy=False, tie="nonzero"):
        return self._run_tie(y, sigma, axis, out, threads, keep, ctx, copy, True, tie)

    def _run_tie(self, x, step, axis, out, threads, keep, ctx, copy, conj, tie):
        t = _tie(tie)
        axis, threads = _axis_threads(axis, threads)
        x = _input(x, copy)
        z = _output(x, out)
        step, steps = _steps(step, conj, self, x.shape, axis)
        if not keep:
            try:
                _C.prox(self._op, step, x, z, axis, threads, False, None, conj, tie=t, steps=steps)
            except (TypeError, ValueError):
                x, steps = _restage(out, x, steps)
                _C.prox(self._op, step, x, z, axis, threads, False, None, conj, tie=t, steps=steps)
            return z
        ctx = self._context(x, axis, threads, ctx)
        with ctx.lock:
            try:
                res = _C.prox(self._op, step, x, z, axis, threads, True, ctx.ws, conj, tie=t, steps=steps)
            except (TypeError, ValueError):
                x, steps = _restage(out, x, steps)
                res = _C.prox(self._op, step, x, z, axis, threads, True, ctx.ws, conj, tie=t, steps=steps)
            ctx.info = Info(*res[:3])
            ctx.conj = conj
            ctx.step = step if steps is None else steps
        return z, ctx


class L0(_Pointwise):
    r"""$g(z) = \lambda \sum_i w_i [z_i \ne 0]$ (hard thresholding at
    $\sqrt{2 \gamma \lambda w_i}$). The map jumps there, from 0 to the
    threshold, and the derivative at the jump is the selected branch's, a
    convention. Parameters: weights (the map is piecewise constant in them)."""

    def __init__(self, lam=1.0, weights=None):
        w = _vec(weights)
        super().__init__(_C.l0(float(lam), w))
        self._layout = [("weights", 1 if w is None else w.size, w is None or w.size == 1)]


class Lq(_Pointwise):
    r"""$g(z) = \lambda \sum_i w_i \lvert z_i \rvert^q$ with $0 < q < 1$ (closed form
    for $q = 1/2$ and $2/3$, safeguarded Newton otherwise). The map jumps from
    0 to $\beta = (2c(1 - q))^{1/(2-q)}$, $c = \gamma\lambda w_i$, at
    $\lvert x_i \rvert = \beta + c q \beta^{q-1}$, and the derivative at the jump
    is the selected branch's, a convention. Parameters: weights;
    ``grads.lam`` is also provided."""

    def __init__(self, lam=1.0, q=0.5, weights=None):
        w = _vec(weights)
        super().__init__(_C.lq(float(lam), float(q), w))
        self.lam = float(lam)
        self._w = np.ones(1) if w is None else w
        self._w0 = float(self._w[0]) if self._w.size == 1 else None  # _fields without a matmul
        self._layout = [("weights", self._w.size, w is None or w.size == 1)]

    def _fields(self, gp):
        f = super()._fields(gp)
        if not self.lam > 0:
            f["lam"] = float("nan")
        else:
            f["lam"] = (self._w0 * float(gp[0]) if self._w0 is not None else float(self._w @ gp)) / self.lam
        return f

    def _derived_dparams(self, name, value):
        if name != "lam":
            return None
        if not self.lam > 0:
            raise ValueError("dparams['lam'] needs lam > 0")
        return {"weights": self._w * (float(value) / self.lam)}


class SCAD(_Pointwise):
    r"""$g(z) = \sum_i w_i \operatorname{SCAD}(z_i)$, the SCAD penalty (Fan and Li
    2001) with threshold $\lambda$ and concavity $a > 1$; entry $i$ is the
    unweighted map at the step $\gamma w_i$. The prox needs
    $a > 1 + \gamma \max(w)$ (ValueError otherwise). Parameters: lam, a, and
    weights when given (a scalar or one per element along the axis)."""

    def __init__(self, lam=1.0, a=3.7, weights=None):
        w = _vec(weights)
        super().__init__(_C.scad(float(lam), float(a), w))
        self._layout = [("lam", 1, True), ("a", 1, True)]
        if w is not None:
            self._layout.append(("weights", w.size, w.size == 1))


class MCP(_Pointwise):
    r"""$g(z) = \sum_i w_i \operatorname{MCP}(z_i)$, the minimax concave penalty
    (Zhang 2010) with threshold $\lambda$ and concavity $b > 0$
    ($w \operatorname{MCP}(\lambda, b) = \operatorname{MCP}(w \lambda, b/w)$).
    The prox needs $b > \gamma \max(w)$ (ValueError otherwise). Parameters: lam,
    b, and weights when given."""

    def __init__(self, lam=1.0, b=3.0, weights=None):
        w = _vec(weights)
        super().__init__(_C.mcp(float(lam), float(b), w))
        self._layout = [("lam", 1, True), ("b", 1, True)]
        if w is not None:
            self._layout.append(("weights", w.size, w.size == 1))


class LogPenalty(_Pointwise):
    r"""$g(z) = \lambda \sum_i \log(1 + \lvert z_i \rvert / \varepsilon)$,
    $\varepsilon > 0$. The map is Lipschitz for $\gamma\lambda < \varepsilon^2$,
    Hölder-½ at $\lvert x \rvert = \varepsilon$ for $\gamma\lambda = \varepsilon^2$,
    and jumps at its tie above; there the derivative is the selected branch's,
    a convention. Parameters: lam, eps."""

    _layout = [("lam", 1, True), ("eps", 1, True)]

    def __init__(self, lam=1.0, eps=1.0):
        super().__init__(_C.log_penalty(float(lam), float(eps)))


# ---------------------------------------------------------------------------
# Spectral operators
# ---------------------------------------------------------------------------

_SPECTRAL_KINDS = {"svd": 0, "eigh": 1}


class SpectralContext:
    """Structure saved by ``Spectral.prox(..., keep=True)``: the decomposition,
    the prox of the spectrum, and the inner operator's context."""

    __slots__ = ("op", "u", "s", "vt", "z", "inner", "shape", "deriv")

    def __init__(self, op, u, s, vt, z, inner, shape):
        self.op, self.u, self.s, self.vt, self.z, self.inner, self.shape = op, u, s, vt, z, inner, shape
        self.deriv = None  # (0.0, 0) after a derivative, as for the closed-form operators

    @property
    def info(self) -> Info:
        """The inner prox call's certificate (ties on the spectrum)."""
        return self.inner.info

    def structure(self, branch=None, kink_tol=0.0):
        """Spectral operators have no structure query (since 1.0.2): their
        structure lives in the clusters of the spectrum, which the
        decomposition determines. Raises TypeError."""
        raise TypeError(f"{type(self.op).__name__} has no structure query: use ctx.inner.structure() "
                        "for the structure on the spectrum")


class Spectral:
    r"""An operator on the singular values (``kind="svd"``) or the eigenvalues
    (``kind="eigh"``, symmetric matrices) of each matrix of a batch (since 1.0):
    $g(X) = h(\sigma(X))$ with $h$ the wrapped operator, so that

    $$\operatorname{prox}_{\gamma g}(X) = U \operatorname{diag}(\operatorname{prox}_{\gamma h}(s)) V^\top
    \quad \text{for} \quad X = U \operatorname{diag}(s) V^\top.$$

    ``op`` must be absolutely symmetric for singular values (``Soft`` gives the
    nuclear norm, ``L1Ball`` the nuclear-norm ball, ``LInf`` the spectral
    norm, a symmetric ``Box`` the spectral-norm ball, and the nonconvex maps
    low-rank penalties) and permutation invariant for eigenvalues (also
    ``NonNeg``: the PSD cone, ``Simplex``: the spectraplex, ``LogBarrier``:
    $-\lambda \log\det$). The decomposition and the matrix products are NumPy's
    (``numpy.linalg.svd``, ``eigh``); the derivatives come from the C core, also
    where singular values repeat or sit on a threshold, where autograd through
    an SVD fails. Between two distinct values the derivative holds their
    divided difference, to rounding that grows as one over their gap (since
    1.0.1 also across a breakpoint of the scalar map between them). An ``eigh`` input that is not symmetric is replaced by
    $(X + X^\top)/2$.
    """

    kind = "svd"  # the class's kind, read by the framework wrappers before building

    @property
    def struct_kind(self):
        """None (since 1.0.2): spectral operators have no structure query
        (:meth:`SpectralContext.structure`)."""
        return None

    def __init__(self, op: Operator, kind="svd"):
        if kind not in _SPECTRAL_KINDS:
            raise ValueError(f"kind must be one of {sorted(_SPECTRAL_KINDS)}")
        if not isinstance(op, Operator) or isinstance(op, _ImageOperator):
            raise TypeError("op must be a fastprox operator acting on vectors")
        if not _C.spectral_check(op._op, _SPECTRAL_KINDS[kind]):
            what = "absolutely symmetric (singular values)" if kind == "svd" \
                else "permutation invariant (eigenvalues)"
            raise ValueError(f"{op!r} is not {what}: its weights must be equal. For weights "
                             "in sorted order, sum_k w_k sigma_k with w nonincreasing, use "
                             "SortedL1(w) or WeightedNuclearNorm(w)")
        self.op = op
        self.kind = kind

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.op!r}, kind={self.kind!r})"

    @property
    def nparams(self) -> int:
        return self.op.nparams

    # The parameters are the inner operator's.
    @property
    def _layout(self):
        return self.op._layout

    def _fields(self, gp):
        return self.op._fields(gp)

    def _flatten(self, dparams):
        if isinstance(dparams, dict):
            dparams = dict(dparams)
            for name in [k for k in dparams if not any(k == f for f, _, _ in self.op._layout)]:
                d = self._derived_dparams(name, dparams[name])
                if d is not None:
                    del dparams[name]
                    for k, v in d.items():
                        dparams[k] = np.asarray(dparams.get(k, 0.0), np.float64) + v
        return self.op._flatten(dparams)

    def _derived_dparams(self, name, value):
        return None

    def _matrices(self, x, copy):
        x = _input(x, copy)
        if x.ndim < 2:
            raise ValueError("spectral operators act on matrices: the last two axes")
        if self.kind == "eigh":
            if x.shape[-1] != x.shape[-2]:
                raise ValueError("kind='eigh' needs square matrices")
            x = (x + np.swapaxes(x, -1, -2)) / 2
        return x

    def _decompose(self, x):
        if self.kind == "svd":
            return np.linalg.svd(x, full_matrices=False)
        s, q = np.linalg.eigh(x)
        return q, s, np.swapaxes(q, -1, -2)

    # -- forward -----------------------------------------------------------
    def prox(self, x, gamma=1.0, *, threads=0, keep=False, ctx=None, copy=False):
        r"""$\operatorname{prox}_{\gamma g}(X)$ of each matrix in the last two axes.
        With ``keep=True`` returns ``(Z, ctx)``."""
        x = self._matrices(x, copy)
        u, s, vt = self._decompose(x)
        return self._prox_from(u, s, vt, gamma, threads, keep, ctx, x.shape)

    def prox_from(self, u, s, vh, gamma=1.0, *, threads=0, keep=False, ctx=None):
        r"""The prox from a decomposition the caller has: $U$ (..., m, r), $s$
        (..., r) and $V^\top$ (..., r, n), as ``numpy.linalg.svd`` returns them
        with ``full_matrices=False`` (for ``eigh``: $Q$, the eigenvalues and
        $Q^\top$). It may hold only the leading triplets when the others map
        to zero, as in singular value thresholding below $\gamma\lambda$;
        derivatives need the full thin decomposition."""
        u, s, vh = (_input(a, True) for a in (u, s, vh))
        return self._prox_from(u, s, vh, gamma, threads, keep, ctx, u.shape[:-1] + vh.shape[-1:])

    def _prox_from(self, u, s, vt, gamma, threads, keep, ctx, shape):
        s = np.ascontiguousarray(s)
        if not keep:
            z = self.op.prox(s, gamma, threads=threads)
            return (u * z[..., None, :]) @ vt
        inner = ctx.inner if isinstance(ctx, SpectralContext) and ctx.op is self else None
        z, inner = self.op.prox(s, gamma, threads=threads, keep=True, ctx=inner)
        return (u * z[..., None, :]) @ vt, SpectralContext(self, u, s, vt, z, inner, shape)

    def value(self, x, *, tol=1e-6):
        r"""$g(X) = h(\sigma(X))$ per matrix: a float for one matrix, else an
        array of the batch shape."""
        x = self._matrices(x, True)
        s = np.linalg.svd(x, compute_uv=False) if self.kind == "svd" else np.linalg.eigvalsh(x)
        return self.op.value(s, tol=tol)

    # -- derivatives -------------------------------------------------------
    def _check_ctx(self, ctx):
        if not isinstance(ctx, SpectralContext) or ctx.op is not self:
            raise ValueError("ctx must come from prox(..., keep=True) on this operator")
        if ctx.u.shape[-1] != ctx.s.shape[-1] or ctx.shape[-1] != ctx.vt.shape[-1] \
                or ctx.vt.shape[-2] != ctx.s.shape[-1] or ctx.s.shape[-1] != min(ctx.shape[-2:]):
            raise ValueError("derivatives need the full thin decomposition")

    def _coefficients(self, s, z, inner, a, dgamma=0.0, dparams=None, rect=False):
        """B and, for a rectangular SVD (rect), r from A = U^T H V: the part
        of the derivative computed by the core, on the CPU. s, z and inner
        come from the prox of the spectrum."""
        a = np.ascontiguousarray(a)
        b = np.empty_like(a)
        r = np.empty_like(s) if rect else None
        if dparams is not None:
            dparams = self._flatten(dparams)  # the derived names (radius) too
        _C.spectral_jvp(self.op._op, inner.ws, _SPECTRAL_KINDS[self.kind], s, z, a, float(dgamma),
                        dparams, b, r)
        return b, r

    def _core(self, ctx, h, dgamma, dparams):
        """B and r from A = U^T H V, and the derivative they give."""
        u, vt = ctx.u, ctx.vt
        if self.kind == "eigh":
            h = (h + np.swapaxes(h, -1, -2)) / 2
        a = np.swapaxes(u, -1, -2) @ h @ np.swapaxes(vt, -1, -2)
        m, n = ctx.shape[-2:]
        b, r = self._coefficients(ctx.s, ctx.z, ctx.inner, a, dgamma, dparams,
                                  self.kind == "svd" and m != n)
        out = u @ b @ vt
        if r is not None:
            if m > n:  # (I - U U^T) H V diag(r) V^T
                out += ((h @ np.swapaxes(vt, -1, -2) - u @ a) * r[..., None, :]) @ vt
            else:      # U diag(r) U^T H (I - V V^T)
                out += (u * r[..., None, :]) @ (np.swapaxes(u, -1, -2) @ h - a @ vt)
        return out, a

    def jvp(self, ctx: SpectralContext, dx, dgamma=0.0, dparams=None, *, tol=None,
            max_iter=_MAX_ITER):
        r"""The derivative of $X \mapsto \operatorname{prox}_{\gamma g}(X)$ in the
        direction ``dx``, plus $d\gamma$ and $d\theta$ (the inner operator's
        parameters) terms. ``tol`` and ``max_iter`` are accepted and ignored,
        as by every closed-form operator (:meth:`Operator.jvp`)."""
        self._check_ctx(ctx)
        _deriv_ctl(tol, max_iter)
        dx = _input(dx, True).astype(ctx.s.dtype, copy=False)
        if dx.shape != ctx.shape:
            raise ValueError(f"dx must have shape {ctx.shape}")
        with ctx.inner.lock:  # the core's scratch is the inner workspace's
            ctx.deriv = _NO_SOLVE
            return self._core(ctx, dx, dgamma, dparams)[0]

    def vjp(self, ctx: SpectralContext, g, *, tol=None, max_iter=_MAX_ITER):
        r"""($J^\top g$, Grads): the map is self-adjoint, and the gradients in
        $\gamma$ and the inner operator's parameters are those of the spectrum.
        ``tol`` and ``max_iter`` as in :meth:`jvp`."""
        self._check_ctx(ctx)
        _deriv_ctl(tol, max_iter)
        g = _input(g, True).astype(ctx.s.dtype, copy=False)
        if g.shape != ctx.shape:
            raise ValueError(f"g must have shape {ctx.shape}")
        with ctx.inner.lock:
            ctx.deriv = _NO_SOLVE
            gx, a = self._core(ctx, g, 0.0, None)
            return gx, self._grads(ctx.inner, a)

    def _grads(self, inner, a):
        """Grads of gamma and the parameters: the inner operator's VJP on diag(A)."""
        _, grads = self.op.vjp(inner, np.ascontiguousarray(np.diagonal(a, axis1=-2, axis2=-1)))
        return Grads(grads.gamma, grads.params, self._fields(grads.params))


class NuclearNorm(Spectral):
    r"""$g(X) = \lambda \lVert X \rVert_* = \lambda \sum_i \sigma_i(X)$: singular
    value thresholding (since 1.0). Its parameters are those of ``Soft``."""

    def __init__(self, lam=1.0):
        super().__init__(Soft(lam))


class WeightedNuclearNorm(Spectral):
    r"""$g(X) = \sum_k w_k \sigma_k(X)$ with $\sigma_1 \ge \sigma_2 \ge \dots$
    the singular values and ``weights`` $w_1 \ge w_2 \ge \dots \ge 0$, one per
    singular value ($\min(m, n)$) or a scalar (since 1.0): ``Spectral(SortedL1(w))``,
    convex. Nondecreasing weights (as in WNNM) give a nonconvex penalty and
    are not supported. Its parameters are those of :class:`SortedL1`."""

    def __init__(self, weights, kind="svd"):
        super().__init__(SortedL1(weights), kind)


class SpectralNormBall(Spectral):
    r"""The indicator of $\{X : \sigma_{\max}(X) \le r\}$: singular values
    clipped at $r$ (since 1.0)."""

    def __init__(self, radius=1.0):
        super().__init__(Box(-radius, radius))

    def _fields(self, gp):
        f = super()._fields(gp)
        f["radius"] = f["upper"] - f["lower"]
        return f

    def _derived_dparams(self, name, value):
        if name != "radius":
            return None
        v = float(value)
        return {"lower": -v, "upper": v}


class PSD(Spectral):
    r"""The indicator of the positive semidefinite cone: negative eigenvalues
    set to zero (since 1.0)."""

    kind = "eigh"

    def __init__(self):
        super().__init__(NonNeg(), "eigh")


# ---------------------------------------------------------------------------
# One-shot functions
# ---------------------------------------------------------------------------


def _once(handle, x, step, axis, out, threads, copy):
    axis, threads = _axis_threads(axis, threads)
    if np.ndim(step) != 0:
        raise TypeError("the one-shot functions take a scalar gamma; use the operator class "
                        "(e.g. TV1D().prox) for one step per row")
    x = _input(x, copy)
    if x.ndim and not -x.ndim <= axis < x.ndim:
        raise ValueError(f"axis {axis} out of range for {x.ndim} dimensions")
    z = _output(x, out)
    try:
        _C.prox(handle, float(step), x, z, axis, threads, False, None, False)
    except (TypeError, ValueError):
        x, = _restage(out, x)
        _C.prox(handle, float(step), x, z, axis, threads, False, None, False)
    return z


def soft_threshold(x, lam=1.0, gamma=1.0, *, weights=None, out=None, axis=-1, threads=0,
                   copy=False):
    r"""prox of $\gamma \lambda \sum_i w_i \lvert z_i \rvert$."""
    return _once(_C.soft(float(lam), _vec(weights)), x, gamma, axis, out, threads, copy)


def elastic_net(x, l1=1.0, l2=1.0, gamma=1.0, *, out=None, threads=0, copy=False):
    r"""prox of $\gamma (\ell_1 \lVert z \rVert_1 + \tfrac{\ell_2}{2} \lVert z \rVert_2^2)$."""
    return _once(_C.elastic_net(float(l1), float(l2)), x, gamma, -1, out, threads, copy)


def huber(x, lam=1.0, delta=1.0, gamma=1.0, *, out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_i h_\delta(z_i)$."""
    return _once(_C.huber(float(lam), float(delta)), x, gamma, -1, out, threads, copy)


def group_soft_threshold(x, lam=1.0, gamma=1.0, *, groups=None, group_weights=None, axis=-1,
                         out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_g c_g \lVert z_g \rVert_2$ along the axis."""
    op = GroupL2(lam, groups, group_weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def prox_l2(x, lam=1.0, gamma=1.0, *, axis=-1, out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \lVert z \rVert_2$ along the axis."""
    return _once(_C.group_l2(float(lam), None, 1, None), x, gamma, axis, out, threads, copy)


def project_box(x, lower=-np.inf, upper=np.inf, *, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\mathrm{lower} \le z \le \mathrm{upper}$."""
    return _once(Box(lower, upper)._op, x, 1.0, axis, out, threads, copy)


def project_nonneg(x, *, out=None, threads=0, copy=False):
    r"""Projection onto $z \ge 0$."""
    return _once(_C.nonneg(), x, 1.0, -1, out, threads, copy)


def project_l2_ball(x, radius=1.0, *, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\lVert z \rVert_2 \le \mathrm{radius}$ along the axis.

    ``radius`` is a number or (since 1.0.3) an array that broadcasts to the
    batch shape, ``x``'s shape without the axis, for one radius per row; equal
    radii give the bits of a number (see :class:`L2Ball`).

    Each call builds the operator, and with an array copies and checks every
    radius (18 µs for 65536 radii) before the projection reads them. In a
    loop with the same radii, build ``L2Ball(radius)`` once and call its
    ``prox``: at 256 × 256 rows of 2 that is 11 µs per call against 48 µs
    here, and 40 against 60 µs on one thread."""
    if np.ndim(radius) == 0:
        return _once(_C.l2_ball(float(radius)), x, 1.0, axis, out, threads, copy)
    shape = np.shape(x)
    ax, _ = _axis_threads(axis, threads)
    if not -len(shape) <= ax < len(shape):
        raise ValueError(f"axis {axis} out of range for {len(shape)} dimensions")
    ax %= len(shape)
    batch = shape[:ax] + shape[ax + 1:]
    try:
        r = np.broadcast_to(np.asarray(radius, np.float64), batch)
    except ValueError:
        raise ValueError(f"radius of shape {np.shape(radius)} does not broadcast to the batch "
                         f"shape {batch} (x's shape without axis {axis})") from None
    return _once(_C.l2_ball_radii(r), x, 1.0, axis, out, threads, copy)


def project_simplex(x, radius=1.0, *, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\{z \ge 0, \sum_i z_i = \mathrm{radius}\}$ along the axis."""
    return _once(_C.simplex(float(radius)), x, 1.0, axis, out, threads, copy)


def project_l1_ball(x, radius=1.0, *, weights=None, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\sum_i w_i \lvert z_i \rvert \le \mathrm{radius}$ along the axis."""
    return _once(_C.l1_ball(float(radius), _vec(weights)), x, 1.0, axis, out, threads, copy)


def prox_linf(x, lam=1.0, gamma=1.0, *, axis=-1, out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \lVert z \rVert_\infty$ along the axis."""
    return _once(_C.linf(float(lam)), x, gamma, axis, out, threads, copy)


def prox_max(x, lam=1.0, gamma=1.0, *, axis=-1, out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \max_i z_i$ along the axis."""
    return _once(_C.max(float(lam)), x, gamma, axis, out, threads, copy)


def prox_sum_largest(x, lam=1.0, k=1, gamma=1.0, *, absolute=False, axis=-1, out=None, threads=0,
                     copy=False):
    r"""prox of $\gamma \lambda$ (sum of the $k$ largest $z_i$, or $\lvert z_i \rvert$)
    along the axis."""
    return _once(SumLargest(lam, k, absolute)._op, x, gamma, axis, out, threads, copy)


def project_hyperplane(x, a=None, b=0.0, lower=-np.inf, upper=np.inf, *, axis=-1, out=None,
                       threads=0, copy=False):
    r"""Projection onto $\{a^\top z = b, \ \mathrm{lower} \le z \le \mathrm{upper}\}$
    along the axis."""
    return _once(Hyperplane(a, b, lower, upper)._op, x, 1.0, axis, out, threads, copy)


def project_halfspace(x, a=None, b=0.0, lower=-np.inf, upper=np.inf, *, axis=-1, out=None,
                      threads=0, copy=False):
    r"""Projection onto $\{a^\top z \le b, \ \mathrm{lower} \le z \le \mathrm{upper}\}$
    along the axis."""
    return _once(HalfSpace(a, b, lower, upper)._op, x, 1.0, axis, out, threads, copy)


def isotonic(x, *, weights=None, increasing=True, axis=-1, out=None, threads=0, copy=False):
    """Isotonic regression (projection onto the monotone cone) along the axis."""
    return _once(_C.isotonic(_vec(weights), bool(increasing)), x, 1.0, axis, out, threads, copy)


def tv1d(x, gamma=1.0, *, weights=None, axis=-1, method="auto", out=None, threads=0,
         copy=False):
    r"""prox of $\gamma \sum_i w_i \lvert z_{i+1} - z_i \rvert$ along the axis."""
    if method not in _TV1D_METHODS:
        raise ValueError(f"method must be one of {sorted(_TV1D_METHODS)}")
    return _once(_C.tv1d(_vec(weights), _TV1D_METHODS[method]), x, gamma, axis, out, threads,
                 copy)


def tv1d_l2(x, gamma=1.0, *, weights=None, axis=-1, out=None, threads=0, copy=False):
    r"""prox of $\gamma \sqrt{\sum_i w_i^2 (z_{i+1} - z_i)^2}$ along the axis."""
    return _once(_C.tv1d_l2(_vec(weights)), x, gamma, axis, out, threads, copy)


def tv_aniso(x, gamma=1.0, *, weights=None, ndim=2, tol=None, ztol=None, max_iter=1000, warm_start=None,
             out=None, threads=0, copy=False, warn=True):
    r"""prox of $\gamma \sum_a w_a \mathrm{TV}_a$ on the last ``ndim`` (2 or 3) axes.
    Returns ``(z, info)``; ``info.gap`` certifies the result and ``info.dual``
    can be passed back as ``warm_start``."""
    return TVAniso(ndim, weights).solve(x, gamma, out=out, threads=threads, copy=copy, tol=tol, ztol=ztol,
                                        max_iter=max_iter, warm_start=warm_start, warn=warn)


def tv_iso(x, gamma=1.0, *, weights=None, ndim=2, tol=None, ztol=None, max_iter=1000, warm_start=None,
           out=None, threads=0, copy=False, warn=True):
    r"""prox of $\gamma \sum_p \lVert (w_a D_a z)_p \rVert_2$ (isotropic TV) on the
    last ``ndim`` (2 or 3) axes. Returns ``(z, info)`` as :func:`tv_aniso`."""
    return TVIso(ndim, weights).solve(x, gamma, out=out, threads=threads, copy=copy, tol=tol, ztol=ztol,
                                      max_iter=max_iter, warm_start=warm_start, warn=warn)


def graph_tv(x, edges, gamma=1.0, *, n=None, weights=None, tol=None, ztol=None, max_iter=1000, out=None,
             threads=0, copy=False, warn=True):
    r"""prox of $\gamma \sum_e w_e \lvert z_u - z_v \rvert$ over ``edges`` (pairs
    $(u, v)$) on the last axis. Returns ``(z, info)`` as :func:`tv_aniso`."""
    x = np.asarray(x)
    return GraphTV(x.shape[-1] if n is None else n, edges, weights).solve(
        x, gamma, out=out, threads=threads, copy=copy, tol=tol, ztol=ztol, max_iter=max_iter,
        warn=warn)


def tree_tv(x, edges, gamma=1.0, *, n=None, weights=None, out=None, threads=0, copy=False):
    r"""prox of $\gamma \sum_e w_e \lvert z_u - z_v \rvert$ over ``edges`` (pairs
    $(u, v)$) that form a forest, on the last axis. Returns ``(z, info)`` as
    :func:`tv_aniso`."""
    x = np.asarray(x)
    return TreeTV(x.shape[-1] if n is None else n, edges, weights).solve(
        x, gamma, out=out, threads=threads, copy=copy)


def hard_threshold(x, lam=1.0, gamma=1.0, *, weights=None, tie="nonzero", out=None, axis=-1,
                   threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_i w_i [z_i \ne 0]$."""
    return L0(lam, weights).prox(x, gamma, axis=axis, out=out, threads=threads, copy=copy,
                                 tie=tie)


def lq(x, lam=1.0, q=0.5, gamma=1.0, *, weights=None, tie="nonzero", out=None, axis=-1,
       threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_i w_i \lvert z_i \rvert^q$, $0 < q < 1$."""
    return Lq(lam, q, weights).prox(x, gamma, axis=axis, out=out, threads=threads, copy=copy,
                                    tie=tie)


def scad(x, lam=1.0, a=3.7, gamma=1.0, *, weights=None, out=None, axis=-1, threads=0, copy=False):
    r"""prox of $\gamma \sum_i w_i \operatorname{SCAD}(\lambda, a)(z_i)$; needs
    $a > 1 + \gamma \max(w)$."""
    return SCAD(lam, a, weights).prox(x, gamma, axis=axis, out=out, threads=threads, copy=copy)


def mcp(x, lam=1.0, b=3.0, gamma=1.0, *, weights=None, out=None, axis=-1, threads=0, copy=False):
    r"""prox of $\gamma \sum_i w_i \operatorname{MCP}(\lambda, b)(z_i)$; needs
    $b > \gamma \max(w)$."""
    return MCP(lam, b, weights).prox(x, gamma, axis=axis, out=out, threads=threads, copy=copy)


def prox_log(x, lam=1.0, eps=1.0, gamma=1.0, *, tie="nonzero", out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_i \log(1 + \lvert z_i \rvert / \varepsilon)$."""
    return LogPenalty(lam, eps).prox(x, gamma, out=out, threads=threads, copy=copy, tie=tie)


def prox_log_barrier(x, lam=1.0, gamma=1.0, *, out=None, threads=0, copy=False):
    r"""prox of $-\gamma \lambda \sum_i \log z_i$."""
    return _once(_C.log_barrier(float(lam)), x, gamma, -1, out, threads, copy)


def prox_l1_box(x, lam=1.0, lower=-np.inf, upper=np.inf, gamma=1.0, *, weights=None, axis=-1,
                out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_i w_i \lvert z_i \rvert$ over
    $\mathrm{lower} \le z \le \mathrm{upper}$."""
    op = L1Box(lam, lower, upper, weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def project_soc(x, *, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\{(t, y) : \lVert y \rVert_2 \le t\}$ along the axis, $t$ the
    first entry."""
    return _once(_C.soc(), x, 1.0, axis, out, threads, copy)


def group_huber(x, lam=1.0, delta=1.0, gamma=1.0, *, groups=None, group_weights=None, axis=-1,
                out=None, threads=0, copy=False):
    r"""prox of $\gamma \lambda \sum_g c_g H_\delta(\lVert z_g \rVert_2)$ along the axis."""
    op = GroupHuber(lam, delta, groups, group_weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def group_scad(x, lam=1.0, a=3.7, gamma=1.0, *, groups=None, group_weights=None, axis=-1,
               out=None, threads=0, copy=False):
    r"""prox of $\gamma \sum_g c_g \operatorname{SCAD}(\lVert z_g \rVert_2)$ along the axis."""
    op = GroupSCAD(lam, a, groups, group_weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def group_mcp(x, lam=1.0, b=3.0, gamma=1.0, *, groups=None, group_weights=None, axis=-1,
              out=None, threads=0, copy=False):
    r"""prox of $\gamma \sum_g c_g \operatorname{MCP}(\lVert z_g \rVert_2)$ along the axis."""
    op = GroupMCP(lam, b, groups, group_weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def tree_soft_threshold(x, groups, group_weights=None, l1=0.0, gamma=1.0, *, axis=-1, out=None,
                        threads=0, copy=False):
    r"""prox of $\gamma (\ell_1 \lVert z \rVert_1 + \sum_g \eta_g \lVert z_g \rVert_2)$ for
    tree-structured groups."""
    op = TreeL2(groups, group_weights, l1)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def sparse_group_soft_threshold(x, l1=1.0, lam=1.0, gamma=1.0, *, groups=None, group_weights=None,
                                axis=-1, out=None, threads=0, copy=False):
    r"""prox of $\gamma (\ell_1 \lVert z \rVert_1 + \lambda \sum_g c_g \lVert z_g \rVert_2)$,
    one group id per entry."""
    op = TreeL2.sparse_group(l1, lam, groups, group_weights)
    return _once(op._op, x, gamma, axis, out, threads, copy)


def project_tv1d_ball(x, alpha=1.0, *, weights=None, axis=-1, out=None, threads=0, copy=False):
    r"""Projection onto $\{z : \sum_i w_i \lvert z_{i+1} - z_i \rvert \le \alpha\}$ along
    the axis."""
    return _once(_C.tv1d_ball(float(alpha), _vec(weights)), x, 1.0, axis, out, threads, copy)
