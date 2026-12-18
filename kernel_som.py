"""
Self-Organizing Map on a torus grid, fully NumPy-vectorized, with an interactive viewer.
Standard SOM *and* batch kernel SOM (RBF / matching / ordinal / mixed kernels).

Input  : list of {name: {"category": ..., "features": [floats]}}
         (categorical / ordinal features must be encoded as numbers: see encode_categorical,
          encode_ordinal)
Output : grid of bubbles (size ~ number of vectors mapped to the neuron),
         hover = list of mapped points + categories,
         mouse wheel = translate the (toroidal) grid by one row (Shift+wheel / arrow keys: columns).

Run the demos :  python som_torus.py                    (standard SOM)
                 python som_torus.py --kernel rbf       (kernel SOM, RBF kernel)
                 python som_torus.py --kernel mixed     (kernel SOM, numeric + nominal + ordinal)
Use your data :  from som_torus import SOMViewer; SOMViewer(data).show()
"""
import argparse
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from matplotlib.lines import Line2D


# =============================================================================
#  Kernels
# =============================================================================
class Kernel:
    """
    A kernel is ANY callable  k(A, B) -> Gram matrix of shape (len(A), len(B)).
    Subclassing Kernel is optional; it only adds two optional hooks used by the SOM:
        fit(X)  : learn data-dependent parameters on the training data (e.g. RBF bandwidth)
        diag(X) : vector of k(x, x) for every row (fast path; otherwise computed row by row)
    """
    def fit(self, X):
        return self

    def diag(self, X):
        X = np.asarray(X)
        return np.array([float(np.asarray(self(X[i:i + 1], X[i:i + 1]))[0, 0]) for i in range(len(X))])

    def __call__(self, A, B):
        raise NotImplementedError


def _as_float(A):
    A = np.asarray(A)
    return A if A.dtype.kind == "f" else A.astype(np.float32)


class RBFKernel(Kernel):
    """k(x, y) = exp(-gamma * ||x - y||^2).  gamma=None and sigma=None -> median heuristic
    gamma = 1 / median(||xi - xj||^2), estimated on (a subsample of) the training data."""

    def __init__(self, gamma=None, sigma=None, n_sample=1000, seed=0):
        if gamma is not None and sigma is not None:
            raise ValueError("give either gamma or sigma, not both")
        self._auto = gamma is None and sigma is None
        self.gamma_ = gamma if gamma is not None else (1.0 / (2.0 * sigma ** 2) if sigma else None)
        self.n_sample, self.seed = n_sample, seed

    def fit(self, X):
        if self._auto:
            X = np.asarray(X, dtype=np.float64)
            if len(X) > self.n_sample:
                X = X[np.random.default_rng(self.seed).choice(len(X), self.n_sample, replace=False)]
            sq = np.einsum("ij,ij->i", X, X)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
            med = np.median(d2[np.triu_indices(len(X), 1)])
            self.gamma_ = 1.0 / max(med, 1e-12)
        return self

    def __call__(self, A, B):
        if self.gamma_ is None:
            self.fit(A)
        A, B = _as_float(A), _as_float(B)
        D = A @ B.T                                   # ||a-b||^2 = |a|^2 + |b|^2 - 2 a.b  (BLAS)
        D *= -2
        D += np.einsum("ij,ij->i", A, A)[:, None]
        D += np.einsum("ij,ij->i", B, B)[None, :]
        np.maximum(D, 0, out=D)
        D *= -self.gamma_
        return np.exp(D, out=D)

    def diag(self, X):
        return np.ones(len(X))


class MatchingKernel(Kernel):
    """Nominal (unordered) categories, encoded as numbers: k(x, y) = fraction of features that
    are equal (or their count with normalize=False). Positive definite."""

    def __init__(self, normalize=True):
        self.normalize = normalize

    def __call__(self, A, B):
        A, B = np.asarray(A), np.asarray(B)
        K = np.zeros((len(A), len(B)), dtype=np.float32)
        for f in range(A.shape[1]):
            K += A[:, f, None] == B[None, :, f]
        return K / A.shape[1] if self.normalize else K

    def diag(self, X):
        return np.full(len(X), 1.0 if self.normalize else float(np.shape(X)[1]))


class OrdinalKernel(Kernel):
    """Ordered categories encoded as ranks 0, 1, 2, ... (A<B<C<D -> 0,1,2,3).
    Li & Racine kernel: k(x, y) = lam ** |rank(x) - rank(y)|, lam in (0, 1]
    (lam -> 0 behaves like the matching kernel, lam = 1 ignores the feature).
    With several features the per-feature kernels are averaged (or summed). Positive definite.
    `lam` may be a scalar or one value per feature."""

    def __init__(self, lam=0.5, normalize=True):
        if np.any(np.asarray(lam) <= 0) or np.any(np.asarray(lam) > 1):
            raise ValueError("lam must be in (0, 1]")
        self.lam, self.normalize = lam, normalize

    def __call__(self, A, B):
        A, B = _as_float(A), _as_float(B)
        d = A.shape[1]
        loglam = np.log(np.broadcast_to(np.asarray(self.lam, dtype=np.float64), (d,)))
        K = np.zeros((len(A), len(B)), dtype=np.float32)
        for f in range(d):
            diff = np.abs(A[:, f, None] - B[None, :, f])
            diff *= loglam[f]
            K += np.exp(diff, out=diff)
        return K / d if self.normalize else K

    def diag(self, X):
        return np.full(len(X), 1.0 if self.normalize else float(np.shape(X)[1]))


class CombinedKernel(Kernel):
    """Kernel on mixed data. parts = [(kernel_1, columns_1), (kernel_2, columns_2), ...]
    mode 'sum'     : sum_j w_j * k_j(x[cols_j], y[cols_j])   (weights default: equal, summing to 1)
    mode 'product' : prod_j k_j(...)   (sums and products of positive definite kernels stay PD)"""

    def __init__(self, parts, weights=None, mode="sum"):
        if mode not in ("sum", "product"):
            raise ValueError("mode must be 'sum' or 'product'")
        self.parts = [(k, np.asarray(c, dtype=np.intp)) for k, c in parts]
        w = np.ones(len(self.parts)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.weights = w / w.sum()
        self.mode = mode

    def fit(self, X):
        X = np.asarray(X)
        for k, c in self.parts:
            if hasattr(k, "fit"):
                k.fit(X[:, c])
        return self

    def __call__(self, A, B):
        A, B = np.asarray(A), np.asarray(B)
        out = None
        for (k, c), w in zip(self.parts, self.weights):
            Kj = np.asarray(k(A[:, c], B[:, c]), dtype=np.float32)
            if self.mode == "sum":
                Kj = Kj * np.float32(w)
                out = Kj if out is None else np.add(out, Kj, out=out)
            else:
                out = Kj if out is None else np.multiply(out, Kj, out=out)
        return out

    def diag(self, X):
        X = np.asarray(X)
        ds = [np.asarray(k.diag(X[:, c]) if hasattr(k, "diag") else Kernel.diag(k, X[:, c]), dtype=np.float64)
              for k, c in self.parts]
        if self.mode == "sum":
            return sum(w * d for w, d in zip(self.weights, ds))
        return np.prod(ds, axis=0)


# ---- easy-to-use factories ---------------------------------------------------
def rbf_kernel(gamma=None, sigma=None):
    """RBF kernel. No argument -> bandwidth chosen automatically (median heuristic)."""
    return RBFKernel(gamma=gamma, sigma=sigma)


def matching_kernel(normalize=True):
    """Kernel for nominal categories (features = integer codes)."""
    return MatchingKernel(normalize=normalize)


def ordinal_kernel(lam=0.5, normalize=True):
    """Kernel for ordered categories (features = ranks, see encode_ordinal)."""
    return OrdinalKernel(lam=lam, normalize=normalize)


def combine_kernels(parts, weights=None, mode="sum"):
    """Mixed data, e.g. combine_kernels([(rbf_kernel(), [0, 1, 2]),
                                          (matching_kernel(), [3, 4]),
                                          (ordinal_kernel(0.5), [5])])"""
    return CombinedKernel(parts, weights=weights, mode=mode)


# ---- encoders: labels -> numbers to put in "features" -------------------------
def encode_ordinal(values, order):
    """['C', 'A', 'D'], order=['A','B','C','D'] -> array([2., 0., 3.])  (rank in the given order)."""
    rank = {lab: float(i) for i, lab in enumerate(order)}
    try:
        return np.array([rank[v] for v in values])
    except KeyError as e:
        raise ValueError(f"label {e} is not in order={list(order)}") from None


def encode_categorical(values):
    """Nominal labels -> (integer codes as float array, list of levels). For the matching kernel."""
    levels, codes = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return codes.astype(np.float64), list(levels)


# =============================================================================
#  SOM core
# =============================================================================
class SOM:
    """
    SOM on a rows x cols torus, standard (mini-batch) or kernel (batch).

    Memory stays bounded whatever the dataset size:
      * BMU search is done in chunks (never builds an n x N matrix, N = rows*cols),
      * neighborhood weights are only built for the *distinct* BMUs of a mini-batch
        and in chunks limited by `mem_budget_mb`.

    Hyperparameters
    ---------------
    metric        : data-space distance used for the BMU search (standard SOM only)
                    'euclidean' | 'manhattan' | 'chebyshev' | 'cosine'
    neighborhood  : 'gaussian' | 'bubble'   (applied to torus grid distance)
    lr0, lr_end   : learning rate, exponential decay lr0 -> lr_end   (standard SOM only)
    sigma0, sigma_end : neighborhood radius (in grid cells), exponential decay
    epochs, batch_size : batch_size=1 is the classical online SOM   (batch_size: standard SOM only)
    init          : 'pca' | 'random'                                (standard SOM only)

    Kernel SOM
    ----------
    is_kernel_som : True -> batch kernel SOM (Boulet et al.). Prototypes live in the feature space
                    of the kernel: w_k = sum_i gamma_ki phi(x_i), gamma_ki = h(k, bmu_i) / sum_j h(k, bmu_j).
                    Distances: ||phi(x) - w_k||^2 = k(x,x) - 2 sum_i gamma_ki k(x, x_i) + gamma_k K gamma_k^T.
                    One epoch = one assignment + representation step on the whole dataset;
                    lr, batch_size, metric and init are ignored. The initial assignment maps every
                    point to the nearest of N random seed points (in kernel distance).
    kernel        : any callable k(A, B) -> Gram matrix (see rbf_kernel, matching_kernel,
                    ordinal_kernel, combine_kernels). Default: rbf_kernel().
    kernel_cache_mb : the n x n Gram matrix is cached if it fits in this budget; otherwise
                    it is recomputed block by block at every epoch (slower, bounded memory).
    Notes: use 'gaussian' neighborhood with kernel SOM (a bubble leaves neurons without any
    occupied neuron within sigma without prototype; they are simply excluded). Quantization
    error is measured in the kernel's feature space.
    """
    METRICS = ("euclidean", "manhattan", "chebyshev", "cosine")
    NEIGHBORHOODS = ("gaussian", "bubble")

    def __init__(self, rows, cols, dim, metric="euclidean", neighborhood="gaussian",
                 lr0=0.8, lr_end=0.01, sigma0=None, sigma_end=0.7, epochs=40,
                 batch_size=16, init="pca", dtype=np.float32, mem_budget_mb=64, seed=0,
                 is_kernel_som=False, kernel=None, kernel_cache_mb=512):
        if metric not in self.METRICS:
            raise ValueError(f"metric must be in {self.METRICS}")
        if neighborhood not in self.NEIGHBORHOODS:
            raise ValueError(f"neighborhood must be in {self.NEIGHBORHOODS}")
        self.rows, self.cols, self.dim = int(rows), int(cols), int(dim)
        self.N = self.rows * self.cols
        self.metric, self.neighborhood = metric, neighborhood
        self.lr0, self.lr_end = float(lr0), float(lr_end)
        self.sigma0 = float(sigma0) if sigma0 else max(self.rows, self.cols) / 2.0
        self.sigma_end = float(sigma_end)
        self.epochs, self.batch_size = int(epochs), int(batch_size)
        self.init, self.dtype, self.seed = init, np.dtype(dtype), seed
        self.mem_budget = int(mem_budget_mb * 2**20)
        self.rng = np.random.default_rng(seed)
        # squared torus distances along each axis: d2r[i, j] = min(|i-j|, R-|i-j|)^2
        self.d2r = self._torus_sq(self.rows)
        self.d2c = self._torus_sq(self.cols)
        self.W = None  # (N, dim) flat weights, neuron k <-> (k // cols, k % cols)
        # kernel SOM
        self.is_kernel_som = bool(is_kernel_som)
        if kernel is not None and not self.is_kernel_som:
            warnings.warn("`kernel` is ignored because is_kernel_som=False")
        if self.is_kernel_som and kernel is None:
            kernel = rbf_kernel()
        if self.is_kernel_som and not callable(kernel):
            raise ValueError("kernel must be a callable k(A, B) -> Gram matrix")
        self.kernel = kernel
        self.kernel_cache_bytes = int(kernel_cache_mb * 2**20)
        self.X_train_ = self._K = self._kdiag = self._model = None
        self.assign_ = self.assign_dist_ = None   # BMU / distance of the training points (kernel SOM)

    # ---------------------------------------------------------------- grid
    def _torus_sq(self, n):
        i = np.arange(n)
        d = np.abs(i[:, None] - i[None, :])
        d = np.minimum(d, n - d)
        return (d * d).astype(self.dtype)

    def _h(self, d2, sigma):
        """Neighborhood function applied *in place* on squared grid distances."""
        s2 = max(sigma, 1e-3) ** 2
        if self.neighborhood == "gaussian":
            d2 *= -1.0 / (2 * s2)
            return np.exp(d2, out=d2)
        return (d2 <= s2).astype(self.dtype)            # bubble

    # ---------------------------------------------------------------- init
    def init_weights(self, X):
        R, C, N = self.rows, self.cols, self.N
        if self.init == "random":
            W = X[self.rng.integers(0, len(X), N)].astype(np.float64)
        else:  # PCA plane spanning +-2 std on the two main components
            mu = X.mean(0, dtype=np.float64)
            Xc = X - mu
            vals, vecs = np.linalg.eigh(Xc.T @ Xc / max(len(X) - 1, 1))
            vals, vecs = vals[::-1], vecs[:, ::-1]
            sd = np.sqrt(np.maximum(vals, 0))
            v1 = vecs[:, 0] * sd[0]
            v2 = vecs[:, 1] * sd[1] if self.dim > 1 else np.zeros(self.dim)
            a = np.linspace(-2, 2, R)[:, None, None]
            b = np.linspace(-2, 2, C)[None, :, None]
            W = (mu + a * v1 + b * v2).reshape(N, self.dim)
        self.W = np.ascontiguousarray(W, dtype=self.dtype)

    # ---------------------------------------------------------------- BMU search
    def bmu(self, X, W=None):
        """Best matching unit of every row of X. Returns (index (n,), distance (n,)).
        Chunked: peak extra memory ~ mem_budget."""
        if self.is_kernel_som:
            return self._kernel_bmu(X)
        W = self.W if W is None else W
        n, N = len(X), len(W)
        chunk = max(1, self.mem_budget // (3 * N * self.dtype.itemsize))
        idx = np.empty(n, dtype=np.intp)
        dist = np.empty(n, dtype=self.dtype)
        if self.metric == "euclidean":
            w2 = np.einsum("ij,ij->i", W, W)
        elif self.metric == "cosine":
            Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
        for s in range(0, n, chunk):
            xb = X[s:s + chunk]
            ar = np.arange(len(xb))
            if self.metric == "euclidean":       # ||x-w||^2 = ||x||^2 - 2x.w + ||w||^2  (BLAS)
                D = xb @ W.T
                D *= -2
                D += w2
                i = D.argmin(1)
                d = D[ar, i] + np.einsum("ij,ij->i", xb, xb)
                dd = np.sqrt(np.maximum(d, 0))
            elif self.metric == "cosine":
                xn = xb / (np.linalg.norm(xb, axis=1, keepdims=True) + 1e-12)
                D = -(xn @ Wn.T)
                i = D.argmin(1)
                dd = 1.0 + D[ar, i]
            else:                                # L1 / Linf: loop on dim, only (b, N) buffers
                D = np.zeros((len(xb), N), dtype=self.dtype)
                tmp = np.empty_like(D)
                for k in range(self.dim):
                    np.subtract(xb[:, k, None], W[None, :, k], out=tmp)
                    np.abs(tmp, out=tmp)
                    if self.metric == "manhattan":
                        D += tmp
                    else:
                        np.maximum(D, tmp, out=D)
                i = D.argmin(1)
                dd = D[ar, i]
            idx[s:s + chunk] = i
            dist[s:s + chunk] = dd
        return idx, dist

    # ---------------------------------------------------------------- standard training
    def _step(self, xb, lr, sigma):
        """One mini-batch update: W += lr/B * sum_x h(bmu(x), .) * (x - W)  (vectorized)."""
        B = len(xb)
        bmu, dist = self.bmu(xb)
        order = np.argsort(bmu, kind="stable")
        uniq, starts, counts = np.unique(bmu[order], return_index=True, return_counts=True)
        sums = np.add.reduceat(xb[order], starts, axis=0)      # (U, dim) sum of x per distinct BMU
        counts = counts.astype(self.dtype)
        r, c = np.divmod(uniq, self.cols)

        num = np.zeros_like(self.W)
        den = np.zeros(self.N, dtype=self.dtype)
        uc = max(1, self.mem_budget // (3 * self.N * self.dtype.itemsize))
        for s in range(0, len(uniq), uc):                      # bounded memory for huge batches
            sl = slice(s, s + uc)
            d2 = (self.d2r[r[sl]][:, :, None] + self.d2c[c[sl]][:, None, :]).reshape(-1, self.N)
            H = self._h(d2, sigma)                             # (u, N) torus neighborhood
            num += H.T @ sums[sl]
            den += H.T @ counts[sl]
        self.W += (lr / B) * (num - den[:, None] * self.W)
        return float(dist.sum())

    def fit(self, X, callback=None):
        """callback(epoch, epochs, quantization_error, lr, sigma) -> truthy to stop
        (lr is NaN for the kernel SOM, which has no learning rate)."""
        X = np.ascontiguousarray(X, dtype=self.dtype)
        if self.is_kernel_som:
            return self._fit_kernel(X, callback)
        self.init_weights(X)
        n = len(X)
        B = max(1, min(self.batch_size, n))
        total = self.epochs * -(-n // B)
        t = 0
        for ep in range(self.epochs):
            perm = self.rng.permutation(n)
            qe = 0.0
            for s in range(0, n, B):
                f = t / max(1, total - 1)
                lr = self.lr0 * (self.lr_end / self.lr0) ** f
                sigma = self.sigma0 * (self.sigma_end / self.sigma0) ** f
                qe += self._step(X[perm[s:s + B]], lr, sigma)
                t += 1
            if callback and callback(ep, self.epochs, qe / n, lr, sigma):
                break
        return self

    # ---------------------------------------------------------------- kernel SOM
    def _kernel_diag(self, X):
        d = getattr(self.kernel, "diag", None)
        if d is not None:
            return np.asarray(d(X), dtype=self.dtype)
        return np.array([float(np.asarray(self.kernel(X[i:i + 1], X[i:i + 1]))[0, 0])
                         for i in range(len(X))], dtype=self.dtype)

    def _hn_chunks(self, sigma, uniq, cnt, extra):
        """Yields (neuron indices, Hn, alive) by chunks of neurons. Hn[k, u] = h(k, u) / sum_v h(k, v) cnt_v
        (= gamma_ki for any point i whose BMU is u). Neurons with no weight at all are 'dead'."""
        U = len(uniq)
        ru, cu = np.divmod(uniq, self.cols)
        kc = max(1, self.mem_budget // (3 * max(U, extra) * self.dtype.itemsize))
        for s in range(0, self.N, kc):
            ks = np.arange(s, min(self.N, s + kc))
            rk, ck = np.divmod(ks, self.cols)
            d2 = self.d2r[rk[:, None], ru[None, :]] + self.d2c[ck[:, None], cu[None, :]]
            H = self._h(d2, sigma)
            sk = H @ cnt
            alive = sk > 1e-20
            H /= np.where(alive, sk, 1)[:, None]
            H[~alive] = 0
            yield ks, H, alive

    def _kernel_assign(self, c, sigma, keep_model=False):
        """Representation step (prototypes from assignment c and radius sigma) followed by the
        assignment step: BMU of every training point. Never builds more than (chunk x n) arrays."""
        n, N, isz = len(c), self.N, self.dtype.itemsize
        order = np.argsort(c, kind="stable")
        uniq, starts, counts = np.unique(c[order], return_index=True, return_counts=True)
        U = len(uniq)
        cnt = counts.astype(self.dtype)

        # G[u, x] = sum_{i in u} k(x_i, x)    (rows of the Gram matrix summed by BMU group)
        G = np.empty((U, n), dtype=self.dtype)
        cb = max(1, self.mem_budget // (2 * n * isz))
        Xo = None if self._K is not None else self.X_train_[order]
        for s in range(0, n, cb):
            e = min(n, s + cb)
            if self._K is not None:
                Kb = self._K[order, s:e]
            else:
                Kb = np.asarray(self.kernel(Xo, self.X_train_[s:e]), dtype=self.dtype)
            G[:, s:e] = np.add.reduceat(Kb, starts, axis=0)
        Kuu = np.add.reduceat(G[:, order], starts, axis=1)     # (U, U) group-group sums

        best = np.full(n, np.inf, dtype=self.dtype)
        idx = np.zeros(n, dtype=np.intp)
        ar = np.arange(n)
        q_all = np.zeros(N, dtype=self.dtype)
        alive_all = np.zeros(N, dtype=bool)
        for ks, Hn, alive in self._hn_chunks(sigma, uniq, cnt, extra=n):
            q = np.einsum("ku,ku->k", Hn @ Kuu, Hn)            # gamma_k K gamma_k^T
            D = Hn @ G                                         # sum_i gamma_ki k(x, x_i)   (kc, n)
            D *= -2
            D += q[:, None]
            D[~alive] = np.inf
            j = D.argmin(0)
            v = D[j, ar]
            better = v < best
            idx[better] = ks[j[better]]
            best[better] = v[better]
            q_all[ks], alive_all[ks] = q, alive
        if keep_model:
            self._model = dict(uniq=uniq, cnt=cnt, order=order, starts=starts, sigma=sigma,
                               q=q_all, alive=alive_all)
        return idx, np.sqrt(np.maximum(best + self._kdiag, 0))

    def _fit_kernel(self, X, callback):
        n, N, isz = len(X), self.N, self.dtype.itemsize
        self.X_train_ = X
        if hasattr(self.kernel, "fit"):
            self.kernel.fit(X)
        self._kdiag = self._kernel_diag(X)
        self._K = None
        if n * n * isz <= self.kernel_cache_bytes:             # cache the Gram matrix if affordable
            K = np.empty((n, n), dtype=self.dtype)
            cb = max(1, self.mem_budget // (2 * n * 8))
            for s in range(0, n, cb):
                K[:, s:s + cb] = self.kernel(X, X[s:s + cb])
            self._K = K

        # initial assignment: nearest (kernel distance) of N random seed points, seed k <-> neuron k
        seeds = self.rng.choice(n, N, replace=N > n)
        Xs, ks_diag = X[seeds], self._kdiag[seeds]
        c = np.empty(n, dtype=np.intp)
        cb = max(1, self.mem_budget // (3 * N * isz))
        for s in range(0, n, cb):
            Kb = np.asarray(self.kernel(X[s:s + cb], Xs), dtype=self.dtype)
            c[s:s + cb] = (ks_diag[None, :] - 2 * Kb).argmin(1)

        T = self.epochs
        sigma = self.sigma0
        for ep in range(T):
            sigma = self.sigma0 * (self.sigma_end / self.sigma0) ** (ep / max(1, T - 1))
            c, dist = self._kernel_assign(c, sigma)
            self.assign_, self.assign_dist_ = c, dist
            if callback and callback(ep, T, float(dist.mean()), float("nan"), sigma):
                break
        # final model = prototypes built from the last assignment; map the training set with it
        self.assign_, self.assign_dist_ = self._kernel_assign(c, sigma, keep_model=True)
        return self

    def _kernel_bmu(self, X):
        """BMU of arbitrary points X with the trained kernel SOM (chunked)."""
        if self._model is None:
            raise RuntimeError("fit the kernel SOM first")
        X = np.ascontiguousarray(X, dtype=self.dtype)
        if X.shape == self.X_train_.shape and np.array_equal(X, self.X_train_):
            return self.assign_, self.assign_dist_             # training set: already computed
        m = self._model
        n, U, isz = len(self.X_train_), len(m["uniq"]), self.dtype.itemsize
        nb = len(X)
        idx = np.empty(nb, dtype=np.intp)
        dist = np.empty(nb, dtype=self.dtype)
        xdiag = self._kernel_diag(X)
        Xs = self.X_train_[m["order"]]                          # training points sorted by BMU
        bs = max(1, self.mem_budget // (3 * max(n, U) * isz))
        for s in range(0, nb, bs):
            xb = X[s:s + bs]
            ar = np.arange(len(xb))
            Kx = np.asarray(self.kernel(xb, Xs), dtype=self.dtype)       # (b, n)
            Gx = np.add.reduceat(Kx, m["starts"], axis=1)                # (b, U)
            best = np.full(len(xb), np.inf, dtype=self.dtype)
            bi = np.zeros(len(xb), dtype=np.intp)
            for ks, Hn, alive in self._hn_chunks(m["sigma"], m["uniq"], m["cnt"], extra=len(xb)):
                D = Gx @ Hn.T                                            # (b, kc)
                D *= -2
                D += m["q"][ks][None, :]
                D[:, ~alive] = np.inf
                j = D.argmin(1)
                v = D[ar, j]
                better = v < best
                bi[better] = ks[j[better]]
                best[better] = v[better]
            idx[s:s + bs] = bi
            dist[s:s + bs] = np.sqrt(np.maximum(best + xdiag[s:s + bs], 0))
        return idx, dist

    # ---------------------------------------------------------------- mapping
    def map(self, X):
        """BMU flat index of each row of X."""
        return self.bmu(np.ascontiguousarray(X, dtype=self.dtype))[0]

    def quantization_error(self, X):
        return float(self.bmu(np.ascontiguousarray(X, dtype=self.dtype))[1].mean())


# =============================================================================
#  Interactive viewer
# =============================================================================
def parse_dataset(data):
    """
    Accepts a list of single-entry dicts   [{name: {"category": c, "features": [...]}}, ...]
    (a plain dict {name: {"category": c, "features": [...]}} is accepted too).
    Returns (names, X (n, d) float64, category codes (n,), category names).
    """
    items = []
    if isinstance(data, dict):
        items = list(data.items())
    else:
        for entry in data:
            items.extend(entry.items())
    names = [str(n) for n, _ in items]
    X = np.asarray([rec["features"] for _, rec in items], dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("All 'features' lists must be numeric and have the same length.")
    cats = np.array([str(rec["category"]) for _, rec in items], dtype=object).astype(str)
    cat_names, codes = np.unique(cats, return_inverse=True)
    return names, X, codes, list(cat_names)


class SOMViewer:
    """
    standardize : True (z-score every feature), False, or a list of column indices to z-score
                  (use this with mixed data: never standardize categorical / ordinal codes).
    is_kernel_som, kernel, kernel_cache_mb : see SOM.
    """

    def __init__(self, data, rows=25, cols=25, standardize=True, max_listed=15, live_view=True,
                 is_kernel_som=False, kernel=None, kernel_cache_mb=512):
        self.point_names, self.X, self.codes, self.names = parse_dataset(data)
        self.K = len(self.names)
        self.max_listed = max_listed
        self.live_view = live_view
        self.is_kernel_som, self.kernel, self.kernel_cache_mb = is_kernel_som, kernel, kernel_cache_mb
        if isinstance(standardize, (bool, np.bool_)):
            cols_std = np.arange(self.X.shape[1]) if standardize else np.array([], dtype=int)
        else:
            cols_std = np.asarray(standardize, dtype=int)
        self.Xn = self.X.copy()
        if len(cols_std):
            mu, sd = self.X[:, cols_std].mean(0), self.X[:, cols_std].std(0)
            self.Xn[:, cols_std] = (self.X[:, cols_std] - mu) / np.where(sd > 0, sd, 1)
        self.cmap = plt.get_cmap("tab20" if self.K > 10 else "tab10")
        self.defaults = dict(rows=rows, cols=cols)
        self.off = [0, 0]                 # displayed translation (rows, cols)
        self.bmu = None
        self.training = False
        self._last_hover = None
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        plt.rcParams["keymap.back"] = ["c", "backspace"]       # free the arrow keys
        plt.rcParams["keymap.forward"] = ["v"]
        self.fig = plt.figure(figsize=(14, 8))
        self.ax = self.fig.add_axes([0.28, 0.06, 0.58, 0.86])

        def slider(i, label, lo, hi, init, step=None, fmt="%.3g"):
            a = self.fig.add_axes([0.10, 0.93 - 0.05 * i, 0.15, 0.03])
            s = Slider(a, label, lo, hi, valinit=init, valstep=step, valfmt=fmt)
            s.label.set_fontsize(8)
            s.valtext.set_fontsize(8)
            return s

        self.s_rows = slider(0, "rows", 4, 80, self.defaults["rows"], 1, "%d")
        self.s_cols = slider(1, "cols", 4, 80, self.defaults["cols"], 1, "%d")
        self.s_ep = slider(2, "epochs", 1, 300, 40, 1, "%d")
        self.s_bs = slider(3, "batch size", 1, 512, 16, 1, "%d")
        self.s_lr0 = slider(4, "lr start", 0.01, 1.0, 0.8)
        self.s_lr1 = slider(5, "lr end", 0.001, 0.3, 0.01)
        self.s_sg0 = slider(6, "sigma start", 0.5, 40, max(self.defaults["rows"], self.defaults["cols"]) / 2)
        self.s_sg1 = slider(7, "sigma end", 0.1, 5, 0.7)

        a1 = self.fig.add_axes([0.03, 0.38, 0.21, 0.16])
        a1.set_title("Data distance" if not self.is_kernel_som else "Distance: kernel (unused)", fontsize=9)
        self.r_metric = RadioButtons(a1, SOM.METRICS, active=0)
        a2 = self.fig.add_axes([0.03, 0.22, 0.21, 0.13])
        a2.set_title("Neighborhood", fontsize=9)
        self.r_neigh = RadioButtons(a2, SOM.NEIGHBORHOODS, active=0)
        for r in (self.r_metric, self.r_neigh):
            for t in r.labels:
                t.set_fontsize(8)
        if self.is_kernel_som:                                  # parameters the kernel SOM ignores
            for s in (self.s_bs, self.s_lr0, self.s_lr1):
                s.label.set_color("0.6")
            for t in self.r_metric.labels:
                t.set_color("0.6")

        self.btn = Button(self.fig.add_axes([0.04, 0.11, 0.2, 0.06]), "Train (reset)")
        self.btn.on_clicked(self.train)
        self.status = self.fig.text(0.03, 0.04, "", fontsize=8, family="monospace")

        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)

    # ------------------------------------------------------------------ training
    def train(self, _=None):
        if self.training:
            return
        self.training = True
        som = SOM(int(self.s_rows.val), int(self.s_cols.val), self.X.shape[1],
                  metric=self.r_metric.value_selected, neighborhood=self.r_neigh.value_selected,
                  lr0=self.s_lr0.val, lr_end=min(self.s_lr1.val, self.s_lr0.val),
                  sigma0=self.s_sg0.val, sigma_end=min(self.s_sg1.val, self.s_sg0.val),
                  epochs=int(self.s_ep.val), batch_size=int(self.s_bs.val),
                  is_kernel_som=self.is_kernel_som, kernel=self.kernel,
                  kernel_cache_mb=self.kernel_cache_mb)
        every = max(1, som.epochs // 8)

        def cb(ep, T, qe, lr, sg):
            lr_txt = "" if lr != lr else f"  lr={lr:.3f}"
            self.status.set_text(f"epoch {ep + 1}/{T}  QE={qe:.4f}{lr_txt}  sigma={sg:.2f}")
            if self.live_view and ((ep + 1) % every == 0 or ep + 1 == T):
                self._set_som(som)
                self.draw()
                plt.pause(0.001)

        try:
            som.fit(self.Xn, callback=cb)
            self._set_som(som)
            qe = som.quantization_error(self.Xn)
            occ = int((self.counts > 0).sum())
            self.status.set_text(f"done. QE={qe:.4f}  occupied neurons: {occ}/{som.N}")
            self.draw()
        finally:
            self.training = False

    def _set_som(self, som):
        R, C, N, K = som.rows, som.cols, som.N, self.K
        if (R, C) != getattr(self, "shape", None):
            self.off = [0, 0]
        self.shape = (R, C)
        self.bmu = som.assign_ if som.is_kernel_som else som.map(self.Xn)
        self.counts = np.bincount(self.bmu, minlength=N)
        self.order = np.argsort(self.bmu, kind="stable")             # members of neuron k:
        self.starts = np.concatenate(([0], np.cumsum(self.counts)))  # order[starts[k]:starts[k+1]]
        cm = np.bincount(self.bmu * K + self.codes, minlength=N * K).reshape(N, K)
        self.dom = cm.argmax(1)                                      # dominant category per neuron

    # ------------------------------------------------------------------ drawing
    def draw(self):
        if self.bmu is None:
            return
        ax, (R, C) = self.ax, self.shape
        ax.clear()
        ax.set_xlim(-0.5, C - 0.5)
        ax.set_ylim(R - 0.5, -0.5)                                   # row 0 at the top
        ax.set_aspect("equal")
        ax.apply_aspect()
        bb = ax.get_window_extent()
        cell_pts = min(bb.width / C, bb.height / R) * 72 / self.fig.dpi
        smax = (0.95 * cell_pts) ** 2

        gy, gx = np.mgrid[0:R, 0:C]                                  # empty-neuron dots
        ax.scatter(gx.ravel(), gy.ravel(), s=3, c="#cccccc", zorder=1)

        occ = np.flatnonzero(self.counts)
        r, c = np.divmod(occ, C)
        x, y = (c + self.off[1]) % C, (r + self.off[0]) % R          # toroidal translation
        cnt = self.counts[occ]
        s = smax * (0.10 + 0.90 * cnt / cnt.max())                   # area ~ number of points
        dom = self.dom[occ]
        for k in np.unique(dom):
            m = dom == k
            ax.scatter(x[m], y[m], s=s[m], color=self.cmap(k % self.cmap.N), alpha=0.85,
                       edgecolors="k", linewidths=0.4, zorder=3)

        step_x, step_y = max(1, int(np.ceil(C / 12))), max(1, int(np.ceil(R / 12)))
        xt, yt = np.arange(0, C, step_x), np.arange(0, R, step_y)
        ax.set_xticks(xt, [str(v) for v in (xt - self.off[1]) % C], fontsize=7)
        ax.set_yticks(yt, [str(v) for v in (yt - self.off[0]) % R], fontsize=7)
        ax.set_xticks(np.arange(-0.5, C), minor=True)
        ax.set_yticks(np.arange(-0.5, R), minor=True)
        ax.grid(which="minor", lw=0.3, alpha=0.4)
        ax.tick_params(which="minor", length=0)
        kind = "kernel SOM" if self.is_kernel_som else "SOM"
        ax.set_title(f"{kind} {R}x{C} torus - wheel: shift rows, Shift+wheel / arrows: shift columns"
                     "\nbubble area = #points, color = majority category, hover for details",
                     fontsize=9)
        handles = [Line2D([], [], marker="o", ls="", color=self.cmap(k % self.cmap.N), label=n)
                   for k, n in enumerate(self.names[:30])]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7,
                  title="category", title_fontsize=8)
        self.annot = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
                                 bbox=dict(boxstyle="round", fc="white", ec="0.3", alpha=0.95),
                                 fontsize=7.5, family="monospace", zorder=10, visible=False)
        self._last_hover = None
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------ events
    def _shift(self, dr, dc):
        if self.bmu is None:
            return
        R, C = self.shape
        self.off[0] = (self.off[0] + dr) % R
        self.off[1] = (self.off[1] + dc) % C
        self.draw()

    def _on_scroll(self, e):
        if e.inaxes is not self.ax or self.training:
            return
        d = -1 if e.button == "up" else 1                            # up => grid moves up
        if e.key == "shift":
            self._shift(0, d)
        else:
            self._shift(d, 0)

    def _on_key(self, e):
        if self.training:
            return
        moves = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
        if e.key in moves:
            self._shift(*moves[e.key])

    def _on_move(self, e):
        if self.bmu is None or self.training:
            return
        R, C = self.shape
        k = None
        if e.inaxes is self.ax and e.xdata is not None:
            x, y = int(round(e.xdata)), int(round(e.ydata))
            if 0 <= x < C and 0 <= y < R:
                k = ((y - self.off[0]) % R) * C + (x - self.off[1]) % C
                if self.counts[k] == 0:
                    k = None
        if k is None:
            if self.annot.get_visible():
                self.annot.set_visible(False)
                self._last_hover = None
                self.fig.canvas.draw_idle()
            return
        if k == self._last_hover:
            return
        self._last_hover = k
        mem = self.order[self.starts[k]:self.starts[k + 1]]
        cc = np.bincount(self.codes[mem], minlength=self.K)
        lines = [f"Neuron ({k // C}, {k % C}) - {len(mem)} point(s)"]
        lines += [f"  {self.names[j]}: {cc[j]}" for j in np.argsort(-cc) if cc[j]][:10]
        lines.append("-" * 28)
        for i in mem[:self.max_listed]:
            v = ", ".join(f"{u:.3g}" for u in self.X[i, :3]) + (", ..." if self.X.shape[1] > 3 else "")
            lines.append(f"{self.point_names[i]} [{self.names[self.codes[i]]}] ({v})")
        if len(mem) > self.max_listed:
            lines.append(f"... +{len(mem) - self.max_listed} more")
        self.annot.set_text("\n".join(lines))
        self.annot.xy = (x, y)
        self.annot.set_position((-12 if x > C / 2 else 12, 12 if y > R / 2 else -12))
        self.annot.set_ha("right" if x > C / 2 else "left")
        self.annot.set_va("bottom" if y > R / 2 else "top")
        self.annot.set_visible(True)
        self.fig.canvas.draw_idle()

    def show(self, train=True):
        if train:
            self.train()
        plt.show()


# =============================================================================
#  Demos
# =============================================================================
def make_demo_dataset(n=3000, dim=12, n_classes=6, seed=1):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (n_classes, dim))
    lab = rng.integers(0, n_classes, n)
    pts = centers[lab] + rng.normal(0, 1.0, (n, dim))
    return [{f"item_{i}": {"category": f"class_{l}", "features": p.tolist()}}
            for i, (p, l) in enumerate(zip(pts, lab))]


def make_demo_mixed_dataset(n=1500, n_classes=6, seed=1):
    """4 numeric columns (0-3), 2 nominal columns (4-5, integer codes), 1 ordinal column (6, ranks 0-3)."""
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, n_classes, n)
    num = rng.normal(0, 3, (n_classes, 4))[lab] + rng.normal(0, 1.0, (n, 4))
    nom1 = np.where(rng.random(n) < 0.8, lab % 3, rng.integers(0, 3, n))
    nom2 = np.where(rng.random(n) < 0.8, (lab // 2) % 3, rng.integers(0, 3, n))
    level = np.clip(np.round(lab * 0.6 + rng.normal(0, 0.6, n)), 0, 3)       # A<B<C<D -> 0..3
    feats = np.column_stack([num, nom1, nom2, level])
    return [{f"item_{i}": {"category": f"class_{l}", "features": f.tolist()}}
            for i, (f, l) in enumerate(zip(feats, lab))]
            


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--dim", type=int, default=12)
    ap.add_argument("--rows", type=int, default=25)
    ap.add_argument("--cols", type=int, default=25)
    ap.add_argument("--kernel", choices=["none", "rbf", "mixed"], default="none")
    a = ap.parse_args()
    if a.kernel == "none":
        SOMViewer(make_demo_dataset(a.n, a.dim), rows=a.rows, cols=a.cols).show()
    elif a.kernel == "rbf":
        SOMViewer(make_demo_dataset(a.n, a.dim), rows=a.rows, cols=a.cols,
                  is_kernel_som=True, kernel=rbf_kernel()).show()
    else:
        k = combine_kernels([(rbf_kernel(), [0, 1, 2, 3]),         # numeric columns
                             (matching_kernel(), [4, 5]),          # nominal columns
                             (ordinal_kernel(0.5), [6])])          # ordered categories
        SOMViewer(make_demo_mixed_dataset(min(a.n, 1500)), rows=a.rows, cols=a.cols,
                  standardize=[0, 1, 2, 3], is_kernel_som=True, kernel=k).show()