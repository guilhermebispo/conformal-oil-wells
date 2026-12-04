"""Time-series foundation-model arm (pilot of the article's new contribution).

A frozen, pretrained time-series model (Chronos, Ansari et al., 2024) embeds
every window; a regularized logistic regression on the embeddings is the
classifier, and a PCA of the embeddings fitted on the training windows is the
representation phi(.) used by the atypicality test and the novelty scores.
Hypothesis under test: embeddings learned on many unrelated series are more
invariant to the well than features learned from the training wells, so the
classifier generalizes better to unseen wells and per-asset guarantees cost
less abstention.

No information from the training labels or wells reaches the embedding: each
window is only referenced to its first sample (the same causal offset as the
other arms) and the foundation model scales each series internally.

Embeddings are cached by window content, so nested selection and the five
seeds reuse them: set FM_CACHE to an .npz path (written by precompute()) and
the arm loads it; windows missing from the cache are embedded on the fly.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config as C
from .models import full_proba

_PIPELINE = None
_CACHE: dict[bytes, np.ndarray] = {}
_CACHE_LOADED = False


def _key(window: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(window, dtype=np.float32).tobytes(),
                           digest_size=16).digest()


def _offset(X: np.ndarray) -> np.ndarray:
    """Causal reference to the first sample (as in models.normalize), no scale."""
    return (X - X[:, :1, :]).astype(np.float32)


def _pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        import torch
        from chronos import ChronosPipeline
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _PIPELINE = ChronosPipeline.from_pretrained(
            C.FM_MODEL, device_map=device,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    return _PIPELINE


def _embed_raw(X: np.ndarray, batch: int = None) -> np.ndarray:
    """(n, T, F) windows -> (n, F * d) embeddings: each channel is embedded as
    a univariate series and mean-pooled over its tokens; channels concatenated."""
    import torch
    batch = batch or C.FM_BATCH
    pipe = _pipeline()
    Z = _offset(X)
    out = []
    for i in range(0, len(Z), batch):
        chunk = Z[i:i + batch]
        per_channel = []
        for f in range(chunk.shape[2]):
            ctx = torch.tensor(chunk[:, :, f], dtype=torch.float32)
            emb, _ = pipe.embed(ctx)                  # (b, tokens, d); last token is EOS
            per_channel.append(emb[:, :-1, :].float().mean(1).cpu().numpy())
        out.append(np.concatenate(per_channel, axis=1))
    return np.concatenate(out, axis=0).astype(np.float32)


def _load_cache():
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    path = os.environ.get("FM_CACHE")
    if path and os.path.exists(path):
        d = np.load(path)
        for k, e in zip(d["keys"], d["emb"]):
            _CACHE[bytes(k)] = e


def embed(X: np.ndarray) -> np.ndarray:
    """Embeddings of the windows X, from the cache when available."""
    _load_cache()
    keys = [_key(w) for w in X]
    missing = [i for i, k in enumerate(keys) if k not in _CACHE]
    if missing:
        new = _embed_raw(X[missing])
        for i, e in zip(missing, new):
            _CACHE[keys[i]] = e
    return np.stack([_CACHE[k] for k in keys])


def precompute(X: np.ndarray, path: str) -> int:
    """Embed every window once and save the cache (keys + embeddings)."""
    keys, idx, seen = [], [], set()
    for i, w in enumerate(X):
        k = _key(w)
        if k not in seen:
            seen.add(k)
            keys.append(k)
            idx.append(i)
    emb = _embed_raw(X[idx])
    np.savez_compressed(path, keys=np.array(keys, dtype="S16"), emb=emb)
    return len(keys)


class FMArm:
    """Logistic regression on frozen foundation-model embeddings."""
    name = "Foundation model (Chronos) + logistic regression"

    def __init__(self, params, seed):
        self.params, self.seed = dict(params), seed
        self.history = []

    def fit(self, X, y, Xval=None, yval=None, epochs=None, norm=None):
        E = embed(X)
        self.scaler = StandardScaler().fit(E)
        Es = self.scaler.transform(E)
        self.model = LogisticRegression(C=self.params["C"], class_weight="balanced",
                                        max_iter=5000, random_state=self.seed).fit(Es, y)
        self.pca = PCA(n_components=min(C.FM_PCA_DIM, Es.shape[1]),
                       random_state=self.seed).fit(Es)
        return self

    def predict_proba(self, X):
        return full_proba(self.model, self.model.predict_proba(self.scaler.transform(embed(X))))

    def represent(self, X):
        return self.pca.transform(self.scaler.transform(embed(X)))

    def logits(self, X):
        """Energy score not defined for this arm (as for the tree ensembles)."""
        return None


# ---------------------------------------------------------------------------
# Hybrid arms (second pilot).  The first pilot (run06_fm) showed a negative
# MCC: Chronos scales every series by its own magnitude, so the embedding
# keeps the shape of a window but loses its amplitude, where fault signatures
# reside.  The hybrid arms give the amplitude back through the 30 window
# statistics of the random forest (training-scale normalization, as in
# models.RFArm) and keep the Chronos embedding for shape.  phi(.) for the
# atypicality test and the novelty scores stays the PCA of the embedding,
# which separated unseen regimes best within wells in the first pilot.
# ---------------------------------------------------------------------------
class _EmbeddingRepresentation:
    def _fit_embedding(self, X):
        E = embed(X)
        self.e_scaler = StandardScaler().fit(E)
        Es = self.e_scaler.transform(E)
        self.e_pca = PCA(n_components=min(C.FM_PCA_DIM, Es.shape[1]), random_state=self.seed).fit(Es)
        return Es

    def _pcs(self, X, k=None):
        Z = self.e_pca.transform(self.e_scaler.transform(embed(X)))
        return Z if k is None else Z[:, :k]

    def represent(self, X):
        return self._pcs(X)

    def logits(self, X):
        return None


class FMHybridRFArm(_EmbeddingRepresentation):
    """Random forest (same grid as the rf arm) on the 30 window statistics plus
    the first FM_HYBRID_PCS principal components of the embedding."""
    name = "Random forest on window statistics + foundation-model embedding"

    def __init__(self, params, seed):
        self.params, self.seed, self.history = dict(params), seed, []

    def _features(self, X):
        from .models import normalize, window_features
        return np.concatenate([window_features(normalize(X, self.norm)),
                               self._pcs(X, C.FM_HYBRID_PCS)], axis=1)

    def fit(self, X, y, Xval=None, yval=None, epochs=None, norm=None):
        from sklearn.ensemble import RandomForestClassifier
        from .models import N_THREADS, fit_normalizer
        self.norm = norm if norm is not None else fit_normalizer(X)
        self._fit_embedding(X)
        self.model = RandomForestClassifier(class_weight="balanced_subsample", random_state=self.seed,
                                            n_jobs=N_THREADS, **self.params)
        self.model.fit(self._features(X), y)
        return self

    def predict_proba(self, X):
        return full_proba(self.model, self.model.predict_proba(self._features(X)))


class FMHybridLRArm(_EmbeddingRepresentation):
    """Logistic regression on the standardized window statistics plus the
    standardized embedding."""
    name = "Logistic regression on window statistics + foundation-model embedding"

    def __init__(self, params, seed):
        self.params, self.seed, self.history = dict(params), seed, []

    def _raw(self, X):
        from .models import normalize, window_features
        return np.concatenate([window_features(normalize(X, self.norm)),
                               self.e_scaler.transform(embed(X))], axis=1)

    def fit(self, X, y, Xval=None, yval=None, epochs=None, norm=None):
        from .models import fit_normalizer
        self.norm = norm if norm is not None else fit_normalizer(X)
        self._fit_embedding(X)
        F = self._raw(X)
        self.f_scaler = StandardScaler().fit(F)
        self.model = LogisticRegression(C=self.params["C"], class_weight="balanced",
                                        max_iter=5000, random_state=self.seed).fit(self.f_scaler.transform(F), y)
        return self

    def predict_proba(self, X):
        return full_proba(self.model, self.model.predict_proba(self.f_scaler.transform(self._raw(X))))
