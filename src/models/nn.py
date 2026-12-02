"""Neural models (owner: Ruaa): PyTorch MLP (working baseline), 1D-CNN (TODO).

Models are wrapped as sklearn-compatible classifiers so they drop into build_pipeline,
cv.evaluate and joblib exactly like every other model. CPU only.

TODO (Ruaa, member 4). Workload: "Neural family: MLP and 1D-CNN in PyTorch (keep small for
runtime) -> Tuned models + results table" (9 h). Log results to results/experiments.csv:
- 1D-CNN over the 561-feature vector (treat features as a 1-D sequence, or reshape the
  per-axis blocks into channels); same wrapper interface as TorchMLPClassifier
- early stopping on an inner stratified split; LR schedule; batch-norm vs layer-norm
- per-row latency: torch.set_num_threads(1) at inference, TorchScript / ONNX export,
  compare against the sklearn models in the accuracy-vs-runtime plot
- robustness: train with src.augment (device simulation) and input noise
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn

from src.config import get_seed


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Small MLP: Linear -> ReLU -> Dropout blocks, trained with Adam + cross-entropy."""

    def __init__(self, hidden_sizes=(256, 128), dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-4, epochs: int = 30, batch_size: int = 64,
                 random_state: int | None = None, verbose: bool = False):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    def _build(self, n_in: int, n_out: int) -> nn.Module:
        layers: list[nn.Module] = []
        prev = n_in
        for h in self.hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        seed = get_seed() if self.random_state is None else self.random_state
        torch.manual_seed(seed)
        X = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y_idx.astype(np.int64))
        self.model_ = self._build(X.shape[1], len(self.classes_))
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(seed)
        self.model_.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=gen)
            total = 0.0
            for start in range(0, len(Xt), self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            if self.verbose:
                print(f"epoch {epoch + 1}/{self.epochs} loss={total / len(Xt):.4f}")
        self.model_.eval()
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        with torch.inference_mode():
            logits = self.model_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_mlp_torch(random_state: int | None = None, **params):
    rs = get_seed() if random_state is None else random_state
    return TorchMLPClassifier(random_state=rs, **params)


MLP_GRID = {"model__hidden_sizes": [(256, 128), (512, 256), (128,)],
            "model__dropout": [0.1, 0.3], "model__lr": [1e-3, 3e-4]}

MODELS = {"mlp_torch": (make_mlp_torch, MLP_GRID)}
