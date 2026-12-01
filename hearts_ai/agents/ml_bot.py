"""Level 4: Supervised ML Value Agents (Ridge, HistGradientBoosting, Tiny PyTorch MLP).

Any regressor with a ``.predict(X) -> 1D array`` method plugs straight into
``ValueModelAgent``. At test time it does ZERO tree search—just one batched
forward pass over the legal cards, picking the lowest predicted final score!
"""

from __future__ import annotations

import random
from typing import Protocol

import numpy as np
import torch
from torch import nn

from hearts_ai.agents.base import Agent
from hearts_ai.engine import Observation
from hearts_ai.features import NUM_FEATURES, encode_legal_batch


class Regressor(Protocol):
    """Minimal scikit-learn-style protocol shared by Ridge, HGB, and TorchMLP."""

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class ValueModelAgent(Agent):
    """Greedy agent that picks the legal card with lowest predicted final score."""

    def __init__(self, model: Regressor, name: str = "ValueModel") -> None:
        self.model = model
        self.name = name

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        X = encode_legal_batch(obs, legal)
        preds = self.model.predict(X)
        return legal[int(np.argmin(preds))]


class TorchMLPRegressor:
    """Tiny 2-hidden-layer PyTorch MLP (231 -> 128 -> 64 -> 1) with sklearn-like API."""

    def __init__(
        self,
        in_features: int = NUM_FEATURES,
        hidden1: int = 128,
        hidden2: int = 64,
        lr: float = 2e-3,
        epochs: int = 12,
        batch_size: int = 1024,
        seed: int = 42,
    ) -> None:
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> TorchMLPRegressor:
        torch.manual_seed(self.seed)
        X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        n = X_t.shape[0]
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                pred = self.net(X_t[idx]).squeeze(-1)
                loss = loss_fn(pred, y_t[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.net.eval()
        return self

    @torch.inference_mode()
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return self.net(X_t).squeeze(-1).numpy()
