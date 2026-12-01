"""Level 5: Action-Masked Actor-Critic Networks (MLP, CTDE, ResNet-CTDE, 4x13 CardCNN-CTDE).

All 4 architectures share the exact same ``PPOAgent`` wrapper, save/load format,
and masked Categorical action head — making apples-to-apples comparisons effortless!
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from hearts_ai.agents.base import Agent
from hearts_ai.cards import NUM_CARDS, NUM_RANKS, NUM_SUITS
from hearts_ai.engine import NUM_PLAYERS, Observation
from hearts_ai.features import (
    HISTORY_VOCAB_SIZE,
    MAX_HISTORY_LEN,
    NUM_CRITIC_FEATURES,
    NUM_RICH_CARD_CHANNELS,
    NUM_RICH_CRITIC_CHANNELS,
    NUM_RICH_CRITIC_FEATURES,
    NUM_RICH_SCALARS,
    NUM_RICH_STATE_FEATURES,
    NUM_STATE_FEATURES,
    encode_history_tokens_from_obs,
    encode_rich_state,
    encode_state,
)


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    """Orthogonal weight init (standard PPO stability trick)."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class _ResBlock(nn.Module):
    """Pre-Norm Residual MLP block: ``h = h + F(LayerNorm(h))`` ("shared whiteboard")."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            _ortho_init(nn.Linear(dim, dim), gain=np.sqrt(2.0)),
            nn.ReLU(),
            _ortho_init(nn.Linear(dim, dim), gain=0.5),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.block(h)


class _CardGridEncoder(nn.Module):
    """4x13 Card-Grid CNN: shares rank-pattern filters across all 4 suits automatically."""

    def __init__(self, in_channels: int, scalar_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.card_floats = in_channels * NUM_CARDS

        # 1x3 and 1x5 convolutions slide along the 13 ranks with shared weights across all 4 suits
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(1, 5), padding=(0, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=(1, 1)),
            nn.ReLU(),
        )
        flat_dim = 16 * NUM_SUITS * NUM_RANKS + scalar_dim
        self.fc = nn.Sequential(
            _ortho_init(nn.Linear(flat_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        card_grid = x[:, : self.card_floats].view(b, self.in_channels, NUM_SUITS, NUM_RANKS)
        scalars = x[:, self.card_floats :]
        conv_flat = self.conv(card_grid).reshape(b, -1)
        return self.fc(torch.cat([conv_flat, scalars], dim=-1))


class ActorCriticNet(nn.Module):
    """Shared-trunk 2-layer MLP Actor-Critic (basic 179-float features)."""

    arch_name: str = "mlp"
    feature_mode: str = "basic"
    is_asymmetric: bool = False

    def __init__(self, state_dim: int = NUM_STATE_FEATURES, hidden: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = state_dim
        self.hidden = hidden

        self.trunk = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.actor = _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01)
        self.critic = _ortho_init(nn.Linear(hidden, 1), gain=1.0)

    def forward(
        self, x: torch.Tensor, critic_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(self.trunk(x))

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


class AsymmetricActorCriticNet(nn.Module):
    """CTDE ('Omniscient Coach') plain 2-layer MLP (basic 179 / 335 features)."""

    arch_name: str = "ctde_mlp"
    feature_mode: str = "basic"
    is_asymmetric: bool = True

    def __init__(
        self,
        state_dim: int = NUM_STATE_FEATURES,
        critic_dim: int = NUM_CRITIC_FEATURES,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = critic_dim
        self.hidden = hidden

        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01),
        )
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, 1), gain=1.0),
        )

    def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_net(x)

    def forward(
        self, x: torch.Tensor, critic_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if critic_x is None:
            raise ValueError("AsymmetricActorCriticNet.forward() requires critic_x.")
        return self.actor_net(x), self.critic_net(critic_x).squeeze(-1)

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


class ResNetCTDENet(nn.Module):
    """Residual MLP + Rich Per-Seat Memory + Omniscient Coach (works for ANY game!)."""

    arch_name: str = "resnet_ctde"
    feature_mode: str = "rich"
    is_asymmetric: bool = True

    def __init__(
        self,
        state_dim: int = NUM_RICH_STATE_FEATURES,
        critic_dim: int = NUM_RICH_CRITIC_FEATURES,
        hidden: int = 256,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = critic_dim
        self.hidden = hidden
        self.num_blocks = num_blocks

        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden), gain=np.sqrt(2.0)),
            nn.ReLU(),
            *[_ResBlock(hidden) for _ in range(num_blocks)],
            nn.LayerNorm(hidden),
            _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01),
        )
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, hidden), gain=np.sqrt(2.0)),
            nn.ReLU(),
            *[_ResBlock(hidden) for _ in range(num_blocks)],
            nn.LayerNorm(hidden),
            _ortho_init(nn.Linear(hidden, 1), gain=1.0),
        )

    def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_net(x)

    def forward(
        self, x: torch.Tensor, critic_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if critic_x is None:
            raise ValueError("ResNetCTDENet.forward() requires critic_x.")
        return self.actor_net(x), self.critic_net(critic_x).squeeze(-1)

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


class CardCNNCTDENet(nn.Module):
    """4x13 Card-Grid CNN + Rich Per-Seat Memory + Omniscient Coach."""

    arch_name: str = "cnn_ctde"
    feature_mode: str = "rich"
    is_asymmetric: bool = True

    def __init__(
        self,
        state_dim: int = NUM_RICH_STATE_FEATURES,
        critic_dim: int = NUM_RICH_CRITIC_FEATURES,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = critic_dim
        self.hidden = hidden

        self.actor_enc = _CardGridEncoder(NUM_RICH_CARD_CHANNELS, NUM_RICH_SCALARS, hidden)
        self.actor_head = _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01)

        self.critic_enc = _CardGridEncoder(NUM_RICH_CRITIC_CHANNELS, NUM_RICH_SCALARS, hidden)
        self.critic_head = _ortho_init(nn.Linear(hidden, 1), gain=1.0)

    def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_head(self.actor_enc(x))

    def forward(
        self, x: torch.Tensor, critic_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if critic_x is None:
            raise ValueError("CardCNNCTDENet.forward() requires critic_x.")
        logits = self.actor_head(self.actor_enc(x))
        value = self.critic_head(self.critic_enc(critic_x)).squeeze(-1)
        return logits, value

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


def hl_gauss_probs(
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Convert scalar targets into HL-Gauss categorical target distributions.

    Implements Farebrother et al. (2024, "Stop Regressing") / Imani & White (2018):
    integrates a Gaussian N(y, sigma^2) over each histogram bin via erf so
    categorical cross-entropy stays smooth and handles bimodal/cliffy returns.
    """
    # targets: (...), bin_edges: (K + 1,)
    inv_denom = 1.0 / (float(np.sqrt(2.0)) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((bin_edges - targets.unsqueeze(-1)) * inv_denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


class DistributionalCTDENet(nn.Module):
    """CTDE Actor-Critic with a Multi-Player Distributional (HL-Gauss) Critic.

    Actor is IDENTICAL to ``AsymmetricActorCriticNet`` (pure controlled ablation!).
    Critic outputs probability distributions over ``num_bins`` normalized terminal
    outcome buckets in [0, 1] for ALL 4 relative seats [me, left, across, right],
    eliminating MSE cliff-blurring and the L6 trick-boundary hack.
    """

    arch_name: str = "dist_ctde_mlp"
    feature_mode: str = "basic"
    is_asymmetric: bool = True
    is_distributional: bool = True
    is_multiplayer_critic: bool = True

    def __init__(
        self,
        state_dim: int = NUM_STATE_FEATURES,
        critic_dim: int = NUM_CRITIC_FEATURES,
        hidden: int = 256,
        num_bins: int = 27,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = critic_dim
        self.hidden = hidden
        self.num_bins = num_bins
        self.sigma_ratio = sigma_ratio

        # Bin centers evenly span [0.0, 1.0]; edges extend half a bin past both ends
        bin_width = 1.0 / float(num_bins - 1)
        centers = torch.linspace(0.0, 1.0, num_bins)
        edges = torch.linspace(-0.5 * bin_width, 1.0 + 0.5 * bin_width, num_bins + 1)
        self.register_buffer("bin_centers", centers)
        self.register_buffer("bin_edges", edges)
        self.hl_sigma = sigma_ratio * bin_width

        # Identical actor to AsymmetricActorCriticNet
        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01),
        )
        # Same trunk width, predicting 4 relative seats x K bins
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, NUM_PLAYERS * num_bins), gain=0.01),
        )

    def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_net(x)

    def critic_logits(self, critic_x: torch.Tensor) -> torch.Tensor:
        """Return raw bin logits of shape ``(B, NUM_PLAYERS, num_bins)``."""
        return self.critic_net(critic_x).view(-1, NUM_PLAYERS, self.num_bins)

    def critic_values_all(self, critic_x: torch.Tensor) -> torch.Tensor:
        """Expected terminal reward in [0, 1] for all 4 relative seats ``(B, 4)``."""
        probs = torch.softmax(self.critic_logits(critic_x), dim=-1)
        return (probs * self.bin_centers).sum(dim=-1)

    def critic_loss(self, critic_x: torch.Tensor, targets_all: torch.Tensor) -> torch.Tensor:
        """HL-Gauss cross-entropy loss across all 4 relative seats."""
        logits = self.critic_logits(critic_x)  # (B, 4, K)
        target_probs = hl_gauss_probs(targets_all, self.bin_edges, self.hl_sigma)
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def forward(
        self, x: torch.Tensor, critic_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if critic_x is None:
            raise ValueError("DistributionalCTDENet.forward() requires critic_x.")
        val_me = self.critic_values_all(critic_x)[:, 0]
        return self.actor_net(x), val_me

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


class HistoryDistCTDENet(nn.Module):
    """Experiment 2.2: Action-History GRU Encoder + Multi-Player Distributional CTDE.

    100% game-agnostic sequence upgrade:
    - Reads the causal play-by-play transcript ``[BOS, (rel_seat_0, act_0), ...]``
      with a compact GRU (d_emb=64, d_hid=128) + ply positional embeddings.
    - Fuses the GRU memory vector ``h_t`` with the 179-float current state inside
      the Actor so the player can track who played what and in what order.
    - Keeps the EXACT same Multi-Player HL-Gauss Distributional Critic as Exp 2.1
      for a clean single-variable comparison!
    """

    arch_name: str = "hist_dist_ctde"
    feature_mode: str = "basic"
    is_asymmetric: bool = True
    is_distributional: bool = True
    is_multiplayer_critic: bool = True
    uses_history: bool = True

    def __init__(
        self,
        state_dim: int = NUM_STATE_FEATURES,
        critic_dim: int = NUM_CRITIC_FEATURES,
        hidden: int = 256,
        hist_emb_dim: int = 64,
        hist_hidden: int = 128,
        num_bins: int = 27,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.critic_dim = critic_dim
        self.hidden = hidden
        self.hist_emb_dim = hist_emb_dim
        self.hist_hidden = hist_hidden
        self.num_bins = num_bins
        self.sigma_ratio = sigma_ratio

        bin_width = 1.0 / float(num_bins - 1)
        centers = torch.linspace(0.0, 1.0, num_bins)
        edges = torch.linspace(-0.5 * bin_width, 1.0 + 0.5 * bin_width, num_bins + 1)
        self.register_buffer("bin_centers", centers)
        self.register_buffer("bin_edges", edges)
        self.hl_sigma = sigma_ratio * bin_width

        # Causal Action-History Sequence Encoder (shared between Actor & rollouts)
        self.tok_emb = nn.Embedding(HISTORY_VOCAB_SIZE, hist_emb_dim)
        self.pos_emb = nn.Embedding(MAX_HISTORY_LEN, hist_emb_dim)
        self.gru = nn.GRU(hist_emb_dim, hist_hidden, batch_first=True)

        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + hist_hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, NUM_CARDS), gain=0.01),
        )
        # Identical Multi-Player Distributional Critic from Experiment 2.1
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden, NUM_PLAYERS * num_bins), gain=0.01),
        )

    def actor_parameters(self):
        """All parameters belonging to the Actor (history encoder + policy MLP)."""
        yield from self.tok_emb.parameters()
        yield from self.pos_emb.parameters()
        yield from self.gru.parameters()
        yield from self.actor_net.parameters()

    def encode_history_seq(self, toks: torch.Tensor) -> torch.Tensor:
        """Encode full causal token sequence ``(B, L)`` -> hidden states ``(B, L, hist_hidden)``."""
        _, seq_len = toks.shape
        pos = torch.arange(seq_len, device=toks.device).unsqueeze(0)
        emb = self.tok_emb(toks) + self.pos_emb(pos)
        out, _ = self.gru(emb)
        return out

    def step_history(
        self, tok_t: torch.Tensor, ply_idx: int, h_prev: torch.Tensor | None
    ) -> torch.Tensor:
        """Incremental O(1) GRU step for rollouts: ``tok_t (B,)`` -> ``h_next (1, B, H)``."""
        pos_vec = self.pos_emb.weight[ply_idx]
        x_step = (self.tok_emb(tok_t) + pos_vec).unsqueeze(1)  # (B, 1, E)
        _, h_next = self.gru(x_step, h_prev)
        return h_next

    def actor_logits_from_h(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.actor_net(torch.cat([x, h], dim=-1))

    def actor_logits(
        self,
        x: torch.Tensor,
        hist_toks: torch.Tensor | None = None,
        hist_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute actor logits given ``x (B, 179)`` and optional history tokens ``(B, L)``."""
        b = x.shape[0]
        if hist_toks is None:
            h = torch.zeros((b, self.hist_hidden), device=x.device, dtype=x.dtype)
        else:
            seq_out = self.encode_history_seq(hist_toks)
            if hist_lens is None:
                h = seq_out[:, -1, :]
            else:
                idx = (hist_lens - 1).clamp_min(0).view(b, 1, 1).expand(b, 1, self.hist_hidden)
                h = seq_out.gather(1, idx).squeeze(1)
        return self.actor_logits_from_h(x, h)

    def critic_logits(self, critic_x: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_x).view(-1, NUM_PLAYERS, self.num_bins)

    def critic_values_all(self, critic_x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.critic_logits(critic_x), dim=-1)
        return (probs * self.bin_centers).sum(dim=-1)

    def critic_loss(self, critic_x: torch.Tensor, targets_all: torch.Tensor) -> torch.Tensor:
        logits = self.critic_logits(critic_x)
        target_probs = hl_gauss_probs(targets_all, self.bin_edges, self.hl_sigma)
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def forward(
        self,
        x: torch.Tensor,
        critic_x: torch.Tensor | None = None,
        hist_toks: torch.Tensor | None = None,
        hist_lens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if critic_x is None:
            raise ValueError("HistoryDistCTDENet.forward() requires critic_x.")
        logits = self.actor_logits(x, hist_toks=hist_toks, hist_lens=hist_lens)
        val_me = self.critic_values_all(critic_x)[:, 0]
        return logits, val_me

    @staticmethod
    def masked_dist(logits: torch.Tensor, legal_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.masked_fill(~legal_mask, -1e9))


class BeliefHistoryCTDENet(HistoryDistCTDENet):
    """Experiment 2.3: Action-History GRU + Auxiliary Belief Head + Multi-Player Dist CTDE.

    Adds ONE targeted supervised head on top of ``[state_179, h_128]`` trained with
    masked cross-entropy to predict which opponent [Left, Across, Right] holds each
    currently unseen card. Gives the GRU ~20-39 dense labels per ply (instead of 1
    sparse end-of-hand RL scalar) and produces a learned belief model for search!
    """

    arch_name: str = "belief_hist_ctde"
    uses_belief: bool = True

    def __init__(
        self,
        state_dim: int = NUM_STATE_FEATURES,
        critic_dim: int = NUM_CRITIC_FEATURES,
        hidden: int = 256,
        hist_emb_dim: int = 64,
        hist_hidden: int = 128,
        num_bins: int = 27,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            critic_dim=critic_dim,
            hidden=hidden,
            hist_emb_dim=hist_emb_dim,
            hist_hidden=hist_hidden,
            num_bins=num_bins,
            sigma_ratio=sigma_ratio,
        )
        # Auxiliary Belief Head: predicts (52 cards x 3 relative opponents) from [x, h_t]
        self.belief_head = nn.Sequential(
            _ortho_init(nn.Linear(state_dim + hist_hidden, 128), gain=np.sqrt(2.0)),
            nn.LayerNorm(128),
            nn.ReLU(),
            _ortho_init(nn.Linear(128, NUM_CARDS * (NUM_PLAYERS - 1)), gain=0.01),
        )

    def actor_parameters(self):
        yield from super().actor_parameters()
        yield from self.belief_head.parameters()

    def belief_logits_from_h(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Return raw opponent-ownership logits of shape ``(B, 52, 3)``."""
        return self.belief_head(torch.cat([x, h], dim=-1)).view(-1, NUM_CARDS, NUM_PLAYERS - 1)

    def belief_loss_from_h(
        self, x: torch.Tensor, h: torch.Tensor, critic_x: torch.Tensor
    ) -> torch.Tensor:
        """Masked cross-entropy loss over all currently unseen opponent cards."""
        # Ground-truth opponent hands live in critic_x[:, 179:335] -> (B, 3, 52) -> (B, 52, 3)
        opp_hands = critic_x[:, self.state_dim : self.state_dim + 3 * NUM_CARDS].view(
            -1, NUM_PLAYERS - 1, NUM_CARDS
        ).transpose(1, 2)
        unseen_mask = opp_hands.sum(dim=-1) > 0.5  # (B, 52)
        if not bool(unseen_mask.any()):
            return x.new_zeros(())
        targets = opp_hands.argmax(dim=-1)  # (B, 52) in {0, 1, 2}
        logits = self.belief_logits_from_h(x, h)  # (B, 52, 3)
        per_card_ce = nn.functional.cross_entropy(
            logits[unseen_mask], targets[unseen_mask], reduction="mean"
        )
        return per_card_ce

    @torch.inference_mode()
    def predict_beliefs(
        self,
        x: torch.Tensor,
        hist_toks: torch.Tensor,
        hist_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict probability distribution ``(B, 52, 3)`` over [Left, Across, Right]."""
        b = x.shape[0]
        seq_out = self.encode_history_seq(hist_toks)
        if hist_lens is None:
            h = seq_out[:, -1, :]
        else:
            idx = (hist_lens - 1).clamp_min(0).view(b, 1, 1).expand(b, 1, self.hist_hidden)
            h = seq_out.gather(1, idx).squeeze(1)
        return torch.softmax(self.belief_logits_from_h(x, h), dim=-1)


AnyPPONet = (
    ActorCriticNet
    | AsymmetricActorCriticNet
    | DistributionalCTDENet
    | HistoryDistCTDENet
    | BeliefHistoryCTDENet
    | ResNetCTDENet
    | CardCNNCTDENet
)


class PPOAgent(Agent):
    """Plays Hearts using any trained Actor-Critic network."""

    def __init__(
        self,
        net: AnyPPONet,
        *,
        deterministic: bool = True,
        name: str = "PPO",
    ) -> None:
        self.net = net
        self.deterministic = deterministic
        self.name = name

    def _encode(self, obs: Observation) -> np.ndarray:
        return encode_rich_state(obs) if self.net.feature_mode == "rich" else encode_state(obs)

    @torch.inference_mode()
    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        self.net.eval()
        x = torch.from_numpy(self._encode(obs)).unsqueeze(0)
        mask_t = torch.tensor(legal_mask, dtype=torch.bool).unsqueeze(0)
        if getattr(self.net, "uses_history", False):
            toks = torch.from_numpy(encode_history_tokens_from_obs(obs)).unsqueeze(0)
            logits = self.net.actor_logits(x, hist_toks=toks)  # type: ignore[call-arg]
        else:
            logits = self.net.actor_logits(x)

        if self.deterministic:
            masked_logits = logits.masked_fill(~mask_t, -1e9)
            return int(masked_logits.argmax(dim=-1).item())

        dist = self.net.masked_dist(logits, mask_t)
        return int(dist.sample().item())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": self.net.arch_name,
            "asymmetric": self.net.is_asymmetric,
            "state_dim": self.net.state_dim,
            "critic_dim": self.net.critic_dim,
            "hidden": self.net.hidden,
            "state_dict": self.net.state_dict(),
        }
        if isinstance(self.net, ResNetCTDENet):
            payload["num_blocks"] = self.net.num_blocks
        if isinstance(self.net, DistributionalCTDENet):
            payload["num_bins"] = self.net.num_bins
            payload["sigma_ratio"] = self.net.sigma_ratio
        if isinstance(self.net, HistoryDistCTDENet):
            payload["num_bins"] = self.net.num_bins
            payload["sigma_ratio"] = self.net.sigma_ratio
            payload["hist_emb_dim"] = self.net.hist_emb_dim
            payload["hist_hidden"] = self.net.hist_hidden
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        deterministic: bool = True,
        name: str = "PPO",
    ) -> PPOAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        arch = ckpt.get("arch")
        if arch is None:
            arch = "ctde_mlp" if ckpt.get("asymmetric", False) else "mlp"

        net: AnyPPONet
        if arch == "belief_hist_ctde":
            net = BeliefHistoryCTDENet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
                hist_emb_dim=ckpt.get("hist_emb_dim", 64),
                hist_hidden=ckpt.get("hist_hidden", 128),
                num_bins=ckpt.get("num_bins", 27),
                sigma_ratio=ckpt.get("sigma_ratio", 0.75),
            )
        elif arch == "hist_dist_ctde":
            net = HistoryDistCTDENet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
                hist_emb_dim=ckpt.get("hist_emb_dim", 64),
                hist_hidden=ckpt.get("hist_hidden", 128),
                num_bins=ckpt.get("num_bins", 27),
                sigma_ratio=ckpt.get("sigma_ratio", 0.75),
            )
        elif arch == "dist_ctde_mlp":
            net = DistributionalCTDENet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
                num_bins=ckpt.get("num_bins", 27),
                sigma_ratio=ckpt.get("sigma_ratio", 0.75),
            )
        elif arch == "resnet_ctde":
            net = ResNetCTDENet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
                num_blocks=ckpt.get("num_blocks", 3),
            )
        elif arch == "cnn_ctde":
            net = CardCNNCTDENet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
            )
        elif arch == "ctde_mlp":
            net = AsymmetricActorCriticNet(
                state_dim=ckpt["state_dim"],
                critic_dim=ckpt["critic_dim"],
                hidden=ckpt["hidden"],
            )
        else:
            net = ActorCriticNet(state_dim=ckpt["state_dim"], hidden=ckpt["hidden"])

        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return cls(net, deterministic=deterministic, name=name)
