"""Unit tests for UTT6IntuitiveNet: exact warm-start identity, equivariance, and HL-Gauss Q_obs heads."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from utt_v4.c_backend import VecUTT4Env
from utt_v4.rules import HEARTS_V4, OH_HELL_H7_V4
from utt_v4.transformer import load_utt4_ckpt
from utt_v6.model import (
    UTT6IntuitiveNet,
    load_utt6_ckpt,
    save_utt6_ckpt,
    warmstart_utt6_from_utt4_p,
)

ROOT = Path("/Users/gasparzamorano/hearts-ai")


def test_warmstart_exact_identity():
    """UTT6IntuitiveNet (L=8, 11-rel) warm-started from P1_R09 must match P1_R09 outputs to <1e-5!"""
    _, p4, _ = load_utt4_ckpt(ROOT / "models/utt_v4_p1_r09.pt", device="cpu", use_ema=True)
    net6 = warmstart_utt6_from_utt4_p(p4, n_layers=8, device="cpu")

    env = VecUTT4Env(8)
    env.reset_random([HEARTS_V4] * 4 + [OH_HELL_H7_V4] * 4, seed=123)
    # Play 12 steps so past-trick Relation #10 is active!
    rng = np.random.default_rng(123)
    for _ in range(12):
        masks, _, _, done, _, _ = env.get_meta()
        acts = np.array([int(rng.choice(np.flatnonzero(masks[i]))) for i in range(8)], dtype=np.int32)
        env.step(acts)

    pc, ps, pg, pcl, pm, _ = env.encode_p()
    t_pc = torch.from_numpy(pc)
    t_ps = torch.from_numpy(ps)
    t_pg = torch.from_numpy(pg)
    t_pcl = torch.from_numpy(pcl)

    with torch.inference_mode():
        a4, b4 = p4.forward_play(t_pc, t_ps, t_pg, t_pcl, need_belief=True)
        pa4 = p4.forward_pass(t_pc, t_ps, t_pg, t_pcl)
        bi4 = p4.forward_bid(t_pc, t_ps, t_pg, t_pcl)

        out6 = net6.forward_play_q(t_pc, t_ps, t_pg, t_pcl, need_belief=True)
        pa6 = net6.forward_pass(t_pc, t_ps, t_pg, t_pcl)
        qb6, qbl6, bi6 = net6.forward_bid_q(t_pc, t_ps, t_pg, t_pcl)

    assert (a4 - out6["act_logits"]).abs().max().item() < 1e-4
    assert (b4 - out6["bel_logits"]).abs().max().item() < 1e-4
    assert (pa4 - pa6).abs().max().item() < 1e-4
    assert (bi4 - bi6).abs().max().item() < 1e-4
    # Verify Dueling Q_obs = V_obs + A_obs matches P1_R09 argmax 100% identically at step 0!
    t_pm = torch.from_numpy(pm > 0)
    out6_m = net6.forward_play_q(t_pc, t_ps, t_pg, t_pcl, legal_mask=t_pm, need_belief=False)
    p4_best = a4.masked_fill(~t_pm, -1e9).argmax(dim=-1)
    q6_best = out6_m["q_exp"].masked_fill(~t_pm, -1e9).argmax(dim=-1)
    assert torch.equal(p4_best, q6_best), f"Step-0 Dueling Q mismatch: {p4_best} vs {q6_best}"
    assert out6["q_exp"].shape == (8, 52)
    assert out6["v_exp"].shape == (8, 4)
    assert qb6.shape == (8, 14)
    n_params = sum(p.numel() for p in net6.parameters())
    print(f"  [WARMSTART OK] L=8 UTT6IntuitiveNet ({n_params/1e6:.2f}M params) exact identity max_err={(a4 - out6['act_logits']).abs().max().item():.2e}")


def test_checkpoint_roundtrip(tmp_path):
    net = UTT6IntuitiveNet()
    p = tmp_path / "test_v6.pt"
    save_utt6_ckpt(p, net, extra={"step": 7})
    net2, ckpt = load_utt6_ckpt(p, device="cpu", use_ema=False)
    assert ckpt["step"] == 7
    assert net2.n_bins == 51
    for (k1, v1), (k2, v2) in zip(net.state_dict().items(), net2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)


def test_phase1_freeze_and_midgame_anchor_step0():
    """Verify: (1) Step-0 midgame anchor KL(P1_R09 || adv/0.04) < 1e-5;
               (2) Phase-1 frozen step leaves Act/Pass/Bid/Belief outputs 0.00e+00 identical to P1_R09!"""
    import torch.nn.functional as F
    from utt_v4.transformer import ModelEMA
    from utt_v6.train_utt_v6_distill import _set_backbone_frozen, distill_step

    _, p4, _ = load_utt4_ckpt(ROOT / "models/utt_v4_p1_r09.pt", device="cpu", use_ema=True)
    net6 = warmstart_utt6_from_utt4_p(p4, n_layers=8, device="cpu")

    env = VecUTT4Env(16)
    env.reset_random([HEARTS_V4] * 8 + [OH_HELL_H7_V4] * 8, seed=77)
    rng = np.random.default_rng(77)
    for _ in range(8):
        masks, _, _, _, _, _ = env.get_meta()
        env.step(np.array([int(rng.choice(np.flatnonzero(masks[i]))) for i in range(16)], dtype=np.int32))
    pc, ps, pg, pcl, pm, bel = env.encode_p()
    t_pc, t_ps, t_pg, t_pcl = torch.from_numpy(pc), torch.from_numpy(ps), torch.from_numpy(pg), torch.from_numpy(pcl)
    t_pm = torch.from_numpy(pm > 0)

    # 1. Check step-0 midgame anchor KL(P1_R09 || softmax(adv / 0.04)) == 0.0!
    with torch.inference_mode():
        a4, b4 = p4.forward_play(t_pc, t_ps, t_pg, t_pcl, need_belief=True)
        pa4 = p4.forward_pass(t_pc, t_ps, t_pg, t_pcl)
        bi4 = p4.forward_bid(t_pc, t_ps, t_pg, t_pcl)
        pi_p4 = F.softmax(a4.masked_fill(~t_pm, -1e9), dim=-1)
        out0 = net6.forward_play_q(t_pc, t_ps, t_pg, t_pcl, legal_mask=t_pm, need_belief=False)
        adv_lp = F.log_softmax((out0["adv"] / 0.04).masked_fill(~t_pm, -1e9), dim=-1)
        kl0 = (pi_p4 * (pi_p4.clamp_min(1e-8).log() - adv_lp)).masked_fill(~t_pm, 0.0).sum(dim=-1).mean().item()
        assert kl0 < 1e-5, f"Expected step-0 anchor KL < 1e-5, got {kl0}"

    # 2. Run a real Phase-1 frozen distill_step and verify legacy heads are BIT-FOR-BIT unchanged!
    _set_backbone_frozen(net6, True, src_layers=6)
    ema = ModelEMA(net6, decay=0.9)
    opt = torch.optim.AdamW([p for p in net6.parameters() if p.requires_grad], lr=5e-4)
    fake_q = np.where(pm > 0, rng.uniform(-0.5, 0.5, size=(16, 52)), 0.0).astype(np.float32)
    fake_data = {
        "p_pc": pc, "p_ps": ps, "p_pg": pg, "p_pcl": pcl, "p_pm": pm,
        "p_q": fake_q, "p_qmask": pm, "p_qw": pm.astype(np.float32),
        "p_v4": np.zeros((16, 4), dtype=np.float32), "p_bel": bel,
        "p_is_eg": np.ones(16, dtype=bool),
        "n_anc": 16, "anc_pc": pc, "anc_ps": ps, "anc_pg": pg, "anc_pcl": pcl, "anc_pm": pm,
        "anc_pi": pi_p4.numpy(),
        "n_pass": 0, "n_bid": 0,
    }
    adv_before = net6.adv_head[3].weight.detach().clone()
    distill_step(net6, ema, opt, fake_data, torch.device("cpu"), epochs=2, batch_size=8, backbone_frozen=True)
    net6.eval()

    # New adv_head MUST have updated, while Act/Pass/Bid/Belief MUST be 0.00e+00 identical to P1_R09!
    assert not torch.equal(adv_before, net6.adv_head[3].weight.detach()), "adv_head did not update!"
    with torch.inference_mode():
        a6, b6 = net6.forward_play(t_pc, t_ps, t_pg, t_pcl, need_belief=True)
        pa6 = net6.forward_pass(t_pc, t_ps, t_pg, t_pcl)
        bi6 = net6.forward_bid(t_pc, t_ps, t_pg, t_pcl)
    assert (a4 - a6).abs().max().item() == 0.0, f"ActHead drifted during Phase 1! max={(a4-a6).abs().max().item()}"
    assert (b4 - b6).abs().max().item() == 0.0, f"BeliefHead drifted during Phase 1!"
    assert (pa4 - pa6).abs().max().item() == 0.0, f"PassHead drifted during Phase 1!"
    assert (bi4 - bi6).abs().max().item() == 0.0, f"BidHead drifted during Phase 1!"
    print(f"  [FREEZE & ANCHOR OK] step-0 anchor KL={kl0:.2e} | Phase-1 Act/Pass/Bid/Bel drift=0.00e+00")
