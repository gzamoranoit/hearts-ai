"""Unified CLI for UTT v8 Stage B Fast League RL (`4.096M -> 20.480M` hands).

Subcommands:
  - `preflight`       : Warmed-up production throughput & `pay4_head` overhead benchmark.
  - `migrate-init`    : Explicit Stage A (`4.096M`) -> Stage B migration creating `resume_latest.pt` + receipt.
  - `train`           : Start (via migration if empty) or fail-closed resume Stage B training.
  - `eval-milestone`  : Lightweight 5-panel greedy + Duplicate-Deal Win Score vs 4M + critic offline + optional N=50.
  - `verify-seeds`    : Fail-closed verification of Stage B's 15M seed registry & holdout isolation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from utt_v8.fast_rl.stage_b.curriculum_b import (
    STAGE_B_SEEDS,
    assert_stage_b_seeds_clean,
    sample_stage_b_rules,
    summarize_stage_b_rules,
)
from utt_v8.fast_rl.stage_b.eval_b import (
    run_stage_b_milestone_eval,
    run_stage_b_preflight,
)
from utt_v8.fast_rl.stage_b.trainer_b import (
    StageBConfig,
    migrate_stage_a_to_stage_b,
    run_stage_b_training,
)


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev_str)


def main() -> None:
    p = argparse.ArgumentParser(description="UTT v8 Stage B Fast League RL CLI")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    sub = p.add_subparsers(dest="cmd", required=True)

    # verify-seeds
    p_vs = sub.add_parser("verify-seeds")
    p_vs.add_argument("--sample-n", type=int, default=1024)

    # preflight
    p_pf = sub.add_parser("preflight")
    p_pf.add_argument("out_dir")
    p_pf.add_argument("--stage-a-dir", required=True)
    p_pf.add_argument("--n-slots", type=int, default=1024)
    p_pf.add_argument("--n-threads", type=int, default=4)
    p_pf.add_argument("--block-hands", type=int, default=8192)
    p_pf.add_argument("--n-timed-blocks", type=int, default=4)
    p_pf.add_argument("--bank-size", type=int, default=4096)

    # migrate-init
    p_mi = sub.add_parser("migrate-init")
    p_mi.add_argument("out_dir")
    p_mi.add_argument("--stage-a-dir", required=True)
    p_mi.add_argument("--label", default="stage_b_20m")
    p_mi.add_argument("--target-hands", type=int, default=20_480_000)
    p_mi.add_argument("--n-slots", type=int, default=1024)
    p_mi.add_argument("--n-threads", type=int, default=4)
    p_mi.add_argument("--max-curated-snaps", type=int, default=20)
    p_mi.add_argument("--allow-overwrite", action="store_true")

    # train
    p_tr = sub.add_parser("train")
    p_tr.add_argument("out_dir")
    p_tr.add_argument("--stage-a-dir", default=None)
    p_tr.add_argument("--label", default="stage_b_20m")
    p_tr.add_argument("--target-hands", type=int, default=None)
    p_tr.add_argument("--max-blocks", type=int, default=0)
    p_tr.add_argument("--max-wall-minutes", type=float, default=0.0)
    p_tr.add_argument("--n-slots", type=int, default=1024)
    p_tr.add_argument("--n-threads", type=int, default=4)
    p_tr.add_argument("--allow-source-migration", action="store_true")

    # eval-milestone
    p_ev = sub.add_parser("eval-milestone")
    p_ev.add_argument("out_dir")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--ref-4m", required=True)
    p_ev.add_argument("--r16-ckpt", required=True)
    p_ev.add_argument("--arm-d-ckpt", default=None)
    p_ev.add_argument("--label", required=True)
    p_ev.add_argument("--count-practiced", type=int, default=32)
    p_ev.add_argument("--count-unlocked", type=int, default=32)
    p_ev.add_argument("--count-unseen", type=int, default=32)
    p_ev.add_argument("--count-suite7", type=int, default=16)
    p_ev.add_argument("--count-hearts", type=int, default=64)
    p_ev.add_argument("--no-critic-offline", action="store_true")
    p_ev.add_argument("--run-search-n50", action="store_true")
    p_ev.add_argument("--search-count", type=int, default=16)

    args = p.parse_args()
    device = _resolve_device(args.device)

    if args.cmd == "verify-seeds":
        s = assert_stage_b_seeds_clean()
        rs = sample_stage_b_rules(int(args.sample_n), int(STAGE_B_SEEDS["train_base"]) + 1000)
        print(json.dumps({"seeds_verified": len(s), "sample_summary": summarize_stage_b_rules(rs)}, indent=2))
    elif args.cmd == "preflight":
        rep = run_stage_b_preflight(
            stage_a_dir=Path(args.stage_a_dir),
            out_dir=Path(args.out_dir),
            device=device,
            n_slots=int(args.n_slots),
            n_threads=int(args.n_threads),
            block_hands=int(args.block_hands),
            n_timed_blocks=int(args.n_timed_blocks),
            bank_size=int(args.bank_size),
        )
        print(json.dumps(rep, indent=2))
    elif args.cmd == "migrate-init":
        cfg = StageBConfig(
            target_total_hands=int(args.target_hands),
            n_slots=int(args.n_slots),
            n_threads=int(args.n_threads),
        )
        rec = migrate_stage_a_to_stage_b(
            stage_a_dir=Path(args.stage_a_dir),
            out_dir=Path(args.out_dir),
            cfg=cfg,
            device=device,
            run_label=str(args.label),
            max_curated_snaps=int(args.max_curated_snaps),
            allow_overwrite=bool(args.allow_overwrite),
        )
        print(json.dumps(rec, indent=2))
    elif args.cmd == "train":
        cfg_opt = None
        if args.stage_a_dir is not None and not (Path(args.out_dir) / "resume_latest.pt").is_file():
            cfg_opt = StageBConfig(
                target_total_hands=int(args.target_hands) if args.target_hands is not None else 20_480_000,
                n_slots=int(args.n_slots),
                n_threads=int(args.n_threads),
            )
        rep = run_stage_b_training(
            out_dir=Path(args.out_dir),
            device=device,
            stage_a_dir=Path(args.stage_a_dir) if args.stage_a_dir else None,
            cfg=cfg_opt,
            run_label=str(args.label),
            max_blocks_this_session=int(args.max_blocks),
            max_wall_minutes=float(args.max_wall_minutes),
            override_target_hands=int(args.target_hands) if args.target_hands is not None else None,
            allow_source_migration=bool(args.allow_source_migration),
        )
        print(json.dumps(rep, indent=2))
    elif args.cmd == "eval-milestone":
        rep = run_stage_b_milestone_eval(
            ckpt_path=Path(args.ckpt),
            ref_4m_path=Path(args.ref_4m),
            r16_ckpt=Path(args.r16_ckpt),
            arm_d_ckpt=Path(args.arm_d_ckpt) if args.arm_d_ckpt else None,
            out_dir=Path(args.out_dir),
            device=device,
            label=str(args.label),
            count_practiced=int(args.count_practiced),
            count_unlocked=int(args.count_unlocked),
            count_unseen=int(args.count_unseen),
            count_suite7=int(args.count_suite7),
            count_hearts=int(args.count_hearts),
            run_critic_offline=not bool(args.no_critic_offline),
            run_search_n50=bool(args.run_search_n50),
            search_count_per_fam=int(args.search_count),
        )
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
