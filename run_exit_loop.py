"""Automated Expert Iteration (ExIt) Loop toward 90%+ Checkered Deck White Stake Win Rate.

Each round executes:
    1. Beam Search (`beam_search.py`) with the current champion checkpoint to collect
       `--target-steps` clean winning Ante 1-8 trajectories (with Boss IDs + 8x aux score labels).
    2. Supervised Fine-Tuning (`train_sft.py`) with auxiliary score + debuff loss.
    3. PPO Fine-Tuning (`train_ppo.py`) with Critic warmup, constant SFT KL anchor,
       Go-Explore high-Ante archive, and state-hash revisit penalty.
    4. 100-seed unseen greedy evaluation (`eval_play.py`, seeds 1000..1099) + monotonic ratchet
       keeping whichever checkpoint achieves the highest `(win_rate, mean_rounds)`.

Usage:
    uv run python run_exit_loop.py --init-checkpoint checkpoints/balatro_sft_v3_a10_ppo_3m.pt --rounds 4
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time


def _run_cmd(cmd: list[str], title: str) -> str:
    print(f"\n{'=' * 78}\n[ExIt] {title}\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed (exit {ret}): {' '.join(cmd)}")
    return "".join(lines)


def _eval_checkpoint(ckpt_path: str, deck: str, episodes: int, seed: int) -> dict[str, float]:
    out = _run_cmd(
        [
            sys.executable,
            "eval_play.py",
            "--checkpoint",
            ckpt_path,
            "--deck",
            deck,
            "--episodes",
            str(episodes),
            "--seed",
            str(seed),
            "--quiet",
        ],
        f"Evaluating {ckpt_path} ({episodes} unseen seeds {seed}..{seed + episodes - 1})",
    )
    m_win = re.search(r"Win rate \(Ante 8\+\)\s*:\s*([0-9.]+)%", out)
    m_rnd = re.search(r"Mean rounds beaten\s*:\s*([0-9.]+)", out)
    m_ant = re.search(r"Mean ante reached\s*:\s*([0-9.]+)", out)
    m_ret = re.search(r"Mean return\s*:\s*([+-]?[0-9.]+)", out)
    return {
        "win_rate": float(m_win.group(1)) if m_win else 0.0,
        "mean_rounds": float(m_rnd.group(1)) if m_rnd else 0.0,
        "mean_ante": float(m_ant.group(1)) if m_ant else 1.0,
        "mean_return": float(m_ret.group(1)) if m_ret else 0.0,
    }


def _parse_beam_rate(out: str) -> float:
    matches = re.findall(r"attempted=\s*\d+\s*\(\s*([0-9.]+)%\)", out)
    return float(matches[-1]) if matches else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description="Automated Expert Iteration (Beam Search -> SFT -> PPO) loop")
    p.add_argument("--init-checkpoint", type=str, required=True)
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--start-round", type=int, default=1)
    p.add_argument("--target-win-rate", type=float, default=90.0)
    # Beam Search args (low-RAM defaults)
    p.add_argument("--target-steps", type=int, default=100_000)
    p.add_argument("--beam-width", type=int, default=6)
    p.add_argument("--branch-factor", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--beam-workers", type=int, default=4)
    # SFT args
    p.add_argument("--sft-epochs", type=int, default=15)
    p.add_argument("--rolling-window", type=int, default=2, help="Train SFT on latest N ExIt datasets combined (low-RAM preallocated)")
    p.add_argument("--torch-threads", type=int, default=6)
    # PPO args
    p.add_argument("--ppo-steps", type=int, default=1_500_000)
    p.add_argument("--ppo-lr", type=float, default=3e-5)
    p.add_argument("--sft-kl-coef", type=float, default=0.005)
    p.add_argument("--revisit-free-penalty", type=float, default=0.15)
    p.add_argument("--novel-free-penalty", type=float, default=0.025)
    p.add_argument("--tag", type=str, default="exit2", help="Prefix for generated data/checkpoints/TensorBoard runs")
    # Eval args
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--log-csv", type=str, default="checkpoints/exit_log.csv")
    args = p.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    write_hdr = not os.path.exists(args.log_csv)
    log_f = open(args.log_csv, "a", newline="")
    log_w = csv.writer(log_f)
    if write_hdr:
        log_w.writerow(
            [
                "round",
                "stage",
                "checkpoint",
                "beam_win_pct",
                "eval_win_pct",
                "mean_rounds",
                "mean_ante",
                "mean_return",
                "elapsed_min",
            ]
        )
        log_f.flush()

    t_start = time.perf_counter()
    champ_ckpt = args.init_checkpoint
    champ_metrics = _eval_checkpoint(champ_ckpt, args.deck, args.eval_episodes, args.eval_seed)
    log_w.writerow(
        [
            args.start_round - 1,
            "init",
            champ_ckpt,
            "",
            champ_metrics["win_rate"],
            champ_metrics["mean_rounds"],
            champ_metrics["mean_ante"],
            champ_metrics["mean_return"],
            round((time.perf_counter() - t_start) / 60.0, 2),
        ]
    )
    log_f.flush()
    print(
        f"\n[ExIt] Initial Champion: {champ_ckpt} -> "
        f"win={champ_metrics['win_rate']:.1f}%, rounds={champ_metrics['mean_rounds']:.2f}",
        flush=True,
    )

    recent_datasets: list[str] = []
    for r in range(args.start_round, args.start_round + args.rounds):
        if champ_metrics["win_rate"] >= args.target_win_rate:
            print(
                f"\n[ExIt] Reached target win rate {champ_metrics['win_rate']:.1f}% >= {args.target_win_rate:.1f}%! Stopping.",
                flush=True,
            )
            break

        data_path = f"data/{args.tag}_r{r}_{args.deck}_100k.npz"
        sft_ckpt = f"checkpoints/balatro_{args.tag}_r{r}_sft.pt"
        ppo_ckpt = f"checkpoints/balatro_{args.tag}_r{r}_ppo.pt"
        ppo_best = f"checkpoints/balatro_{args.tag}_r{r}_ppo_best.pt"
        ppo_csv = f"checkpoints/metrics_{args.tag}_r{r}.csv"

        # 1. Tactical Beam Search trajectory generation (disjoint 1M-spaced seed range per round!)
        beam_seed = 5_000_000 + 1_000_000 * r
        beam_out = _run_cmd(
            [
                sys.executable,
                "beam_search.py",
                "--checkpoint",
                champ_ckpt,
                "--deck",
                args.deck,
                "--stake",
                str(args.stake),
                "--beam-width",
                str(args.beam_width),
                "--branch-factor",
                str(args.branch_factor),
                "--temperature",
                str(args.temperature),
                "--min-ante",
                "9",
                "--max-ante-stop",
                "9",
                "--target-steps",
                str(args.target_steps),
                "--workers",
                str(args.beam_workers),
                "--start-seed",
                str(beam_seed),
                "--out",
                data_path,
            ],
            f"Round {r} Step 1/3: Tactical Beam Search ({args.target_steps:,} steps from {champ_ckpt})",
        )
        beam_rate = _parse_beam_rate(beam_out)
        recent_datasets.append(data_path)
        sft_files = recent_datasets[-max(1, args.rolling_window) :]

        # 2. SFT with Auxiliary Score + Debuff + Calibrated Critic (`value_head`) Loss
        _run_cmd(
            [
                sys.executable,
                "train_sft.py",
                "--data",
                *sft_files,
                "--epochs",
                str(args.sft_epochs),
                "--torch-threads",
                str(args.torch_threads),
                "--save-path",
                sft_ckpt,
                "--run-name",
                f"{args.tag}_r{r}_sft",
            ],
            f"Round {r} Step 2/3: SFT on {sft_files}",
        )
        sft_metrics = _eval_checkpoint(sft_ckpt, args.deck, args.eval_episodes, args.eval_seed)
        log_w.writerow(
            [
                r,
                "sft",
                sft_ckpt,
                beam_rate,
                sft_metrics["win_rate"],
                sft_metrics["mean_rounds"],
                sft_metrics["mean_ante"],
                sft_metrics["mean_return"],
                round((time.perf_counter() - t_start) / 60.0, 2),
            ]
        )
        log_f.flush()

        # 3. PPO Fine-Tuning from SFT checkpoint (Critic warmup + constant KL anchor + revisit penalty)
        _run_cmd(
            [
                sys.executable,
                "train_ppo.py",
                "--deck",
                args.deck,
                "--stake",
                str(args.stake),
                "--total-steps",
                str(args.ppo_steps),
                "--num-envs",
                "16",
                "--num-steps",
                "128",
                "--minibatch-size",
                "256",
                "--update-epochs",
                "4",
                "--lr",
                str(args.ppo_lr),
                "--ent-coef",
                "0.003",
                "--ent-coef-end",
                "0.001",
                "--archive-envs",
                "8",
                "--min-archive-ante",
                "3",
                "--archive-cap",
                "48",
                "--critic-warmup",
                "15",
                "--critic-warmup-lr",
                "0.001",
                "--sft-kl-coef",
                str(args.sft_kl_coef),
                "--revisit-free-penalty",
                str(args.revisit_free_penalty),
                "--novel-free-penalty",
                str(args.novel_free_penalty),
                "--torch-threads",
                str(args.torch_threads),
                "--env-threads",
                "4",
                "--seed",
                str(1000 + r),
                "--resume",
                sft_ckpt,
                "--save-path",
                ppo_ckpt,
                "--metrics-csv",
                ppo_csv,
                "--run-name",
                f"{args.tag}_r{r}_ppo",
            ],
            f"Round {r} Step 3/3: PPO ({args.ppo_steps:,} steps) from {sft_ckpt}",
        )

        # 4. Evaluate final & best PPO checkpoints and ratchet champion
        candidates = [(sft_ckpt, sft_metrics)]
        ppo_metrics = _eval_checkpoint(ppo_ckpt, args.deck, args.eval_episodes, args.eval_seed)
        log_w.writerow(
            [
                r,
                "ppo_final",
                ppo_ckpt,
                beam_rate,
                ppo_metrics["win_rate"],
                ppo_metrics["mean_rounds"],
                ppo_metrics["mean_ante"],
                ppo_metrics["mean_return"],
                round((time.perf_counter() - t_start) / 60.0, 2),
            ]
        )
        candidates.append((ppo_ckpt, ppo_metrics))

        if os.path.exists(ppo_best):
            best_metrics = _eval_checkpoint(ppo_best, args.deck, args.eval_episodes, args.eval_seed)
            log_w.writerow(
                [
                    r,
                    "ppo_best",
                    ppo_best,
                    beam_rate,
                    best_metrics["win_rate"],
                    best_metrics["mean_rounds"],
                    best_metrics["mean_ante"],
                    best_metrics["mean_return"],
                    round((time.perf_counter() - t_start) / 60.0, 2),
                ]
            )
            candidates.append((ppo_best, best_metrics))
        log_f.flush()

        # Monotonic ratchet: advance champion only if strictly better on (win_rate, mean_rounds)
        for ckpt_c, met_c in candidates:
            if (met_c["win_rate"], met_c["mean_rounds"]) > (
                champ_metrics["win_rate"],
                champ_metrics["mean_rounds"],
            ):
                champ_ckpt = ckpt_c
                champ_metrics = met_c

        print(
            f"\n[ExIt] End of Round {r} | Beam Win={beam_rate:.1f}% | "
            f"SFT={sft_metrics['win_rate']:.1f}% ({sft_metrics['mean_rounds']:.2f}r) | "
            f"PPO={ppo_metrics['win_rate']:.1f}% ({ppo_metrics['mean_rounds']:.2f}r) | "
            f"Champion={champ_ckpt} ({champ_metrics['win_rate']:.1f}%, {champ_metrics['mean_rounds']:.2f}r)",
            flush=True,
        )

    log_f.close()
    print(
        f"\n[ExIt] Finished! Best Champion: {champ_ckpt} -> "
        f"win={champ_metrics['win_rate']:.1f}%, rounds={champ_metrics['mean_rounds']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
