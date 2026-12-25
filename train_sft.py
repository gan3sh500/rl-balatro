"""Supervised Fine-Tuning (Behavior Cloning) for BalatroTransformer on winning trajectories.

Trains `BalatroTransformer` via masked Cross-Entropy over the legal candidate actions
recorded by `teacher.py`, logging loss/accuracy/entropy to TensorBoard and saving a
checkpoint directly compatible with `eval_play.py`, `export_replay.py`, and
`train_ppo.py --resume checkpoints/balatro_sft.pt`.

Usage:
    uv run python train_sft.py --data data/sft_all_decks_100k.npz --epochs 15
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from model import BalatroTransformer

OBS_KEYS = ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts")
CAND_KEYS = ("cand_type", "cand_ent_tok", "cand_ent_role", "cand_card_bits", "cand_card_ctx", "cand_card_cnt")


def load_dataset(paths: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Load and concatenate one or more `.npz` datasets created by `teacher.py`."""
    obs_lists: dict[str, list[np.ndarray]] = {k: [] for k in OBS_KEYS}
    cand_lists: dict[str, list[np.ndarray]] = {k: [] for k in CAND_KEYS}
    n_legal_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []

    for path in paths:
        d = np.load(path)
        for k in OBS_KEYS:
            obs_lists[k].append(d[f"obs_{k}"])
        for k in CAND_KEYS:
            cand_lists[k].append(d[k])
        n_legal_list.append(d["n_legal"])
        act_list.append(d["actions"])
        print(f"Loaded {path}: {len(d['actions']):,} steps ({len(d['seeds'])} wins)")

    obs = {k: np.concatenate(v, axis=0) for k, v in obs_lists.items()}
    cands = {k: np.concatenate(v, axis=0) for k, v in cand_lists.items()}
    cands["n_legal"] = np.concatenate(n_legal_list, axis=0)
    actions = np.concatenate(act_list, axis=0)
    return obs, cands, actions


def run_epoch(
    model: BalatroTransformer,
    obs: dict[str, np.ndarray],
    cands: dict[str, np.ndarray],
    actions: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    if is_train:
        indices = np.random.permutation(indices)

    total_loss = 0.0
    total_top1 = 0
    total_top3 = 0
    total_type_ok = 0
    total_ent = 0.0
    total_n = 0

    for start in range(0, len(indices), batch_size):
        mb = indices[start : start + batch_size]
        mb_k = max(1, int(cands["n_legal"][mb].max()))

        mb_obs = {
            k: torch.as_tensor(v[mb], dtype=torch.float32, device=device) for k, v in obs.items()
        }
        mb_cands = {
            k: torch.as_tensor(cands[k][mb, :mb_k], device=device) for k in CAND_KEYS
        }
        mb_cands["n_legal"] = torch.as_tensor(cands["n_legal"][mb], device=device)
        mb_act = torch.as_tensor(actions[mb], dtype=torch.long, device=device)

        with torch.set_grad_enabled(is_train):
            h, _ = model.encode_state(mb_obs)
            logits = model.score_candidates(h, mb_cands)
            loss = F.cross_entropy(logits, mb_act)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        bsz = len(mb)
        with torch.no_grad():
            total_loss += float(loss.item()) * bsz
            preds = logits.argmax(dim=-1)
            total_top1 += int((preds == mb_act).sum().item())

            k3 = min(3, logits.shape[1])
            top3 = logits.topk(k3, dim=-1).indices
            total_top3 += int((top3 == mb_act.unsqueeze(-1)).any(dim=-1).sum().item())

            # Check action-type accuracy (e.g. PlayHand vs Discard vs BuyCard vs OpenBooster)
            cand_type_t = mb_cands["cand_type"]
            pred_types = cand_type_t.gather(1, preds.unsqueeze(1)).squeeze(1)
            true_types = cand_type_t.gather(1, mb_act.unsqueeze(1)).squeeze(1)
            total_type_ok += int((pred_types == true_types).sum().item())

            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1).mean()
            total_ent += float(ent.item()) * bsz
            total_n += bsz

    return {
        "loss": total_loss / max(total_n, 1),
        "top1": 100.0 * total_top1 / max(total_n, 1),
        "top3": 100.0 * total_top3 / max(total_n, 1),
        "type_acc": 100.0 * total_type_ok / max(total_n, 1),
        "entropy": total_ent / max(total_n, 1),
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    obs, cands, actions = load_dataset(args.data)
    n_total = len(actions)
    # Contiguous split: last `val_frac` of transitions belong to completely held-out winning runs
    n_val = max(1, int(n_total * args.val_frac))
    n_train = n_total - n_val
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_total)

    model = BalatroTransformer(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ffn_dim=args.d_model * 2,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    writer = None
    if args.tb_dir:
        run_name = args.run_name or f"sft_{time.strftime('%Y%m%d_%H%M%S')}"
        tb_path = os.path.join(args.tb_dir, run_name)
        writer = SummaryWriter(log_dir=tb_path)
        print(f"TensorBoard logging to: {tb_path}")

    print(
        f"SFT BalatroTransformer ({n_params:,} params) on {device} | "
        f"train={n_train:,}, val={n_val:,}, epochs={args.epochs}, bs={args.batch_size}"
    )
    header = (
        f"{'ep':>3} | {'time':>5} | {'tr_loss':>7} | {'tr_acc':>6} | "
        f"{'va_loss':>7} | {'va_top1':>7} | {'va_top3':>7} | {'va_type':>7} | {'va_ent':>6}"
    )
    print(header)
    print("-" * len(header))

    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(
            model, obs, cands, actions, train_idx, args.batch_size, device, optimizer=optimizer
        )
        va = run_epoch(model, obs, cands, actions, val_idx, args.batch_size, device, optimizer=None)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        elapsed = time.perf_counter() - t0
        print(
            f"{epoch:3d} | {elapsed:4.0f}s | {tr['loss']:7.4f} | {tr['top1']:5.1f}% | "
            f"{va['loss']:7.4f} | {va['top1']:6.1f}% | {va['top3']:6.1f}% | "
            f"{va['type_acc']:6.1f}% | {va['entropy']:6.2f}",
            flush=True,
        )

        if writer is not None:
            writer.add_scalar("sft/train_loss", tr["loss"], epoch)
            writer.add_scalar("sft/train_top1", tr["top1"], epoch)
            writer.add_scalar("sft/val_loss", va["loss"], epoch)
            writer.add_scalar("sft/val_top1", va["top1"], epoch)
            writer.add_scalar("sft/val_top3", va["top3"], epoch)
            writer.add_scalar("sft/val_type_acc", va["type_acc"], epoch)
            writer.add_scalar("sft/val_entropy", va["entropy"], epoch)
            writer.add_scalar("sft/lr", lr_now, epoch)
            writer.flush()

        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            tmp = f"{args.save_path}.tmp"
            # Omit optimizer_state_dict so downstream PPO starts with fresh RL optimizer moments!
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": {
                        "d_model": args.d_model,
                        "n_heads": args.n_heads,
                        "n_layers": args.n_layers,
                    },
                    "global_step": 0,
                    "total_episodes": 0,
                    "best_rounds": -1.0,
                    "sft_val_loss": best_val_loss,
                    "sft_val_top1": va["top1"],
                    "sft_val_type_acc": va["type_acc"],
                    "sft_epochs": epoch,
                },
                tmp,
            )
            os.replace(tmp, args.save_path)

    if writer is not None:
        writer.close()
    print(f"\nSaved best SFT checkpoint to {args.save_path} (best_val_loss={best_val_loss:.4f}).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised pretraining (SFT) for BalatroTransformer.")
    p.add_argument("--data", type=str, nargs="+", default=["data/sft_all_decks_100k.npz"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--torch-threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tb-dir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default="sft_all_decks_100k")
    p.add_argument("--save-path", type=str, default="checkpoints/balatro_sft.pt")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
