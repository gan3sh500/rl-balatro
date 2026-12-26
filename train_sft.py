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

from model import BalatroTransformer, D_CAND_PREVIEW, MAX_PLAY_PREVIEW

OBS_KEYS = ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts")
RICH_OBS_KEYS = ("extra_global", "joker_rich", "ent_econ")
CAND_KEYS = ("cand_type", "cand_ent_tok", "cand_ent_role", "cand_card_bits", "cand_card_ctx", "cand_card_cnt")
AUX_KEYS = ("aux_card_bits", "aux_log_score", "aux_debuffed", "aux_valid")


def _compute_sft_returns(obs_global: np.ndarray, gamma: float = 0.995) -> np.ndarray:
    """Compute discounted return-to-go targets for SFT Critic (`value_head`) calibration.

    Matches PPO's approximate value scale (~30 at Ante 1 down to ~12 at Ante 8 Boss)
    so every SFT checkpoint immediately has a calibrated Critic for Beam Search and PPO.
    """
    n = len(obs_global)
    antes = np.round(obs_global[:, 10].astype(np.float32) * 8.0).astype(np.int32)
    rounds = np.round(obs_global[:, 11].astype(np.float32) * 10.0).astype(np.int32)
    # Episode boundary: Ante resets to 1 after reaching >= 8
    ep_starts = np.concatenate(([0], np.where((antes[1:] == 1) & (antes[:-1] >= 8))[0] + 1, [n]))
    returns = np.zeros(n, dtype=np.float32)

    for s, e in zip(ep_starts[:-1], ep_starts[1:]):
        if e <= s:
            continue
        # Step reward proxy matching train_ppo.py's blind + boss + win shaping
        r_ep = np.zeros(e - s, dtype=np.float32)
        for i in range(1, e - s):
            if rounds[s + i] > rounds[s + i - 1]:
                a_scale = max(1, int(antes[s + i - 1])) / 8.0
                r_ep[i - 1] += 1.25 * a_scale + 0.45
        # Final step clears Ante 8 Boss -> win bonus
        r_ep[-1] += 9.5
        g_val = 0.0
        for i in range(e - s - 1, -1, -1):
            g_val = float(r_ep[i]) + gamma * g_val
            returns[s + i] = g_val
    return returns


def load_dataset(
    paths: list[str],
    load_preview: bool = False,
    load_rich: bool = False,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    dict[str, np.ndarray] | None,
    np.ndarray,
    tuple[np.ndarray, np.ndarray] | None,
]:
    """Load and concatenate one or more `.npz` datasets using preallocated low-RAM buffers."""
    active_obs_keys = OBS_KEYS + (RICH_OBS_KEYS if load_rich else ())
    if len(paths) == 1:
        with np.load(paths[0]) as d:
            if load_rich and any(f"obs_{k}" not in d.files for k in RICH_OBS_KEYS):
                raise RuntimeError(f"--rich-obs requires rich obs arrays in {paths[0]}!")
            obs = {k: d[f"obs_{k}"].astype(np.float16, copy=False) for k in active_obs_keys}
            cands = {k: d[k] for k in CAND_KEYS}
            cands["n_legal"] = d["n_legal"]
            actions = d["actions"]
            aux = {k: d[k] for k in AUX_KEYS} if "aux_valid" in d.files else None
            preview = (
                (d["preview_data"], d["preview_row"])
                if load_preview and "preview_data" in d.files and "preview_row" in d.files
                else None
            )
            aux_msg = f" + {int(aux['aux_valid'].sum()):,} aux score labels" if aux is not None else ""
            prev_msg = f" + {len(preview[0]):,} sparse previews" if preview is not None else ""
            rich_msg = " + rich_obs(v4.4)" if load_rich else ""
            print(f"Loaded {paths[0]}: {len(actions):,} steps ({len(d['seeds'])} wins){aux_msg}{prev_msg}{rich_msg}")
        returns = _compute_sft_returns(obs["global"])
        return obs, cands, actions, aux, returns, preview

    # Two-pass preallocated load so concatenating 400k+ steps never doubles peak RAM!
    lengths: list[int] = []
    prev_lengths: list[int] = []
    obs_shapes: dict[str, tuple[int, ...]] = {}
    cand_dtypes: dict[str, np.dtype] = {}
    aux_shapes: dict[str, tuple[int, ...]] = {}
    aux_dtypes: dict[str, np.dtype] = {}
    has_aux_all = True
    has_prev_all = load_preview

    for path in paths:
        with np.load(path) as d:
            if load_rich and any(f"obs_{k}" not in d.files for k in RICH_OBS_KEYS):
                raise RuntimeError(f"--rich-obs requires rich obs arrays in {path}!")
            n_p = len(d["actions"])
            lengths.append(n_p)
            if not obs_shapes:
                for k in active_obs_keys:
                    obs_shapes[k] = d[f"obs_{k}"].shape[1:]
                for k in CAND_KEYS:
                    cand_dtypes[k] = d[k].dtype
            if "aux_valid" in d.files:
                if not aux_shapes:
                    for k in AUX_KEYS:
                        aux_shapes[k] = d[k].shape[1:]
                        aux_dtypes[k] = d[k].dtype
            else:
                has_aux_all = False
            if load_preview and "preview_data" in d.files and "preview_row" in d.files:
                prev_lengths.append(len(d["preview_data"]))
            else:
                has_prev_all = False

    n_total = sum(lengths)
    obs = {k: np.empty((n_total, *obs_shapes[k]), dtype=np.float16) for k in active_obs_keys}
    cands = {k: np.empty((n_total, 500), dtype=cand_dtypes[k]) for k in CAND_KEYS}
    cands["n_legal"] = np.empty((n_total,), dtype=np.int16)
    actions = np.empty((n_total,), dtype=np.int64)
    aux = (
        {k: np.empty((n_total, *aux_shapes[k]), dtype=aux_dtypes[k]) for k in AUX_KEYS}
        if has_aux_all
        else None
    )
    if has_prev_all:
        prev_data = np.empty((sum(prev_lengths), MAX_PLAY_PREVIEW, D_CAND_PREVIEW), dtype=np.float16)
        prev_row = np.full((n_total,), -1, dtype=np.int32)
    else:
        prev_data = None
        prev_row = None

    pos = 0
    prev_pos = 0
    for path, n_p in zip(paths, lengths):
        with np.load(path) as d:
            for k in active_obs_keys:
                obs[k][pos : pos + n_p] = d[f"obs_{k}"].astype(np.float16, copy=False)
            for k in CAND_KEYS:
                cands[k][pos : pos + n_p] = d[k]
            cands["n_legal"][pos : pos + n_p] = d["n_legal"]
            actions[pos : pos + n_p] = d["actions"]
            if aux is not None:
                for k in AUX_KEYS:
                    aux[k][pos : pos + n_p] = d[k]
            if has_prev_all and prev_data is not None and prev_row is not None:
                pd = d["preview_data"]
                pr = d["preview_row"]
                n_pd = len(pd)
                prev_data[prev_pos : prev_pos + n_pd] = pd
                mapped = np.where(pr >= 0, pr + prev_pos, -1).astype(np.int32)
                prev_row[pos : pos + n_p] = mapped
                prev_pos += n_pd
            print(f"Loaded {path}: {n_p:,} steps ({len(d['seeds'])} wins)")
        pos += n_p

    if aux is not None:
        print(f"Total combined: {n_total:,} steps + {int(aux['aux_valid'].sum()):,} aux score labels")
    preview = (prev_data, prev_row) if has_prev_all and prev_data is not None and prev_row is not None else None
    returns = _compute_sft_returns(obs["global"])
    return obs, cands, actions, aux, returns, preview


def run_epoch(
    model: BalatroTransformer,
    obs: dict[str, np.ndarray],
    cands: dict[str, np.ndarray],
    actions: np.ndarray,
    aux: dict[str, np.ndarray] | None,
    returns: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float = 1.0,
    aux_score_coef: float = 0.25,
    aux_debuff_coef: float = 0.25,
    vf_coef: float = 0.05,
    preview: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    if is_train:
        indices = np.random.permutation(indices)

    total_loss = 0.0
    total_ce = 0.0
    total_v_mae = 0.0
    total_aux_mae = 0.0
    total_aux_deb_ok = 0
    total_aux_n = 0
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
        if preview is not None and model.use_cand_preview:
            prev_data, prev_row = preview
            p_rows = prev_row[mb]
            k_p = min(mb_k, prev_data.shape[1])
            mb_prev = np.zeros((len(mb), k_p, prev_data.shape[2]), dtype=np.float32)
            has_p = p_rows >= 0
            if np.any(has_p):
                mb_prev[has_p] = prev_data[p_rows[has_p], :k_p, :]
            mb_cands["cand_preview"] = torch.as_tensor(mb_prev, dtype=torch.float32, device=device)
        mb_act = torch.as_tensor(actions[mb], dtype=torch.long, device=device)
        mb_ret = torch.as_tensor(returns[mb], dtype=torch.float32, device=device)

        with torch.set_grad_enabled(is_train):
            h, _ = model.encode_state(mb_obs)
            logits = model.score_candidates(h, mb_cands, mb_obs)
            ce_loss = F.cross_entropy(logits, mb_act)
            loss = ce_loss

            # Train Critic head on detached backbone features so every SFT checkpoint
            # immediately has a calibrated V(s) for Beam Search & PPO without perturbing actor features!
            pred_val, cat_logits, _ = model.predict_value_dist(
                h[:, 0].detach(), mb_obs["global"]
            )
            if model.use_hl_gauss_critic and cat_logits is not None:
                v_loss = model.hl_gauss(cat_logits, mb_ret)
            else:
                v_loss = F.smooth_l1_loss(pred_val, mb_ret)
            if vf_coef > 0.0:
                loss = loss + vf_coef * v_loss

            if aux is not None and (aux_score_coef > 0.0 or aux_debuff_coef > 0.0):
                mb_aval = torch.as_tensor(aux["aux_valid"][mb], dtype=torch.bool, device=device)
                if torch.any(mb_aval):
                    mb_abits = torch.as_tensor(aux["aux_card_bits"][mb], device=device)
                    mb_ascore = torch.as_tensor(aux["aux_log_score"][mb], dtype=torch.float32, device=device)
                    mb_adeb = torch.as_tensor(aux["aux_debuffed"][mb], dtype=torch.float32, device=device)
                    pred_score, pred_deb_logit = model.predict_play_aux(h, mb_abits, mb_obs)
                    p_sc = pred_score[mb_aval]
                    t_sc = mb_ascore[mb_aval]
                    p_db = pred_deb_logit[mb_aval]
                    t_db = mb_adeb[mb_aval]

                    score_loss = F.smooth_l1_loss(p_sc, t_sc)
                    deb_loss = F.binary_cross_entropy_with_logits(p_db, t_db)
                    loss = loss + aux_score_coef * score_loss + aux_debuff_coef * deb_loss

                    with torch.no_grad():
                        n_av = int(mb_aval.sum().item())
                        total_aux_mae += float((p_sc - t_sc).abs().sum().item())
                        total_aux_deb_ok += int(((p_db > 0.0).float() == t_db).sum().item())
                        total_aux_n += n_av

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        bsz = len(mb)
        with torch.no_grad():
            total_loss += float(loss.item()) * bsz
            total_ce += float(ce_loss.item()) * bsz
            total_v_mae += float((pred_val - mb_ret).abs().sum().item())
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
        "ce": total_ce / max(total_n, 1),
        "v_mae": total_v_mae / max(total_n, 1),
        "top1": 100.0 * total_top1 / max(total_n, 1),
        "top3": 100.0 * total_top3 / max(total_n, 1),
        "type_acc": 100.0 * total_type_ok / max(total_n, 1),
        "entropy": total_ent / max(total_n, 1),
        "aux_mae": total_aux_mae / max(total_aux_n, 1),
        "aux_deb_acc": 100.0 * total_aux_deb_ok / max(total_aux_n, 1) if total_aux_n > 0 else 0.0,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    obs, cands, actions, aux, returns, preview = load_dataset(
        args.data, load_preview=args.cand_preview, load_rich=args.rich_obs
    )
    if args.cand_preview and preview is None:
        raise RuntimeError("--cand-preview requires a dataset containing 'preview_data' and 'preview_row'!")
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
        use_modern_backbone=args.modern_backbone,
        use_content_table=args.content_table,
        catalog_emb_dim=args.catalog_emb_dim,
        use_cand_preview=args.cand_preview,
        use_rich_obs=args.rich_obs,
        use_hl_gauss_critic=args.hl_gauss_critic,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    aux_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("aux_")
    )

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

    use_aux = aux is not None and (args.aux_score_coef > 0.0 or args.aux_debuff_coef > 0.0)
    print(
        f"SFT BalatroTransformer ({n_params - aux_params:,} actor-critic + {aux_params:,} aux params) "
        f"on {device} | train={n_train:,}, val={n_val:,}, epochs={args.epochs}, bs={args.batch_size}, "
        f"aux={'ON' if use_aux else 'OFF'}, vf_coef={args.vf_coef}"
    )
    header = (
        f"{'ep':>3} | {'time':>5} | {'tr_ce':>7} | {'tr_acc':>6} | "
        f"{'va_ce':>7} | {'va_top1':>7} | {'va_top3':>7} | {'va_type':>7} | "
        f"{'aux_mae':>7} | {'v_mae':>6}"
    )
    print(header)
    print("-" * len(header))

    best_val_ce = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(
            model,
            obs,
            cands,
            actions,
            aux,
            returns,
            train_idx,
            args.batch_size,
            device,
            optimizer=optimizer,
            aux_score_coef=args.aux_score_coef,
            aux_debuff_coef=args.aux_debuff_coef,
            vf_coef=args.vf_coef,
            preview=preview,
        )
        va = run_epoch(
            model,
            obs,
            cands,
            actions,
            aux,
            returns,
            val_idx,
            args.batch_size,
            device,
            optimizer=None,
            aux_score_coef=args.aux_score_coef,
            aux_debuff_coef=args.aux_debuff_coef,
            vf_coef=args.vf_coef,
            preview=preview,
        )
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        elapsed = time.perf_counter() - t0
        print(
            f"{epoch:3d} | {elapsed:4.0f}s | {tr['ce']:7.4f} | {tr['top1']:5.1f}% | "
            f"{va['ce']:7.4f} | {va['top1']:6.1f}% | {va['top3']:6.1f}% | "
            f"{va['type_acc']:6.1f}% | {va['aux_mae']:7.3f} | {va['v_mae']:6.2f}",
            flush=True,
        )

        if writer is not None:
            writer.add_scalar("sft/train_loss", tr["loss"], epoch)
            writer.add_scalar("sft/train_ce", tr["ce"], epoch)
            writer.add_scalar("sft/train_top1", tr["top1"], epoch)
            writer.add_scalar("sft/val_loss", va["loss"], epoch)
            writer.add_scalar("sft/val_ce", va["ce"], epoch)
            writer.add_scalar("sft/val_top1", va["top1"], epoch)
            writer.add_scalar("sft/val_top3", va["top3"], epoch)
            writer.add_scalar("sft/val_type_acc", va["type_acc"], epoch)
            writer.add_scalar("sft/val_entropy", va["entropy"], epoch)
            writer.add_scalar("sft/val_v_mae", va["v_mae"], epoch)
            if use_aux:
                writer.add_scalar("sft/val_aux_mae", va["aux_mae"], epoch)
                writer.add_scalar("sft/val_aux_deb_acc", va["aux_deb_acc"], epoch)
            writer.add_scalar("sft/lr", lr_now, epoch)
            writer.flush()

        if va["ce"] < best_val_ce:
            best_val_ce = va["ce"]
            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            tmp = f"{args.save_path}.tmp"
            # Omit optimizer_state_dict so downstream PPO starts with fresh RL optimizer moments!
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": model.model_config(),
                    "global_step": 0,
                    "total_episodes": 0,
                    "best_rounds": -1.0,
                    "sft_val_loss": best_val_ce,
                    "sft_val_top1": va["top1"],
                    "sft_val_type_acc": va["type_acc"],
                    "sft_val_aux_mae": va["aux_mae"],
                    "sft_epochs": epoch,
                },
                tmp,
            )
            os.replace(tmp, args.save_path)

    if writer is not None:
        writer.close()
    print(f"\nSaved best SFT checkpoint to {args.save_path} (best_val_ce={best_val_ce:.4f}).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised pretraining (SFT) for BalatroTransformer.")
    p.add_argument("--data", type=str, nargs="+", default=["data/sft_all_decks_100k.npz"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--aux-score-coef", type=float, default=0.25, help="Weight on auxiliary log1p(score) Huber loss")
    p.add_argument("--aux-debuff-coef", type=float, default=0.25, help="Weight on auxiliary debuffed/zero-score BCE loss")
    p.add_argument("--vf-coef", type=float, default=0.05, help="Weight on detached Critic value_head calibration loss")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--modern-backbone", action="store_true", help="v4.1: Pre-RMSNorm + QK-Norm + SwiGLU + Grouped Partial RoPE")
    p.add_argument("--content-table", action="store_true", help="v4.2: Frozen 36-dim static content_table + factorized catalog_emb")
    p.add_argument("--catalog-emb-dim", type=int, default=24, help="Factorized catalog_id_emb width when --content-table is enabled")
    p.add_argument("--cand-preview", action="store_true", help="v4.3: Live PlayHand preview_play (rolls=low + high) candidate scorer")
    p.add_argument("--rich-obs", action="store_true", help="v4.4: Rich human-visible obs (Skip Tags, Fool, 16-dim deck, 8x19 Jokers, ent_econ)")
    p.add_argument("--hl-gauss-critic", action="store_true", help="v4.5: Dual-Phase (Combat vs Non-Combat) 64-bin HL-Gauss Critic + win_prob_head")
    p.add_argument("--torch-threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tb-dir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default="sft_all_decks_100k")
    p.add_argument("--save-path", type=str, default="checkpoints/balatro_sft.pt")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
