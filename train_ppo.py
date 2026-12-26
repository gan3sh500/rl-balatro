"""From-scratch PPO trainer for Balatro (Checkered Deck, White Stake).

Clean, single-file PPO implementation paired with `BalatroTransformer` in `model.py`:
- Parallel Rust simulation via `BalatroVectorEnv` (`AutoresetMode.SAME_STEP`)
- Generalized Advantage Estimation (GAE)
- Clipped PPO policy loss + value loss + entropy bonus
- Rolling episode metrics (rounds beaten, ante reached, return, entropy, KL)
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from jackdaw.env import ActionType, ShapedReward
from jackdaw.env.rust_gym import MAX_ACTIONS

from archive_env import HybridBalatroVecEnv
from model import (
    BalatroTransformer,
    D_CAND_PREVIEW,
    D_CONSUMABLE,
    D_GLOBAL,
    D_JOKER,
    D_PLAYING_CARD,
    D_SHOP,
    D_THREAT,
    MAX_CONS,
    MAX_HAND,
    MAX_JOKER,
    MAX_PACK,
    MAX_PLAY_PREVIEW,
    MAX_SHOP,
    encode_action_tables,
)

OBS_SHAPES: dict[str, tuple[int, ...]] = {
    "global": (D_GLOBAL,),
    "hand_card": (MAX_HAND, D_PLAYING_CARD),
    "joker": (MAX_JOKER, D_JOKER),
    "consumable": (MAX_CONS, D_CONSUMABLE),
    "shop_item": (MAX_SHOP, D_SHOP),
    "pack_card": (MAX_PACK, D_PLAYING_CARD),
    "entity_counts": (5,),
}

CAND_SPECS: dict[str, np.dtype] = {
    "cand_type": np.dtype(np.int8),
    "cand_ent_tok": np.dtype(np.int8),
    "cand_ent_role": np.dtype(np.int8),
    "cand_card_bits": np.dtype(np.uint8),
    "cand_card_ctx": np.dtype(np.int8),
    "cand_card_cnt": np.dtype(np.int8),
}

HAND_FREE_TYPES = frozenset(
    {
        int(ActionType.SwapHandLeft),
        int(ActionType.SwapHandRight),
        int(ActionType.SortHandRank),
        int(ActionType.SortHandSuit),
    }
)
JOKER_FREE_TYPES = frozenset(
    {
        int(ActionType.SwapJokersLeft),
        int(ActionType.SwapJokersRight),
    }
)
ALL_FREE_TYPES = HAND_FREE_TYPES | JOKER_FREE_TYPES
IN_ROUND_ECON_TYPES = frozenset(
    {
        int(ActionType.PlayHand),
        int(ActionType.Discard),
    }
)
CASHOUT_TYPE = int(ActionType.CashOut)


def make_reward(win_heavy: bool = False) -> ShapedReward:
    """Balanced shaped reward computed natively in Rust by `BalatroVectorEnv`.

    When `win_heavy=True`, slashes mid-game dense shaping ~3x and makes clearing Ante 8 Boss
    worth +36.0 (vs -3.0 loss, keeping total return inside HL-Gauss [-5, 65]) so strong SFT
    policies optimize true Ante-8 win rate instead of farming Ante 5-7 survival rounds.
    """
    if win_heavy:
        return ShapedReward(
            step_cost=0.001,
            shop_step_cost=0.003,
            blind_beaten=0.8,
            boss_beaten=0.4,
            hands_left=0.04,
            score_progress=0.15,
            win=36.0,
            loss=3.0,
        )
    return ShapedReward(
        step_cost=0.002,
        shop_step_cost=0.005,
        blind_beaten=2.5,
        boss_beaten=1.25,
        hands_left=0.12,
        score_progress=0.4,
        win=12.0,
        loss=0.5,
    )


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    global_step: int,
    total_episodes: int,
    best_rounds: float,
) -> None:
    """Atomically write checkpoint so eval_play.py can read it safely mid-training."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp"
    saved_args = dict(vars(args))
    saved_args.update(model.model_config())
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": saved_args,
            "global_step": global_step,
            "total_episodes": total_episodes,
            "best_rounds": best_rounds,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def build_ppo_optimizer(model: nn.Module, lr: float, emb_fix: bool = True) -> torch.optim.Optimizer:
    """AnteZero `emb_fix`: route nn.Embedding weights to eps=1e-8, wd=0.0 so they don't lag 30x."""
    if not emb_fix:
        return torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    emb_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    emb_params = [p for p in model.parameters() if id(p) in emb_ids]
    other_params = [p for p in model.parameters() if id(p) not in emb_ids]
    groups = []
    if other_params:
        groups.append({"params": other_params, "lr": lr, "eps": 1e-5, "weight_decay": 0.0})
    if emb_params:
        groups.append({"params": emb_params, "lr": lr, "eps": 1e-8, "weight_decay": 0.0})
    return torch.optim.Adam(groups)


def obs_to_tensors(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in obs.items()}


def cands_to_tensors(
    cands: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, device=device) for k, v in cands.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    num_envs = args.num_envs
    num_steps = args.num_steps
    batch_size = num_envs * num_steps
    num_updates = args.total_steps // batch_size

    if args.deck.lower() == "all":
        from teacher import ALL_DECKS

        back_keys = list(ALL_DECKS)
    else:
        back_keys = [args.deck]
    envs = HybridBalatroVecEnv(
        num_envs=num_envs,
        archive_envs=args.archive_envs,
        back_keys=back_keys,
        stakes=[args.stake],
        reward_fn=make_reward(win_heavy=args.win_heavy_reward),
        env_threads=args.env_threads,
        min_archive_ante=args.min_archive_ante,
        archive_cap=args.archive_cap,
        seed=args.seed,
    )

    start_step = 0
    total_episodes = 0
    best_rounds = -1.0
    ref_model: BalatroTransformer | None = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        cfg = dict(ckpt.get("args") or {})
        adding_threat = bool(args.enable_dps_threat and not cfg.get("use_dps_threat", False))
        if args.enable_dps_threat:
            cfg["use_dps_threat"] = True
        model = BalatroTransformer.from_config(cfg).to(device)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=not adding_threat)
        if missing:
            print(f"  [warmstart] zero-initialized new modules: {missing}")
        optimizer = build_ppo_optimizer(model, lr=args.lr, emb_fix=not args.no_emb_fix)
        if (
            "optimizer_state_dict" in ckpt
            and args.critic_warmup == 0
            and not adding_threat
            and args.no_emb_fix
        ):
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("global_step", 0))
        total_episodes = int(ckpt.get("total_episodes", 0))
        best_rounds = float(ckpt.get("best_rounds", -1.0)) if not args.reset_best else -1.0
        if args.sft_kl_coef > 0:
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
        print(
            f"Resumed from {args.resume} (step={start_step:,}, episodes={total_episodes:,}, "
            f"critic_warmup={args.critic_warmup}, sft_kl_coef={args.sft_kl_coef}, "
            f"emb_fix={not args.no_emb_fix}, cfg={model.model_config()})"
        )
    else:
        model = BalatroTransformer(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            ffn_dim=args.d_model * 2,
            use_dps_threat=args.enable_dps_threat,
        ).to(device)
        optimizer = build_ppo_optimizer(model, lr=args.lr, emb_fix=not args.no_emb_fix)

    ema_model: BalatroTransformer | None = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Training BalatroTransformer ({n_params:,} params) on {device} | "
        f"deck={args.deck}, stake={args.stake} | "
        f"envs={num_envs} ({envs.n_fresh} fresh + {envs.n_archive} archive), "
        f"free_pen=(hand:{args.hand_free_penalty}, joker:{args.joker_free_penalty}) | "
        f"batch={batch_size}, updates={num_updates}"
    )

    # Pre-allocate rollout buffers in numpy (compact RAM footprint)
    active_obs_shapes = dict(OBS_SHAPES)
    if model.use_dps_threat:
        active_obs_shapes["threat"] = (D_THREAT,)
    obs_buf = {
        k: np.zeros((num_steps, num_envs, *shape), dtype=np.float32)
        for k, shape in active_obs_shapes.items()
    }
    cand_buf = {
        k: np.zeros((num_steps, num_envs, MAX_ACTIONS), dtype=dt)
        for k, dt in CAND_SPECS.items()
    }
    n_legal_buf = np.zeros((num_steps, num_envs), dtype=np.int16)
    preview_buf = (
        np.zeros((num_steps, num_envs, MAX_PLAY_PREVIEW, D_CAND_PREVIEW), dtype=np.float16)
        if model.use_cand_preview
        else None
    )

    actions_buf = np.zeros((num_steps, num_envs), dtype=np.int64)
    logprobs_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    rewards_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    dones_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    values_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    win_target_buf = np.full((num_steps, num_envs), -1.0, dtype=np.float32)

    # Episode tracking (fresh Ante-1 runs tracked separately from Go-Explore archive runs)
    ep_ret = np.zeros(num_envs, dtype=np.float64)
    ep_len = np.zeros(num_envs, dtype=np.int64)
    recent_returns: deque[float] = deque(maxlen=100)
    recent_lengths: deque[int] = deque(maxlen=100)
    recent_rounds: deque[int] = deque(maxlen=100)
    recent_antes: deque[int] = deque(maxlen=100)
    recent_wins: deque[bool] = deque(maxlen=100)
    recent_arch_wins: deque[bool] = deque(maxlen=100)
    recent_arch_rounds: deque[int] = deque(maxlen=100)
    recent_cashout_dollars: deque[int] = deque(maxlen=200)

    obs = envs.reset(seed=args.seed)
    global_step = start_step
    steps_this_run = 0
    start_time = time.perf_counter()

    csv_file = None
    csv_writer = None
    if args.metrics_csv:
        os.makedirs(os.path.dirname(args.metrics_csv) or ".", exist_ok=True)
        write_header = not os.path.exists(args.metrics_csv) or not args.resume
        csv_file = open(args.metrics_csv, "a" if args.resume else "w", newline="")
        csv_writer = csv.writer(csv_file)
        if write_header:
            csv_writer.writerow(
                [
                    "update",
                    "global_step",
                    "sps",
                    "mean_rounds",
                    "mean_ante",
                    "max_ante",
                    "win_rate",
                    "mean_return",
                    "mean_len",
                    "entropy",
                    "approx_kl",
                    "v_loss",
                ]
            )

    writer = None
    if args.tb_dir:
        run_name = args.run_name or f"{args.deck}_{time.strftime('%Y%m%d_%H%M%S')}"
        tb_path = os.path.join(args.tb_dir, run_name)
        writer = SummaryWriter(log_dir=tb_path)
        print(f"TensorBoard logging to: {tb_path}")

    header = (
        f"{'upd':>4} | {'steps':>9} | {'sps':>5} | {'rounds':>6} | {'ante':>4} | "
        f"{'maxA':>4} | {'win%':>5} | {'aWin%':>5} | {'free%':>5} | {'ret':>6} | "
        f"{'ent':>5} | {'kl':>6} | {'vloss':>6}"
    )
    print(header)
    print("-" * len(header))

    env_arange = np.arange(num_envs)
    seen_free_hashes: list[set[str]] = [set() for _ in range(num_envs)]
    critic_optimizer = (
        torch.optim.Adam(model.critic_parameters(), lr=args.critic_warmup_lr, eps=1e-5)
        if args.critic_warmup > 0
        else None
    )

    for update in range(1, num_updates + 1):
        in_warmup = update <= args.critic_warmup
        # Linear learning-rate and entropy-coefficient annealing (starts after Critic warmup)
        eff_upd = max(0, update - args.critic_warmup - 1)
        eff_total = max(1, num_updates - args.critic_warmup)
        frac = 1.0 - eff_upd / eff_total
        lr_now = args.lr * (0.15 + 0.85 * frac)
        ent_coef_now = args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * frac
        sft_kl_end = args.sft_kl_coef if args.sft_kl_end < 0 else args.sft_kl_end
        sft_kl_coef_now = sft_kl_end + (args.sft_kl_coef - sft_kl_end) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ------------------------------------------------------------------
        # 1. Rollout phase: collect `num_steps` transitions across `num_envs`
        # ------------------------------------------------------------------
        model.eval()
        free_moves_in_rollout = 0
        econ_reward_in_rollout = 0.0
        win_target_buf.fill(-1.0)
        ep_start_t = np.zeros(num_envs, dtype=np.int64)
        for t in range(num_steps):
            global_step += num_envs
            steps_this_run += num_envs

            raw_tables = envs.action_tables()
            cands = encode_action_tables(raw_tables, obs["shop_item"], obs["entity_counts"])
            k_step = cands["cand_type"].shape[1]
            n_legal_buf[t] = cands["n_legal"]
            for k in cand_buf:
                cand_buf[k][t, :, :k_step] = cands[k]
            cands_t = cands_to_tensors(cands, device)
            if preview_buf is not None:
                prev_t_np = envs.compute_previews(raw_tables)
                preview_buf[t] = prev_t_np
                k_p = min(k_step, MAX_PLAY_PREVIEW)
                cands_t["cand_preview"] = torch.as_tensor(
                    prev_t_np[:, :k_p, :], dtype=torch.float32, device=device
                )
            if model.use_dps_threat:
                obs["threat"] = envs.compute_threats()
            for k in obs_buf:
                obs_buf[k][t] = obs[k]

            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(
                    obs_to_tensors(obs, device), cands_t
                )

            act_np = action.cpu().numpy()
            actions_buf[t] = act_np
            logprobs_buf[t] = logprob.cpu().numpy()
            values_buf[t] = value.cpu().numpy()

            prev_dollars = envs.dollars.copy()
            chosen_types = cands["cand_type"][env_arange, act_np]
            for i in range(num_envs):
                if int(chosen_types[i]) == int(ActionType.RerollBoss):
                    envs.invalidate_boss(i)
            if args.revisit_free_penalty > 0:
                for i in range(num_envs):
                    if int(chosen_types[i]) in ALL_FREE_TYPES:
                        seen_free_hashes[i].add(envs.state_hash(i))

            next_obs, rewards, terminated, truncated, finished = envs.step(act_np)
            done = terminated | truncated
            curr_dollars = envs.dollars

            # 1. Free-move penalty: state_hash() revisit penalty kills ping-pong/no-op loops
            #    while keeping novel card/Joker reordering (Lucky/Mult before Glass, Photochad) cheap!
            # 2. Anti-hack economy shaping:
            #    - CashOut payout (blind reward + leftover hands + interest up to $25 + Gold/Econ Jokers)
            #    - Mid-round money earned ONLY on PlayHand/Discard (Gold Seal, Lucky, Mail-In Rebate, etc.)
            #    - Never triggers on SellJoker/SellConsumable (prevents dump-before-dying exploit)
            for i in range(num_envs):
                ct = int(chosen_types[i])
                if ct in ALL_FREE_TYPES:
                    free_moves_in_rollout += 1
                    if args.revisit_free_penalty > 0:
                        if done[i]:
                            seen_free_hashes[i].clear()
                            rewards[i] -= args.novel_free_penalty
                        else:
                            post_h = envs.state_hash(i)
                            if post_h in seen_free_hashes[i]:
                                rewards[i] -= args.revisit_free_penalty
                            else:
                                rewards[i] -= args.novel_free_penalty
                                seen_free_hashes[i].add(post_h)
                    elif ct in HAND_FREE_TYPES:
                        rewards[i] -= args.hand_free_penalty
                    else:
                        rewards[i] -= args.joker_free_penalty
                else:
                    if seen_free_hashes[i]:
                        seen_free_hashes[i].clear()

                if not done[i] and args.econ_reward_coef > 0:
                    delta_d = int(curr_dollars[i] - prev_dollars[i])
                    if ct == CASHOUT_TYPE:
                        if i < envs.n_fresh:
                            recent_cashout_dollars.append(int(curr_dollars[i]))
                        if delta_d > 0:
                            bonus = args.econ_reward_coef * min(delta_d, args.econ_dollar_cap)
                            rewards[i] += bonus
                            econ_reward_in_rollout += bonus
                    elif ct in IN_ROUND_ECON_TYPES and delta_d > 0:
                        bonus = args.econ_reward_coef * min(delta_d, args.econ_dollar_cap)
                        rewards[i] += bonus
                        econ_reward_in_rollout += bonus

            rewards_buf[t] = rewards
            dones_buf[t] = done.astype(np.float32)

            ep_ret += rewards
            ep_len += 1
            for fin in finished:
                i = fin["env_idx"]
                win_target_buf[ep_start_t[i] : t + 1, i] = 1.0 if fin["won"] else 0.0
                ep_start_t[i] = t + 1
                if fin["is_archive"]:
                    recent_arch_wins.append(fin["won"])
                    recent_arch_rounds.append(fin["rounds"])
                else:
                    recent_returns.append(float(ep_ret[i]))
                    recent_lengths.append(int(ep_len[i]))
                    recent_rounds.append(fin["rounds"])
                    recent_antes.append(fin["ante"])
                    recent_wins.append(fin["won"])
                ep_ret[i] = 0.0
                ep_len[i] = 0
                total_episodes += 1

            obs = next_obs

        # ------------------------------------------------------------------
        # 2. Compute GAE advantages & returns
        # ------------------------------------------------------------------
        with torch.no_grad():
            if model.use_dps_threat:
                obs["threat"] = envs.compute_threats()
            next_value = model.get_value(obs_to_tensors(obs, device)).cpu().numpy()

        advantages = np.zeros_like(rewards_buf)
        last_gae = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(num_steps)):
            nonterminal = 1.0 - dones_buf[t]
            next_val = next_value if t == num_steps - 1 else values_buf[t + 1]
            delta = rewards_buf[t] + args.gamma * nonterminal * next_val - values_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values_buf

        # Flatten (T, E, ...) -> (B, ...)
        b_obs = {k: v.reshape(batch_size, *active_obs_shapes[k]) for k, v in obs_buf.items()}
        b_cand = {k: v.reshape(batch_size, MAX_ACTIONS) for k, v in cand_buf.items()}
        b_n_legal = n_legal_buf.reshape(batch_size)
        b_actions = actions_buf.reshape(batch_size)
        b_logprobs = logprobs_buf.reshape(batch_size)
        b_advantages = advantages.reshape(batch_size)
        b_returns = returns.reshape(batch_size)
        b_values = values_buf.reshape(batch_size)
        b_win_target = win_target_buf.reshape(batch_size)
        b_preview = (
            preview_buf.reshape(batch_size, MAX_PLAY_PREVIEW, D_CAND_PREVIEW)
            if preview_buf is not None
            else None
        )

        # ------------------------------------------------------------------
        # 3. PPO policy & value update epochs
        # ------------------------------------------------------------------
        model.train()
        inds = np.arange(batch_size)
        pg_losses, v_losses, entropies, approx_kls, sft_kls = [], [], [], [], []

        for _ in range(args.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, args.minibatch_size):
                mb = inds[start : start + args.minibatch_size]
                mb_k = max(1, int(b_n_legal[mb].max()))

                mb_obs = {
                    k: torch.as_tensor(v[mb], dtype=torch.float32, device=device)
                    for k, v in b_obs.items()
                }
                mb_cands = {
                    k: torch.as_tensor(v[mb, :mb_k], device=device) for k, v in b_cand.items()
                }
                mb_cands["n_legal"] = torch.as_tensor(b_n_legal[mb], device=device)
                if b_preview is not None:
                    k_p = min(mb_k, MAX_PLAY_PREVIEW)
                    mb_cands["cand_preview"] = torch.as_tensor(
                        b_preview[mb, :k_p, :], dtype=torch.float32, device=device
                    )

                mb_actions = torch.as_tensor(b_actions[mb], dtype=torch.long, device=device)
                mb_old_logprobs = torch.as_tensor(b_logprobs[mb], dtype=torch.float32, device=device)
                mb_adv = torch.as_tensor(b_advantages[mb], dtype=torch.float32, device=device)
                mb_ret = torch.as_tensor(b_returns[mb], dtype=torch.float32, device=device)
                mb_old_val = torch.as_tensor(b_values[mb], dtype=torch.float32, device=device)
                mb_win = torch.as_tensor(b_win_target[mb], dtype=torch.float32, device=device)

                if in_warmup:
                    # Critic-only warmup: freeze Transformer backbone & Actor so untrained Critic
                    # calibrates V(s) cleanly without corrupting the SFT policy!
                    with torch.no_grad():
                        h, _ = model.encode_state(mb_obs)
                        logits = model.score_candidates(h, mb_cands, mb_obs)
                        probs = torch.softmax(logits, dim=-1)
                        log_probs = torch.log_softmax(logits, dim=-1)
                        ent_val = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1).mean().item()
                    new_value, cat_logits, win_logit = model.predict_value_dist(
                        h[:, 0], mb_obs["global"]
                    )
                    if model.use_hl_gauss_critic and cat_logits is not None:
                        v_loss = model.hl_gauss(cat_logits, mb_ret)
                        if win_logit is not None and torch.any(mb_win >= 0.0):
                            wm = mb_win >= 0.0
                            v_loss = v_loss + args.win_prob_coef * F.binary_cross_entropy_with_logits(
                                win_logit[wm], mb_win[wm]
                            )
                    else:
                        v_loss = 0.5 * ((new_value - mb_ret) ** 2).mean()
                    assert critic_optimizer is not None
                    critic_optimizer.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_parameters(), args.max_grad_norm)
                    critic_optimizer.step()

                    pg_losses.append(0.0)
                    v_losses.append(v_loss.item())
                    entropies.append(ent_val)
                    approx_kls.append(0.0)
                    sft_kls.append(0.0)
                    continue

                # Normalize advantages per minibatch
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                h, _ = model.encode_state(mb_obs)
                new_value, cat_logits, win_logit = model.predict_value_dist(
                    h[:, 0], mb_obs["global"]
                )
                logits = model.score_candidates(h, mb_cands, mb_obs)
                dist = torch.distributions.Categorical(logits=logits)
                new_logprob = dist.log_prob(mb_actions)
                entropy = dist.entropy()

                log_ratio = new_logprob - mb_old_logprobs
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    approx_kls.append(approx_kl)

                # Clipped PPO surrogate objective
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss: 64-bin HL-Gauss cross-entropy (+ win_prob BCE) OR clipped MSE
                if model.use_hl_gauss_critic and cat_logits is not None:
                    v_loss = model.hl_gauss(cat_logits, mb_ret)
                    if win_logit is not None and torch.any(mb_win >= 0.0):
                        wm = mb_win >= 0.0
                        v_loss = v_loss + args.win_prob_coef * F.binary_cross_entropy_with_logits(
                            win_logit[wm], mb_win[wm]
                        )
                else:
                    v_clipped = mb_old_val + torch.clamp(
                        new_value - mb_old_val, -args.clip_coef, args.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (new_value - mb_ret) ** 2, (v_clipped - mb_ret) ** 2
                    ).mean()

                # Optional LLM-style KL penalty anchoring policy gently to the frozen SFT model
                sft_kl_val = 0.0
                sft_kl_loss = torch.tensor(0.0, device=device)
                if ref_model is not None and sft_kl_coef_now > 0:
                    with torch.no_grad():
                        ref_h, _ = ref_model.encode_state(mb_obs)
                        ref_logits = ref_model.score_candidates(ref_h, mb_cands, mb_obs)
                        ref_logp = F.log_softmax(ref_logits, dim=-1)
                    cur_logp = F.log_softmax(logits, dim=-1)
                    cur_p = cur_logp.exp()
                    # Masked slots have cur_p ~= 0; clamp log diff safely
                    kl_per_state = (cur_p * (cur_logp - ref_logp).clamp(-20.0, 20.0)).sum(dim=-1)
                    sft_kl_loss = kl_per_state.clamp(min=0.0).mean()
                    sft_kl_val = float(sft_kl_loss.item())
                sft_kls.append(sft_kl_val)

                ent_loss = entropy.mean()
                loss = (
                    pg_loss
                    - ent_coef_now * ent_loss
                    + args.vf_coef * v_loss
                    + sft_kl_coef_now * sft_kl_loss
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                if ema_model is not None:
                    with torch.no_grad():
                        d = args.ema_decay
                        for ep, mp in zip(ema_model.parameters(), model.parameters()):
                            ep.mul_(d).add_(mp, alpha=1.0 - d)

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                entropies.append(ent_loss.item())

        # ------------------------------------------------------------------
        # 4. Log progress & periodically save checkpoints
        # ------------------------------------------------------------------
        mean_rounds = float(np.mean(recent_rounds)) if recent_rounds else 0.0
        mean_ante = float(np.mean(recent_antes)) if recent_antes else 1.0
        max_ante = int(np.max(recent_antes)) if recent_antes else 1
        win_rate = float(100.0 * np.mean(recent_wins)) if recent_wins else 0.0
        arch_win_rate = float(100.0 * np.mean(recent_arch_wins)) if recent_arch_wins else 0.0
        free_pct = 100.0 * free_moves_in_rollout / max(batch_size, 1)
        mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
        mean_len = float(np.mean(recent_lengths)) if recent_lengths else 0.0

        if update % args.log_every == 0 or update == 1 or update == num_updates:
            elapsed = time.perf_counter() - start_time
            sps = int(steps_this_run / max(elapsed, 1e-6))
            print(
                f"{update:4d} | {global_step:9,d} | {sps:5d} | {mean_rounds:6.2f} | "
                f"{mean_ante:4.2f} | {max_ante:4d} | {win_rate:5.1f} | {arch_win_rate:5.1f} | "
                f"{free_pct:5.1f} | {mean_ret:6.2f} | {np.mean(entropies):5.2f} | "
                f"{np.mean(approx_kls):6.4f} | {np.mean(v_losses):6.4f}",
                flush=True,
            )
            if args.archive_envs > 0 and (update % (args.log_every * 5) == 0 or update == num_updates):
                print(f"       archive: [{envs.archive.summary()}]", flush=True)
            if writer is not None:
                writer.add_scalar("eval/mean_rounds", mean_rounds, global_step)
                writer.add_scalar("eval/mean_ante", mean_ante, global_step)
                writer.add_scalar("eval/max_ante", max_ante, global_step)
                writer.add_scalar("eval/win_rate", win_rate, global_step)
                writer.add_scalar("eval/mean_return", mean_ret, global_step)
                writer.add_scalar("eval/mean_len", mean_len, global_step)
                writer.add_scalar("train/policy_loss", float(np.mean(pg_losses)), global_step)
                writer.add_scalar("train/value_loss", float(np.mean(v_losses)), global_step)
                writer.add_scalar("train/entropy", float(np.mean(entropies)), global_step)
                writer.add_scalar("train/approx_kl", float(np.mean(approx_kls)), global_step)
                if ref_model is not None:
                    writer.add_scalar("train/sft_kl", float(np.mean(sft_kls)), global_step)
                writer.add_scalar("train/free_move_pct", free_pct, global_step)
                writer.add_scalar(
                    "train/econ_reward_per_step",
                    econ_reward_in_rollout / max(batch_size, 1),
                    global_step,
                )
                if recent_cashout_dollars:
                    writer.add_scalar(
                        "eval/mean_cashout_dollars",
                        float(np.mean(recent_cashout_dollars)),
                        global_step,
                    )
                writer.add_scalar("train/lr", lr_now, global_step)
                writer.add_scalar("train/ent_coef", ent_coef_now, global_step)
                writer.add_scalar("perf/sps", sps, global_step)
                if args.archive_envs > 0:
                    writer.add_scalar("archive/win_rate", arch_win_rate, global_step)
                    mean_arch_r = float(np.mean(recent_arch_rounds)) if recent_arch_rounds else 0.0
                    writer.add_scalar("archive/mean_rounds", mean_arch_r, global_step)
                    writer.add_scalar("archive/total_added", envs.archive.total_added, global_step)
                    for a, buf in envs.archive.buckets.items():
                        writer.add_scalar(f"archive/size_A{a}", len(buf), global_step)
                writer.flush()
            if csv_writer is not None:
                csv_writer.writerow(
                    [
                        update,
                        global_step,
                        sps,
                        round(mean_rounds, 4),
                        round(mean_ante, 4),
                        max_ante,
                        round(win_rate, 3),
                        round(mean_ret, 4),
                        round(mean_len, 2),
                        round(float(np.mean(entropies)), 4),
                        round(float(np.mean(approx_kls)), 5),
                        round(float(np.mean(v_losses)), 5),
                    ]
                )
                assert csv_file is not None
                csv_file.flush()

        if args.save_path and (update % args.save_every == 0 or update == num_updates):
            save_checkpoint(
                args.save_path, model, optimizer, args, global_step, total_episodes, best_rounds
            )
            if ema_model is not None:
                base, ext = os.path.splitext(args.save_path)
                save_checkpoint(
                    f"{base}_ema{ext}", ema_model, optimizer, args, global_step, total_episodes, best_rounds
                )
            if len(recent_rounds) >= 50:
                score_now = win_rate if args.win_heavy_reward else mean_rounds
                if score_now > best_rounds:
                    best_rounds = score_now
                    base, ext = os.path.splitext(args.save_path)
                    best_path = f"{base}_best{ext}"
                    save_checkpoint(
                        best_path,
                        ema_model if ema_model is not None else model,
                        optimizer,
                        args,
                        global_step,
                        total_episodes,
                        best_rounds,
                    )

    if writer is not None:
        writer.close()
    if csv_file is not None:
        csv_file.close()
    if args.save_path:
        print(
            f"\nSaved checkpoint to {args.save_path} "
            f"(step={global_step:,}, episodes={total_episodes:,}, best_rounds={best_rounds:.2f})."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a small Entity Transformer on Balatro with PPO.")
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=65_536)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.004)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--env-threads", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--save-path", type=str, default="checkpoints/balatro_ppo.pt")
    p.add_argument("--metrics-csv", type=str, default="checkpoints/metrics.csv")
    p.add_argument("--tb-dir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--critic-warmup", type=int, default=0, help="Updates to train only value_head before unfreezing policy (for SFT->PPO)")
    p.add_argument("--critic-warmup-lr", type=float, default=1e-3)
    p.add_argument("--sft-kl-coef", type=float, default=0.0, help="Optional KL penalty to frozen resumed SFT policy")
    p.add_argument("--sft-kl-end", type=float, default=-1.0, help="Final SFT KL coef after linear annealing (<0 keeps constant)")
    p.add_argument("--archive-envs", type=int, default=8, help="Envs resetting from high-Ante archive")
    p.add_argument("--min-archive-ante", type=int, default=3)
    p.add_argument("--archive-cap", type=int, default=48)
    p.add_argument("--hand-free-penalty", type=float, default=0.10)
    p.add_argument("--joker-free-penalty", type=float, default=0.06)
    p.add_argument("--revisit-free-penalty", type=float, default=0.15, help="Steep penalty on ping-pong/no-op free moves (state_hash revisit); set 0 for flat legacy penalties")
    p.add_argument("--novel-free-penalty", type=float, default=0.005, help="Tiny tie-breaker cost for novel card/Joker reordering when revisit penalty is active")
    p.add_argument("--econ-reward-coef", type=float, default=0.02, help="Reward per dollar earned on CashOut or in-round Play/Discard")
    p.add_argument("--econ-dollar-cap", type=int, default=20, help="Per-step cap on rewarded dollars to prevent outlier spikes")
    p.add_argument("--win-prob-coef", type=float, default=0.1, help="BCE weight on win_prob_head when using v4.5 HL-Gauss critic")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA weight decay (e.g. 0.995 saves <save_path>_ema.pt)")
    p.add_argument("--win-heavy-reward", action="store_true", help="Slash mid-game shaping ~3x and boost Ante-8 win to +36 / loss -3")
    p.add_argument("--enable-dps-threat", action="store_true", help="v4.6: Enable zero-init Boss DPS Threat Meter (safe to warmstart from v4.5 ckpts)")
    p.add_argument("--no-emb-fix", action="store_true", help="Disable AnteZero emb_fix (eps=1e-8, wd=0.0 for embeddings)")
    p.add_argument("--reset-best", action="store_true", help="Reset best_rounds tracker on resume")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
