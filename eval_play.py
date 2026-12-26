"""Watch a trained BalatroTransformer checkpoint play Checkered Deck (White Stake).

Examples:
    # Watch 1 detailed run (greedy policy)
    uv run python eval_play.py

    # Watch live with a 0.4s pause between moves
    uv run python eval_play.py --delay 0.4 --seed 123

    # Evaluate across 50 unseen seeds without per-step spam
    uv run python eval_play.py --episodes 50 --quiet
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch
from torch.distributions import Categorical

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter

from model import (
    BalatroTransformer,
    BossBlindCache,
    compute_cand_previews,
    encode_action_tables,
    enrich_obs_inplace,
    extract_rich_obs,
)
from train_ppo import make_reward

SUIT_SYM = {"Spades": "♠", "Hearts": "♥", "Diamonds": "♦", "Clubs": "♣"}
RANK_SHORT = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "10",
    "9": "9",
    "8": "8",
    "7": "7",
    "6": "6",
    "5": "5",
    "4": "4",
    "3": "3",
    "2": "2",
}


def fmt_card(c: dict) -> str:
    if c.get("face_down"):
        return "[??]"
    r = RANK_SHORT.get(str(c.get("rank")), str(c.get("rank", "?")))
    s = SUIT_SYM.get(str(c.get("suit")), "?")
    tag = ""
    if c.get("debuff"):
        tag += "!"
    if c.get("edition"):
        tag += f"({c['edition'][:3]})"
    return f"{r}{s}{tag}"


def fmt_action(raw_act: tuple[int, int | None, list[int] | None], pv: dict) -> str:
    t, ent, cards = raw_act
    name = ActionType(t).name
    hand = pv.get("hand") or []
    jokers = pv.get("jokers") or []
    cons = pv.get("consumables") or []
    shop = pv.get("shop") or {}
    pack_obj = pv.get("pack") or {}
    pack = pack_obj.get("cards", []) if isinstance(pack_obj, dict) else pack_obj

    parts = [name]
    if ent is not None:
        label = f"#{ent}"
        if t in (ActionType.BuyCard, ActionType.BuyAndUse):
            items = shop.get("jokers") or []
            if 0 <= ent < len(items):
                label = f"{items[ent]['key']} (${items[ent]['cost']})"
        elif t == ActionType.RedeemVoucher:
            items = shop.get("vouchers") or []
            if 0 <= ent < len(items):
                label = f"{items[ent]['key']} (${items[ent]['cost']})"
        elif t == ActionType.OpenBooster:
            items = shop.get("boosters") or []
            if 0 <= ent < len(items):
                label = f"{items[ent]['key']} (${items[ent]['cost']})"
        elif t in (ActionType.SellJoker, ActionType.SwapJokersLeft, ActionType.SwapJokersRight):
            if 0 <= ent < len(jokers):
                label = f"{jokers[ent]['key']}[{ent}]"
        elif t in (ActionType.SellConsumable, ActionType.UseConsumable):
            if 0 <= ent < len(cons):
                label = f"{cons[ent]['key']}[{ent}]"
        elif t == ActionType.PickPackCard:
            if 0 <= ent < len(pack):
                item = pack[ent]
                label = item.get("key") or fmt_card(item)
                if label == "c_base":
                    label = fmt_card(item)
        elif t in (ActionType.SwapHandLeft, ActionType.SwapHandRight):
            if 0 <= ent < len(hand):
                label = f"{fmt_card(hand[ent])}[{ent}]"
        parts.append(label)

    if cards:
        card_str = " ".join(fmt_card(hand[i]) if 0 <= i < len(hand) else f"?{i}" for i in cards)
        parts.append(f"[{card_str}]")

    return " ".join(parts)


def load_model(checkpoint_path: str, device: torch.device) -> tuple[BalatroTransformer, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    model = BalatroTransformer.from_config(saved_args).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        print(f"  [compat] loaded legacy checkpoint (initialized new modules: {len(missing)} tensors)")
    model.eval()
    return model, ckpt


def run_episode(
    env: BalatroGymnasiumEnv,
    model: BalatroTransformer,
    device: torch.device,
    seed: int,
    greedy: bool,
    verbose: bool,
    delay: float,
) -> dict:
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    action_counts: Counter[str] = Counter()
    hand_types_played: Counter[str] = Counter()

    if verbose:
        print(f"\n================ SEED {seed} ({'GREEDY' if greedy else 'SAMPLE'}) ================")

    last_header = ""
    boss_cache = BossBlindCache()
    while True:
        pv = env.player_view()
        raw_table = env._core.action_table()
        enrich_obs_inplace(obs, env.game, boss_cache=boss_cache)

        batch_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        if model.use_rich_obs:
            rich = extract_rich_obs(obs, env.game, boss_cache=boss_cache)
            for rk, rv in rich.items():
                batch_obs[rk] = np.expand_dims(rv, 0)
        cands = encode_action_tables([raw_table], batch_obs["shop_item"], batch_obs["entity_counts"])
        cand_prev = compute_cand_previews(env.game, raw_table) if model.use_cand_preview else None
        if model.use_dps_threat:
            if cand_prev is not None:
                boss_cache.update_dps(env.game, cand_preview=cand_prev)
            batch_obs["threat"] = np.expand_dims(
                boss_cache.compute_threat_features(env.game, cand_preview=cand_prev), 0
            )

        with torch.no_grad():
            obs_t = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in batch_obs.items()}
            cands_t = {k: torch.as_tensor(v, device=device) for k, v in cands.items()}
            if cand_prev is not None:
                cands_t["cand_preview"] = torch.as_tensor(cand_prev, dtype=torch.float32, device=device).unsqueeze(0)
            h, value = model.encode_state(obs_t)
            logits = model.score_candidates(h, cands_t, obs_t)[0]
            probs = torch.softmax(logits, dim=-1)
            if greedy:
                act_idx = int(torch.argmax(logits).item())
            else:
                act_idx = int(Categorical(logits=logits).sample().item())
            act_prob = float(probs[act_idx].item())
            v_est = float(value[0].item())

        chosen_raw = raw_table[act_idx]
        if chosen_raw[0] == ActionType.RerollBoss:
            boss_cache.invalidate_boss()
        act_name = ActionType(chosen_raw[0]).name
        action_counts[act_name] += 1

        game = pv["game"]
        rnd = pv["current_round"]
        blind = pv.get("blind") or {}
        phase = pv.get("phase", "")

        if verbose:
            hdr = f"--- Ante {game['ante']} | {blind.get('name', game['blind_on_deck'])} (target {blind.get('chips', '?')}) | ${game['dollars']} ---"
            if hdr != last_header:
                print(f"\n{hdr}")
                jokers = pv.get("jokers") or []
                if jokers:
                    print("  Jokers:", ", ".join(j["key"] for j in jokers))
                last_header = hdr

            if phase == "selecting_hand":
                hand_str = " ".join(fmt_card(c) for c in (pv.get("hand") or []))
                print(
                    f"  [Step {steps:3d}] Chips {game['chips']}/{blind.get('chips', '?')} "
                    f"| H:{rnd['hands_left']} D:{rnd['discards_left']} | Hand: {hand_str}"
                )
            elif phase == "shop":
                shop = pv.get("shop") or {}
                s_items = [f"{x['key']}(${x['cost']})" for x in (shop.get("jokers") or [])]
                s_vouch = [f"{x['key']}(${x['cost']})" for x in (shop.get("vouchers") or [])]
                s_packs = [f"{x['key']}(${x['cost']})" for x in (shop.get("boosters") or [])]
                print(
                    f"  [Step {steps:3d}] SHOP (${game['dollars']}): "
                    f"cards={s_items} vouchers={s_vouch} packs={s_packs}"
                )

            act_desc = fmt_action(chosen_raw, pv)
            print(f"    -> {act_desc:<46s} (p={act_prob*100:4.1f}%, V={v_est:+.2f})")

        prev_chips = game["chips"]
        obs, reward, terminated, truncated, info = env.step(act_idx)
        total_reward += float(reward)
        steps += 1

        if chosen_raw[0] == ActionType.PlayHand:
            pv_after = env.player_view()
            played_hand = pv_after["game"].get("last_hand_played")
            if played_hand:
                hand_types_played[played_hand] += 1
            if verbose:
                new_chips = pv_after["game"]["chips"]
                # When a blind is cleared, chips resets or moves to round_eval
                delta_str = (
                    f"+{new_chips - prev_chips} (total {new_chips})"
                    if new_chips >= prev_chips and pv_after.get("phase") == "selecting_hand"
                    else "BLIND CLEARED!" if pv_after.get("phase") == "round_eval" else f"total {new_chips}"
                )
                print(f"       scored {played_hand or '?'}: {delta_str} | r={reward:+.3f}")

        if verbose and delay > 0:
            time.sleep(delay)

        if terminated or truncated:
            ante = info.get("balatro/ante_reached", 1)
            rounds = info.get("balatro/rounds_beaten", 0)
            won = bool(info.get("balatro/won", False))
            if verbose:
                status = "WON (ANTE 8 CLEARED!)" if won else "GAME OVER"
                print(
                    f"\n=== {status} | Ante reached: {ante} | Rounds beaten: {rounds} | "
                    f"Steps: {steps} | Return: {total_reward:+.2f} ==="
                )
                if hand_types_played:
                    print("Hands played:", dict(hand_types_played.most_common()))
                print("Action mix  :", dict(action_counts.most_common(8)))
            return {
                "seed": seed,
                "ante": ante,
                "rounds": rounds,
                "won": won,
                "steps": steps,
                "return": total_reward,
                "hands": hand_types_played,
                "actions": action_counts,
            }


def main() -> None:
    p = argparse.ArgumentParser(description="Watch or benchmark a trained BalatroTransformer.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/balatro_ppo.pt")
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--sample", action="store_true", help="Sample actions instead of greedy argmax")
    p.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between steps")
    p.add_argument("--quiet", action="store_true", help="Only print summary stats")
    args = p.parse_args()

    device = torch.device("cpu")
    model, ckpt = load_model(args.checkpoint, device)
    print(
        f"Loaded {args.checkpoint} (trained steps={ckpt.get('global_step', '?'):,}, "
        f"episodes={ckpt.get('total_episodes', '?'):,})"
    )

    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[args.deck],
        stakes=[args.stake],
        reward_fn=make_reward(),
    )

    results = []
    all_hands: Counter[str] = Counter()
    all_actions: Counter[str] = Counter()
    for ep in range(args.episodes):
        res = run_episode(
            env=env,
            model=model,
            device=device,
            seed=args.seed + ep,
            greedy=not args.sample,
            verbose=not args.quiet,
            delay=args.delay,
        )
        results.append(res)
        all_hands.update(res["hands"])
        all_actions.update(res["actions"])

    if args.episodes > 1 or args.quiet:
        rounds = [r["rounds"] for r in results]
        antes = [r["ante"] for r in results]
        rets = [r["return"] for r in results]
        wins = [r["won"] for r in results]
        print(f"\n=== Summary over {len(results)} unseen seeds ({'SAMPLE' if args.sample else 'GREEDY'}) ===")
        print(f"  Mean rounds beaten : {np.mean(rounds):.2f} (median {np.median(rounds):.1f}, max {np.max(rounds)})")
        print(f"  Mean ante reached  : {np.mean(antes):.2f} (max {np.max(antes)})")
        print(f"  Win rate (Ante 8+) : {100.0 * np.mean(wins):.1f}%")
        print(f"  Mean return        : {np.mean(rets):+.2f}")
        print(f"  Top hands played   : {dict(all_hands.most_common(6))}")
        print(f"  Top action types   : {dict(all_actions.most_common(8))}")


if __name__ == "__main__":
    main()
