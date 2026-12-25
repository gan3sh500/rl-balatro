"""Explore jackdaw-balatro on Checkered Deck (White Stake).

Inspects:
1. Observation dict shapes and entity counts
2. Real Blind (`SELECTING_HAND`) vs Shop (`SHOP`) states and action tables
3. Built-in `ShapedReward` signals during gameplay
4. Random-policy baseline & `BalatroVectorEnv` throughput on this machine
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
from jackdaw.env import (
    ActionType,
    BalatroGymnasiumEnv,
    BalatroVectorEnv,
    DirectAdapter,
    ShapedReward,
)

BACK_KEYS = ["b_checkered"]
STAKES = [1]  # White Stake
ENTITY_NAMES = ("hand_card", "joker", "consumable", "shop_item", "pack_card")


def summarize_actions(action_table) -> str:
    counts = Counter(ActionType(a.action_type).name for a in action_table)
    return ", ".join(f"{name}:{n}" for name, n in counts.most_common())


def inspect_single_episode() -> None:
    print("=== 1. Single Episode Inspection (Checkered Deck, White Stake) ===")
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=BACK_KEYS,
        stakes=STAKES,
        reward_fn=ShapedReward(),
    )
    obs, info = env.reset(seed=42)

    print("Observation dict shapes:")
    for k, v in obs.items():
        print(f"  {k:15s}: shape={v.shape}, dtype={v.dtype}")

    rng = np.random.default_rng(42)
    seen_blind = False
    seen_shop = False
    nonzero_rewards = []

    for step in range(300):
        state = env.game.state() if hasattr(env.game, "state") else None
        table = list(env._action_table)
        mask = info["action_mask"]
        n_legal = int(mask.sum())

        # Determine phase from global[0:6] one-hot
        phase_idx = int(np.argmax(obs["global"][:6]))
        counts = dict(zip(ENTITY_NAMES, obs["entity_counts"].astype(int).tolist()))

        # Print first SELECTING_HAND (blind) and first SHOP state we encounter
        action_types_present = {ActionType(a.action_type) for a in table}
        if not seen_blind and ActionType.PlayHand in action_types_present:
            seen_blind = True
            print(f"\n[Step {step}] BLIND state (phase_idx={phase_idx}, legal_actions={n_legal})")
            print(f"  entity_counts : {counts}")
            print(f"  action mix    : {summarize_actions(table)}")
            print(f"  sample actions: {table[:3]} ... {table[-2:]}")

        if not seen_shop and ActionType.NextRound in action_types_present:
            seen_shop = True
            print(f"\n[Step {step}] SHOP state (phase_idx={phase_idx}, legal_actions={n_legal})")
            print(f"  entity_counts : {counts}")
            print(f"  action mix    : {summarize_actions(table)}")
            print(f"  sample actions: {table[:6]}")

        # For this demo, pick a valid PlayHand / SelectBlind / CashOut / Buy when available
        # (preferring non-free actions so we quickly reach the shop in the demo)
        legal_indices = np.flatnonzero(mask)
        # Prefer PlayHand / SelectBlind / CashOut to reliably beat Small Blind once
        preferred = [
            i
            for i in legal_indices
            if ActionType(table[i].action_type)
            in (ActionType.SelectBlind, ActionType.CashOut, ActionType.PlayHand)
        ]
        if ActionType.PlayHand in action_types_present:
            # Pick a 5-card play if present so we see a blind clear & shop!
            five_card = [
                i
                for i in legal_indices
                if ActionType(table[i].action_type) == ActionType.PlayHand
                and table[i].card_target is not None
                and len(table[i].card_target) == 5
            ]
            action = int(rng.choice(five_card)) if five_card else int(rng.choice(preferred))
        elif preferred:
            action = int(rng.choice(preferred))
        else:
            action = int(rng.choice(legal_indices))

        chosen_fa = table[action]
        obs, reward, terminated, truncated, info = env.step(action)

        if abs(reward) > 0.005:
            nonzero_rewards.append(
                (step, ActionType(chosen_fa.action_type).name, round(float(reward), 4))
            )

        if seen_blind and seen_shop and len(nonzero_rewards) >= 4:
            break
        if terminated or truncated:
            print(
                f"\n  Episode ended at step {step}: ante={info.get('balatro/ante_reached')}, "
                f"rounds_beaten={info.get('balatro/rounds_beaten')}, won={info.get('balatro/won')}"
            )
            obs, info = env.reset()

    print("\nSample notable ShapedReward steps (step, action_type, reward):")
    for item in nonzero_rewards[:10]:
        print(" ", item)


def benchmark_random_baseline(num_envs: int = 32, total_steps: int = 20_000) -> None:
    print(f"\n=== 2. Vectorized Random Baseline ({num_envs} envs, {total_steps:,} env-steps) ===")
    envs = BalatroVectorEnv(
        num_envs=num_envs,
        back_keys=BACK_KEYS,
        stakes=STAKES,
        reward_fn=ShapedReward(),
    )
    obs, info = envs.reset(seed=0)
    rng = np.random.default_rng(0)

    ep_rewards = np.zeros(num_envs, dtype=np.float64)
    ep_lengths = np.zeros(num_envs, dtype=np.int64)
    finished_rewards: list[float] = []
    finished_lengths: list[int] = []
    finished_antes: list[int] = []
    finished_rounds: list[int] = []
    finished_wins: list[bool] = []

    iters = total_steps // num_envs
    t0 = time.perf_counter()
    for _ in range(iters):
        masks = info["action_mask"]
        n_legal = masks.sum(axis=1)
        # Legal actions occupy slots 0..n_legal-1 in Jackdaw's action table
        actions = (rng.random(num_envs) * np.maximum(n_legal, 1)).astype(np.int64)

        obs, rewards, terminated, truncated, info = envs.step(actions)
        ep_rewards += rewards
        ep_lengths += 1

        done = terminated | truncated
        if np.any(done):
            ended_mask = info.get("_balatro/ante_reached", done)
            for i in np.flatnonzero(ended_mask):
                finished_rewards.append(float(ep_rewards[i]))
                finished_lengths.append(int(ep_lengths[i]))
                finished_antes.append(int(info["balatro/ante_reached"][i]))
                finished_rounds.append(int(info["balatro/rounds_beaten"][i]))
                finished_wins.append(bool(info["balatro/won"][i]))
                ep_rewards[i] = 0.0
                ep_lengths[i] = 0

    dt = time.perf_counter() - t0
    sps = (iters * num_envs) / dt
    print(f"Throughput        : {sps:,.0f} steps/sec ({dt:.2f}s across {envs.num_threads} threads)")
    print(f"Completed runs    : {len(finished_rounds)}")
    if finished_rounds:
        print(f"Mean rounds beaten: {np.mean(finished_rounds):.2f} (max {np.max(finished_rounds)})")
        print(f"Mean ante reached : {np.mean(finished_antes):.2f} (max {np.max(finished_antes)})")
        print(f"Mean ep reward    : {np.mean(finished_rewards):.3f}")
        print(f"Mean ep length    : {np.mean(finished_lengths):.1f} steps")
        print(f"Win rate          : {100.0 * np.mean(finished_wins):.2f}%")


if __name__ == "__main__":
    inspect_single_episode()
    benchmark_random_baseline()
