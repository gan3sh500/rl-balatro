"""Policy-Guided Beam Search & Expert Iteration (ExIt) Trajectory Generator for Balatro.

Uses a trained `BalatroTransformer` Actor-Critic checkpoint + microsecond `Game.clone()`
branching at every Blind/Shop boundary to find much stronger trajectories than single-pass
rollouts (higher Ante 9 win rate AND deeper Endless Ante 10-13+ runs).

Winning trajectories are verified and recorded via deterministic replay on `DirectAdapter`
into the exact `.npz` format consumed by `train_sft.py`, enabling an AlphaZero / ExIt loop:
    Policy_t + Beam Search -> Stronger SFT Dataset -> SFT -> PPO -> Policy_{t+1}

Usage:
    # Benchmark Beam Search win rate & max Ante on 20 unseen Checkered seeds
    uv run python beam_search.py --checkpoint checkpoints/balatro_sft_a10_ppo.pt --benchmark 20

    # Generate Expert Iteration (ExIt) SFT dataset of winning runs (or Min Ante 11/12)
    uv run python beam_search.py --checkpoint checkpoints/balatro_sft_a10_ppo.pt \
        --min-ante 10 --target-steps 100000 --out data/exit_checkered_a10_100k.npz
"""

from __future__ import annotations

import argparse
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from jackdaw.core import Game
from jackdaw.engine.actions import GamePhase
from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter
from jackdaw.env.game_interface import game_state
from jackdaw.env.rust_gym import MAX_ACTIONS, gym_obs

from model import (
    AUX_PLAY_SAMPLES,
    BalatroTransformer,
    BossBlindCache,
    encode_action_tables,
    enrich_obs_inplace,
    sample_aux_play_targets,
)
from train_ppo import make_reward


class _CloneSlotAdapter:
    """Reusable GameAdapter that resets directly into an injected cloned `Game`."""

    def __init__(self) -> None:
        self._game: Game | None = None

    def load(self, game: Game) -> None:
        self._game = game.clone()

    def reset(
        self,
        back_key: str,
        stake: int,
        seed: str,
        *,
        challenge: dict[str, Any] | str | None = None,
    ):
        if self._game is None:
            challenge_id = challenge.get("id") if isinstance(challenge, dict) else challenge
            self._game = Game.new(back_key, stake, seed, challenge_id)
        return game_state(self._game)

    def step(self, action):
        assert self._game is not None
        self._game.step(action)
        return game_state(self._game)

    def get_legal_actions(self):
        assert self._game is not None
        return self._game.legal_actions()

    @property
    def game(self) -> Game:
        assert self._game is not None
        return self._game

    @property
    def done(self) -> bool:
        assert self._game is not None
        return self._game.phase == GamePhase.GAME_OVER

    @property
    def won(self) -> bool:
        assert self._game is not None
        return game_state(self._game).won


ActionTuple = tuple[int, int | None, tuple[int, ...] | None]


@dataclass
class BeamNode:
    game: Game
    actions: list[ActionTuple]
    ante: int
    rounds: int
    won: bool
    score: float
    safe_len: int  # length of `actions` at most recent BLIND_SELECT (trims final losing blind)
    peak_hand_score: float = 0.0
    end_hands_left: int = 0


def _norm_action(raw: tuple[int, int | None, list[int] | None]) -> ActionTuple:
    t, ent, cards = raw
    return (int(t), int(ent) if ent is not None else None, tuple(int(c) for c in cards) if cards else None)


def _raw_table_from_env(env: BalatroGymnasiumEnv) -> list[tuple[int, int | None, list[int] | None]]:
    if env._core is not None:
        return env._core.action_table()
    return [
        (
            int(fa.action_type),
            fa.entity_target,
            list(fa.card_target) if fa.card_target is not None else None,
        )
        for fa in env._action_table
    ]


def _blind_progress_key(env: BalatroGymnasiumEnv) -> tuple[int, int, str]:
    pv = env.player_view()
    g = pv["game"]
    return (int(g["ante"]), int(g["round"]), str(g.get("blind_on_deck", "")))


def _node_score(
    env: BalatroGymnasiumEnv,
    v_est: float,
    won: bool,
    n_actions: int = 0,
    peak_hand_score: float = 0.0,
    end_hands_left: int = 0,
) -> float:
    g = env.game
    n_jokers = len(g.jokers)
    dollars = max(0, int(g.dollars))
    # Prioritize clearing blinds & winning, guided by ACTUAL build scoring power (peak_hand_score),
    # leftover hands (1-shot strength), $25+ interest economy, and trained Critic V(s).
    return (
        (30.0 if won else 0.0)
        + 3.0 * float(g.round)
        + 1.8 * math.log1p(max(0.0, peak_hand_score))
        + 0.4 * float(max(0, end_hands_left))
        + 0.5 * float(v_est)
        + 0.6 * math.log1p(min(dollars, 50))
        + 0.25 * float(n_jokers)
        - 0.005 * float(n_actions)
    )


def _sample_with_shop_exploration(
    lg: torch.Tensor,
    raw_table: list[tuple[int, int | None, list[int] | None]],
    phase: GamePhase,
    temperature: float,
    shop_temp: float,
    shop_dirichlet: float,
    torch_gen: torch.Generator,
) -> int:
    """Sample from policy logits; in Shop/Pack phases, add type-balanced exploration noise.

    Prevents all beam branches from collapsing onto `NextRound` when Joker slots are full,
    forcing genuine exploration of `SellJoker`, `BuyCard`, `OpenBooster`, `RedeemVoucher`, `Reroll`.
    """
    n_tbl = len(raw_table)
    lg_v = lg[:n_tbl]
    in_shop = phase in (GamePhase.SHOP, GamePhase.PACK_OPENING, GamePhase.BLIND_SELECT)
    t_eff = shop_temp if in_shop else temperature
    probs = torch.softmax(lg_v / max(t_eff, 1e-3), dim=-1)

    if in_shop and shop_dirichlet > 0.0 and n_tbl > 1:
        # Group legal indices by CONSTRUCTIVE ActionType (never randomly sell Jokers/Consumables!)
        by_type: dict[int, list[int]] = {}
        skip_types = {
            int(ActionType.SwapJokersLeft),
            int(ActionType.SwapJokersRight),
            int(ActionType.SellJoker),
            int(ActionType.SellConsumable),
            int(ActionType.SkipPack),
            int(ActionType.SkipBlind),
        }
        for k, (t, _e, _c) in enumerate(raw_table):
            if t in skip_types:
                continue
            by_type.setdefault(int(t), []).append(k)
        if len(by_type) > 1:
            uni = torch.zeros_like(probs)
            per_type = 1.0 / float(len(by_type))
            for idxs in by_type.values():
                w = per_type / float(len(idxs))
                for k in idxs:
                    uni[k] = w
            probs = (1.0 - shop_dirichlet) * probs + shop_dirichlet * uni
            probs = probs / probs.sum().clamp(min=1e-8)

    return int(torch.multinomial(probs, 1, generator=torch_gen).item())


# Weak early-game Jokers eligible to be replaced when 5/5 slots are full and a carry Joker appears
_UPGRADE_CARRY_JOKERS: frozenset[str] = frozenset(
    {
        "j_blueprint",
        "j_brainstorm",
        "j_photograph",
        "j_hanging_chad",
        "j_card_sharp",
        "j_constellation",
        "j_ramen",
        "j_blackboard",
        "j_tribe",
        "j_bloodstone",
        "j_cavendish",
        "j_hologram",
        "j_drivers_license",
        "j_baseball",
        "j_acrobat",
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_vampire",
        "j_glass",
        "j_steel_joker",
        "j_lucky_cat",
        "j_throwback",
        "j_campfire",
        "j_oops",
        "j_sock_and_buskin",
        "j_baron",
        "j_mime",
        "j_triboulet",
        "j_yorick",
        "j_canio",
        "j_stuntman",
        "j_arrowhead",
        "j_supernova",
        "j_green_joker",
        "j_bull",
        "j_bootstraps",
        "j_flash",
    }
)


def _maybe_propose_joker_upgrade(
    game: Game,
    raw_table: list[tuple[int, int | None, list[int] | None]],
) -> int | None:
    """When 5/5 Joker slots are full in SHOP and an affordable carry Joker is offered,
    propose selling the weakest non-carry, non-eternal Joker so the next step can buy it!
    """
    if game.phase != GamePhase.SHOP or len(game.jokers) < 5:
        return None
    # Check if shop currently offers an affordable carry Joker (using shop_jokers)
    shop_jokers = getattr(game, "shop_jokers", ()) or ()
    dollars = int(game.dollars)
    has_carry_offer = False
    for item in shop_jokers:
        key = getattr(item, "key", "")
        cost = int(getattr(item, "cost", 99))
        if key in _UPGRADE_CARRY_JOKERS and cost <= dollars + 3:
            has_carry_offer = True
            break
    if not has_carry_offer:
        return None

    # Find cheapest sellable Joker that is NOT already a carry Joker
    sell_cands: list[tuple[int, int]] = []
    for k, (t, ent, _c) in enumerate(raw_table):
        if t == int(ActionType.SellJoker) and ent is not None and 0 <= ent < len(game.jokers):
            j = game.jokers[ent]
            if getattr(j, "eternal", False):
                continue
            if getattr(j, "key", "") not in _UPGRADE_CARRY_JOKERS:
                sell_cands.append((int(getattr(j, "sell_cost", 3)), k))
    if sell_cands:
        sell_cands.sort(key=lambda x: x[0])
        return sell_cands[0][1]
    return None


def _load_policy(checkpoint_path: str) -> BalatroTransformer:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})
    d_model = saved_args.get("d_model", 64)
    model = BalatroTransformer(
        d_model=d_model,
        n_heads=saved_args.get("n_heads", 4),
        n_layers=saved_args.get("n_layers", 2),
        ffn_dim=d_model * 2,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def _replay_and_record(
    seed: int,
    deck: str,
    stake: int,
    actions: list[ActionTuple],
    endless: bool,
) -> tuple[
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    list[int],
    dict[str, np.ndarray],
] | None:
    """Deterministically replay semantic action tuples on DirectAdapter to pack SFT + aux tensors."""
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[deck],
        stakes=[stake],
        reward_fn=make_reward(),
        end_on_win=not endless,
    )
    obs, _ = env.reset(seed=seed)
    step_obs: list[dict[str, np.ndarray]] = []
    step_cands: list[dict[str, np.ndarray]] = []
    step_actions: list[int] = []
    step_aux_bits: list[np.ndarray] = []
    step_aux_score: list[np.ndarray] = []
    step_aux_deb: list[np.ndarray] = []
    step_aux_valid: list[np.ndarray] = []
    boss_cache = BossBlindCache()
    aux_rng = np.random.default_rng(seed * 31 + 7)

    for act_tuple in actions:
        enrich_obs_inplace(obs, env.game, boss_cache=boss_cache)
        raw_table = env._core.action_table()
        # Match exact semantic action tuple so DirectAdapter vs CloneSlotAdapter table sampling never drifts
        act_idx = -1
        for k, raw in enumerate(raw_table):
            if _norm_action(raw) == act_tuple:
                act_idx = k
                break

        used_factored = False
        if act_idx < 0:
            # Legal card combo omitted by 200-combo random subsample: inject into table for SFT
            # and advance cleanly via Rust `step_factored` (exact same game state transition!).
            t_req, ent_req, cards_req = act_tuple
            replace_idx = -1
            for k in range(len(raw_table) - 1, -1, -1):
                if int(raw_table[k][0]) == t_req:
                    replace_idx = k
                    break
            if replace_idx < 0:
                return None
            raw_table = list(raw_table)
            raw_table[replace_idx] = (
                t_req,
                ent_req,
                list(cards_req) if cards_req is not None else None,
            )
            act_idx = replace_idx
            used_factored = True

        b_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        cands = encode_action_tables([raw_table], b_obs["shop_item"], b_obs["entity_counts"])
        ab, asc, adeb, aval = sample_aux_play_targets(
            env.game, raw_table, act_idx, aux_rng, AUX_PLAY_SAMPLES
        )
        step_obs.append({k: v.copy() for k, v in obs.items()})
        step_cands.append({k: v[0] for k, v in cands.items()})
        step_actions.append(act_idx)
        step_aux_bits.append(ab)
        step_aux_score.append(asc)
        step_aux_deb.append(adeb)
        step_aux_valid.append(aval)

        if used_factored:
            t_req, ent_req, cards_req = act_tuple
            data, _rew, term, trunc, _n, _ep, _np, _ref = env._core.step_factored(
                t_req, ent_req, list(cards_req) if cards_req is not None else None
            )
            obs = gym_obs(data)
        else:
            obs, _, term, trunc, _ = env.step(act_idx)
        if term or trunc:
            break

    if not step_actions:
        return None

    aux = {
        "aux_card_bits": np.stack(step_aux_bits, axis=0),
        "aux_log_score": np.stack(step_aux_score, axis=0),
        "aux_debuffed": np.stack(step_aux_deb, axis=0),
        "aux_valid": np.stack(step_aux_valid, axis=0),
    }
    return step_obs, step_cands, step_actions, aux


def _tactical_refine_action(
    game: Game,
    raw_table: list[tuple[int, int | None, list[int] | None]],
    logits_1d: torch.Tensor,
    chosen_act: int,
) -> int:
    """Search-time 1-ply visible-state tactical refinement (zero hidden-RNG peeking).

    Used ONLY inside Beam Search data generation (zero PPO/eval overhead!):
    1. On Verdant Leaf (`bl_final_leaf`), sells the weakest non-eternal Joker if cards are debuffed.
    2. When playing a hand (or on the final hand), evaluates top-24 policy PlayHands +
       Photochad/leftmost-card contrasts with Rust `preview_play()` (~0.35 ms) to catch
       higher-scoring hands (Photochad Ace-skip, The Needle 1-shot, Glass/Mult ordering).
    3. If the chosen play scores 0 (e.g., repeat Flush on The Eye, wrong hand on The Mouth,
       <5 cards on The Psychic), scans all legal PlayHands to find the best non-zero hand!
    """
    if game.phase != GamePhase.SELECTING_HAND:
        return chosen_act

    # 1. Verdant Leaf: sell 1 weakest non-eternal Joker on turn 1 to remove all-card debuff
    if (
        game.blind.key == "bl_final_leaf"
        and not game.blind.disabled
        and len(game.jokers) >= 2
        and raw_table[chosen_act][0] == int(ActionType.PlayHand)
    ):
        sell_cands: list[tuple[int, int]] = []
        for k, (t, ent, _cards) in enumerate(raw_table):
            if t == int(ActionType.SellJoker) and ent is not None and 0 <= ent < len(game.jokers):
                j = game.jokers[ent]
                if not getattr(j, "eternal", False):
                    # Prefer selling lowest sell_cost non-xMult joker (approximated by sell_cost)
                    sell_cands.append((int(getattr(j, "sell_cost", 3)), k))
        if sell_cands:
            sell_cands.sort(key=lambda x: x[0])
            return sell_cands[0][1]

    t_chosen = raw_table[chosen_act][0]
    play_idxs = [k for k, (t, _e, c) in enumerate(raw_table) if t == int(ActionType.PlayHand) and c]
    if not play_idxs:
        return chosen_act

    # Even if policy chose Discard, still check if a legal PlayHand immediately 1-shots the blind!
    remaining_chips = max(0.0, float(game.blind.chips) - float(game.chips))
    want_play = (t_chosen == int(ActionType.PlayHand)) or (game.hands_left <= 1)

    # Gather top-24 policy PlayHand candidates (+ chosen_act)
    n_tbl = len(raw_table)
    lg_np = logits_1d[:n_tbl].numpy()
    play_idxs_sorted = sorted(play_idxs, key=lambda k: float(lg_np[k]), reverse=True)
    probe: list[int] = list(play_idxs_sorted[:24])
    probe_set = set(probe)
    if t_chosen == int(ActionType.PlayHand) and chosen_act not in probe_set:
        probe.append(chosen_act)
        probe_set.add(chosen_act)

    # Also include up to 12 highest-logit plays with leftmost card > 0 (catches Photochad Ace-skip!)
    added_alt = 0
    for k in play_idxs_sorted[24:]:
        cards = raw_table[k][2]
        if cards and cards[0] > 0:
            probe.append(k)
            probe_set.add(k)
            added_alt += 1
            if added_alt >= 12:
                break

    best_k = chosen_act
    best_score = -1.0
    best_logit = -1e9
    for k in probe:
        cards = raw_table[k][2]
        if not cards:
            continue
        try:
            sc = float(game.preview_play(list(cards)).total)
        except Exception:
            continue
        lv = float(lg_np[k])
        if sc > best_score or (sc == best_score and lv > best_logit):
            best_score = sc
            best_logit = lv
            best_k = k

    # If policy wanted to Discard (and has hands > 1), only override if we can immediately 1-shot the blind!
    if not want_play:
        if remaining_chips > 0.0 and best_score >= remaining_chips:
            return best_k
        return chosen_act

    # Emergency 0-score rescue (The Eye repeat Flush / The Mouth / The Psychic): scan ALL legal plays!
    if best_score <= 0.0:
        for k in play_idxs_sorted:
            if k in probe_set:
                continue
            cards = raw_table[k][2]
            if not cards:
                continue
            try:
                sc = float(game.preview_play(list(cards)).total)
            except Exception:
                continue
            lv = float(lg_np[k])
            if sc > best_score or (sc == best_score and lv > best_logit):
                best_score = sc
                best_logit = lv
                best_k = k

    if best_score <= 0.0:
        return chosen_act

    # 3. Clone-verified order optimization (zero hardcoded Joker/card rules!):
    #    Check if a single adjacent Joker swap or Hand-card swap strictly boosts `preview_play`
    #    by >= 12% (automatically discovers +Mult before xMult, Blueprint copying, Face-first
    #    Photochad, and Lucky/Mult before Glass/Bloodstone!).
    best_cards = raw_table[best_k][2]
    if best_cards and best_score > 0.0:
        best_swap_k = -1
        best_swap_sc = best_score * 1.12
        best_cards_list = list(best_cards)

        # Check adjacent Joker swaps (<= 4)
        for k, (t, ent, _c) in enumerate(raw_table):
            if t == int(ActionType.SwapJokersRight) and ent is not None:
                try:
                    g_try = game.clone()
                    # Perform exact SwapJokersRight on cloned game via legal_actions
                    la = g_try.legal_actions()
                    target_fa = next(
                        (fa for fa in la if int(fa.action_type) == t and fa.entity_target == ent),
                        None,
                    )
                    if target_fa is not None:
                        g_try.step(target_fa)
                        sc_try = float(g_try.preview_play(best_cards_list).total)
                        if sc_try > best_swap_sc:
                            best_swap_sc = sc_try
                            best_swap_k = k
                except Exception:
                    continue

        # Check adjacent Hand-card swaps among played cards (<= 4, e.g. King left of Ace, Lucky left of Glass)
        if best_swap_k < 0 and len(best_cards_list) >= 2:
            played_set = set(best_cards_list)
            for k, (t, ent, _c) in enumerate(raw_table):
                if (
                    t == int(ActionType.SwapHandLeft)
                    and ent is not None
                    and ent in played_set
                    and (ent - 1) in played_set
                ):
                    try:
                        g_try = game.clone()
                        la = g_try.legal_actions()
                        target_fa = next(
                            (fa for fa in la if int(fa.action_type) == t and fa.entity_target == ent),
                            None,
                        )
                        if target_fa is not None:
                            g_try.step(target_fa)
                            sc_try = float(g_try.preview_play(best_cards_list).total)
                            if sc_try > best_swap_sc:
                                best_swap_sc = sc_try
                                best_swap_k = k
                    except Exception:
                        continue

        if best_swap_k >= 0:
            return best_swap_k

    return best_k


def run_beam_search_seed(
    model: BalatroTransformer,
    seed: int,
    deck: str = "b_checkered",
    stake: int = 1,
    beam_width: int = 10,
    branch_factor: int = 4,
    temperature: float = 0.85,
    shop_temp: float = 1.5,
    shop_dirichlet: float = 0.25,
    min_ante: int = 9,
    max_ante_stop: int = 9,
    max_stage_steps: int = 80,
    record_steps: bool = False,
    tactical: bool = True,
) -> dict[str, Any]:
    """Run policy-guided Beam Search on a single seed, branching at every Blind/Shop boundary."""
    endless = max_ante_stop > 9 or min_ante > 9
    rng_seed = seed * 1009 + 17
    torch_gen = torch.Generator(device="cpu").manual_seed(rng_seed)

    # Create root game cleanly via DirectAdapter so seed handling matches eval_play/teacher 100%
    root_env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[deck],
        stakes=[stake],
        reward_fn=make_reward(),
        end_on_win=not endless,
    )
    root_env.reset(seed=seed)
    root_node = BeamNode(
        game=root_env.game.clone(),
        actions=[],
        ante=int(root_env.game.ante),
        rounds=int(root_env.game.round),
        won=False,
        score=0.0,
        safe_len=0,
    )

    max_branches = beam_width * branch_factor
    adapters = [_CloneSlotAdapter() for _ in range(max_branches)]
    boss_caches = [BossBlindCache() for _ in range(max_branches)]
    envs = [
        BalatroGymnasiumEnv(
            adapter_factory=lambda a=ad: a,
            back_keys=[deck],
            stakes=[stake],
            reward_fn=make_reward(),
            end_on_win=not endless,
        )
        for ad in adapters
    ]

    beam: list[BeamNode] = [root_node]
    # Keep per-Ante beam snapshots so if a Boss Blind wipes out the whole beam,
    # we can backtrack to the previous Ante's shop and explore an alternate build!
    ante_snapshots: dict[int, list[BeamNode]] = {1: [root_node]}
    backtracks_left = 2
    best_finished: BeamNode | None = None
    best_ever: BeamNode = root_node

    # Max stages: 3 blinds per ante (+ buffer for skips and backtracks)
    max_stages = max_ante_stop * 4 + 14

    for _stage in range(max_stages):
        if not beam:
            break

        cur_min_ante = min(n.ante for n in beam)
        if cur_min_ante not in ante_snapshots:
            ante_snapshots[cur_min_ante] = list(beam)

        # Expand each beam node into `branch_factor` rollouts:
        # b == 0: greedy (+ tactical play/order assist),
        # b >= 1: shop-diversified exploration (+ tactical play/order assist on b <= 2)
        active_indices: list[int] = []
        branch_greedy: list[bool] = []
        branch_tactical: list[bool] = []
        branch_shop_temp: list[float] = []
        branch_actions: list[list[ActionTuple]] = []
        branch_obs: list[dict[str, np.ndarray]] = []
        branch_start_key: list[tuple[int, int, str]] = []
        branch_safe_len: list[int] = []
        branch_peak_score: list[float] = []
        branch_end_hands: list[int] = []
        branch_swap_streak: list[int] = []
        branch_done: list[bool] = []
        branch_won: list[bool] = []
        branch_dead: list[bool] = []

        slot = 0
        for node in beam:
            for b in range(branch_factor):
                adapters[slot].load(node.game)
                obs_s, _ = envs[slot].reset(seed=seed)
                active_indices.append(slot)
                branch_greedy.append(b == 0)
                branch_tactical.append(tactical and (b <= max(1, branch_factor - 2)))
                branch_shop_temp.append(shop_temp if b == 1 else shop_temp * 1.25)
                branch_actions.append(list(node.actions))
                branch_obs.append(obs_s)
                branch_start_key.append(_blind_progress_key(envs[slot]))
                branch_safe_len.append(len(node.actions))
                branch_peak_score.append(node.peak_hand_score)
                branch_end_hands.append(node.end_hands_left)
                branch_swap_streak.append(0)
                branch_done.append(False)
                branch_won.append(node.won)
                branch_dead.append(False)
                slot += 1

        n_cur = slot
        # Step all active branches forward in batched PyTorch inference until each finishes 1 blind+shop cycle
        for _step in range(max_stage_steps):
            live = [i for i in range(n_cur) if not branch_done[i]]
            if not live:
                break

            # Prepare batched obs + candidate action tables for live branches
            raw_tables = []
            for i in live:
                enrich_obs_inplace(branch_obs[i], envs[i].game, boss_cache=boss_caches[i])
                raw_tables.append(_raw_table_from_env(envs[i]))

            obs_keys = branch_obs[live[0]].keys()
            b_obs = {k: np.stack([branch_obs[i][k] for i in live], axis=0) for k in obs_keys}
            cands = encode_action_tables(raw_tables, b_obs["shop_item"], b_obs["entity_counts"])

            with torch.no_grad():
                obs_t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in b_obs.items()}
                cands_t = {k: torch.as_tensor(v) for k, v in cands.items()}
                h, _ = model.encode_state(obs_t)
                logits = model.score_candidates(h, cands_t, obs_t)

                chosen_actions: list[int] = []
                for idx_in_batch, i in enumerate(live):
                    lg = logits[idx_in_batch]
                    if branch_greedy[i]:
                        act = int(torch.argmax(lg).item())
                    else:
                        upg = (
                            _maybe_propose_joker_upgrade(envs[i].game, raw_tables[idx_in_batch])
                            if (tactical and (i % branch_factor == 2))
                            else None
                        )
                        if upg is not None:
                            act = upg
                        else:
                            act = _sample_with_shop_exploration(
                                lg,
                                raw_tables[idx_in_batch],
                                envs[i].game.phase,
                                temperature,
                                branch_shop_temp[i],
                                shop_dirichlet,
                                torch_gen,
                            )
                    if branch_tactical[i] and branch_swap_streak[i] < 3:
                        act = _tactical_refine_action(envs[i].game, raw_tables[idx_in_batch], lg, act)
                    chosen_actions.append(act)

            for idx_in_batch, i in enumerate(live):
                act = chosen_actions[idx_in_batch]
                act_norm = _norm_action(raw_tables[idx_in_batch][act])
                branch_actions[i].append(act_norm)
                if act_norm[0] in (
                    int(ActionType.SwapHandLeft),
                    int(ActionType.SwapHandRight),
                    int(ActionType.SwapJokersLeft),
                    int(ActionType.SwapJokersRight),
                ):
                    branch_swap_streak[i] += 1
                else:
                    branch_swap_streak[i] = 0

                prev_phase = envs[i].game.phase
                next_obs, _, term, trunc, info = envs[i].step(act)
                branch_obs[i] = next_obs

                g = envs[i].game
                if act_norm[0] == int(ActionType.PlayHand):
                    ls = getattr(g, "last_score", None)
                    if ls is not None and float(getattr(ls, "total", 0.0)) > branch_peak_score[i]:
                        branch_peak_score[i] = float(ls.total)
                if prev_phase == GamePhase.SELECTING_HAND and g.phase == GamePhase.ROUND_EVAL:
                    branch_end_hands[i] = int(getattr(g, "hands_left", 0))

                if info.get("balatro/won", False) or g.ante >= 9:
                    branch_won[i] = True

                if term or trunc:
                    branch_done[i] = True
                    # In non-endless mode, term with won=True is a clean victory; otherwise dead
                    if not (not endless and branch_won[i]):
                        branch_dead[i] = True
                elif g.phase == GamePhase.BLIND_SELECT:
                    cur_key = _blind_progress_key(envs[i])
                    if cur_key != branch_start_key[i]:
                        # Completed 1 full blind + shop (or skip) cycle cleanly!
                        branch_safe_len[i] = len(branch_actions[i])
                        branch_done[i] = True
                        if g.ante >= max_ante_stop:
                            # Reached target Ante!
                            pass

        # Evaluate surviving branches with Critic V(s) and deduplicate by state_hash
        survivors_idx = [i for i in range(n_cur) if not branch_dead[i]]
        if not survivors_idx:
            # Wipeout (usually a tough Boss Blind): backtrack 1 Ante if budget remains!
            if backtracks_left > 0:
                backtracks_left -= 1
                target_a = max(1, cur_min_ante - 1)
                while target_a > 1 and target_a not in ante_snapshots:
                    target_a -= 1
                beam = list(ante_snapshots.get(target_a, [root_node]))
                shop_temp = min(2.2, shop_temp * 1.2)
                continue
            break

        # Batched Critic evaluation for surviving branches
        for i in survivors_idx:
            enrich_obs_inplace(branch_obs[i], envs[i].game, boss_cache=boss_caches[i])
        obs_keys = branch_obs[survivors_idx[0]].keys()
        surv_obs = {k: np.stack([branch_obs[i][k] for i in survivors_idx], axis=0) for k in obs_keys}
        with torch.no_grad():
            surv_obs_t = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in surv_obs.items()}
            _, values_t = model.encode_state(surv_obs_t)
            v_vals = values_t.numpy()

        seen_hashes: set[str] = set()
        next_beam: list[BeamNode] = []
        for idx_in_s, i in enumerate(survivors_idx):
            g = envs[i].game
            ante_now = int(g.ante)
            rounds_now = int(g.round)
            won_now = bool(branch_won[i] or ante_now >= 9)
            sc = _node_score(
                envs[i],
                float(v_vals[idx_in_s]),
                won_now,
                len(branch_actions[i]),
                branch_peak_score[i],
                branch_end_hands[i],
            )

            node = BeamNode(
                game=g.clone(),
                actions=branch_actions[i],
                ante=ante_now,
                rounds=rounds_now,
                won=won_now,
                score=sc,
                safe_len=branch_safe_len[i] if endless else len(branch_actions[i]),
                peak_hand_score=branch_peak_score[i],
                end_hands_left=branch_end_hands[i],
            )

            if (node.ante, node.rounds, node.score) > (
                best_ever.ante,
                best_ever.rounds,
                best_ever.score,
            ):
                best_ever = node

            # Check if this branch reached our target stopping Ante (or won in standard mode)
            reached_goal = (ante_now >= max_ante_stop) or (not endless and won_now)
            if reached_goal:
                if best_finished is None or (node.ante, node.rounds, node.score) > (
                    best_finished.ante,
                    best_finished.rounds,
                    best_finished.score,
                ):
                    best_finished = node
                continue

            # Only keep states that actually advanced to BLIND_SELECT cleanly (skip timed-out loops)
            if g.phase == GamePhase.BLIND_SELECT:
                h_key = g.state_hash()
                if h_key not in seen_hashes:
                    seen_hashes.add(h_key)
                    next_beam.append(node)

        # If we already hit our target Ante on at least one branch, stop early!
        if best_finished is not None:
            break

        next_beam.sort(key=lambda n: n.score, reverse=True)
        # Diversity-preserving beam selection: keep at most 2 branches per identical Joker lineup
        # first so the beam explores genuinely distinct builds through Ante 2-7!
        selected: list[BeamNode] = []
        overflow: list[BeamNode] = []
        lineup_counts: Counter[tuple[str, ...]] = Counter()
        for n in next_beam:
            lkey = tuple(sorted(j.key for j in n.game.jokers))
            if lineup_counts[lkey] < 2:
                selected.append(n)
                lineup_counts[lkey] += 1
            else:
                overflow.append(n)
            if len(selected) >= beam_width:
                break
        if len(selected) < beam_width:
            selected.extend(overflow[: beam_width - len(selected)])
        if not selected and backtracks_left > 0:
            backtracks_left -= 1
            target_a = max(1, cur_min_ante - 1)
            while target_a > 1 and target_a not in ante_snapshots:
                target_a -= 1
            beam = list(ante_snapshots.get(target_a, [root_node]))
            shop_temp = min(2.2, shop_temp * 1.2)
            continue
        beam = selected

    winner = best_finished if best_finished is not None else best_ever
    qualified = (winner.ante >= min_ante) if endless else winner.won
    final_actions = winner.actions[: winner.safe_len] if (endless and winner.safe_len > 0) else winner.actions
    jokers_end = [j.key for j in winner.game.jokers]

    res: dict[str, Any] = {
        "seed": seed,
        "deck": deck,
        "won": winner.won,
        "qualified": qualified,
        "ante": winner.ante,
        "rounds": winner.rounds,
        "steps": len(final_actions),
        "jokers": jokers_end,
    }

    if record_steps and qualified:
        rec = _replay_and_record(seed, deck, stake, final_actions, endless)
        if rec is None:
            res["qualified"] = False
            return res
        s_obs, s_cands, s_acts, s_aux = rec
        res["obs"] = s_obs
        res["cands"] = s_cands
        res["actions"] = s_acts
        res.update(s_aux)
        res["steps"] = len(s_acts)

    return res


# Global worker-local model cache so each process loads checkpoint once
_WORKER_MODEL: BalatroTransformer | None = None
_WORKER_CKPT_PATH: str = ""


def _worker_run(task: tuple[Any, ...]) -> dict[str, Any]:
    global _WORKER_MODEL, _WORKER_CKPT_PATH
    (
        ckpt_path,
        seed,
        deck,
        stake,
        beam_width,
        branch_factor,
        temperature,
        shop_temp,
        shop_dirichlet,
        min_ante,
        max_ante_stop,
        record_steps,
        tactical,
    ) = task
    if _WORKER_MODEL is None or _WORKER_CKPT_PATH != ckpt_path:
        torch.set_num_threads(1)
        _WORKER_MODEL = _load_policy(ckpt_path)
        _WORKER_CKPT_PATH = ckpt_path
    return run_beam_search_seed(
        model=_WORKER_MODEL,
        seed=seed,
        deck=deck,
        stake=stake,
        beam_width=beam_width,
        branch_factor=branch_factor,
        temperature=temperature,
        shop_temp=shop_temp,
        shop_dirichlet=shop_dirichlet,
        min_ante=min_ante,
        max_ante_stop=max_ante_stop,
        record_steps=record_steps,
        tactical=tactical,
    )


def benchmark(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    tasks = [
        (
            args.checkpoint,
            args.start_seed + i,
            args.deck,
            args.stake,
            args.beam_width,
            args.branch_factor,
            args.temperature,
            args.shop_temp,
            args.shop_dirichlet,
            args.min_ante,
            args.max_ante_stop,
            False,
            not args.no_tactical,
        )
        for i in range(args.benchmark)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_worker_run, tasks):
            results.append(res)
            status = f"WIN (A{res['ante']})" if res["won"] else f"loss A{res['ante']}"
            print(
                f"  seed={res['seed']} | {status:10s} | rounds={res['rounds']:2d} | "
                f"steps={res['steps']:3d} | jokers={res['jokers'][:5]}",
                flush=True,
            )

    dt = time.perf_counter() - t0
    wins = sum(r["won"] for r in results)
    quals = sum(r["qualified"] for r in results)
    antes = [r["ante"] for r in results]
    rounds = [r["rounds"] for r in results]
    ante_dist = Counter(antes)
    print(
        f"\n=== Beam Search Benchmark ({args.benchmark} seeds, W={args.beam_width}, "
        f"B={args.branch_factor}, T={args.temperature}, {dt:.1f}s) ==="
    )
    print(f"  Win rate (Ante 9+) : {wins}/{args.benchmark} ({100.0 * wins / args.benchmark:.1f}%)")
    if args.min_ante > 9:
        print(f"  Qualified (A>={args.min_ante:2d}) : {quals}/{args.benchmark} ({100.0 * quals / args.benchmark:.1f}%)")
    print(f"  Mean rounds beaten : {np.mean(rounds):.2f} (median {np.median(rounds):.1f}, max {np.max(rounds)})")
    print(f"  Mean ante reached  : {np.mean(antes):.2f} (max {np.max(antes)})")
    print(f"  Ante distribution  : {dict(sorted(ante_dist.items()))}")
    print(f"  Speed              : {args.benchmark / dt:.2f} seeds/sec")


def generate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    kept: list[dict[str, Any]] = []
    ante_counts: Counter[int] = Counter()
    collected_steps = 0
    attempted = 0
    next_seed = args.start_seed
    batch = max(args.workers * 4, 16)

    goal = f"{args.target_steps:,} steps" if args.target_steps > 0 else f"{args.generate} runs"
    print(
        f"Beam Search ExIt generation: {goal} (deck={args.deck}, min_ante={args.min_ante}, "
        f"stop_ante={args.max_ante_stop}, W={args.beam_width}, B={args.branch_factor}, "
        f"T={args.temperature}, workers={args.workers})",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        while (args.target_steps > 0 and collected_steps < args.target_steps) or (
            args.target_steps == 0 and len(kept) < args.generate
        ):
            tasks = [
                (
                    args.checkpoint,
                    next_seed + i,
                    args.deck,
                    args.stake,
                    args.beam_width,
                    args.branch_factor,
                    args.temperature,
                    args.shop_temp,
                    args.shop_dirichlet,
                    args.min_ante,
                    args.max_ante_stop,
                    True,
                    not args.no_tactical,
                )
                for i in range(batch)
            ]
            next_seed += batch
            futures = [ex.submit(_worker_run, t) for t in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                attempted += 1
                if res["qualified"]:
                    if (args.target_steps > 0 and collected_steps < args.target_steps) or (
                        args.target_steps == 0 and len(kept) < args.generate
                    ):
                        kept.append(res)
                        collected_steps += len(res["actions"])
                        ante_counts[res["ante"]] += 1

            elapsed = time.perf_counter() - t0
            rate = 100.0 * len(kept) / max(attempted, 1)
            eta_str = ""
            if args.target_steps > 0 and collected_steps > 0:
                eta = elapsed * max(0, args.target_steps - collected_steps) / collected_steps
                eta_str = f" | ETA {eta/60:.1f}m"
            elif args.generate > 0 and len(kept) > 0:
                eta = elapsed * max(0, args.generate - len(kept)) / len(kept)
                eta_str = f" | ETA {eta/60:.1f}m"
            print(
                f"  kept={len(kept):4d} | steps={collected_steps:7,d} | "
                f"attempted={attempted:5d} ({rate:5.1f}%) | elapsed={elapsed:.1f}s{eta_str}",
                flush=True,
            )

    total_steps = sum(len(w["actions"]) for w in kept)
    obs_keys = list(kept[0]["obs"][0].keys())
    packed: dict[str, np.ndarray] = {}

    for k in obs_keys:
        sample = kept[0]["obs"][0][k]
        arr = np.empty((total_steps, *sample.shape), dtype=sample.dtype)
        pos = 0
        for w in kept:
            for o in w["obs"]:
                arr[pos] = o[k]
                pos += 1
        packed[f"obs_{k}"] = arr

    cand_keys = ("cand_type", "cand_ent_tok", "cand_ent_role", "cand_card_bits", "cand_card_ctx", "cand_card_cnt")
    for k in cand_keys:
        dt_k = kept[0]["cands"][0][k].dtype
        arr = np.zeros((total_steps, MAX_ACTIONS), dtype=dt_k)
        pos = 0
        for w in kept:
            for c in w["cands"]:
                m = c[k].shape[0]
                arr[pos, :m] = c[k]
                pos += 1
        packed[k] = arr

    n_legal = np.empty((total_steps,), dtype=np.int16)
    actions = np.empty((total_steps,), dtype=np.int64)
    pos = 0
    for w in kept:
        for c, a in zip(w["cands"], w["actions"]):
            n_legal[pos] = int(c["n_legal"])
            actions[pos] = int(a)
            pos += 1
    packed["n_legal"] = n_legal
    packed["actions"] = actions
    packed["seeds"] = np.array([w["seed"] for w in kept], dtype=np.int64)
    packed["decks"] = np.array([w["deck"] for w in kept])
    packed["antes"] = np.array([w["ante"] for w in kept], dtype=np.int16)
    packed["aux_card_bits"] = np.concatenate([w["aux_card_bits"] for w in kept], axis=0)
    packed["aux_log_score"] = np.concatenate([w["aux_log_score"] for w in kept], axis=0)
    packed["aux_debuffed"] = np.concatenate([w["aux_debuffed"] for w in kept], axis=0)
    packed["aux_valid"] = np.concatenate([w["aux_valid"] for w in kept], axis=0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **packed)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    dt = time.perf_counter() - t0
    print(
        f"\nSaved {len(kept)} Beam Search trajectories ({total_steps:,} steps, "
        f"{total_steps/len(kept):.1f} steps/run) to {args.out} ({size_mb:.1f} MB) in {dt:.1f}s."
    )
    print("Max Ante dist:", dict(sorted(ante_counts.items())))


def main() -> None:
    p = argparse.ArgumentParser(description="Policy-Guided Beam Search for Balatro ExIt")
    p.add_argument("--checkpoint", type=str, default="checkpoints/balatro_sft_a10_ppo.pt")
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--beam-width", type=int, default=10)
    p.add_argument("--branch-factor", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--shop-temp", type=float, default=1.5, help="Higher temperature in Shop/Pack phases for build diversity")
    p.add_argument("--shop-dirichlet", type=float, default=0.25, help="Action-type balanced exploration noise in Shop/Pack phases")
    p.add_argument("--min-ante", type=int, default=9)
    p.add_argument("--max-ante-stop", type=int, default=9, help="Stop expanding a branch once it reaches this Ante")
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--generate", type=int, default=0)
    p.add_argument("--target-steps", type=int, default=0)
    p.add_argument("--out", type=str, default="data/exit_checkered_wins.npz")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start-seed", type=int, default=1000)
    p.add_argument("--no-tactical", action="store_true", help="Disable 1-ply visible preview_play tactical refinement")
    args = p.parse_args()

    if args.max_ante_stop < args.min_ante:
        args.max_ante_stop = args.min_ante

    if args.benchmark > 0:
        benchmark(args)
    if args.generate > 0 or args.target_steps > 0:
        generate(args)
    if args.benchmark == 0 and args.generate == 0 and args.target_steps == 0:
        args.benchmark = 10
        benchmark(args)


if __name__ == "__main__":
    main()
