"""Convert Jackdaw Arena tape archives (`tapes-*.jsonl.gz`) into SFT `.npz` datasets.

Replays verified winning runs from `TylerFlar/jackdaw-arena-archive` deterministically via
`env._core.reset(..., seed)` and `env._core.step_factored(...)`, verifies `final_state_hash`,
and records full observations (enriched with Pack IDs + Boss Blind IDs), candidate action
tables, exact action indices, and 8x contrastive `preview_play` auxiliary score/debuff labels.

Usage:
    # Convert all 490 Checkered White Stake wins from zenith-3 (98.0% win-rate agent!)
    uv run python convert_arena_tapes.py \
        --input data/arena/tapes-zenith-3.jsonl.gz \
        --deck b_checkered --stakes 1 \
        --out data/arena_zenith3_checkered_s1.npz
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter
from jackdaw.env.rust_gym import MAX_ACTIONS, gym_obs

from model import (
    AUX_PLAY_SAMPLES,
    BossBlindCache,
    D_CAND_PREVIEW,
    MAX_PLAY_PREVIEW,
    compute_cand_previews,
    encode_action_tables,
    enrich_obs_inplace,
    extract_rich_obs,
    sample_aux_play_targets,
)
from train_ppo import make_reward


def _norm_raw(raw: tuple[int, int | None, list[int] | None]) -> tuple[int, int | None, tuple[int, ...] | None]:
    t, ent, cards = raw
    return (int(t), int(ent) if ent is not None else None, tuple(int(c) for c in cards) if cards else None)


def _replay_tape(
    tape_dict: dict[str, Any], with_preview: bool = False, with_rich_obs: bool = False
) -> dict[str, Any] | None:
    back = str(tape_dict["back"])
    stake = int(tape_dict["stake"])
    seed_str = str(tape_dict["seed"])
    rng_seed = tape_dict.get("rng_seed")
    indices = tape_dict["indices"]
    expected_hash = tape_dict.get("final_state_hash", "")
    end_on_win = bool(tape_dict.get("end_on_win", True))

    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[back],
        stakes=[stake],
        reward_fn=make_reward(),
        end_on_win=end_on_win,
        max_free_moves=int(tape_dict.get("max_free_moves") or 10),
    )
    env.reset(seed=0)
    data, _n = env._core.reset(
        back, stake, seed_str, None, int(rng_seed) if rng_seed is not None else None
    )
    obs = gym_obs(data)

    step_obs: list[dict[str, np.ndarray]] = []
    step_cands: list[dict[str, np.ndarray]] = []
    step_actions: list[int] = []
    step_aux_bits: list[np.ndarray] = []
    step_aux_score: list[np.ndarray] = []
    step_aux_deb: list[np.ndarray] = []
    step_aux_valid: list[np.ndarray] = []
    step_previews: list[np.ndarray | None] = []
    action_type_counts: Counter[str] = Counter()

    boss_cache = BossBlindCache()
    aux_rng = np.random.default_rng(abs(hash(seed_str)) % (2**32 - 1))

    for act in indices:
        t_req = int(act["action_type"])
        ent_req = int(act["entity_target"]) if act["entity_target"] is not None else None
        cards_req = [int(c) for c in act["card_target"]] if act["card_target"] is not None else None
        target_norm = (t_req, ent_req, tuple(cards_req) if cards_req else None)

        enrich_obs_inplace(obs, env.game, boss_cache=boss_cache)
        raw_table = env._core.action_table()

        act_idx = -1
        for k, raw in enumerate(raw_table):
            if _norm_raw(raw) == target_norm:
                act_idx = k
                break

        if act_idx < 0:
            # Legal combo omitted by 200-combo random subsample: inject into candidate table for SFT
            replace_idx = -1
            for k in range(len(raw_table) - 1, -1, -1):
                if int(raw_table[k][0]) == t_req:
                    replace_idx = k
                    break
            if replace_idx < 0:
                if len(raw_table) < MAX_ACTIONS:
                    raw_table = list(raw_table)
                    raw_table.append((t_req, ent_req, cards_req))
                    act_idx = len(raw_table) - 1
                else:
                    return None
            else:
                raw_table = list(raw_table)
                raw_table[replace_idx] = (t_req, ent_req, cards_req)
                act_idx = replace_idx

        b_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        cands = encode_action_tables([raw_table], b_obs["shop_item"], b_obs["entity_counts"])
        ab, asc, adeb, aval = sample_aux_play_targets(
            env.game, raw_table, act_idx, aux_rng, AUX_PLAY_SAMPLES
        )
        if with_preview:
            step_previews.append(compute_cand_previews(env.game, raw_table))

        o_rec = {k: v.copy() for k, v in obs.items()}
        if with_rich_obs:
            o_rec.update(extract_rich_obs(obs, env.game, boss_cache=boss_cache))
        step_obs.append(o_rec)
        step_cands.append({k: v[0] for k, v in cands.items()})
        step_actions.append(act_idx)
        step_aux_bits.append(ab)
        step_aux_score.append(asc)
        step_aux_deb.append(adeb)
        step_aux_valid.append(aval)
        action_type_counts[ActionType(t_req).name] += 1

        try:
            data, _rew, term, trunc, _n, _ep, _np, _ref = env._core.step_factored(
                t_req, ent_req, cards_req
            )
            obs = gym_obs(data)
        except Exception:
            return None
        if term or trunc:
            break

    if expected_hash and env.game.state_hash() != expected_hash:
        return None

    return {
        "seed": seed_str,
        "deck": back,
        "stake": stake,
        "ante": int(env.game.ante),
        "won": bool(env.game.won),
        "obs": step_obs,
        "cands": step_cands,
        "actions": step_actions,
        "aux_card_bits": np.stack(step_aux_bits, axis=0),
        "aux_log_score": np.stack(step_aux_score, axis=0),
        "aux_debuffed": np.stack(step_aux_deb, axis=0),
        "aux_valid": np.stack(step_aux_valid, axis=0),
        "previews": step_previews if with_preview else None,
        "action_types": action_type_counts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Jackdaw Arena JSONL.GZ tapes into SFT .npz")
    p.add_argument("--input", type=str, default="data/arena/tapes-zenith-3.jsonl.gz")
    p.add_argument("--deck", type=str, default="b_checkered", help="Deck key or 'all'")
    p.add_argument("--stakes", type=str, default="1", help="Comma-separated stakes, e.g. '1' or '1,2,3,4,5,6,7,8'")
    p.add_argument("--max-runs", type=int, default=0, help="Optional cap on number of matching runs (0 = all)")
    p.add_argument("--include-losses", action="store_true")
    p.add_argument("--with-preview", action="store_true", help="Record sparse v4.3 PlayHand preview_play features")
    p.add_argument("--with-rich-obs", action="store_true", help="Record v4.4 rich human-visible obs (Skip Tags, Fool, deck, 8x19 Jokers, ent_econ)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=str, default="data/arena_zenith3_checkered_s1.npz")
    args = p.parse_args()

    allowed_stakes = {int(x.strip()) for x in args.stakes.split(",") if x.strip()}
    t0 = time.perf_counter()

    selected: list[dict[str, Any]] = []
    with gzip.open(args.input, "rt") as f:
        for line in f:
            d = json.loads(line)
            if args.deck.lower() != "all" and d.get("back") != args.deck:
                continue
            if int(d.get("stake", 0)) not in allowed_stakes:
                continue
            if not args.include_losses and d.get("end_reason") != "won":
                continue
            selected.append(d)
            if args.max_runs > 0 and len(selected) >= args.max_runs:
                break

    print(
        f"Filtered {len(selected):,} tapes from {args.input} "
        f"(deck={args.deck}, stakes={sorted(allowed_stakes)}) in {time.perf_counter()-t0:.1f}s. Replaying...",
        flush=True,
    )

    kept: list[dict[str, Any]] = []
    failed = 0
    total_act_types: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_replay_tape, td, args.with_preview, args.with_rich_obs) for td in selected]
        for idx, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res is None:
                failed += 1
            else:
                kept.append(res)
                total_act_types.update(res["action_types"])
            if idx % 100 == 0 or idx == len(selected):
                tot_s = sum(len(w["actions"]) for w in kept)
                print(
                    f"  replayed={idx:4d}/{len(selected)} | verified={len(kept):4d} "
                    f"(failed={failed}) | steps={tot_s:8,d} | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if not kept:
        raise RuntimeError("No tapes verified cleanly!")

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
    packed["seeds"] = np.array([w["seed"] for w in kept])
    packed["decks"] = np.array([w["deck"] for w in kept])
    packed["stakes"] = np.array([w["stake"] for w in kept], dtype=np.int8)
    packed["antes"] = np.array([w["ante"] for w in kept], dtype=np.int16)
    packed["aux_card_bits"] = np.concatenate([w["aux_card_bits"] for w in kept], axis=0)
    packed["aux_log_score"] = np.concatenate([w["aux_log_score"] for w in kept], axis=0)
    packed["aux_debuffed"] = np.concatenate([w["aux_debuffed"] for w in kept], axis=0)
    packed["aux_valid"] = np.concatenate([w["aux_valid"] for w in kept], axis=0)

    if args.with_preview:
        n_prev = sum(1 for w in kept for pr in w["previews"] if pr is not None)
        prev_data = np.empty((n_prev, MAX_PLAY_PREVIEW, D_CAND_PREVIEW), dtype=np.float16)
        prev_row = np.full((total_steps,), -1, dtype=np.int32)
        p_idx = 0
        s_idx = 0
        for w in kept:
            for pr in w["previews"]:
                if pr is not None:
                    prev_data[p_idx] = pr
                    prev_row[s_idx] = p_idx
                    p_idx += 1
                s_idx += 1
        packed["preview_data"] = prev_data
        packed["preview_row"] = prev_row
        print(f"Packed sparse previews: {n_prev:,}/{total_steps:,} steps ({prev_data.nbytes / 1e6:.1f} MB raw)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **packed)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    dt = time.perf_counter() - t0
    print(
        f"\nSaved {len(kept):,} verified runs ({total_steps:,} steps, "
        f"{total_steps/len(kept):.1f} steps/run) to {args.out} ({size_mb:.1f} MB) in {dt:.1f}s."
    )
    print("Top action types:", dict(total_act_types.most_common(12)))


if __name__ == "__main__":
    main()
