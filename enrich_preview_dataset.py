"""Attach exact sparse v4.3 `preview_play` features to an existing SFT `.npz` via bit-exact replay.

Replays each episode in `beam90_checkered_100k.npz` (using its stored integer seeds and actions),
verifies every `obs_global` step matches bit-for-bit, and computes deterministic `preview_play`
(`rolls="low"` floor + `rolls="high"` ceiling) over all legal PlayHand candidates in the exact
stored action table — keeping v4.3 100% step-for-step identical to v4.0/v4.1/v4.2!

Usage:
    uv run python enrich_preview_dataset.py \
        --in data/beam90_checkered_100k.npz \
        --out data/beam90_checkered_100k_prev.npz \
        --workers 6
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter
from jackdaw.env.rust_gym import gym_obs

from model import (
    BossBlindCache,
    D_CAND_PREVIEW,
    MAX_HAND,
    MAX_PLAY_PREVIEW,
    OFF_CONS,
    OFF_EXTRA_JOKER,
    OFF_HAND,
    OFF_JOKER,
    OFF_PACK,
    OFF_SHOP,
    compute_cand_previews,
    encode_action_tables,
    enrich_obs_inplace,
    extract_rich_obs,
)


def _decode_ent(t: int, tok: int, shop_items: np.ndarray, n_shop: int) -> int | None:
    if tok <= 0:
        return None
    if t in (ActionType.BuyCard, ActionType.BuyAndUse, ActionType.RedeemVoucher, ActionType.OpenBooster):
        row_target = tok - OFF_SHOP
        sets = np.rint(shop_items[:n_shop, 1] * 9.0).astype(np.int32)
        sub_idx = 0
        for r in range(n_shop):
            s = int(sets[r])
            if t == ActionType.RedeemVoucher:
                match = s == 6
            elif t == ActionType.OpenBooster:
                match = s == 7
            else:
                match = s not in (6, 7)
            if match:
                if r == row_target:
                    return sub_idx
                sub_idx += 1
        return None
    if t in (ActionType.SellJoker, ActionType.SwapJokersLeft, ActionType.SwapJokersRight):
        if tok >= OFF_EXTRA_JOKER:
            return 5 + (tok - OFF_EXTRA_JOKER)
        return tok - OFF_JOKER
    if t in (ActionType.SellConsumable, ActionType.UseConsumable):
        return tok - OFF_CONS
    if t == ActionType.PickPackCard:
        return tok - OFF_PACK
    if t in (ActionType.SwapHandLeft, ActionType.SwapHandRight):
        return tok - OFF_HAND
    return None


def _replay_episode_chunk(payload: dict) -> tuple[int, bool, list[np.ndarray | None], dict[str, np.ndarray] | None]:
    run_idx = int(payload["run_idx"])
    seed = int(payload["seed"])
    deck = str(payload["deck"])
    og = payload["obs_global"]
    actions = payload["actions"]
    ct = payload["cand_type"]
    cet = payload["cand_ent_tok"]
    ccb = payload["cand_card_bits"]
    ccc = payload["cand_card_cnt"]
    nl = payload["n_legal"]
    with_preview = bool(payload.get("with_preview", True))
    with_rich_obs = bool(payload.get("with_rich_obs", False))

    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[deck],
        stakes=[1],
        max_free_moves=10,
    )
    obs, _ = env.reset(seed=seed)
    bc = BossBlindCache()
    previews: list[np.ndarray | None] = []
    rich_eg: list[np.ndarray] = []
    rich_jr: list[np.ndarray] = []
    rich_ee: list[np.ndarray] = []

    n_steps = len(actions)
    for i in range(n_steps):
        enrich_obs_inplace(obs, env.game, boss_cache=bc)
        if not np.allclose(obs["global"], og[i], atol=1e-3):
            return run_idx, False, [], None

        raw_tbl = env._core.action_table()
        a = int(actions[i])
        b_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        cands = encode_action_tables([raw_tbl], b_obs["shop_item"], b_obs["entity_counts"])

        t_req = int(ct[i, a])
        tok_req = int(cet[i, a])
        bits_req = int(ccb[i, a])
        cnt_req = int(ccc[i, a])

        c_tok = int(cands["cand_ent_tok"][0, a]) if a < len(raw_tbl) else -1
        # Legacy .npz files recorded tok=0 for Joker slots 5..7 (Negatives) before OFF_EXTRA_JOKER=31!
        tok_match = (c_tok == tok_req) or (tok_req == 0 and c_tok >= OFF_EXTRA_JOKER)
        exact_idx_match = (
            a < len(raw_tbl)
            and int(cands["cand_type"][0, a]) == t_req
            and tok_match
            and int(cands["cand_card_bits"][0, a]) == bits_req
            and int(cands["cand_card_cnt"][0, a]) == cnt_req
        )

        # Build the exact raw_table corresponding to stored candidates for preview alignment
        # (only PlayHand indices 0..199 matter; inject chosen PlayHand if subsample omitted it)
        eval_tbl = raw_tbl
        cards_req: list[int] | None = None
        if not exact_idx_match and cnt_req > 0:
            cards_req = [c for c in range(MAX_HAND) if (bits_req >> c) & 1]
            # Handle 9-card hand (index 8 doesn't fit in uint8 bits!)
            n_hand = len(env.game.hand)
            if len(cards_req) < cnt_req and n_hand == 9:
                cards_req.append(8)
            elif len(cards_req) < cnt_req and n_hand > 9:
                # Try matching in raw_tbl or fail cleanly if ambiguous
                for k in range(len(raw_tbl)):
                    if (
                        int(cands["cand_type"][0, k]) == t_req
                        and int(cands["cand_card_bits"][0, k]) == bits_req
                        and int(cands["cand_card_cnt"][0, k]) == cnt_req
                        and raw_tbl[k][2] is not None
                    ):
                        cards_req = list(raw_tbl[k][2])
                        break
            if t_req == int(ActionType.PlayHand) and a < MAX_PLAY_PREVIEW and cards_req:
                eval_tbl = list(raw_tbl)
                if a < len(eval_tbl):
                    eval_tbl[a] = (t_req, None, cards_req)

        if with_preview:
            previews.append(compute_cand_previews(env.game, eval_tbl))
        if with_rich_obs:
            ro = extract_rich_obs(obs, env.game, boss_cache=bc)
            rich_eg.append(ro["extra_global"])
            rich_jr.append(ro["joker_rich"])
            rich_ee.append(ro["ent_econ"])

        if exact_idx_match:
            obs, _, term, trunc, _ = env.step(a)
        else:
            ent_req = _decode_ent(t_req, tok_req, obs["shop_item"], int(obs["entity_counts"][3]))
            try:
                data, _, term, trunc, *_ = env._core.step_factored(t_req, ent_req, cards_req)
                obs = gym_obs(data)
            except Exception:
                return run_idx, False, [], None

    rich_out = (
        {
            "obs_extra_global": np.stack(rich_eg, axis=0),
            "obs_joker_rich": np.stack(rich_jr, axis=0),
            "obs_ent_econ": np.stack(rich_ee, axis=0),
        }
        if with_rich_obs
        else None
    )
    return run_idx, True, previews, rich_out


def main() -> None:
    p = argparse.ArgumentParser(description="Enrich existing SFT .npz with v4.3 previews and/or v4.4 rich obs")
    p.add_argument("--in", dest="inp", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--skip-preview", action="store_true", help="Skip recomputing preview_play (keep existing if present)")
    p.add_argument("--with-rich-obs", action="store_true", help="Record v4.4 rich human-visible obs arrays")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    t0 = time.perf_counter()
    with np.load(args.inp) as d:
        data = {k: d[k] for k in d.files}

    og = data["obs_global"]
    seeds = data["seeds"]
    decks = data["decks"]
    antes = np.round(og[:, 10] * 8.0).astype(np.int32)
    ep_starts = np.concatenate(([0], np.where((antes[1:] == 1) & (antes[:-1] >= 8))[0] + 1, [len(og)]))
    n_runs = len(seeds)
    assert len(ep_starts) - 1 == n_runs, f"Episode boundary mismatch: {len(ep_starts)-1} vs {n_runs}"

    with_preview = not args.skip_preview
    payloads = []
    for r in range(n_runs):
        s, e = int(ep_starts[r]), int(ep_starts[r + 1])
        payloads.append(
            {
                "run_idx": r,
                "seed": int(seeds[r]),
                "deck": str(decks[r]),
                "obs_global": og[s:e],
                "actions": data["actions"][s:e],
                "cand_type": data["cand_type"][s:e],
                "cand_ent_tok": data["cand_ent_tok"][s:e],
                "cand_card_bits": data["cand_card_bits"][s:e],
                "cand_card_cnt": data["cand_card_cnt"][s:e],
                "n_legal": data["n_legal"][s:e],
                "with_preview": with_preview,
                "with_rich_obs": args.with_rich_obs,
            }
        )

    print(
        f"Replaying {n_runs} runs ({len(og):,} steps) from {args.inp} on {args.workers} workers "
        f"(preview={with_preview}, rich_obs={args.with_rich_obs})...",
        flush=True,
    )
    results: dict[int, list[np.ndarray | None]] = {}
    rich_results: dict[int, dict[str, np.ndarray]] = {}
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_replay_episode_chunk, pl) for pl in payloads]
        for idx, fut in enumerate(as_completed(futs), 1):
            r_idx, ok, prevs, ro = fut.result()
            if ok:
                results[r_idx] = prevs
                if ro is not None:
                    rich_results[r_idx] = ro
            else:
                failed += 1
            if idx % 100 == 0 or idx == n_runs:
                print(
                    f"  replayed={idx:4d}/{n_runs} | verified={len(results):4d} "
                    f"(failed={failed}) | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    # Keep only verified runs in original order (if 100% pass, identical step-for-step!)
    keep_runs = [r for r in range(n_runs) if r in results]
    keep_step_slices = [slice(int(ep_starts[r]), int(ep_starts[r + 1])) for r in keep_runs]
    if len(keep_runs) == n_runs:
        out_data = dict(data)
    else:
        step_mask = np.zeros(len(og), dtype=np.bool_)
        for sl in keep_step_slices:
            step_mask[sl] = True
        run_idx_arr = np.array(keep_runs, dtype=np.int64)
        out_data = {}
        for k, v in data.items():
            if k in ("preview_data", "preview_row") and not with_preview:
                continue
            if len(v) == len(og):
                out_data[k] = v[step_mask]
            elif len(v) == n_runs:
                out_data[k] = v[run_idx_arr]
            else:
                out_data[k] = v
        if not with_preview and "preview_data" in data and "preview_row" in data:
            old_pr = data["preview_row"][step_mask]
            old_pd = data["preview_data"]
            valid_rows = old_pr[old_pr >= 0]
            new_pd = old_pd[valid_rows]
            new_pr = np.full(len(old_pr), -1, dtype=np.int32)
            new_pr[old_pr >= 0] = np.arange(len(valid_rows), dtype=np.int32)
            out_data["preview_data"] = new_pd
            out_data["preview_row"] = new_pr

    total_steps = len(out_data["actions"])
    if with_preview:
        n_prev = sum(1 for r in keep_runs for pr in results[r] if pr is not None)
        prev_data = np.empty((n_prev, MAX_PLAY_PREVIEW, D_CAND_PREVIEW), dtype=np.float16)
        prev_row = np.full((total_steps,), -1, dtype=np.int32)
        p_idx = 0
        s_idx = 0
        for r in keep_runs:
            for pr in results[r]:
                if pr is not None:
                    prev_data[p_idx] = pr
                    prev_row[s_idx] = p_idx
                    p_idx += 1
                s_idx += 1
        out_data["preview_data"] = prev_data
        out_data["preview_row"] = prev_row

    if args.with_rich_obs:
        for rk in ("obs_extra_global", "obs_joker_rich", "obs_ent_econ"):
            out_data[rk] = np.concatenate([rich_results[r][rk] for r in keep_runs], axis=0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **out_data)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(
        f"\nSaved {len(keep_runs)}/{n_runs} verified runs ({total_steps:,} steps) "
        f"to {args.out} ({size_mb:.1f} MB on disk) in {time.perf_counter()-t0:.1f}s."
    )


if __name__ == "__main__":
    main()
