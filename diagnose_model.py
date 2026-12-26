"""Comprehensive failure-mode diagnostic audit for any trained BalatroTransformer checkpoint.

Runs greedy evaluation over unseen seeds and breaks down:
- Failure Ante & Blind histogram + Boss Blind killer leaderboard
- Unspent dollars, Joker slots, and economy metrics at death
- Lethal-hand misses (when a guaranteed rolls='low' 1-shot existed in action_table)
- Held-card value discipline (Blue Seal / Gold / Steel preserved on lethal clears)
- Key Joker & synergy behavior (Blueprint, Brainstorm, Green Joker, Ride the Bus, Mail, Square, DNA, etc.)
- Compact autopsy of representative early, mid, and late-game losses.

Usage:
    uv run python diagnose_model.py \
        --checkpoint checkpoints/balatro_v45_wh_zenith3_s14_ppo_ema.pt \
        --episodes 100 --seed 1000
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
import torch

from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter

from eval_play import load_model
from model import (
    BossBlindCache,
    compute_cand_previews,
    encode_action_tables,
    enrich_obs_inplace,
    extract_rich_obs,
)
from train_ppo import make_reward


def diagnose(checkpoint_path: str, deck: str, stake: int, seed_start: int, episodes: int) -> None:
    device = torch.device("cpu")
    model, ckpt = load_model(checkpoint_path, device)
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[deck],
        stakes=[stake],
        reward_fn=make_reward(),
    )

    wins = 0
    fail_antes: Counter[int] = Counter()
    fail_blinds: Counter[str] = Counter()
    fail_bosses: Counter[str] = Counter()
    boss_seen: Counter[str] = Counter()
    boss_died: Counter[str] = Counter()

    loss_dollars: list[int] = []
    loss_jokers_n: list[int] = []
    loss_empty_jslots: list[int] = []
    loss_score_ratios: list[float] = []  # chips / blind.chips at death

    shop_exits = 0
    shop_exits_25plus = 0
    skips = 0
    blind_selects = 0

    # Combat & tactical discipline counters
    lethal_steps = 0
    lethal_cleared = 0
    lethal_played_nonlethal = 0
    lethal_nonplay = 0
    lethal_zero_debuffed = 0
    losses_with_missed_lethal_final_round = 0

    blue_seal_lethal_opp = 0
    blue_seal_lethal_kept = 0
    gold_lethal_opp = 0
    gold_lethal_kept = 0
    steel_lethal_opp = 0
    steel_lethal_kept = 0

    # Joker mechanics
    bp_runs = bp_wins = bp_rightmost_steps = bp_total_steps = 0
    bs_runs = bs_wins = bs_slot0_common_steps = bs_total_steps = 0
    rtb_plays = rtb_face_resets = 0
    green_steps = green_discards = 0
    square_plays = square_exact4 = 0
    dna_h1_opp = dna_h1_hit = 0
    trading_d1_opp = trading_d1_hit = 0
    sixth_h1_opp = sixth_h1_hit = 0

    # Action counters on wins vs losses
    act_win: Counter[str] = Counter()
    act_loss: Counter[str] = Counter()
    jokers_in_wins: Counter[str] = Counter()
    jokers_in_losses: Counter[str] = Counter()

    loss_records: list[dict] = []

    for ep in range(episodes):
        seed = seed_start + ep
        obs, _ = env.reset(seed=seed)
        bc = BossBlindCache()

        ep_acts: Counter[str] = Counter()
        ep_had_bp = False
        ep_had_bs = False
        missed_lethal_this_round = False
        last_round_id = -1
        last_blind_key = ""
        last_blind_chips = 0
        last_chips = 0
        last_hands_left = 0
        last_discards_left = 0
        shop_buys_before_death = 0
        rerolls_ep = 0
        sells_ep = 0
        swaps_ep = 0
        seen_boss_this_ante: set[tuple[int, str]] = set()

        while True:
            g = env.game
            raw_table = env._core.action_table()
            enrich_obs_inplace(obs, g, boss_cache=bc)
            batch_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
            if model.use_rich_obs:
                rich = extract_rich_obs(obs, g, boss_cache=bc)
                for rk, rv in rich.items():
                    batch_obs[rk] = np.expand_dims(rv, 0)

            cands = encode_action_tables([raw_table], batch_obs["shop_item"], batch_obs["entity_counts"])
            cand_prev = compute_cand_previews(g, raw_table)
            if model.use_dps_threat:
                batch_obs["threat"] = np.expand_dims(
                    bc.compute_threat_features(g, cand_preview=cand_prev), 0
                )

            with torch.no_grad():
                obs_t = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in batch_obs.items()}
                cands_t = {k: torch.as_tensor(v, device=device) for k, v in cands.items()}
                if model.use_cand_preview and cand_prev is not None:
                    cands_t["cand_preview"] = torch.as_tensor(cand_prev, dtype=torch.float32, device=device).unsqueeze(0)
                h, _ = model.encode_state(obs_t)
                logits = model.score_candidates(h, cands_t, obs_t)[0]
                act_idx = int(torch.argmax(logits).item())

            t_act, ent_act, cards_act = raw_table[act_idx]
            if t_act == ActionType.RerollBoss:
                bc.invalidate_boss()
            act_name = ActionType(t_act).name
            ep_acts[act_name] += 1

            # Track phase & economy stats
            if t_act == ActionType.NextRound:
                shop_exits += 1
                if g.dollars >= 25:
                    shop_exits_25plus += 1
            elif t_act in (ActionType.SelectBlind, ActionType.SkipBlind):
                blind_selects += 1
                if t_act == ActionType.SkipBlind:
                    skips += 1
            elif t_act == ActionType.Reroll:
                rerolls_ep += 1
            elif t_act == ActionType.SellJoker:
                sells_ep += 1
            elif t_act in (ActionType.SwapJokersLeft, ActionType.SwapJokersRight):
                swaps_ep += 1
            elif t_act in (ActionType.BuyCard, ActionType.OpenBooster, ActionType.RedeemVoucher):
                shop_buys_before_death += 1

            # Track Joker roster & positioning
            jkeys = [j.key for j in g.jokers]
            if "j_blueprint" in jkeys:
                ep_had_bp = True
                if cand_prev is not None:
                    bp_total_steps += 1
                    if jkeys[-1] == "j_blueprint":
                        bp_rightmost_steps += 1
            if "j_brainstorm" in jkeys:
                ep_had_bs = True
                if cand_prev is not None:
                    bs_total_steps += 1
                    if jkeys[0] in ("j_joker", "j_banner", "j_drunkard", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker", "j_ice_cream", "j_popcorn", "j_blue_joker", "j_brainstorm"):
                        bs_slot0_common_steps += 1

            # Combat diagnostics
            if cand_prev is not None:
                if g.round != last_round_id:
                    last_round_id = int(g.round)
                    missed_lethal_this_round = False
                bkey = str(g.blind.key)
                if bkey not in ("bl_small", "bl_big") and (int(g.ante), bkey) not in seen_boss_this_ante:
                    seen_boss_this_ante.add((int(g.ante), bkey))
                    boss_seen[bkey] += 1

                last_blind_key = bkey
                last_blind_chips = int(g.blind.chips)
                last_chips = int(g.chips)
                last_hands_left = int(g.hands_left)
                last_discards_left = int(g.discards_left)

                has_lethal = bool(np.any(cand_prev[:, 4] > 0.5))
                if has_lethal:
                    lethal_steps += 1
                    if t_act == ActionType.PlayHand and act_idx < 200:
                        if cand_prev[act_idx, 4] > 0.5:
                            lethal_cleared += 1
                            # Check held Blue Seal / Gold / Steel cards on lethal play!
                            played_set = set(cards_act or [])
                            for ci, card in enumerate(g.hand):
                                if card.seal == "Blue":
                                    blue_seal_lethal_opp += 1
                                    if ci not in played_set:
                                        blue_seal_lethal_kept += 1
                                if card.key == "m_gold":
                                    gold_lethal_opp += 1
                                    if ci not in played_set:
                                        gold_lethal_kept += 1
                                if card.key == "m_steel":
                                    steel_lethal_opp += 1
                                    if ci not in played_set:
                                        steel_lethal_kept += 1
                        else:
                            lethal_played_nonlethal += 1
                            missed_lethal_this_round = True
                            if cand_prev[act_idx, 5] > 0.5:
                                lethal_zero_debuffed += 1
                    else:
                        lethal_nonplay += 1
                        # Only flag missed lethal if we didn't merely swap jokers/hand or use consumable
                        if t_act == ActionType.Discard:
                            missed_lethal_this_round = True

                # Specific Joker discipline checks
                if "j_green_joker" in jkeys:
                    green_steps += 1
                    if t_act == ActionType.Discard:
                        green_discards += 1
                if "j_square" in jkeys and t_act == ActionType.PlayHand and cards_act:
                    square_plays += 1
                    if len(cards_act) == 4:
                        square_exact4 += 1
                if "j_ride_the_bus" in jkeys and t_act == ActionType.PlayHand and cards_act:
                    rtb_plays += 1
                    try:
                        sc_cards = g.scoring_cards(cards_act)
                        if any(c.rank in ("Jack", "Queen", "King") for c in sc_cards):
                            rtb_face_resets += 1
                    except Exception:
                        pass
                # First-hand checks (when chips==0)
                if g.chips == 0 and t_act == ActionType.PlayHand and cards_act:
                    if "j_dna" in jkeys:
                        dna_h1_opp += 1
                        if len(cards_act) == 1:
                            dna_h1_hit += 1
                    if "j_sixth_sense" in jkeys and any(c.rank == "6" for c in g.hand):
                        sixth_h1_opp += 1
                        if len(cards_act) == 1 and g.hand[cards_act[0]].rank == "6":
                            sixth_h1_hit += 1
                if "j_trading" in jkeys and g.discards_left >= 3 and t_act == ActionType.Discard and cards_act:
                    trading_d1_opp += 1
                    if len(cards_act) == 1:
                        trading_d1_hit += 1

            obs, _rew, term, trunc, info = env.step(act_idx)
            if term or trunc:
                won = bool(info.get("balatro/won", False))
                final_ante = int(info.get("balatro/ante_reached", env.game.ante))
                final_rounds = int(info.get("balatro/rounds_beaten", 0))
                final_jokers = [j.key for j in env.game.jokers]
                if ep_had_bp:
                    bp_runs += 1
                    if won:
                        bp_wins += 1
                if ep_had_bs:
                    bs_runs += 1
                    if won:
                        bs_wins += 1
                if won:
                    wins += 1
                    act_win.update(ep_acts)
                    jokers_in_wins.update(set(final_jokers))
                else:
                    act_loss.update(ep_acts)
                    jokers_in_losses.update(set(final_jokers))
                    fail_antes[final_ante] += 1
                    b_cat = "Small" if last_blind_key == "bl_small" else ("Big" if last_blind_key == "bl_big" else "Boss")
                    fail_blinds[b_cat] += 1
                    if b_cat == "Boss":
                        fail_bosses[last_blind_key] += 1
                        boss_died[last_blind_key] += 1
                    loss_dollars.append(int(env.game.dollars))
                    loss_jokers_n.append(len(final_jokers))
                    loss_empty_jslots.append(max(0, 5 - len(final_jokers)))
                    ratio = float(env.game.chips) / max(1.0, float(last_blind_chips))
                    loss_score_ratios.append(min(ratio, 1.0))
                    if missed_lethal_this_round:
                        losses_with_missed_lethal_final_round += 1

                    hl = env.game.hand_levels
                    top_lvls = sorted(
                        [(k, int(v.level) if hasattr(v, "level") else int(v)) for k, v in hl.items()]
                        if isinstance(hl, dict)
                        else [],
                        key=lambda x: -x[1],
                    )[:3]
                    loss_records.append(
                        {
                            "seed": seed,
                            "ante": final_ante,
                            "rounds": final_rounds,
                            "blind": last_blind_key,
                            "chips": int(env.game.chips),
                            "target": last_blind_chips,
                            "ratio": ratio,
                            "dollars": int(env.game.dollars),
                            "jokers": final_jokers,
                            "missed_lethal": missed_lethal_this_round,
                            "rerolls": rerolls_ep,
                            "sells": sells_ep,
                            "swaps": swaps_ep,
                            "top_lvls": top_lvls,
                        }
                    )
                break

    n_loss = episodes - wins
    print(f"=== Diagnostic Audit: {checkpoint_path} ({episodes} unseen {deck} S{stake} seeds) ===")
    print(f"Win rate: {wins}/{episodes} ({100*wins/episodes:.1f}%) | Losses: {n_loss}")

    print("\n1. Failure Timing & Blinds:")
    print("  By Ante  :", dict(sorted(fail_antes.items())))
    print("  By Blind :", dict(fail_blinds))
    print("  Top Killer Bosses (died / seen):")
    for bk, cnt in fail_bosses.most_common(12):
        s_cnt = boss_seen.get(bk, cnt)
        print(f"    {bk:20s}: {cnt:2d} deaths / {s_cnt:2d} seen ({100*cnt/max(s_cnt,1):5.1f}% lethal)")

    print("\n2. State at Death (Losses Only):")
    print(f"  Mean unspent $ at death : ${np.mean(loss_dollars):.1f} (median ${np.median(loss_dollars):.1f}, max ${np.max(loss_dollars)}, >=$15: {sum(d>=15 for d in loss_dollars)}/{n_loss}, >=$25: {sum(d>=25 for d in loss_dollars)}/{n_loss})")
    print(f"  Mean Jokers at death    : {np.mean(loss_jokers_n):.2f} (died with <5 jokers: {sum(j<5 for j in loss_jokers_n)}/{n_loss})")
    print(f"  Score / Target at death : mean {100*np.mean(loss_score_ratios):.1f}% (close >75%: {sum(r>=0.75 for r in loss_score_ratios)}/{n_loss}, blowout <35%: {sum(r<0.35 for r in loss_score_ratios)}/{n_loss})")
    print(f"  Shop exits with $25+    : {shop_exits_25plus}/{shop_exits} ({100*shop_exits_25plus/max(shop_exits,1):.1f}%)")
    print(f"  Blind skip rate         : {skips}/{blind_selects} ({100*skips/max(blind_selects,1):.2f}%)")

    print("\n3. Combat, Lethal & Held-Card Discipline:")
    print(f"  Guaranteed lethal avail : {lethal_steps} steps -> cleared {lethal_cleared} ({100*lethal_cleared/max(lethal_steps,1):.1f}%), played non-lethal {lethal_played_nonlethal} ({100*lethal_played_nonlethal/max(lethal_steps,1):.1f}%, debuffed/0={lethal_zero_debuffed}), non-PlayHand {lethal_nonplay} ({100*lethal_nonplay/max(lethal_steps,1):.1f}%)")
    print(f"  Losses after missed lethal in final round: {losses_with_missed_lethal_final_round}/{n_loss}")
    print(f"  Blue Seal kept on lethal: {blue_seal_lethal_kept}/{blue_seal_lethal_opp} ({100*blue_seal_lethal_kept/max(blue_seal_lethal_opp,1):.1f}%)")
    print(f"  Gold Card kept on lethal: {gold_lethal_kept}/{gold_lethal_opp} ({100*gold_lethal_kept/max(gold_lethal_opp,1):.1f}%)")
    print(f"  Steel Card kept lethal  : {steel_lethal_kept}/{steel_lethal_opp} ({100*steel_lethal_kept/max(steel_lethal_opp,1):.1f}%)")

    print("\n4. Joker Synergy & Mechanic Discipline:")
    print(f"  Blueprint : {bp_wins}/{bp_runs} wins | wasted rightmost {bp_rightmost_steps}/{bp_total_steps} ({100*bp_rightmost_steps/max(bp_total_steps,1):.1f}%)")
    print(f"  Brainstorm: {bs_wins}/{bs_runs} wins | flat common slot0 {bs_slot0_common_steps}/{bs_total_steps} ({100*bs_slot0_common_steps/max(bs_total_steps,1):.1f}%)")
    print(f"  Green Joker discards    : {green_discards}/{green_steps} ({100*green_discards/max(green_steps,1):.1f}%)")
    print(f"  Ride the Bus face resets: {rtb_face_resets}/{rtb_plays} ({100*rtb_face_resets/max(rtb_plays,1):.1f}%)")
    print(f"  Square Joker exact 4    : {square_exact4}/{square_plays} ({100*square_exact4/max(square_plays,1):.1f}%)")
    print(f"  DNA H1 1-card           : {dna_h1_hit}/{dna_h1_opp}")
    print(f"  Trading Card D1 1-card  : {trading_d1_hit}/{trading_d1_opp}")
    print(f"  Sixth Sense H1 solo 6   : {sixth_h1_hit}/{sixth_h1_opp}")

    print("\n5. Per-Run Action Rates (Wins vs Losses):")
    for a in ("PlayHand", "Discard", "Reroll", "BuyCard", "SellJoker", "OpenBooster", "PickPackCard", "UseConsumable", "RedeemVoucher", "SwapJokersLeft", "SwapJokersRight"):
        w_rate = act_win[a] / max(wins, 1)
        l_rate = act_loss[a] / max(n_loss, 1)
        print(f"  {a:16s}: win={w_rate:5.1f}/run | loss={l_rate:5.1f}/run")

    print("\n6. All 38 Loss Autopsies (Sorted by Ante):")
    for rec in sorted(loss_records, key=lambda r: (r["ante"], r["rounds"])):
        ml = " [MISSED-LETHAL!]" if rec["missed_lethal"] else ""
        print(
            f"  seed={rec['seed']} A{rec['ante']} r{rec['rounds']:2d} {rec['blind']:16s} "
            f"{rec['chips']:7,d}/{rec['target']:7,d} ({100*rec['ratio']:4.0f}%) "
            f"${rec['dollars']:2d} rer={rec['rerolls']:2d} sell={rec['sells']:2d} swap={rec['swaps']:2d} "
            f"J={rec['jokers']}{ml}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/balatro_v45_wh_zenith3_s14_ppo_ema.pt")
    p.add_argument("--deck", type=str, default="b_checkered")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    diagnose(args.checkpoint, args.deck, args.stake, args.seed, args.episodes)


if __name__ == "__main__":
    main()
