"""High-win-rate Checkered Deck (White Stake) Lookahead Teacher & SFT Trajectory Generator.

Uses `Game.preview_play()` (exact Rust scoring) plus Checkered-Deck Flush strategy:
- Exact best-hand selection over the legal `PlayHand` entries in Jackdaw's action table
- Suit-aware & Boss-debuff-aware discarding toward 5-card Flushes / Straight Flushes
- $25 interest-floor economy management (spending freely early, protecting $25 mid-game)
- Tiered Joker evaluation with `SellJoker` upgrading (replacing weak commons with xMult/scaling)
- Automatic Joker reordering (+Chips/+Mult left, xMult right, Blueprint/Brainstorm alignment)
- Smart Celestial/Buffoon/Arcana/Spectral booster pack selection (prioritizing Jupiter!)

Every action is chosen directly as an index into `env._core.action_table()` so recorded
winning trajectories map 1-to-1 to `BalatroTransformer`'s SFT Cross-Entropy objective.

Usage:
    # Benchmark win rate on 50 unseen seeds
    uv run python teacher.py --benchmark 50

    # Generate 200 winning Ante 9 trajectories in parallel and save for SFT
    uv run python teacher.py --generate 200 --out data/sft_checkered_wins.npz
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

from jackdaw.core import CardView, Game
from jackdaw.engine.actions import GamePhase
from jackdaw.engine.data import load
from jackdaw.env import ActionType, BalatroGymnasiumEnv, DirectAdapter
from jackdaw.env.rust_gym import MAX_ACTIONS

from model import (
    AUX_PLAY_SAMPLES,
    BossBlindCache,
    encode_action_tables,
    enrich_obs_inplace,
    sample_aux_play_targets,
)
from train_ppo import make_reward

_CENTERS = load("centers")

# All 15 standard playable Balatro decks (excluding b_challenge which requires a challenge id)
ALL_DECKS: tuple[str, ...] = (
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
)

# Map Balatro poker hand type -> Planet center key
HAND_TO_PLANET: dict[str, str] = {
    "High Card": "c_pluto",
    "Pair": "c_mercury",
    "Two Pair": "c_uranus",
    "Three of a Kind": "c_venus",
    "Straight": "c_saturn",
    "Flush": "c_jupiter",
    "Full House": "c_earth",
    "Four of a Kind": "c_mars",
    "Straight Flush": "c_neptune",
    "Five of a Kind": "c_planet_x",
    "Flush House": "c_ceres",
    "Flush Five": "c_eris",
}

# Pure high-Chips jokers (especially dominant on Plasma Deck!)
CHIPS_JOKERS: set[str] = {
    "j_stuntman",
    "j_arrowhead",
    "j_bull",
    "j_blue_joker",
    "j_castle",
    "j_runner",
    "j_square",
    "j_wee",
    "j_banner",
    "j_ice_cream",
    "j_crafty",
    "j_sly",
    "j_wily",
    "j_clever",
    "j_devious",
    "j_scary_face",
    "j_odd_todd",
    "j_hiker",
    "j_stone",
}

# ---------------------------------------------------------------------------
# Checkered Deck (Flush-focused) Joker, Voucher, Planet, Tarot & Spectral tables
# ---------------------------------------------------------------------------

# Jokers that multiply Mult (ordered to the RIGHT of flat +Mult jokers)
XMULT_JOKERS: set[str] = {
    "j_blueprint",
    "j_brainstorm",
    "j_tribe",
    "j_bloodstone",
    "j_card_sharp",
    "j_cavendish",
    "j_hologram",
    "j_constellation",
    "j_drivers_license",
    "j_blackboard",
    "j_ramen",
    "j_acrobat",
    "j_baseball",
    "j_steel_joker",
    "j_campfire",
    "j_lucky_cat",
    "j_glass",
    "j_vampire",
    "j_throwback",
    "j_ancient",
    "j_photograph",
    "j_stencil",
    "j_obelisk",
    "j_idol",
    "j_loyalty_card",
    "j_seeing_double",
    "j_duo",
    "j_trio",
    "j_family",
    "j_order",
    "j_triboulet",
    "j_yorick",
    "j_canio",
    "j_hit_the_road",
    "j_madness",
}

# Checkered Deck base Joker ratings (0..100)
JOKER_TIER: dict[str, int] = {
    # S+ Tier: run-winning multipliers & copiers
    "j_blueprint": 100,
    "j_brainstorm": 99,
    "j_triboulet": 100,
    "j_yorick": 98,
    "j_perkeo": 95,
    "j_canio": 92,
    "j_tribe": 96,            # X2 on Flush!
    "j_bloodstone": 96,       # 1 in 2 for X1.5 per Heart!
    "j_cavendish": 95,        # X3 Mult!
    "j_card_sharp": 94,       # X3 Mult on repeat Flush!
    "j_constellation": 93,    # +0.1 XMult per Planet!
    "j_hologram": 92,         # +0.25 XMult per card added
    "j_blackboard": 91,       # X3 Mult when held cards are all Spades!
    "j_drivers_license": 88,
    "j_baseball": 86,
    "j_acrobat": 85,
    "j_ramen": 85,
    "j_lucky_cat": 84,
    "j_glass": 83,
    "j_steel_joker": 83,
    "j_campfire": 82,
    "j_vampire": 80,
    "j_photograph": 84,
    "j_hanging_chad": 86,     # Crazy with Photograph / Bloodstone / Arrowhead / Lusty!
    "j_sock_and_buskin": 85,
    "j_dusk": 82,
    "j_oops": 84,             # Doubles Bloodstone (guaranteed X1.5 per Heart!) & Lucky!
    # A Tier: Checkered Deck Flush & scaling powerhouses
    "j_arrowhead": 88,        # +50 chips per Spade!
    "j_lusty_joker": 76,      # +3 mult per Heart (+15 mult/Flush)
    "j_wrathful_joker": 76,   # +3 mult per Spade (+15 mult/Flush)
    "j_droll": 72,            # +10 mult Flush
    "j_crafty": 72,           # +80 chips Flush
    "j_castle": 78,           # Scales huge chips on 2-suit deck!
    "j_supernova": 76,        # +Mult = times Flush played!
    "j_green_joker": 75,
    "j_ride_the_bus": 72,
    "j_red_card": 74,
    "j_swashbuckler": 70,
    "j_abstract": 72,
    "j_gros_michel": 76,      # +15 mult early & unlocks Cavendish!
    "j_flash": 74,
    "j_fortune_teller": 74,
    "j_boots": 78,            # +2 mult per $5 -> +10+ mult with $25+ econ!
    "j_bull": 78,             # +2 chips per $1 -> +50+ chips with $25+ econ!
    "j_blue_joker": 70,
    "j_stuntman": 82,         # +250 chips!
    "j_banner": 68,
    "j_scary_face": 70,
    "j_smiley": 70,
    "j_even_steven": 70,
    "j_odd_todd": 70,
    "j_scholar": 68,
    "j_fibonacci": 74,
    "j_hack": 74,
    "j_walkie_talkie": 65,
    "j_misprint": 62,
    "j_popcorn": 66,          # Great early survival, sell later
    "j_ice_cream": 66,        # Great early survival, sell later
    "j_seltzer": 74,
    "j_raised_fist": 64,
    "j_mystic_summit": 64,
    "j_erosion": 66,
    "j_smeared": 72,          # Makes all cards same suit on Checkered! (Spade+Heart still 2 suits, wait: Spade=Club, Heart=Diamond -> neutral on Checkered unless wild/tarot)
    "j_four_fingers": 72,     # Easy Straight Flushes!
    "j_shortcut": 68,         # Easy Straight Flushes!
    "j_juggler": 64,          # +1 hand size
    "j_drunkard": 62,
    "j_burglar": 72,          # +3 hands!
    "j_merry_andy": 60,
    "j_troubadour": 64,
    "j_chicot": 80,           # Disables Boss Blinds (huge against The Head / The Goad!)
    # Economy jokers (strong early/mid, lower late so they get upgraded in Ante 6-8)
    "j_golden": 70,
    "j_rocket": 76,
    "j_mail": 74,
    "j_to_the_moon": 76,
    "j_cloud_9": 68,
    "j_business": 68,
    "j_faceless": 66,
    "j_reserved_parking": 68,
    "j_delayed_grat": 66,
    "j_chaos": 64,
    "j_egg": 62,
    "j_gift": 66,
    "j_satellite": 70,
    "j_trading": 68,
    "j_ticket": 66,
    "j_midas_mask": 64,
    "j_riff_raff": 68,
    "j_astronomer": 76,       # Free Planets & Celestial Packs!
    "j_hallucination": 66,
    "j_cartomancer": 68,
    "j_vagabond": 64,
    # Weak / off-synergy on Checkered Deck
    "j_onyx_agate": 10,       # Clubs (0 in Checkered!)
    "j_greedy_joker": 10,     # Diamonds (0 in Checkered!)
    "j_gluttenous_joker": 10, # Clubs (0 in Checkered!)
    "j_flower_pot": 8,        # Needs all 4 suits!
    "j_seeing_double": 12,    # Needs Clubs!
    "j_jolly": 25,
    "j_mad": 25,
    "j_zany": 25,
    "j_crazy": 25,
    "j_sly": 25,
    "j_wily": 25,
    "j_clever": 25,
    "j_devious": 25,
    "j_half": 15,             # <=3 cards conflicts with Flush
    "j_joker": 38,
    "j_credit_card": 12,
    "j_splash": 30,
    "j_sixth_sense": 35,
    "j_seance": 25,
    "j_superposition": 20,
    "j_8_ball": 20,
    "j_diet_cola": 25,
    "j_luchador": 40,
    "j_mr_bones": 45,
    "j_diet_cola": 20,
    "j_invisible": 76,
    "j_showman": 45,
    "j_pareidolia": 55,
    "j_marble": 25,
    "j_stone": 20,
    "j_dna": 60,
    "j_caino": 92,
}

ECON_JOKERS: set[str] = {
    "j_golden",
    "j_rocket",
    "j_mail",
    "j_to_the_moon",
    "j_cloud_9",
    "j_business",
    "j_faceless",
    "j_reserved_parking",
    "j_delayed_grat",
    "j_chaos",
    "j_egg",
    "j_gift",
    "j_satellite",
    "j_riff_raff",
    "j_midas_mask",
}

GOOD_VOUCHERS: dict[str, int] = {
    "v_telescope": 100,        # Guarantees Jupiter in Celestial Packs!
    "v_grabber": 95,           # +1 hand!
    "v_nacho_tong": 95,
    "v_antimatter": 100,       # +1 Joker slot!
    "v_blank": 65,             # Unlocks Antimatter
    "v_observatory": 90,
    "v_paint_brush": 88,       # +1 hand size!
    "v_palette": 88,
    "v_clearance_sale": 85,
    "v_liquidation": 85,
    "v_overstock_norm": 82,
    "v_overstock_plus": 82,
    "v_wasteful": 78,
    "v_recyclomancy": 78,
    "v_seed_money": 85,
    "v_money_tree": 82,
    "v_hone": 78,
    "v_glow_up": 80,
    "v_directors_cut": 76,     # Reroll The Head / The Goad!
    "v_retcon": 80,
    "v_planet_merchant": 76,
    "v_planet_tycoon": 74,
    "v_reroll_surplus": 74,
    "v_reroll_glut": 72,
    "v_crystal_ball": 68,
    "v_tarot_merchant": 62,
}

# Preferred Tarots for Checkered Deck Flush runs
TAROT_PRIORITY: dict[str, int] = {
    "c_hermit": 98,            # Double money (up to +$20)!
    "c_temperance": 96,        # Sell value of Jokers!
    "c_emperor": 88,           # 2 free Tarots
    "c_high_priestess": 88,    # 2 free Planets
    "c_justice": 86,           # Glass card (X2 mult!)
    "c_chariot": 84,           # Steel card (X1.5 held!)
    "c_empress": 80,           # +4 Mult cards
    "c_magician": 78,          # Lucky cards
    "c_heirophant": 74,        # +30 Chips cards
    "c_devil": 74,             # Gold card ($3)
    "c_wheel_of_fortune": 72,  # Edition on Joker!
    "c_death": 70,             # Copy high/enhanced card
    "c_hanged_man": 68,        # Thin low cards
    "c_strength": 66,          # Upgrade ranks
    "c_fool": 76,              # Copy last Planet/Tarot
    "c_sun": 62,               # Convert to Hearts
    "c_world": 62,             # Convert to Spades
    # Avoid polluting 2-suit deck with Clubs/Diamonds!
    "c_moon": 5,
    "c_star": 5,
    "c_lovers": 40,
    "c_tower": 10,             # Stone breaks Flushes
}

SPECTRAL_PRIORITY: dict[str, int] = {
    "c_immolate": 92,          # +$20 and thins 5 cards!
    "c_deja_vu": 90,           # Red Seal!
    "c_trance": 88,            # Blue Seal (free Jupiter every round!)
    "c_aura": 84,              # Foil/Holo/Poly card
    "c_talisman": 78,          # Gold Seal
    "c_medium": 72,            # Purple Seal
    "c_soul": 100,             # Legendary Joker!
    "c_black_hole": 96,        # Upgrade all hands!
    "c_ectoplasm": 76,         # Negative Joker slot
    "c_wraith": 60,            # Rare Joker (only if low cash!)
    "c_ankh": 55,
    "c_hex": 50,
    "c_cryptid": 70,
    "c_sigil": 55,
    "c_ouija": 20,
    "c_grim": 35,
    "c_familiar": 35,
    "c_incantation": 30,
}

RANK_VAL = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}


def _card_set(card: CardView) -> str:
    center = _CENTERS.get(card.key, {})
    return "" if card.front is not None else str(center.get("set") or "")


def _num(val: Any, default: float = 0.0) -> float:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def joker_rating(
    card: CardView, ante: int, owned_keys: set[str], dollars: int, deck: str = "b_checkered"
) -> float:
    """Estimate deck-aware value of a Joker (0..150)."""
    k = card.key
    base = float(JOKER_TIER.get(k, 42))

    # Deck-specific adjustments
    is_checkered = deck == "b_checkered"
    if not is_checkered:
        # On 4-suit decks, suit-locked Flush jokers are less consistent than universal/pair/2P/straight jokers
        if k in ("j_lusty_joker", "j_wrathful_joker", "j_greedy_joker", "j_gluttenous_joker"):
            base = 60.0
        elif k in ("j_arrowhead", "j_onyx_agate", "j_bloodstone"):
            base = 76.0
        elif k in ("j_tribe",):
            base = 82.0
        elif k in ("j_droll", "j_crafty"):
            base = 62.0
        elif k in ("j_jolly", "j_mad", "j_zany", "j_crazy", "j_sly", "j_wily", "j_clever", "j_devious"):
            base = 62.0
        elif k == "j_seeing_double":
            base = 74.0
        elif k == "j_flower_pot":
            base = 58.0
        elif k == "j_half":
            base = 68.0
        elif k in ("j_duo", "j_trio", "j_family", "j_order"):
            base = 92.0
        elif k == "j_trousers":
            base = 86.0
        elif k == "j_square":
            base = 78.0
        elif k == "j_runner":
            base = 80.0
        elif k == "j_wee":
            base = 78.0
        elif k in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_abstract", "j_gros_michel", "j_blue_joker", "j_red_card", "j_swashbuckler", "j_fortune_teller", "j_flash", "j_boots", "j_bull"):
            base += 8.0
        # On Abandoned Deck (no face cards), penalize face-card jokers and boost Straights/4OAK
        if deck == "b_abandoned":
            if k in ("j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley", "j_business", "j_faceless", "j_reserved_parking", "j_midas_mask", "j_triboulet", "j_canio"):
                base = 12.0
            elif k in ("j_runner", "j_order", "j_shortcut", "j_four_fingers", "j_ride_the_bus"):
                base += 16.0
        # On Plasma Deck, Chips are MASSIVE early-to-mid game because Chips & Mult average!
        if deck == "b_plasma":
            if k in CHIPS_JOKERS:
                base += 28.0 if ante <= 5 else 12.0
            if k == "j_stuntman":
                base = 108.0
            if k == "j_bull":
                base = 96.0
            if k == "j_wee":
                base = 92.0
            if k == "j_blue_joker":
                base = 88.0
        # On Green Deck (no interest! money from hands/discards left), econ interest jokers drop
        if deck == "b_green" and k in ("j_to_the_moon", "j_seed_money"):
            base = 10.0

    # Contextual adjustments
    if k in ECON_JOKERS:
        # Economy jokers are awesome Ante 1-5, less vital in Ante 7-8
        if ante <= 4:
            base += 10.0
        elif ante >= 7:
            base -= 28.0
    if k in ("j_popcorn", "j_ice_cream") and ante >= 5:
        base -= 22.0
    if k == "j_gros_michel" and ante >= 6:
        base -= 12.0
    if k == "j_bloodstone" and "j_oops" in owned_keys:
        base += 15.0
    if k == "j_oops" and "j_bloodstone" in owned_keys:
        base += 18.0
    if k == "j_photograph" and "j_hanging_chad" in owned_keys:
        base += 16.0
    if k == "j_hanging_chad" and "j_photograph" in owned_keys:
        base += 16.0

    # Dynamic scaling already accumulated on an owned joker
    a = card.ability
    xm = _num(a.get("x_mult"), 1.0)
    if xm > 1.2:
        base = max(base, 72.0 + min(xm, 6.0) * 8.0)
    extra = a.get("extra")
    if k in ("j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash") and _num(extra) > 10:
        base += min(_num(extra) * 0.5, 18.0)
    if k == "j_constellation" and _num(extra) > 1.2:
        base = max(base, 88.0 + min(_num(extra) * 5.0, 20.0))

    # Editions add huge value (Negative is effectively free!)
    ed = card.edition
    if ed == "polychrome":
        base += 24.0
    elif ed == "holo":
        base += 14.0
    elif ed == "foil":
        base += 9.0
    elif ed == "negative":
        base += 45.0

    # Penalize rental/perishable (mostly higher stakes, safe to include)
    if card.rental:
        base -= 18.0
    if card.perishable:
        base -= 12.0

    return base


def _joker_order_key(card: CardView) -> tuple[int, float]:
    """Desired left-to-right Joker ordering:
    0: +Chips / Econ / Utility
    1: +Mult (flat or scaling)
    2: xMult (to the right of +Mult!)
    Blueprint/Brainstorm handled explicitly.
    """
    k = card.key
    if k in XMULT_JOKERS or card.edition == "polychrome" or _num(card.ability.get("x_mult"), 1.0) > 1.0:
        return (2, _num(card.ability.get("x_mult"), 1.5))
    if k in ("j_lusty_joker", "j_wrathful_joker", "j_droll", "j_supernova", "j_green_joker",
             "j_ride_the_bus", "j_red_card", "j_abstract", "j_gros_michel", "j_swashbuckler",
             "j_flash", "j_fortune_teller", "j_boots", "j_smiley", "j_even_steven",
             "j_fibonacci", "j_misprint", "j_popcorn", "j_raised_fist", "j_mystic_summit",
             "j_erosion", "j_joker") or card.edition == "holo":
        return (1, 0.0)
    return (0, 0.0)


def _find_joker_swap_action(
    game: Game, raw_table: list[tuple[int, int | None, list[int] | None]]
) -> int | None:
    """Return a SwapJokersLeft/Right index strictly reducing inversions toward canonical order.

    Canonical left-to-right order (guaranteed acyclic, zero ping-pong):
    - If Brainstorm is owned: strongest scoring joker at slot 0, then +Chips/+Mult, then xMult.
    - Blueprint sits immediately left of the strongest non-copier joker (or rightmost xMult)
      without ever conflicting with Brainstorm's slot-0 joker.
    """
    jokers = game.jokers
    n = len(jokers)
    if n < 2:
        return None

    def copy_value(j: CardView) -> float:
        if j.key in ("j_blueprint", "j_brainstorm"):
            return -1.0
        if j.key in ECON_JOKERS:
            return 10.0
        if j.key in XMULT_JOKERS or _num(j.ability.get("x_mult"), 1.0) > 1.0:
            return 100.0 + float(JOKER_TIER.get(j.key, 75))
        return float(JOKER_TIER.get(j.key, 40))

    # Assign each joker a strict canonical priority key (lower = further left)
    has_brainstorm = any(j.key == "j_brainstorm" for j in jokers)
    has_blueprint = any(j.key == "j_blueprint" for j in jokers)
    non_copiers = [k for k in range(n) if jokers[k].key not in ("j_blueprint", "j_brainstorm")]
    # Tie-break by unique sort_id so the SAME physical joker stays best_idx after a swap!
    best_idx = (
        max(non_copiers, key=lambda k: (copy_value(jokers[k]), jokers[k].sort_id))
        if non_copiers
        else None
    )

    # Base priority: 0=chips/econ, 1=+Mult, 2=xMult, 3.5=Brainstorm
    prio = []
    for k, j in enumerate(jokers):
        if j.key == "j_brainstorm":
            prio.append(3.5)
        elif j.key == "j_blueprint":
            prio.append(2.2)  # sits just left of best_idx (at 2.5)
        elif has_brainstorm and k == best_idx:
            prio.append(-1.0)  # Brainstorm copies slot 0!
        else:
            bucket, xm = _joker_order_key(j)
            # Only elevate best_idx to 2.5 when Blueprint is present (so equal jokers don't swap!)
            if has_blueprint and not has_brainstorm and k == best_idx:
                prio.append(2.5)
            else:
                prio.append(float(bucket) + min(xm, 9.0) * 0.01)

    # Single bubble-sort step: swap first adjacent pair with prio[i] > prio[i+1] + eps
    for i in range(n - 1):
        if prio[i] > prio[i + 1] + 1e-6:
            for idx, (t, ent, _) in enumerate(raw_table):
                if t == ActionType.SwapJokersRight and ent == i:
                    return idx
    return None


def _card_keep_score(card: CardView, target_suit: str | None) -> float:
    """Score a hand card for keeping vs discarding (higher = keep)."""
    if card.face_down:
        return 10.0
    score = float(RANK_VAL.get(card.rank or "", 5))
    if card.debuff:
        score -= 25.0
    if target_suit is not None:
        if card.suit == target_suit or card.key == "m_wild":
            score += 40.0
        else:
            score -= 15.0
    if card.key in ("m_steel", "m_gold"):
        score += 18.0
    elif card.key in ("m_glass", "m_mult", "m_lucky", "m_bonus"):
        score += 10.0
    if card.seal == "Blue":
        score += 22.0
    elif card.seal == "Red":
        score += 15.0
    elif card.seal == "Gold":
        score += 10.0
    if card.edition in ("polychrome", "holo", "foil"):
        score += 12.0
    return score


def choose_teacher_action(
    game: Game,
    pv: dict[str, Any],
    raw_table: list[tuple[int, int | None, list[int] | None]],
) -> int:
    """Pick the best legal action index in `raw_table` across any White Stake deck."""
    phase = game.phase
    jokers = game.jokers
    owned_keys = {j.key for j in jokers}
    ante = game.ante
    dollars = game.dollars
    deck = str(pv["run"].get("back") or "b_checkered")
    is_checkered = deck == "b_checkered"
    joker_slots = pv["game"]["joker_slots"]
    cons_slots = pv["game"]["consumable_slots"]
    has_joker_room = len(jokers) < joker_slots

    # Identify our primary target hand & Planet dynamically from play history + deck
    most_played = pv["game"].get("most_played_hand") or ("Flush" if is_checkered else "Two Pair")
    if is_checkered:
        target_planet = "c_jupiter"
    elif deck == "b_abandoned" and pv["game"].get("hands_played", 0) < 6:
        target_planet = "c_saturn"  # Straight / Full House shine on Abandoned
    else:
        target_planet = HAND_TO_PLANET.get(most_played, "c_jupiter")

    # Helper to find first action matching type (+ optional entity)
    def find_act(atype: ActionType, ent: int | None = None) -> int | None:
        for idx, (t, e, _) in enumerate(raw_table):
            if t == atype and (ent is None or e == ent):
                return idx
        return None

    # ------------------------------------------------------------------
    # 1. Always use owned Planets, Ghost Deck Hex (when holding 1 good Joker), & economy Tarots
    # ------------------------------------------------------------------
    consumables = game.consumables
    for idx, (t, ent, cards) in enumerate(raw_table):
        if t == ActionType.UseConsumable and ent is not None and ent < len(consumables):
            c = consumables[ent]
            cset = _card_set(c)
            if cset == "Planet":
                return idx
            # Ghost Deck Hex: Polychrome our first solid Joker (destroys other jokers so only when len==1!)
            if c.key == "c_hex" and len(jokers) == 1 and jokers[0].edition is None:
                if joker_rating(jokers[0], ante, owned_keys, dollars, deck) >= 55.0:
                    return idx
            if c.key == "c_ankh" and len(jokers) == 1:
                if joker_rating(jokers[0], ante, owned_keys, dollars, deck) >= 75.0:
                    return idx
            if c.key in ("c_hermit", "c_temperance", "c_emperor", "c_high_priestess", "c_wheel_of_fortune"):
                if c.key == "c_hermit" and dollars < 10 and ante <= 4:
                    continue  # wait for more cash if possible
                return idx
            if c.key == "c_fool" and pv["game"].get("last_tarot_planet") in (
                "c_hermit", "c_temperance", "c_jupiter", "c_saturn", "c_earth", "c_mercury", "c_uranus", "c_mars"
            ):
                return idx

    # ------------------------------------------------------------------
    # 2. BLIND_SELECT
    # ------------------------------------------------------------------
    if phase == GamePhase.BLIND_SELECT:
        # Reroll nasty suit-debuff Boss Blinds (The Head / The Goad) if we have Director's Cut / Retcon
        blinds = pv.get("blinds") or {}
        boss_key = (blinds.get("Boss") or {}).get("key", "")
        if pv["game"].get("blind_on_deck") == "Boss" and boss_key in ("bl_head", "bl_goad", "bl_plant"):
            rr_boss = find_act(ActionType.RerollBoss)
            if rr_boss is not None and dollars >= 15:
                return rr_boss

        swap = _find_joker_swap_action(game, raw_table)
        if swap is not None:
            return swap

        sel = find_act(ActionType.SelectBlind)
        if sel is not None:
            return sel
        return 0

    # ------------------------------------------------------------------
    # 3. ROUND_EVAL
    # ------------------------------------------------------------------
    if phase == GamePhase.ROUND_EVAL:
        co = find_act(ActionType.CashOut)
        if co is not None:
            return co
        return 0

    # ------------------------------------------------------------------
    # 4. SELECTING_HAND — Exact `preview_play` + Flush-aware Discarding
    # ------------------------------------------------------------------
    if phase == GamePhase.SELECTING_HAND:
        hand = game.hand
        hands_left = game.hands_left
        discards_left = game.discards_left
        blind_info = pv.get("blind") or {}
        target_chips = float(blind_info.get("chips") or 0.0)
        remaining = max(0.0, target_chips - float(game.chips))

        # Use targeted Tarots on good cards during a blind if we hold them
        if consumables:
            best_tarot_idx = None
            best_tarot_score = -1e9
            for idx, (t, ent, cards) in enumerate(raw_table):
                if t == ActionType.UseConsumable and ent is not None and ent < len(consumables):
                    c = consumables[ent]
                    prio = TAROT_PRIORITY.get(c.key, 30)
                    if prio < 50:
                        continue
                    # Pick targets intelligently (high rank for Glass/Mult/Bonus, low rank for Hanged Man)
                    card_score = 0.0
                    if cards:
                        vals = [RANK_VAL.get(hand[ci].rank or "", 5) for ci in cards if ci < len(hand)]
                        if c.key == "c_hanged_man":
                            card_score = -sum(vals)
                        else:
                            card_score = sum(vals)
                    total_s = prio * 10.0 + card_score
                    if total_s > best_tarot_score:
                        best_tarot_score = total_s
                        best_tarot_idx = idx
            if best_tarot_idx is not None:
                return best_tarot_idx

        # Collect PlayHand candidates and prune smartly before calling exact preview_play
        play_entries = [
            (idx, tuple(cards))
            for idx, (t, _, cards) in enumerate(raw_table)
            if t == ActionType.PlayHand and cards
        ]
        if not play_entries:
            return 0

        # Prioritize Flushes, Straights, Pairs/Trips/FullHouse/4OAK so exact `preview_play`
        # catches the true highest-scoring hand on ANY deck (not just Checkered Flushes)!
        def quick_rank_combo(combo: tuple[int, ...]) -> tuple[int, int, int]:
            cards_c = [hand[i] for i in combo if i < len(hand)]
            suits = [c.suit for c in cards_c if not c.face_down and c.suit is not None]
            ranks_list = [RANK_VAL.get(c.rank or "", 0) for c in cards_c if not c.face_down]
            is_flush = int(len(combo) == 5 and len(suits) == 5 and len(set(suits)) == 1)
            rc = Counter(ranks_list)
            top_counts = sorted(rc.values(), reverse=True)
            is_4oak = int(bool(top_counts) and top_counts[0] >= 4)
            is_fh = int(len(top_counts) >= 2 and top_counts[0] == 3 and top_counts[1] == 2)
            is_str = 0
            if len(combo) == 5 and len(set(ranks_list)) == 5:
                sr = sorted(ranks_list)
                if sr[-1] - sr[0] == 4 or sr == [2, 3, 4, 5, 14]:
                    is_str = 1
            is_3oak = int(bool(top_counts) and top_counts[0] == 3)
            is_2p = int(len(top_counts) >= 2 and top_counts[0] == 2 and top_counts[1] == 2)
            tier = (
                6 if (is_flush and is_str) else
                5 if is_4oak else
                4 if is_fh else
                3 if (is_flush or is_str) else
                2 if (is_3oak or is_2p) else
                1 if (bool(top_counts) and top_counts[0] == 2) else 0
            )
            debuffs = sum(1 for c in cards_c if c.debuff)
            return (tier, -debuffs, len(combo) * 10 + sum(ranks_list))

        play_entries_sorted = sorted(play_entries, key=lambda x: quick_rank_combo(x[1]), reverse=True)
        # Evaluate top 48 candidates with exact Rust `preview_play`
        best_play_idx = play_entries_sorted[0][0]
        best_play_score = -1.0
        best_play_tiebreak = -1e9
        best_play_is_strong = False
        best_play_type = "High Card"

        for idx, combo in play_entries_sorted[:48]:
            try:
                res = game.preview_play(list(combo))
                sc = float(res.total)
                ht = str(res.hand_type)
                play_dollars = float(res.dollars)
            except Exception:
                continue
            # Prefer exact clearing hand that saves Glass cards & earns dollars; otherwise max score
            glass_used = sum(1 for i in combo if i < len(hand) and hand[i].key == "m_glass")
            clears = sc >= remaining and remaining > 0
            strong_ht = ht in (
                "Flush", "Straight", "Full House", "Four of a Kind",
                "Straight Flush", "Five of a Kind", "Flush House", "Flush Five",
            )
            if clears and best_play_score >= remaining and remaining > 0:
                tb = play_dollars * 10.0 - glass_used * 25.0 + (1.0 if strong_ht else 0.0)
                if tb > best_play_tiebreak:
                    best_play_tiebreak = tb
                    best_play_score = sc
                    best_play_idx = idx
                    best_play_type = ht
                    best_play_is_strong = strong_ht
            elif sc > best_play_score:
                best_play_score = sc
                best_play_idx = idx
                best_play_type = ht
                best_play_tiebreak = play_dollars * 10.0 - glass_used * 25.0 + (1.0 if strong_ht else 0.0)
                best_play_is_strong = strong_ht

        # If this hand clears the blind right now, play it immediately!
        if best_play_score >= remaining and remaining > 0:
            return best_play_idx

        # Otherwise decide whether to DISCARD to dig for a Flush or strong hand
        avoid_discard_joker = any(
            k in owned_keys for k in ("j_green_joker", "j_ramen", "j_delayed_grat", "j_banner")
        )
        if discards_left > 0:
            suit_counts = Counter(
                c.suit for c in hand if not c.face_down and not c.debuff and c.suit is not None
            )
            rank_counts = Counter(
                c.rank for c in hand if not c.face_down and not c.debuff and c.rank is not None
            )
            best_suit, best_suit_cnt = suit_counts.most_common(1)[0] if suit_counts else ("Hearts", 0)

            per_hand_needed = remaining / max(hands_left, 1)
            # Only discard if our best hand is weak vs the blind target (don't waste discards on good 2P/3OAK/Flush!)
            if is_checkered:
                need_better = (not best_play_is_strong) or (best_play_score < per_hand_needed * 0.85)
            else:
                need_better = (best_play_score < per_hand_needed * 0.90) and (
                    not best_play_is_strong or best_play_score < per_hand_needed * 0.65
                )

            if need_better and not (avoid_discard_joker and best_play_score >= per_hand_needed * 0.65):
                discard_entries = [
                    (idx, tuple(cards))
                    for idx, (t, _, cards) in enumerate(raw_table)
                    if t == ActionType.Discard and cards
                ]
                if discard_entries:
                    # On Checkered (or when holding >=4 of a suit), chase Flush; else protect Pairs/Trips/high cards!
                    chase_suit = best_suit if (is_checkered or best_suit_cnt >= 4) else None
                    keep_scores = []
                    for c in hand:
                        ks = _card_keep_score(c, chase_suit)
                        if chase_suit is None and not c.face_down and not c.debuff:
                            if rank_counts.get(c.rank, 0) >= 2:
                                ks += 45.0 * (rank_counts[c.rank] - 1)
                        keep_scores.append(ks)
                    thresh = 25.0 if chase_suit is not None else 15.0
                    low_cards = [i for i, ks in enumerate(keep_scores) if ks < thresh]
                    desired_n = min(5, max(1, len(low_cards)))

                    best_disc_idx = None
                    best_disc_val = -1e9
                    for idx, combo in discard_entries:
                        val = -sum(keep_scores[i] for i in combo if i < len(hand))
                        val -= abs(len(combo) - desired_n) * 6.0
                        if chase_suit is not None:
                            val += sum(
                                18.0 for i in combo
                                if i < len(hand) and (hand[i].debuff or hand[i].suit != chase_suit)
                            )
                        if val > best_disc_val:
                            best_disc_val = val
                            best_disc_idx = idx
                    if best_disc_idx is not None:
                        return best_disc_idx

        return best_play_idx

    # ------------------------------------------------------------------
    # 5. PACK_OPENING — Smart Jupiter / Joker / Tarot / Spectral picks
    # ------------------------------------------------------------------
    if phase == GamePhase.PACK_OPENING:
        pack_cards = game.pack_cards
        best_idx = None
        best_score = -1.0

        for idx, (t, ent, cards) in enumerate(raw_table):
            if t != ActionType.PickPackCard or ent is None or ent >= len(pack_cards):
                continue
            c = pack_cards[ent]
            cset = _card_set(c)
            sc = 10.0
            if cset == "Planet":
                if c.key == target_planet:
                    sc = 130.0
                elif c.key in ("c_jupiter", "c_earth", "c_saturn", "c_mars", "c_uranus"):
                    sc = 85.0
                elif c.key in ("c_neptune", "c_ceres", "c_eris", "c_planet_x"):
                    sc = 75.0
                else:
                    sc = 50.0
            elif cset == "Joker":
                if has_joker_room or c.edition == "negative":
                    sc = 30.0 + joker_rating(c, ante, owned_keys, dollars, deck)
                else:
                    sc = 5.0
            elif cset == "Tarot":
                sc = float(TAROT_PRIORITY.get(c.key, 35))
                if not is_checkered and c.key in ("c_moon", "c_star"):
                    sc = 55.0
                if cards:
                    hand = game.hand
                    vals = [RANK_VAL.get(hand[ci].rank or "", 5) for ci in cards if ci < len(hand)]
                    if c.key == "c_hanged_man":
                        sc += -sum(vals) * 0.2
                    else:
                        sc += sum(vals) * 0.2
            elif cset == "Spectral":
                sc = float(SPECTRAL_PRIORITY.get(c.key, 30))
                if c.key == "c_wraith" and dollars > 15:
                    sc = 10.0
                if c.key == "c_hex" and len(jokers) > 1:
                    sc = 5.0
                if c.key == "c_ankh" and len(jokers) > 1:
                    sc = 5.0
            else:
                # Standard playing card: prefer seals/editions/enhancements (and H/S on Checkered)
                sc = 15.0
                if is_checkered:
                    sc += 15.0 if c.suit in ("Hearts", "Spades") else -12.0
                if c.seal in ("Blue", "Red", "Gold"):
                    sc += 35.0
                if c.edition in ("polychrome", "holo", "foil"):
                    sc += 25.0
                if c.key in ("m_steel", "m_glass", "m_gold", "m_lucky"):
                    sc += 20.0

            if sc > best_score:
                best_score = sc
                best_idx = idx

        # Skip bad pack cards (e.g. off-suit plain playing cards or Club/Diamond tarots)
        if best_idx is not None and best_score >= 25.0:
            return best_idx
        skip = find_act(ActionType.SkipPack)
        if skip is not None:
            return skip
        return best_idx if best_idx is not None else 0

    # ------------------------------------------------------------------
    # 6. SHOP — $25 Interest Floor + Joker Upgrading + Jupiter & Packs
    # ------------------------------------------------------------------
    if phase == GamePhase.SHOP:
        swap = _find_joker_swap_action(game, raw_table)
        if swap is not None:
            return swap

        shop_cards = game.shop_jokers
        shop_vouchers = game.shop_vouchers
        shop_boosters = game.shop_boosters
        rnd = pv["current_round"]
        reroll_cost = int(rnd["reroll_cost"])
        free_rerolls = int(rnd["free_rerolls"])

        # Interest floor: Green Deck has no interest (floor=0); never starve a thin Joker roster!
        if deck == "b_green":
            floor = 0
        elif ante <= 2 and len(jokers) < 3:
            floor = 0
        elif ante <= 4 and len(jokers) < min(4, joker_slots):
            floor = 10
        elif ante >= 7:
            floor = 0  # All-in to beat Ante 7-8 Boss!
        else:
            floor = 25
        spendable = max(0, dollars - floor)

        # Count how many xMult jokers we currently have (crucial for beating Ante 6-8!)
        n_xmult = sum(
            1 for j in jokers
            if j.key in XMULT_JOKERS or j.edition == "polychrome" or _num(j.ability.get("x_mult"), 1.0) > 1.0
        )

        def eff_joker_rating(c: CardView) -> float:
            r = joker_rating(c, ante, owned_keys, dollars, deck)
            is_xm = c.key in XMULT_JOKERS or c.edition == "polychrome" or _num(c.ability.get("x_mult"), 1.0) > 1.0
            if is_xm and ante >= 3 and n_xmult < 2:
                r += 16.0
            return r

        # Find weakest currently owned joker (for upgrade/replacement)
        owned_ratings = [
            (eff_joker_rating(j), i, j)
            for i, j in enumerate(jokers)
            if not j.eternal
        ]
        owned_ratings.sort(key=lambda x: x[0])
        weakest_rating = owned_ratings[0][0] if owned_ratings else 0.0
        weakest_idx = owned_ratings[0][1] if owned_ratings else None

        # A. BuyAndUse primary Planet — top priority even slightly dipping floor!
        for idx, (t, ent, _) in enumerate(raw_table):
            if t == ActionType.BuyAndUse and ent is not None and ent < len(shop_cards):
                c = shop_cards[ent]
                if c.key == target_planet and c.cost <= max(spendable, dollars - 10 if ante >= 2 else dollars):
                    return idx

        # B. Evaluate shop Jokers (buy directly OR sell weakest Joker to upgrade!)
        best_shop_joker = None  # (rating, idx, card)
        for idx, (t, ent, _) in enumerate(raw_table):
            if t == ActionType.BuyCard and ent is not None and ent < len(shop_cards):
                c = shop_cards[ent]
                if _card_set(c) == "Joker":
                    r = eff_joker_rating(c)
                    if best_shop_joker is None or r > best_shop_joker[0]:
                        best_shop_joker = (r, idx, c)

        if best_shop_joker is not None:
            r, idx, c = best_shop_joker
            # Allow breaking $25 floor for strong jokers (r >= 82) or Negative jokers
            allowed_cash = dollars if (r >= 82 or c.edition == "negative" or len(jokers) < 3) else spendable
            min_rating = 48.0 if len(jokers) < 3 else 60.0
            if c.cost <= allowed_cash and r >= min_rating:
                return idx

        # Upgrade full Joker roster: if slots are full, check ALL shop Jokers (even if BuyCard isn't legal yet!)
        if not has_joker_room and weakest_idx is not None:
            weakest_sell = jokers[weakest_idx].sell_cost
            for c in shop_cards:
                if _card_set(c) != "Joker" or c.edition == "negative":
                    continue
                r = eff_joker_rating(c)
                if r >= weakest_rating + 12.0 and r >= 70.0 and (dollars + weakest_sell) >= c.cost:
                    if r >= 82.0 or ante >= 5 or (dollars + weakest_sell - c.cost) >= floor:
                        sell_act = find_act(ActionType.SellJoker, weakest_idx)
                        if sell_act is not None:
                            return sell_act

        # C. Redeem strong Vouchers (Telescope, Grabber, Antimatter, Clearance Sale, etc.)
        best_vouch = None
        for idx, (t, ent, _) in enumerate(raw_table):
            if t == ActionType.RedeemVoucher and ent is not None and ent < len(shop_vouchers):
                v = shop_vouchers[ent]
                vr = GOOD_VOUCHERS.get(v.key, 40)
                allowed_cash = dollars if vr >= 88 else spendable
                if v.cost <= allowed_cash and vr >= 72:
                    if best_vouch is None or vr > best_vouch[0]:
                        best_vouch = (vr, idx)
        if best_vouch is not None:
            return best_vouch[1]

        # D. Open Celestial Packs (for Jupiter!) & Buffoon/Arcana/Spectral Packs
        best_pack = None
        for idx, (t, ent, _) in enumerate(raw_table):
            if t == ActionType.OpenBooster and ent is not None and ent < len(shop_boosters):
                p = shop_boosters[ent]
                pk = p.key
                pr = 0
                if "celestial" in pk:
                    pr = 95
                elif "buffoon" in pk and (has_joker_room or weakest_rating < 68.0):
                    pr = 90 if len(jokers) < 4 else 72
                elif "arcana" in pk:
                    pr = 78
                elif "spectral" in pk:
                    pr = 72
                elif "standard" in pk and "j_hologram" in owned_keys:
                    pr = 82
                # Open Celestial Packs (for Jupiter!) even slightly below $25 floor once we have $12+
                if "celestial" in pk:
                    allowed_cash = dollars if dollars >= 12 else spendable
                else:
                    allowed_cash = dollars if (pr >= 90 and ante <= 2) else spendable
                if pr >= 70 and p.cost <= allowed_cash:
                    if best_pack is None or pr > best_pack[0]:
                        best_pack = (pr, idx)
        if best_pack is not None:
            return best_pack[1]

        # E. BuyAndUse strong shop Tarots (Hermit / Temperance / Emperor / High Priestess) or Jupiter
        for idx, (t, ent, _) in enumerate(raw_table):
            if t == ActionType.BuyAndUse and ent is not None and ent < len(shop_cards):
                c = shop_cards[ent]
                if c.key == "c_hermit" and dollars >= 8:
                    return idx
                if c.key == "c_temperance" and len(jokers) >= 2:
                    return idx
                if c.key in ("c_emperor", "c_high_priestess") and c.cost <= spendable:
                    return idx

        # F. Buy useful Tarots into consumable slots if we have room & cash above floor
        if len(consumables) < cons_slots:
            for idx, (t, ent, _) in enumerate(raw_table):
                if t == ActionType.BuyCard and ent is not None and ent < len(shop_cards):
                    c = shop_cards[ent]
                    if _card_set(c) == "Planet" and c.key == target_planet and c.cost <= spendable:
                        return idx
                    if _card_set(c) == "Tarot" and TAROT_PRIORITY.get(c.key, 0) >= 80 and c.cost <= spendable:
                        return idx

        # G. Reroll ONLY if free OR we have plenty of cash above our $25 floor (and still want upgrades)
        rr = find_act(ActionType.Reroll)
        if rr is not None:
            if free_rerolls > 0:
                return rr
            need_power = has_joker_room or weakest_rating < 82.0 or ante >= 6
            if need_power and (dollars - reroll_cost) >= floor and reroll_cost <= 9:
                return rr
            # Desperate Ante 1-2 with 0 jokers
            if len(jokers) == 0 and dollars >= reroll_cost + 4:
                return rr

        # H. Move on to next round
        nxt = find_act(ActionType.NextRound)
        if nxt is not None:
            return nxt
        return 0

    return 0


# ---------------------------------------------------------------------------
# Parallel episode runner & SFT dataset builder
# ---------------------------------------------------------------------------


def _run_seed(args_tuple: tuple[int, str, int, bool, int]) -> dict[str, Any]:
    seed, deck, stake, record_steps, min_ante = args_tuple
    endless = min_ante > 9
    env = BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[deck],
        stakes=[stake],
        reward_fn=make_reward(),
        end_on_win=not endless,
    )

    # Pass 1 (fast): run without recording obs/candidates so rejected seeds pay zero copy/encode cost
    obs, _ = env.reset(seed=seed)
    step_count = 0
    while True:
        g = env.game
        pv = env.player_view()
        raw_table = env._core.action_table()
        act_idx = choose_teacher_action(g, pv, raw_table)
        obs, _, term, trunc, info = env.step(act_idx)
        step_count += 1
        if term or trunc:
            won = bool(info.get("balatro/won", False))
            ante = int(info.get("balatro/ante_reached", 1))
            rounds = int(info.get("balatro/rounds_beaten", 0))
            qualified = (ante >= min_ante) if endless else won
            break

    res: dict[str, Any] = {
        "seed": seed,
        "deck": deck,
        "won": won,
        "qualified": qualified,
        "ante": ante,
        "rounds": rounds,
        "steps": step_count,
    }
    if not (record_steps and qualified):
        return res

    # Pass 2 (deterministic replay): only qualifying runs pay observation/action-table/aux encoding cost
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
    last_safe_len = 0

    while True:
        g = env.game
        enrich_obs_inplace(obs, g, boss_cache=boss_cache)
        pv = env.player_view()
        if endless and pv.get("phase") == "blind_select":
            last_safe_len = len(step_actions)
        raw_table = env._core.action_table()
        act_idx = choose_teacher_action(g, pv, raw_table)

        b_obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        cands = encode_action_tables([raw_table], b_obs["shop_item"], b_obs["entity_counts"])
        ab, asc, adeb, aval = sample_aux_play_targets(g, raw_table, act_idx, aux_rng, AUX_PLAY_SAMPLES)
        step_obs.append({k: v.copy() for k, v in obs.items()})
        step_cands.append({k: v[0] for k, v in cands.items()})
        step_actions.append(act_idx)
        step_aux_bits.append(ab)
        step_aux_score.append(asc)
        step_aux_deb.append(adeb)
        step_aux_valid.append(aval)

        obs, _, term, trunc, info = env.step(act_idx)
        if term or trunc:
            if endless and last_safe_len > 0:
                step_obs = step_obs[:last_safe_len]
                step_cands = step_cands[:last_safe_len]
                step_actions = step_actions[:last_safe_len]
                step_aux_bits = step_aux_bits[:last_safe_len]
                step_aux_score = step_aux_score[:last_safe_len]
                step_aux_deb = step_aux_deb[:last_safe_len]
                step_aux_valid = step_aux_valid[:last_safe_len]
            res["steps"] = len(step_actions)
            res["obs"] = step_obs
            res["cands"] = step_cands
            res["actions"] = step_actions
            res["aux_card_bits"] = np.stack(step_aux_bits, axis=0)
            res["aux_log_score"] = np.stack(step_aux_score, axis=0)
            res["aux_debuffed"] = np.stack(step_aux_deb, axis=0)
            res["aux_valid"] = np.stack(step_aux_valid, axis=0)
            return res


def benchmark(
    num_seeds: int, decks: list[str], stake: int, workers: int, start_seed: int, min_ante: int = 9
) -> None:
    t0 = time.perf_counter()
    tasks = [(start_seed + i, decks[i % len(decks)], stake, False, min_ante) for i in range(num_seeds)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_run_seed, tasks):
            results.append(res)
    dt = time.perf_counter() - t0
    wins = sum(r["won"] for r in results)
    quals = sum(r["qualified"] for r in results)
    antes = [r["ante"] for r in results]
    rounds = [r["rounds"] for r in results]
    steps = [r["steps"] for r in results]
    deck_label = decks[0] if len(decks) == 1 else f"ALL {len(decks)} DECKS"
    print(f"=== Teacher Benchmark ({num_seeds} seeds, {deck_label}, stake {stake}, {dt:.2f}s) ===")
    print(f"  Win rate (Ante 9) : {wins}/{num_seeds} ({100.0 * wins / num_seeds:.1f}%)")
    if min_ante > 9:
        print(f"  Qualified (A>={min_ante:2d}): {quals}/{num_seeds} ({100.0 * quals / num_seeds:.1f}%)")
    print(f"  Mean rounds beaten: {np.mean(rounds):.2f} (median {np.median(rounds):.1f}, max {np.max(rounds)})")
    print(f"  Mean ante reached : {np.mean(antes):.2f} (max {np.max(antes)})")
    print(f"  Mean ep length    : {np.mean(steps):.1f} steps")


def generate_dataset(
    target_wins: int,
    target_steps: int,
    out_path: str,
    decks: list[str],
    stake: int,
    workers: int,
    start_seed: int,
    min_ante: int = 9,
) -> None:
    t0 = time.perf_counter()
    wins_data: list[dict[str, Any]] = []
    deck_wins: Counter[str] = Counter()
    ante_counts: Counter[int] = Counter()
    collected_steps = 0
    attempted = 0
    next_seed = start_seed
    batch = max(workers * 10, 100) if min_ante > 9 else max(workers * 4, 40)

    goal_desc = (
        f"{target_steps:,} steps (min Ante {min_ante})"
        if target_steps > 0
        else f"{target_wins:,} runs (min Ante {min_ante})"
    )
    print(
        f"Generating {goal_desc} across {len(decks)} deck(s) (stake {stake}) "
        f"using {workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while (target_steps > 0 and collected_steps < target_steps) or (
            target_steps == 0 and len(wins_data) < target_wins
        ):
            tasks = [
                (next_seed + i, decks[(next_seed + i) % len(decks)], stake, True, min_ante)
                for i in range(batch)
            ]
            next_seed += batch
            futures = [ex.submit(_run_seed, t) for t in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                attempted += 1
                if res["qualified"]:
                    if (target_steps > 0 and collected_steps < target_steps) or (
                        target_steps == 0 and len(wins_data) < target_wins
                    ):
                        wins_data.append(res)
                        collected_steps += len(res["actions"])
                        deck_wins[res["deck"]] += 1
                        ante_counts[res["ante"]] += 1
            elapsed = time.perf_counter() - t0
            rate = 100.0 * len(wins_data) / max(attempted, 1)
            if target_steps > 0 and collected_steps > 0:
                eta = elapsed * max(0, target_steps - collected_steps) / collected_steps
                eta_str = f" | ETA {eta/60:.1f}m"
            elif target_wins > 0 and len(wins_data) > 0:
                eta = elapsed * max(0, target_wins - len(wins_data)) / len(wins_data)
                eta_str = f" | ETA {eta/60:.1f}m"
            else:
                eta_str = ""
            print(
                f"  kept={len(wins_data):4d} | steps={collected_steps:7,d} | "
                f"attempted={attempted:6d} ({rate:4.2f}%) | "
                f"elapsed={elapsed:.1f}s{eta_str}",
                flush=True,
            )

    # Pack into compact fixed-width numpy arrays matching train_ppo.py's exact shapes!
    total_steps = sum(len(w["actions"]) for w in wins_data)
    obs_keys = list(wins_data[0]["obs"][0].keys())
    packed: dict[str, np.ndarray] = {}

    for k in obs_keys:
        sample = wins_data[0]["obs"][0][k]
        arr = np.empty((total_steps, *sample.shape), dtype=sample.dtype)
        pos = 0
        for w in wins_data:
            for o in w["obs"]:
                arr[pos] = o[k]
                pos += 1
        packed[f"obs_{k}"] = arr

    cand_keys = ("cand_type", "cand_ent_tok", "cand_ent_role", "cand_card_bits", "cand_card_ctx", "cand_card_cnt")
    for k in cand_keys:
        dt = wins_data[0]["cands"][0][k].dtype
        arr = np.zeros((total_steps, MAX_ACTIONS), dtype=dt)
        pos = 0
        for w in wins_data:
            for c in w["cands"]:
                m = c[k].shape[0]
                arr[pos, :m] = c[k]
                pos += 1
        packed[k] = arr

    n_legal = np.empty((total_steps,), dtype=np.int16)
    actions = np.empty((total_steps,), dtype=np.int64)
    seeds = np.array([w["seed"] for w in wins_data], dtype=np.int64)
    win_decks = np.array([w["deck"] for w in wins_data])
    win_antes = np.array([w["ante"] for w in wins_data], dtype=np.int16)
    pos = 0
    for w in wins_data:
        for c, a in zip(w["cands"], w["actions"]):
            n_legal[pos] = int(c["n_legal"])
            actions[pos] = int(a)
            pos += 1
    packed["n_legal"] = n_legal
    packed["actions"] = actions
    packed["seeds"] = seeds
    packed["decks"] = win_decks
    packed["antes"] = win_antes
    packed["aux_card_bits"] = np.concatenate([w["aux_card_bits"] for w in wins_data], axis=0)
    packed["aux_log_score"] = np.concatenate([w["aux_log_score"] for w in wins_data], axis=0)
    packed["aux_debuffed"] = np.concatenate([w["aux_debuffed"] for w in wins_data], axis=0)
    packed["aux_valid"] = np.concatenate([w["aux_valid"] for w in wins_data], axis=0)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **packed)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    dt = time.perf_counter() - t0
    print(
        f"\nSaved {len(wins_data)} trajectories ({total_steps:,} steps, "
        f"{total_steps/len(wins_data):.1f} steps/run) to {out_path} ({size_mb:.1f} MB) in {dt:.1f}s."
    )
    print("Runs by deck:", dict(deck_wins.most_common()))
    print("Max Ante dist:", dict(sorted(ante_counts.items())))


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-Deck Balatro Lookahead Teacher & SFT Generator")
    p.add_argument("--deck", type=str, default="b_checkered", help="Deck key or 'all' for all 15 decks")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--min-ante", type=int, default=9, help="Min Ante reached to keep (>9 enables Endless mode)")
    p.add_argument("--benchmark", type=int, default=0, help="Benchmark win rate on N unseen seeds")
    p.add_argument("--generate", type=int, default=0, help="Generate N qualifying trajectories for SFT")
    p.add_argument("--target-steps", type=int, default=0, help="Generate qualifying runs until >= N steps")
    p.add_argument("--out", type=str, default="data/sft_wins.npz")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--start-seed", type=int, default=10_000)
    args = p.parse_args()

    decks = list(ALL_DECKS) if args.deck.lower() == "all" else [args.deck]
    if args.benchmark > 0:
        benchmark(args.benchmark, decks, args.stake, args.workers, args.start_seed, args.min_ante)
    if args.generate > 0 or args.target_steps > 0:
        generate_dataset(
            args.generate,
            args.target_steps,
            args.out,
            decks,
            args.stake,
            args.workers,
            args.start_seed,
            args.min_ante,
        )
    if args.benchmark == 0 and args.generate == 0 and args.target_steps == 0:
        benchmark(60, decks, args.stake, args.workers, args.start_seed, args.min_ante)


if __name__ == "__main__":
    main()
