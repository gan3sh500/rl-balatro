"""Small Entity Transformer Actor-Critic for Balatro (jackdaw-balatro).

Architecture overview:
- Encodes the 31-token Balatro state (1 global + 8 hand cards + 5 jokers +
  2 consumables + 10 shop items + 5 pack cards) into a shared `d_model` space,
  including learned embeddings for Balatro's catalog IDs (jokers, tarots,
  planets, vouchers, boosters).
- Runs a Pre-LN Transformer Encoder with attention padding masks so empty
  entity slots are ignored.
- Critic head: predicts scalar state value V(s) from the transformed global token.
- Factored Actor heads: produce semantic scores for
    1. Action type (23 ActionTypes)
    2. Entity targets (per entity token x 4 semantic roles: use/buy, sell, swap L/R)
    3. Hand-card selection (per hand card x 3 contexts: play, discard, consumable)
       plus card-count preferences (1..5 cards).
  Any dynamic list of legal FactoredActions from Jackdaw's action table is scored
  purely via fast batched tensor ops and sampled with `Categorical(logits=...)`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from jackdaw.engine.data import load as _load_jackdaw_data
from jackdaw.env import ActionType
from jackdaw.env.observation import (
    D_CONSUMABLE,
    D_GLOBAL,
    D_JOKER,
    D_PLAYING_CARD,
    D_SHOP,
    NUM_CENTER_KEYS,
    center_key_id,
)
from jackdaw.env.rust_gym import MAX_ACTIONS

NUM_ACTION_TYPES = 23
D_CONTENT_TABLE = 36
MAX_PLAY_PREVIEW = 200
D_CAND_PREVIEW = 10

# v4.4 Rich Human-Visible State dimensions
MAX_JOKER_RICH = 8
D_JOKER_RICH = 19        # 15 base + 4 dynamic scaling (chips, mult, xmult, counter/econ)
D_EXTRA_GLOBAL = 20      # [sm_tag, bg_tag, fool_cid, n_jokers/8] + 16 remaining-deck stats
D_ENT_ECON = 4           # [cost/15, sell_cost/10, affordable, has_free_slot]
D_THREAT = 6             # v4.6 Boss DPS Threat Meter (peak_dps, boss_chips, deficit, panic_spend, pre_boss, empty_j)
OFF_EXTRA_JOKER = 31     # Tokens 31..33 hold Joker slots 5..7 (Negatives) without shifting 0..30!
NUM_TOKENS_RICH = 34     # 31 base + 3 extra Negative Joker slots

_TAG_KEY_TO_ID: dict[str, int] = {
    k: i for i, k in enumerate(sorted(_load_jackdaw_data("tags")), start=1)
}
NUM_TAGS: int = len(_TAG_KEY_TO_ID)  # 24

_EDITION_MAP = {"e_foil": 1, "e_holo": 2, "e_polychrome": 3, "e_negative": 4}
_FOOL_CID: int = center_key_id("c_fool")


def tag_key_id(key: str | None) -> int:
    return _TAG_KEY_TO_ID.get(key or "", 0)

_PROB_JOKER_KEYS = frozenset({
    "j_bloodstone", "j_space", "j_misprint", "j_business", "j_8_ball",
    "j_reserved_parking", "j_hallucination", "j_gros_michel", "j_cavendish", "j_oops",
})

# Static semantic mechanic sets used to build the frozen (NUM_CENTER_KEYS+1, 36) content_table
_XMULT_KEYS = frozenset({
    "j_photograph", "j_bloodstone", "j_baron", "j_triboulet", "j_steel_joker", "j_glass",
    "j_cavendish", "j_card_sharp", "j_acrobat", "j_drivers_license", "j_seeing_double",
    "j_the_duo", "j_the_trio", "j_the_family", "j_the_order", "j_the_tribe", "j_baseball",
    "j_ancient", "j_idol", "j_blackboard", "j_flower_pot", "j_hologram", "j_constellation",
    "j_vampire", "j_obelisk", "j_lucky_cat", "j_campfire", "j_canio", "j_yorick",
    "j_hit_the_road", "j_madness", "j_stencil", "j_throwback", "j_ramen", "j_loyalty_card",
    "j_cat", "j_caino", "m_glass", "m_steel", "e_polychrome",
})
_RETRIGGER_COPY_KEYS = frozenset({
    "j_blueprint", "j_brainstorm", "j_hanging_chad", "j_sock_and_buskin", "j_dusk",
    "j_hack", "j_seltzer", "j_mime", "j_oops", "j_invisible",
})
_ECON_KEYS = frozenset({
    "j_egg", "j_golden", "j_cloud_9", "j_rocket", "j_to_the_moon", "j_delayed_grat",
    "j_business", "j_faceless", "j_todo_list", "j_reserved_parking", "j_mail", "j_matador",
    "j_satellite", "j_rough_gem", "j_midas_mask", "j_trading", "j_chaos", "j_credit_card",
    "j_gift", "j_ticket", "j_bull", "j_bootstraps", "c_temperance", "c_hermit",
    "v_seed_money", "v_money_tree", "v_clearance_sale", "v_liquidation",
    "v_reroll_surplus", "v_reroll_glut", "m_gold", "m_lucky",
})
_SCALING_KEYS = frozenset({
    "j_green_joker", "j_ride_the_bus", "j_supernova", "j_runner", "j_square", "j_castle",
    "j_wee", "j_trousers", "j_flash", "j_red_card", "j_ceremonial", "j_fortune_teller",
    "j_constellation", "j_hologram", "j_vampire", "j_obelisk", "j_lucky_cat", "j_campfire",
    "j_caino", "j_canio", "j_yorick", "j_throwback", "j_steel_joker", "j_glass", "j_madness",
    "j_bull", "j_bootstraps", "j_swashbuckler", "j_erosion", "j_abstract", "j_egg",
    "j_rocket", "j_hiker", "j_stone", "j_blue_joker", "j_spare_trousers", "j_hit_the_road",
})
_DECK_MANIP_KEYS = frozenset({
    "j_dna", "j_trading", "j_hiker", "j_midas_mask", "j_vampire", "j_smeared",
    "j_four_fingers", "j_shortcut", "j_splash", "j_pareidolia", "j_marble", "j_certificate",
    "j_vagabond", "j_cartomancer", "j_superposition", "j_8_ball", "j_hallucination",
    "j_sixth_sense", "j_seance", "j_burnt", "j_space", "j_astronomer",
})
_SYNERGY_KEYS = frozenset({
    "j_photograph", "j_scary_face", "j_smiley", "j_sock_and_buskin", "j_baron", "j_triboulet",
    "j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_rough_gem", "j_ancient", "j_idol",
    "j_droll", "j_crafty", "j_the_tribe", "j_lusty_joker", "j_wrathful_joker",
    "j_greedy_joker", "j_gluttenous_joker", "j_walkie_talkie", "j_even_steven",
    "j_odd_todd", "j_scholar", "j_fibonacci", "j_shoot_the_moon", "j_business", "j_faceless",
    "j_reserved_parking", "j_midas_mask", "j_seeing_double", "j_flower_pot", "j_blackboard",
})


def build_content_table() -> torch.Tensor:
    """Build deterministic frozen `(NUM_CENTER_KEYS + 1, D_CONTENT_TABLE)` semantic feature table.

    Row 0 is all zeros (padding). Rows 1..NUM_CENTER_KEYS encode item set, rarity, cost,
    compatibility flags, booster kind/size, mechanical categories (chips/+mult/xmult/retrigger/
    econ/scaling/deck-manip/synergy), and normalized config magnitudes from Jackdaw's centers.json.
    """
    centers = _load_jackdaw_data("centers")
    table = np.zeros((NUM_CENTER_KEYS + 1, D_CONTENT_TABLE), dtype=np.float32)

    set_map = {
        "Joker": 0, "Tarot": 1, "Planet": 2, "Spectral": 3,
        "Voucher": 4, "Booster": 5, "Enhanced": 6,
    }
    kind_map = {"Arcana": 0, "Buffoon": 1, "Celestial": 2, "Spectral": 3, "Standard": 4}

    for key, info in centers.items():
        cid = center_key_id(key)
        if cid <= 0 or cid > NUM_CENTER_KEYS:
            continue
        row = table[cid]
        cset = info.get("set")
        row[set_map.get(cset, 7)] = 1.0

        rarity = int(info.get("rarity") or 0)
        if 1 <= rarity <= 4:
            row[7 + rarity] = 1.0

        cost = float(info.get("cost") or 0.0)
        row[12] = min(cost / 10.0, 2.0)
        row[13] = 1.0 if info.get("blueprint_compat") else 0.0
        row[14] = 1.0 if info.get("eternal_compat") else 0.0
        row[15] = 1.0 if info.get("perishable_compat") else 0.0

        bkind = info.get("kind")
        if bkind in kind_map:
            row[16 + kind_map[bkind]] = 1.0

        cfg = info.get("config")
        cfg_d = cfg if isinstance(cfg, dict) else {}
        extra_v = cfg_d.get("extra")
        extra_d = extra_v if isinstance(extra_v, dict) else {}
        eff = str(info.get("effect") or "")

        row[21] = float(cfg_d.get("choose") or 0.0) / 2.0
        if cset == "Booster" and isinstance(extra_v, (int, float)):
            row[22] = float(extra_v) / 5.0

        chips_val = float(cfg_d.get("t_chips") or cfg_d.get("bonus") or extra_d.get("chips") or 0.0)
        mult_val = float(cfg_d.get("mult") or cfg_d.get("t_mult") or extra_d.get("mult") or extra_d.get("s_mult") or 0.0)
        xmult_val = float(cfg_d.get("Xmult") or cfg_d.get("x_mult") or extra_d.get("Xmult") or extra_d.get("x_mult") or 0.0)

        # Mechanical category tags
        if chips_val > 0 or "Chips" in eff or key in ("j_banner", "j_blue_joker", "j_bull", "j_castle", "j_ice_cream", "j_odd_todd", "j_runner", "j_scary_face", "j_scholar", "j_sly", "j_square", "j_stone", "j_stuntman", "j_wee", "j_wily", "j_clever", "j_devious", "j_crafty", "j_hiker", "j_arrowhead", "j_walkie_talkie", "e_foil", "m_bonus", "m_stone"):
            row[23] = 1.0
        if mult_val > 0 or ("Mult" in eff and "X" not in eff) or key in ("j_green_joker", "j_ride_the_bus", "j_supernova", "j_abstract", "j_swashbuckler", "j_erosion", "j_flash", "j_red_card", "j_ceremonial", "j_fortune_teller", "j_trousers", "j_spare_trousers", "j_bootstraps", "j_gros_michel", "j_popcorn", "j_mystic_summit", "j_misprint", "j_half", "j_even_steven", "j_fibonacci", "j_smiley", "j_onyx_agate", "j_raised_fist", "j_shoot_the_moon", "j_abstract", "e_holo", "m_mult"):
            row[24] = 1.0
        if xmult_val > 1.0 or "X3" in eff or key in _XMULT_KEYS:
            row[25] = 1.0
        if "Copycat" in eff or key in _RETRIGGER_COPY_KEYS:
            row[26] = 1.0
        if "Dollar" in eff or "Payout" in eff or "dollars" in extra_d or key in _ECON_KEYS:
            row[27] = 1.0
        if key in _SCALING_KEYS or (cset == "Joker" and info.get("perishable_compat") is False):
            row[28] = 1.0
        if any(k in cfg_d for k in ("mod_conv", "suit_conv", "remove_card", "max_highlighted")) or eff in ("Enhance", "Suit Conversion", "Card Conversion", "Card Removal") or key in _DECK_MANIP_KEYS:
            row[29] = 1.0
        if "hand_type" in cfg_d or "type" in cfg_d or "Suit" in eff or "Face" in eff or key in _SYNERGY_KEYS:
            row[30] = 1.0

        # Normalized magnitudes
        row[31] = float(np.log1p(max(0.0, cost))) / 3.0
        row[32] = float(cfg_d.get("max_highlighted") or 0.0) / 5.0
        row[33] = float(np.log1p(max(0.0, xmult_val))) / 2.0
        row[34] = float(np.log1p(max(0.0, mult_val))) / 4.0
        row[35] = float(np.log1p(max(0.0, chips_val))) / 5.0

    return torch.from_numpy(table)

# Contiguous IDs for all 30 Balatro Blinds (1..30; 0 = unknown/none)
_BLIND_KEY_TO_ID: dict[str, int] = {
    k: i for i, k in enumerate(sorted(_load_jackdaw_data("blinds")), start=1)
}
NUM_BLINDS: int = len(_BLIND_KEY_TO_ID)  # 30
AUX_PLAY_SAMPLES: int = 8  # Contrastive candidate PlayHand score targets per step in SFT


def blind_key_id(key: str) -> int:
    return _BLIND_KEY_TO_ID.get(key, 0)

# Token layout inside the 31-token Transformer sequence:
#   0      : global context
#   1..8   : hand_card  (max 8)
#   9..13  : joker      (max 5)
#   14..15 : consumable (max 2)
#   16..25 : shop_item  (max 10)
#   26..30 : pack_card  (max 5)
OFF_HAND = 1
OFF_JOKER = 9
OFF_CONS = 14
OFF_SHOP = 16
OFF_PACK = 26
NUM_TOKENS = 31

MAX_HAND = 8
MAX_JOKER = 5
MAX_CONS = 2
MAX_SHOP = 10
MAX_PACK = 5

# Shop item set IDs from jackdaw's observation encoder (row[1] == set_id / 9.0)
_SHOP_SET_VOUCHER = 6
_SHOP_SET_BOOSTER = 7

# Semantic entity roles so "buy/use" and "sell" or "swap" don't share one scalar per entity
ROLE_USE_OR_BUY = 0
ROLE_SELL = 1
ROLE_SWAP_LEFT = 2
ROLE_SWAP_RIGHT = 3
NUM_ENTITY_ROLES = 4

# Card-selection contexts
CARD_CTX_PLAY = 0
CARD_CTX_DISCARD = 1
CARD_CTX_CONSUMABLE = 2
NUM_CARD_CTX = 3


def enrich_pack_cards_inplace(pack_arr: np.ndarray, game) -> None:
    """Write booster-pack item catalog IDs into unused padding slot `pack_arr[:, 14]`.

    Jackdaw's v1 observation encoder encodes pack cards with playing-card features
    only, leaving Buffoon/Celestial/Arcana/Spectral pack choices blank. Populating
    `feat[14] = center_key_id(card.key) / NUM_CENTER_KEYS` lets the Transformer
    identify Jokers, Planets (like Jupiter), Tarots, and Spectrals inside packs
    using its shared `catalog_emb` table.
    """
    pack_cards = game.pack_cards
    n = min(len(pack_cards), pack_arr.shape[0])
    for i in range(n):
        key = pack_cards[i].key
        if key and key != "c_base":
            pack_arr[i, 14] = center_key_id(key) / float(NUM_CENTER_KEYS)


class BossBlindCache:
    """Tiny per-env cache of the current Ante's Boss Blind ID, target chips, Skip Tags & DPS.

    Reading `game.player_view(0)["blinds"]` once per Ante (~0.3 ms) — and automatically
    refreshing whenever `RerollBoss` spends money in BlindSelect — keeps PPO rollouts at
    full speed while exposing the exact upcoming Boss Blind, its chip target (e.g. 300k
    Violet Vessel, 2x Wall, 1-hand Needle), and empirical build DPS for the Threat Meter.
    """

    def __init__(self) -> None:
        self._key: tuple[str, int] | None = None
        self._boss_id: int = 0
        self._boss_key: str = ""
        self._boss_chips: float = 600.0
        self._small_tag_id: int = 0
        self._big_tag_id: int = 0
        self._joker_slots: int = 5
        self._is_pre_boss: bool = False
        self._last_bs_dollars: int | None = None
        # Empirical peak single-hand DPS tracking (last completed round + current round)
        self._cur_round: int = -1
        self._cur_round_peak: float = 0.0
        self._prev_round_peak: float = 0.0

    def clone_dps(self) -> float:
        return max(self._cur_round_peak, self._prev_round_peak)

    def seed_dps(self, peak_dps: float) -> None:
        self._prev_round_peak = max(0.0, float(peak_dps))
        self._cur_round_peak = 0.0
        self._cur_round = -1

    def invalidate_boss(self) -> None:
        self._boss_id = 0
        self._key = None

    def update_dps(self, game, cand_preview: np.ndarray | None = None) -> None:
        rnd = int(game.round)
        if rnd != self._cur_round:
            if self._cur_round >= 0 and self._cur_round_peak > 0.0:
                self._prev_round_peak = self._cur_round_peak
            self._cur_round = rnd
            self._cur_round_peak = 0.0
        ls = getattr(game, "last_score", None)
        if ls is not None:
            tot = float(getattr(ls, "total", ls) or 0.0)
            if tot > self._cur_round_peak:
                self._cur_round_peak = tot
        if cand_preview is not None and len(cand_preview) > 0:
            # Recover max rolls="low" score in hand (col 0 = log1p(tot_lo)/15.0)
            max_log = float(cand_preview[:, 0].max()) * 15.0
            if max_log > 0.0:
                est_tot = float(np.expm1(min(max_log, 25.0)))
                if est_tot > self._cur_round_peak:
                    self._cur_round_peak = est_tot

    def _refresh_ante(self, game) -> None:
        try:
            pv = game.player_view(0)
            blinds = pv.get("blinds") or {}
            boss_d = blinds.get("Boss") or {}
            boss_key = str(boss_d.get("key") or "")
            sm_d = blinds.get("Small") or {}
            bg_d = blinds.get("Big") or {}
            self._boss_key = boss_key
            self._boss_id = blind_key_id(boss_key)
            self._boss_chips = max(300.0, float(boss_d.get("chips") or 600.0))
            self._small_tag_id = tag_key_id(sm_d.get("tag"))
            self._big_tag_id = tag_key_id(bg_d.get("tag"))
            self._joker_slots = int((pv.get("game") or {}).get("joker_slots", 5))
            # True when Small & Big are no longer upcoming/select (next blind IS the Boss!)
            bg_state = str(bg_d.get("state") or "")
            self._is_pre_boss = bg_state in ("Defeated", "Skipped") or str(boss_d.get("state") or "") == "Select"
            self._key = (str(game.seed), int(game.ante))
        except Exception:
            pass

    def _maybe_refresh_on_reroll_or_ante(self, game, force_refresh: bool = False) -> None:
        cache_key = (str(game.seed), int(game.ante))
        # Detect RerollBoss (costs $10 in BlindSelect while seed & ante stay identical!)
        phase_str = str(getattr(game, "phase", ""))
        in_blind_select = "BLIND_SELECT" in phase_str or "BlindSelect" in phase_str
        rerolled_boss = False
        if in_blind_select:
            d_now = int(game.dollars)
            if self._last_bs_dollars is not None and d_now < self._last_bs_dollars and self._key == cache_key:
                rerolled_boss = True
            self._last_bs_dollars = d_now
        else:
            self._last_bs_dollars = None

        if force_refresh or rerolled_boss or self._key != cache_key or self._boss_id == 0:
            self._refresh_ante(game)

    def get_boss_id(self, game, force_refresh: bool = False) -> int:
        # Fast path (~13 us): when inside an active Boss Blind, read directly from game.blind
        cache_key = (str(game.seed), int(game.ante))
        b_key = game.blind.key
        if b_key and b_key not in ("bl_small", "bl_big"):
            bid = blind_key_id(b_key)
            if bid > 0:
                if self._key != cache_key:
                    self._small_tag_id = 0
                    self._big_tag_id = 0
                    self._key = cache_key
                self._boss_key = str(b_key)
                self._boss_id = bid
                self._boss_chips = max(300.0, float(game.blind.chips))
                self._is_pre_boss = True
                return bid

        self._maybe_refresh_on_reroll_or_ante(game, force_refresh=force_refresh)
        return self._boss_id

    def get_meta(self, game, force_refresh: bool = False) -> tuple[int, int, int, int]:
        """Return `(boss_id, small_tag_id, big_tag_id, joker_slots)` cached per Ante."""
        self._maybe_refresh_on_reroll_or_ante(game, force_refresh=force_refresh)
        b_key = game.blind.key
        if b_key and b_key not in ("bl_small", "bl_big"):
            bid = blind_key_id(b_key)
            if bid > 0:
                self._boss_key = str(b_key)
                self._boss_id = bid
                self._boss_chips = max(300.0, float(game.blind.chips))
                self._is_pre_boss = True
        return self._boss_id, self._small_tag_id, self._big_tag_id, self._joker_slots

    def compute_threat_features(
        self, game, cand_preview: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute 6-dim Boss DPS Threat Meter (100% public player info, zero seed peeking).

        Features:
          [0] log1p(peak_hand_dps) / 15.0         - empirical single-hand score of our build
          [1] log1p(upcoming_boss_chips) / 15.0   - exact visible target of this Ante's Boss
          [2] dps_deficit                         - log gap vs Boss target/hand (Needle -> 1 hand!)
          [3] panic_spend                         - max(0, dps_deficit) * log1p(surplus_cash > $25)
          [4] is_pre_boss                         - 1.0 when next blind IS the Boss Blind
          [5] empty_joker_slots / 5.0             - unfilled Joker slots while facing Boss
        """
        self._maybe_refresh_on_reroll_or_ante(game)
        self.update_dps(game, cand_preview=cand_preview)

        # Update is_pre_boss cleanly during Shop after beating Big Blind (round % 3 == 2)
        b_key = str(game.blind.key or "")
        in_boss = bool(b_key and b_key not in ("bl_small", "bl_big"))
        if in_boss:
            self._boss_key = b_key
            self._boss_chips = max(300.0, float(game.blind.chips))
            is_pre_boss = 1.0
        else:
            # In Balatro: Small -> round_in_ante 1, Big -> 2, Boss -> 3. After Big finishes,
            # blind.key is still bl_big during RoundEval/Shop!
            is_pre_boss = 1.0 if (b_key == "bl_big" or self._is_pre_boss) else 0.0

        peak_dps = max(self._cur_round_peak, self._prev_round_peak, 50.0)
        boss_chips = max(300.0, float(self._boss_chips))
        # The Needle gives only 1 hand -> full Boss chips must be cleared in ONE hand!
        if self._boss_key == "bl_needle":
            eff_hands = 1.0
        else:
            hl = int(game.hands_left)
            eff_hands = float(hl) if (in_boss and hl > 0) else 4.0

        needed_per_hand = boss_chips / max(eff_hands, 1.0)
        log_peak = float(np.log1p(peak_dps))
        log_boss = float(np.log1p(boss_chips))
        deficit = float(np.clip((np.log1p(needed_per_hand) - log_peak) / 5.0, -1.5, 2.0))
        surplus_cash = max(0.0, float(game.dollars) - 25.0)
        panic_spend = float(np.clip(max(0.0, deficit) * np.log1p(surplus_cash) / 5.0, 0.0, 2.5))
        empty_j = max(0, 5 - len(game.jokers)) / 5.0

        return np.array(
            [
                min(log_peak / 15.0, 2.5),
                min(log_boss / 15.0, 2.5),
                deficit,
                panic_spend,
                is_pre_boss,
                empty_j,
            ],
            dtype=np.float32,
        )


def _joker_dynamic_channels(joker) -> tuple[float, float, float, float]:
    """Extract 4 explicit dynamic scaling channels from a live Jackdaw Joker object.

    Returns `(log1p_chips/5, log1p_mult/4, log1p_xmult_above_1/2, counter_or_econ/10)`.
    """
    ab = joker.ability
    ex = ab.get("extra")
    ex_d = ex if isinstance(ex, dict) else {}

    chips = max(0.0, float(ab.get("t_chips") or 0.0) + float(ab.get("bonus") or 0.0))
    if "chips" in ex_d and isinstance(ex_d["chips"], (int, float)):
        chips = max(chips, float(ex_d["chips"]))

    mult = max(0.0, float(ab.get("mult") or 0.0) + float(ab.get("t_mult") or 0.0))
    if "mult" in ex_d and isinstance(ex_d["mult"], (int, float)):
        mult = max(mult, float(ex_d["mult"]))

    xmult = max(1.0, float(ab.get("x_mult") or 1.0), float(ab.get("caino_xmult") or 1.0))
    if "x_mult" in ex_d and isinstance(ex_d["x_mult"], (int, float)):
        xmult = max(xmult, float(ex_d["x_mult"]))
    if "Xmult" in ex_d and isinstance(ex_d["Xmult"], (int, float)):
        xmult = max(xmult, float(ex_d["Xmult"]))

    counter = float(ab.get("extra_value") or 0.0) + float(ab.get("h_size") or 0.0) + float(ab.get("d_size") or 0.0)
    if isinstance(ex, (int, float)):
        counter += float(ex)
    elif "dollars" in ex_d and isinstance(ex_d["dollars"], (int, float)):
        counter += float(ex_d["dollars"])

    return (
        min(float(np.log1p(max(0.0, chips))) / 5.0, 2.5),
        min(float(np.log1p(max(0.0, mult))) / 4.0, 2.5),
        min(float(np.log1p(max(0.0, xmult - 1.0))) / 2.0, 2.5),
        float(np.clip(counter / 10.0, -2.0, 3.0)),
    )


def extract_rich_obs(
    obs: dict[str, np.ndarray],
    game,
    boss_cache: BossBlindCache | None = None,
) -> dict[str, np.ndarray]:
    """Extract compact v4.4 human-visible features (`extra_global`, `joker_rich`, `ent_econ`).

    Zero Rust fork needed (< 0.04 ms/step). Adds:
    - Small & Big Skip Tag IDs + The Fool's last Tarot/Planet ID
    - 16-dim live remaining-deck suit/rank/enhancement/seal composition (`game.deck`)
    - 19-dim Joker features across up to 8 slots (un-blinds Negative Jokers 6..8 + dynamic scaling!)
    - 4-dim per-entity economy vector (`cost`, `sell_cost`, `affordable`, `has_free_slot`)
    """
    if boss_cache is not None:
        _bid, sm_tag, bg_tag, base_j_slots = boss_cache.get_meta(game)
    else:
        sm_tag, bg_tag, base_j_slots = 0, 0, 5

    # Only query The Fool's last_tarot_planet when c_fool is visible in consumables/shop/pack
    fool_cid = 0
    jokers = game.jokers
    cons = game.consumables
    pack = game.pack_cards
    shop_jokers = game.shop_jokers
    has_fool = (
        any(c.key == "c_fool" for c in cons)
        or any(c.key == "c_fool" for c in pack)
        or any(c.key == "c_fool" for c in shop_jokers)
    )
    if has_fool:
        try:
            ltp = (game.player_view(0).get("game") or {}).get("last_tarot_planet")
            if ltp:
                fool_cid = center_key_id(str(ltp))
        except Exception:
            pass

    extra_global = np.zeros((D_EXTRA_GLOBAL,), dtype=np.float32)
    extra_global[0] = float(sm_tag)
    extra_global[1] = float(bg_tag)
    extra_global[2] = float(fool_cid)
    n_j_total = len(jokers)
    extra_global[3] = min(n_j_total, MAX_JOKER_RICH) / float(MAX_JOKER_RICH)

    # 16-dim live remaining-deck composition (public player info in Balatro!)
    deck = game.deck
    dlen = len(deck)
    inv_d = 1.0 / max(dlen, 1)
    suit_cnt = [0, 0, 0, 0]  # Hearts, Diamonds, Clubs, Spades
    n_face = n_ace = n_low = 0
    n_steel = n_gold = n_glass = n_lucky = n_other_enh = 0
    n_blue = n_red = n_gp_seal = 0
    for c in deck:
        s = c.suit
        if s == "Hearts":
            suit_cnt[0] += 1
        elif s == "Diamonds":
            suit_cnt[1] += 1
        elif s == "Clubs":
            suit_cnt[2] += 1
        elif s == "Spades":
            suit_cnt[3] += 1
        r = c.rank
        if r in ("Jack", "Queen", "King"):
            n_face += 1
        elif r == "Ace":
            n_ace += 1
        elif r in ("2", "3", "4", "5"):
            n_low += 1
        ck = c.key
        if ck == "m_steel":
            n_steel += 1
        elif ck == "m_gold":
            n_gold += 1
        elif ck == "m_glass":
            n_glass += 1
        elif ck == "m_lucky":
            n_lucky += 1
        elif ck != "c_base":
            n_other_enh += 1
        sl = c.seal
        if sl == "Blue":
            n_blue += 1
        elif sl == "Red":
            n_red += 1
        elif sl in ("Gold", "Purple"):
            n_gp_seal += 1

    extra_global[4] = suit_cnt[0] * inv_d
    extra_global[5] = suit_cnt[1] * inv_d
    extra_global[6] = suit_cnt[2] * inv_d
    extra_global[7] = suit_cnt[3] * inv_d
    extra_global[8] = n_face * inv_d
    extra_global[9] = n_ace * inv_d
    extra_global[10] = n_low * inv_d
    extra_global[11] = min(n_steel / 10.0, 2.0)
    extra_global[12] = min(n_gold / 10.0, 2.0)
    extra_global[13] = min(n_glass / 10.0, 2.0)
    extra_global[14] = min(n_lucky / 10.0, 2.0)
    extra_global[15] = min(n_other_enh / 10.0, 2.0)
    extra_global[16] = min(n_blue / 5.0, 2.0)
    extra_global[17] = min(n_red / 5.0, 2.0)
    extra_global[18] = min(n_gp_seal / 5.0, 2.0)
    extra_global[19] = min(dlen / 52.0, 2.0)

    # 8 x 19 Joker features (base 15 + 4 dynamic scaling channels; un-blinds slots 5..7!)
    joker_rich = np.zeros((MAX_JOKER_RICH, D_JOKER_RICH), dtype=np.float32)
    joker_rich[:MAX_JOKER, :D_JOKER] = obs["joker"]
    n_neg = sum(1 for j in jokers if j.edition == "e_negative")
    eff_j_slots = max(base_j_slots, 5) + n_neg
    for idx in range(min(n_j_total, MAX_JOKER_RICH)):
        j = jokers[idx]
        if idx >= MAX_JOKER:
            # Populate base 15 dims for Negative/extra Jokers in slots 5..7
            joker_rich[idx, 0] = center_key_id(j.key) / float(NUM_CENTER_KEYS)
            joker_rich[idx, 2] = _EDITION_MAP.get(str(j.edition or ""), 0) / 4.0
            joker_rich[idx, 3] = min(float(j.sell_cost) / 10.0, 2.0)
            joker_rich[idx, 4] = 1.0 if j.debuff else 0.0
            joker_rich[idx, 5] = 1.0 if j.eternal else 0.0
            joker_rich[idx, 6] = 1.0 if j.perishable else 0.0
            joker_rich[idx, 7] = 1.0 if j.rental else 0.0
            joker_rich[idx, 9] = 1.0 if j.face_down else 0.0
        c0, c1, c2, c3 = _joker_dynamic_channels(j)
        joker_rich[idx, 15] = c0
        joker_rich[idx, 16] = c1
        joker_rich[idx, 17] = c2
        joker_rich[idx, 18] = c3

    # 34 x 4 Per-entity economy features [cost/15, sell_cost/10, affordable, has_free_slot]
    ent_econ = np.zeros((NUM_TOKENS_RICH, D_ENT_ECON), dtype=np.float32)
    dollars = float(game.dollars)
    # Jokers (0..4 at OFF_JOKER..OFF_JOKER+4, 5..7 at OFF_EXTRA_JOKER..OFF_EXTRA_JOKER+2)
    for idx in range(min(n_j_total, MAX_JOKER_RICH)):
        tok = (OFF_JOKER + idx) if idx < MAX_JOKER else (OFF_EXTRA_JOKER + idx - MAX_JOKER)
        ent_econ[tok, 1] = min(float(jokers[idx].sell_cost) / 10.0, 2.0)
        ent_econ[tok, 2] = 1.0
        ent_econ[tok, 3] = 0.0 if jokers[idx].eternal else 1.0  # sellable flag for owned jokers
    # Consumables
    n_cons = len(cons)
    for idx in range(min(n_cons, MAX_CONS)):
        tok = OFF_CONS + idx
        ent_econ[tok, 1] = min(float(cons[idx].sell_cost) / 10.0, 2.0)
        ent_econ[tok, 2] = 1.0
        ent_econ[tok, 3] = 1.0
    # Shop items (obs["shop_item"]: row[1]=set/9, row[2]=cost/10, row[3]=affordable, row[5]=edition/4)
    n_shop = int(obs["entity_counts"][3])
    joker_has_room = n_j_total < eff_j_slots
    cons_has_room = n_cons < MAX_CONS
    for r in range(min(n_shop, MAX_SHOP)):
        tok = OFF_SHOP + r
        s_row = obs["shop_item"][r]
        cost_est = float(s_row[2]) * 10.0
        set_id = int(round(float(s_row[1]) * 9.0))
        ed_id = int(round(float(s_row[5]) * 4.0))
        ent_econ[tok, 0] = min(cost_est / 15.0, 2.0)
        ent_econ[tok, 2] = 1.0 if (float(s_row[3]) > 0.5 or dollars >= cost_est) else 0.0
        if set_id == 0:  # Joker
            ent_econ[tok, 3] = 1.0 if (joker_has_room or ed_id == 4) else 0.0
        elif set_id in (1, 2, 3):  # Tarot / Planet / Spectral
            ent_econ[tok, 3] = 1.0 if cons_has_room else 0.0
        else:  # Voucher / Booster / Playing card
            ent_econ[tok, 3] = 1.0
    # Pack cards (free to pick once pack is open)
    n_pack = int(obs["entity_counts"][4])
    for r in range(min(n_pack, MAX_PACK)):
        tok = OFF_PACK + r
        ent_econ[tok, 2] = 1.0
        ent_econ[tok, 3] = 1.0

    return {
        "extra_global": extra_global.astype(np.float16),
        "joker_rich": joker_rich.astype(np.float16),
        "ent_econ": ent_econ.astype(np.float16),
    }


def enrich_obs_inplace(
    obs: dict[str, np.ndarray],
    game,
    boss_cache: BossBlindCache | None = None,
    force_boss_refresh: bool = False,
) -> None:
    """Enrich a single-env observation dict with Pack item IDs + Boss Blind ID.

    - Writes booster-pack item catalog IDs into `obs["pack_card"][:, 14]` (padding).
    - Writes active or upcoming Boss Blind ID (`1..30 / 30`) into `obs["global"][5]`
      (the unused `GAME_OVER` phase one-hot slot, which is always 0.0 on live steps).
    """
    if obs["entity_counts"][4] > 0:
        enrich_pack_cards_inplace(obs["pack_card"], game)
    if boss_cache is not None:
        bid = boss_cache.get_boss_id(game, force_refresh=force_boss_refresh)
    else:
        b_key = game.blind.key
        if b_key and b_key not in ("bl_small", "bl_big"):
            bid = blind_key_id(b_key)
        else:
            try:
                pv = game.player_view(0)
                boss_key = str(((pv.get("blinds") or {}).get("Boss") or {}).get("key") or "")
                bid = blind_key_id(boss_key)
            except Exception:
                bid = 0
    obs["global"][5] = bid / float(NUM_BLINDS)


def compute_cand_previews(
    game,
    raw_table: list[tuple[int, int | None, list[int] | None]],
) -> np.ndarray | None:
    """Compute exact deterministic score previews for all legal PlayHand candidates (v4.3).

    Uses ``rolls="low"`` (guaranteed floor, zero RNG leakage) plus ``rolls="high"``
    (probabilistic ceiling for Bloodstone / Lucky / Space / Misprint / etc. — only called
    when a probabilistic Joker or Lucky card is actually present!).

    Returns a ``(MAX_PLAY_PREVIEW, D_CAND_PREVIEW)`` float16 array, or ``None`` if no
    ``PlayHand`` actions exist in ``raw_table`` (zero overhead on Shop/Pack/Blind-select).
    """
    limit = min(len(raw_table), MAX_PLAY_PREVIEW)
    play_idxs: list[tuple[int, list[int]]] = []
    for k in range(limit):
        t, _ent, cards = raw_table[k]
        if t == ActionType.PlayHand and cards:
            play_idxs.append((k, cards))
    if not play_idxs:
        return None

    rem_chips = max(1.0, float(game.blind.chips) - float(game.chips))
    has_prob = any(j.key in _PROB_JOKER_KEYS for j in game.jokers) or any(
        c.key == "m_lucky" for c in game.hand
    )

    out = np.zeros((MAX_PLAY_PREVIEW, D_CAND_PREVIEW), dtype=np.float32)
    log_lows: list[tuple[int, float]] = []
    best_log_lo = 0.0

    for k, cards in play_idxs:
        try:
            sc_lo = game.preview_play(cards, rolls="low")
            tot_lo = max(0.0, float(sc_lo.total))
            ch_lo = max(0.0, float(sc_lo.chips))
            mu_lo = max(0.0, float(sc_lo.mult))
            deb = bool(getattr(sc_lo, "debuffed", False)) or (tot_lo <= 0.0)
            dol_lo = float(getattr(sc_lo, "dollars", 0.0))
        except Exception:
            continue

        if has_prob:
            try:
                sc_hi = game.preview_play(cards, rolls="high")
                tot_hi = max(tot_lo, float(sc_hi.total))
            except Exception:
                tot_hi = tot_lo
        else:
            tot_hi = tot_lo

        log_lo = float(np.log1p(tot_lo))
        log_hi = float(np.log1p(tot_hi))
        if log_lo > best_log_lo:
            best_log_lo = log_lo
        log_lows.append((k, log_lo))

        row = out[k]
        row[0] = min(log_lo / 15.0, 2.5)
        row[1] = min(float(np.log1p(ch_lo)) / 10.0, 2.5)
        row[2] = min(float(np.log1p(mu_lo)) / 10.0, 2.5)
        row[3] = min(tot_lo / rem_chips, 2.0) * 0.5
        row[4] = 1.0 if tot_lo >= rem_chips else 0.0
        row[5] = 1.0 if deb else 0.0
        row[6] = float(np.clip(dol_lo / 10.0, -1.0, 2.0))
        row[8] = float(np.clip((log_hi - log_lo) / 5.0, 0.0, 2.0))
        row[9] = 1.0 if (tot_hi >= rem_chips and tot_lo < rem_chips) else 0.0

    for k, log_lo in log_lows:
        out[k, 7] = float(np.clip((log_lo - best_log_lo) / 5.0, -2.0, 0.0))

    return out.astype(np.float16)


def sample_aux_play_targets(
    game,
    raw_table: list[tuple[int, int | None, list[int] | None]],
    chosen_act_idx: int,
    rng: np.random.Generator,
    n_samples: int = AUX_PLAY_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute contrastive `preview_play` score targets for SFT auxiliary head training.

    Returns ``(card_bits, log_score, is_debuffed, valid)`` each of shape ``(n_samples,)``.
    Zero cost during PPO or inference — called ONLY during SFT dataset recording!
    """
    card_bits = np.zeros(n_samples, dtype=np.uint8)
    log_score = np.zeros(n_samples, dtype=np.float16)
    is_debuffed = np.zeros(n_samples, dtype=np.uint8)
    valid = np.zeros(n_samples, dtype=np.uint8)

    play_entries = [
        (idx, cards)
        for idx, (t, _ent, cards) in enumerate(raw_table)
        if t == ActionType.PlayHand and cards
    ]
    if not play_entries:
        return card_bits, log_score, is_debuffed, valid

    # Always include chosen PlayHand if applicable, plus a diverse sample across the table
    # (spanning high-scoring, leftmost-card contrasts, and lower/debuffed hands).
    chosen_map = {idx: cards for idx, cards in play_entries}
    picked: list[list[int]] = []
    seen_bits: set[int] = set()

    def _bits_of(cards: list[int]) -> int:
        b = 0
        for c in cards:
            if 0 <= c < MAX_HAND:
                b |= 1 << c
        return b

    def _add(cards: list[int]) -> None:
        b = _bits_of(cards)
        if b > 0 and b not in seen_bits:
            seen_bits.add(b)
            picked.append(cards)

    if chosen_act_idx in chosen_map:
        _add(chosen_map[chosen_act_idx])

    # Evaluate a fast pool of up to 32 plays to guarantee we include the best play,
    # worst/debuffed play (e.g. The Eye / The Psychic), and leftmost-card contrasts!
    pool_size = min(len(play_entries), 32)
    if len(play_entries) <= pool_size:
        pool = [c for _, c in play_entries]
    else:
        idxs = rng.choice(len(play_entries), size=pool_size, replace=False)
        pool = [play_entries[int(i)][1] for i in idxs]

    scored_pool: list[tuple[float, bool, list[int]]] = []
    for cards in pool:
        try:
            sc = game.preview_play(cards)
            tot = float(max(0.0, sc.total))
            deb = bool(getattr(sc, "debuffed", False)) or (tot <= 0.0)
            scored_pool.append((tot, deb, cards))
        except Exception:
            continue

    if scored_pool:
        scored_pool.sort(key=lambda x: x[0], reverse=True)
        # 1. Best scoring play in pool
        _add(scored_pool[0][2])
        # 2. Any debuffed / 0-score play (critical for teaching The Eye / The Mouth / The Psychic!)
        for tot, deb, cards in reversed(scored_pool):
            if deb:
                _add(cards)
                break
        # 3. Lowest scoring play in pool (contrastive negative)
        _add(scored_pool[-1][2])
        # 4. Leftmost-card contrast: find a play with a different leftmost card (slot 0 vs slot >=1)
        for _tot, _deb, cards in scored_pool:
            if len(picked) >= n_samples:
                break
            if cards and cards[0] > 0:
                _add(cards)
                break
        # 5. Fill remaining slots with stratified plays across the score spectrum
        if len(picked) < n_samples and len(scored_pool) > 2:
            lin = np.linspace(0, len(scored_pool) - 1, num=min(len(scored_pool), n_samples * 2), dtype=int)
            for p_idx in lin:
                if len(picked) >= n_samples:
                    break
                _add(scored_pool[int(p_idx)][2])

    # Final preview_play pass for the selected <= n_samples unique hands
    for i, cards in enumerate(picked[:n_samples]):
        try:
            sc = game.preview_play(cards)
            tot = float(max(0.0, sc.total))
            deb = bool(getattr(sc, "debuffed", False)) or (tot <= 0.0)
            card_bits[i] = _bits_of(cards)
            log_score[i] = np.float16(min(np.log1p(tot), 30.0))
            is_debuffed[i] = 1 if deb else 0
            valid[i] = 1
        except Exception:
            continue

    return card_bits, log_score, is_debuffed, valid


def encode_action_tables(
    raw_tables: list[list[tuple[int, int | None, list[int] | None]]],
    shop_items: np.ndarray,
    entity_counts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Encode a batch of Jackdaw raw action tables into compact padded numpy arrays.

    Parameters
    ----------
    raw_tables:
        List of length B, where ``raw_tables[b]`` is ``envs._core.action_table(b)``:
        a list of ``(action_type, entity_target, card_target)`` tuples.
    shop_items:
        ``(B, 10, D_SHOP)`` float32 array from ``obs["shop_item"]`` so we can map
        ``BuyCard`` / ``RedeemVoucher`` / ``OpenBooster`` indices to exact shop rows.
    entity_counts:
        ``(B, 5)`` float32 array from ``obs["entity_counts"]``.

    Returns
    -------
    dict with arrays of shape ``(B, K_max)`` (and ``n_legal`` of shape ``(B,)``),
    where ``K_max`` is ``max(1, max_b len(raw_tables[b]))``.
    """
    B = len(raw_tables)
    n_legal = np.array([min(len(t), MAX_ACTIONS) for t in raw_tables], dtype=np.int16)
    K = max(1, int(n_legal.max()))

    cand_type = np.zeros((B, K), dtype=np.int8)
    cand_ent_tok = np.zeros((B, K), dtype=np.int8)  # 0 = none, 1..30 = token idx
    cand_ent_role = np.zeros((B, K), dtype=np.int8)  # 0..3
    cand_card_bits = np.zeros((B, K), dtype=np.uint8)  # bitmask over hand cards 0..7
    cand_card_ctx = np.zeros((B, K), dtype=np.int8)  # 0..2
    cand_card_cnt = np.zeros((B, K), dtype=np.int8)  # 0 = no cards, 1..5 = count

    for b, table in enumerate(raw_tables):
        n_shop = int(entity_counts[b, 3])
        # Build sub-area -> shop_item row lookup only when shop has items
        shop_card_rows: list[int] = []
        voucher_rows: list[int] = []
        booster_rows: list[int] = []
        if n_shop > 0:
            sets = np.rint(shop_items[b, :n_shop, 1] * 9.0).astype(np.int32)
            for r in range(n_shop):
                s = int(sets[r])
                if s == _SHOP_SET_VOUCHER:
                    voucher_rows.append(r)
                elif s == _SHOP_SET_BOOSTER:
                    booster_rows.append(r)
                else:
                    shop_card_rows.append(r)

        limit = int(n_legal[b])
        for k in range(limit):
            t, ent, cards = table[k]
            cand_type[b, k] = t

            if ent is not None:
                tok = 0
                role = ROLE_USE_OR_BUY
                if t == ActionType.BuyCard or t == ActionType.BuyAndUse:
                    if 0 <= ent < len(shop_card_rows):
                        tok = OFF_SHOP + shop_card_rows[ent]
                elif t == ActionType.RedeemVoucher:
                    if 0 <= ent < len(voucher_rows):
                        tok = OFF_SHOP + voucher_rows[ent]
                elif t == ActionType.OpenBooster:
                    if 0 <= ent < len(booster_rows):
                        tok = OFF_SHOP + booster_rows[ent]
                elif t == ActionType.SellJoker:
                    role = ROLE_SELL
                    if 0 <= ent < MAX_JOKER:
                        tok = OFF_JOKER + ent
                    elif MAX_JOKER <= ent < MAX_JOKER_RICH:
                        tok = OFF_EXTRA_JOKER + (ent - MAX_JOKER)
                elif t == ActionType.SellConsumable:
                    role = ROLE_SELL
                    if 0 <= ent < MAX_CONS:
                        tok = OFF_CONS + ent
                elif t == ActionType.UseConsumable:
                    if 0 <= ent < MAX_CONS:
                        tok = OFF_CONS + ent
                elif t == ActionType.PickPackCard:
                    if 0 <= ent < MAX_PACK:
                        tok = OFF_PACK + ent
                elif t == ActionType.SwapJokersLeft:
                    role = ROLE_SWAP_LEFT
                    if 0 <= ent < MAX_JOKER:
                        tok = OFF_JOKER + ent
                    elif MAX_JOKER <= ent < MAX_JOKER_RICH:
                        tok = OFF_EXTRA_JOKER + (ent - MAX_JOKER)
                elif t == ActionType.SwapJokersRight:
                    role = ROLE_SWAP_RIGHT
                    if 0 <= ent < MAX_JOKER:
                        tok = OFF_JOKER + ent
                    elif MAX_JOKER <= ent < MAX_JOKER_RICH:
                        tok = OFF_EXTRA_JOKER + (ent - MAX_JOKER)
                elif t == ActionType.SwapHandLeft:
                    role = ROLE_SWAP_LEFT
                    if 0 <= ent < MAX_HAND:
                        tok = OFF_HAND + ent
                elif t == ActionType.SwapHandRight:
                    role = ROLE_SWAP_RIGHT
                    if 0 <= ent < MAX_HAND:
                        tok = OFF_HAND + ent
                cand_ent_tok[b, k] = tok
                cand_ent_role[b, k] = role

            if cards is not None and len(cards) > 0:
                bits = 0
                for c in cards:
                    if 0 <= c < MAX_HAND:
                        bits |= 1 << c
                cand_card_bits[b, k] = bits
                cand_card_cnt[b, k] = min(len(cards), 5)
                if t == ActionType.PlayHand:
                    cand_card_ctx[b, k] = CARD_CTX_PLAY
                elif t == ActionType.Discard:
                    cand_card_ctx[b, k] = CARD_CTX_DISCARD
                else:
                    cand_card_ctx[b, k] = CARD_CTX_CONSUMABLE

    return {
        "n_legal": n_legal,
        "cand_type": cand_type,
        "cand_ent_tok": cand_ent_tok,
        "cand_ent_role": cand_ent_role,
        "cand_card_bits": cand_card_bits,
        "cand_card_ctx": cand_card_ctx,
        "cand_card_cnt": cand_card_cnt,
    }


def classify_play_hands_torch(
    hand_card: torch.Tensor, sel_cards: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch Balatro poker-hand classifier (100% match to Rust `preview_play`).

    Parameters
    ----------
    hand_card: ``(B, 8, 15)`` float32 tensor from ``obs["hand_card"]``.
    sel_cards: ``(B, K, 8)`` float32 0/1 tensor of selected hand slots.

    Returns
    -------
    ``(B, K)`` long tensor in ``0..11`` matching ``obs["global"][30:90]`` row order:
    0=Flush Five, 1=Flush House, 2=Five of a Kind, 3=Straight Flush, 4=Four of a Kind,
    5=Full House, 6=Flush, 7=Straight, 8=Three of a Kind, 9=Two Pair, 10=Pair, 11=High Card.
    """
    B, K, _ = sel_cards.shape
    device = hand_card.device
    rank_ids = torch.round(hand_card[..., 0] * 14.0).long().clamp(0, 14)
    suit_ids = torch.round(hand_card[..., 1] * 3.0).long().clamp(0, 3)
    enh_ids = torch.round(hand_card[..., 3] * 8.0).long().clamp(0, 8)
    face_down = hand_card[..., 7] > 0.5
    # Exact jackdaw enhancement IDs: m_wild=3, m_stone=6
    is_wild = enh_ids == 3
    is_stone = enh_ids == 6
    valid_card = (rank_ids > 0) & (~face_down) & (~is_stone)

    sel_valid = (sel_cards > 0.5) & valid_card.unsqueeze(1)
    n_valid = sel_valid.sum(dim=-1)

    rank_oh = torch.nn.functional.one_hot(rank_ids, num_classes=15).float()
    rank_oh[:, :, 0] = 0.0
    rank_counts = torch.bmm(sel_valid.float(), rank_oh)
    top2 = rank_counts.topk(2, dim=-1).values
    c1 = top2[..., 0]
    c2 = top2[..., 1]

    suit_oh = torch.nn.functional.one_hot(suit_ids, num_classes=4).float()
    suit_oh = torch.where(is_wild.unsqueeze(-1), torch.ones_like(suit_oh), suit_oh)
    suit_counts = torch.bmm(sel_valid.float(), suit_oh)
    is_flush = (n_valid >= 5) & (suit_counts.max(dim=-1).values >= 5.0)

    present = rank_counts > 0.5
    wheel_pres = torch.cat([present[..., 14:15], present[..., 2:15]], dim=-1).float()
    win_sums = wheel_pres.unfold(-1, 5, 1).sum(dim=-1)
    is_straight = (n_valid >= 5) & (win_sums.max(dim=-1).values >= 5.0)

    row = torch.full((B, K), 11, dtype=torch.long, device=device)
    row = torch.where(c1 >= 2.0, 10, row)
    row = torch.where((c1 >= 2.0) & (c2 >= 2.0), 9, row)
    row = torch.where(c1 >= 3.0, 8, row)
    row = torch.where(is_straight, 7, row)
    row = torch.where(is_flush, 6, row)
    row = torch.where((c1 >= 3.0) & (c2 >= 2.0), 5, row)
    row = torch.where(c1 >= 4.0, 4, row)
    row = torch.where(is_straight & is_flush, 3, row)
    row = torch.where(c1 >= 5.0, 2, row)
    row = torch.where((c1 >= 3.0) & (c2 >= 2.0) & is_flush, 1, row)
    row = torch.where((c1 >= 5.0) & is_flush, 0, row)
    return row


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


class RMSNorm(nn.Module):
    """RMSNorm using PyTorch native op when available (matches Zenith-3)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    out_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


class HLGaussLoss(nn.Module):
    """64-bin Histogram Loss with Gaussian target smoothing (Farebrother et al. 2024 / Zenith-3)."""

    def __init__(self, vmin: float = -5.0, vmax: float = 65.0, num_bins: int = 64) -> None:
        super().__init__()
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.num_bins = int(num_bins)
        self.bin_width = (self.vmax - self.vmin) / self.num_bins
        self.sigma = 0.75 * self.bin_width
        edges = torch.linspace(self.vmin, self.vmax, self.num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def target_probs(self, target: torch.Tensor) -> torch.Tensor:
        t = target.float().clamp(self.vmin, self.vmax).unsqueeze(-1)  # (..., 1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - t) / (self.sigma * np.sqrt(2.0))))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=-1)
        return (probs * self.centers).sum(dim=-1).to(logits.dtype)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = self.target_probs(target)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(probs * log_probs).sum(dim=-1).mean()


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm + Grouped Partial RoPE + SwiGLU Transformer block (v4.1)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, rotary_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rotary_dim = rotary_dim

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_partial_rope(q, cos, sin, self.rotary_dim)
        k = _apply_partial_rope(k, cos, sin, self.rotary_dim)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.out_proj(attn_out)

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class BalatroTransformer(nn.Module):
    """Small Entity Transformer Actor-Critic for Balatro."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_dim: int = 128,
        use_modern_backbone: bool = False,
        rope_base: float = 100.0,
        use_content_table: bool = False,
        catalog_emb_dim: int = 24,
        use_cand_preview: bool = False,
        use_rich_obs: bool = False,
        use_hl_gauss_critic: bool = False,
        hl_num_bins: int = 64,
        hl_vmin: float = -5.0,
        hl_vmax: float = 65.0,
        use_dps_threat: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_dim = ffn_dim
        self.use_modern_backbone = use_modern_backbone
        self.rope_base = rope_base
        self.use_content_table = use_content_table
        self.catalog_emb_dim = catalog_emb_dim
        self.use_cand_preview = use_cand_preview
        self.use_rich_obs = use_rich_obs
        self.use_hl_gauss_critic = use_hl_gauss_critic
        self.hl_num_bins = hl_num_bins
        self.hl_vmin = hl_vmin
        self.hl_vmax = hl_vmax
        self.use_dps_threat = use_dps_threat

        # Per-entity input projections
        self.global_proj = nn.Sequential(
            _ortho_init(nn.Linear(D_GLOBAL, d_model)),
            RMSNorm(d_model) if use_modern_backbone else nn.LayerNorm(d_model),
            nn.SiLU() if use_modern_backbone else nn.GELU(),
        )
        self.hand_proj = _ortho_init(nn.Linear(D_PLAYING_CARD, d_model))
        self.joker_proj = _ortho_init(
            nn.Linear(D_JOKER_RICH if use_rich_obs else D_JOKER, d_model)
        )
        self.cons_proj = _ortho_init(nn.Linear(D_CONSUMABLE, d_model))
        self.shop_proj = _ortho_init(nn.Linear(D_SHOP, d_model))
        self.pack_proj = _ortho_init(nn.Linear(D_PLAYING_CARD, d_model))

        # Balatro center key representations (jokers, tarots, planets, vouchers, boosters)
        if use_content_table:
            # v4.2: factorized ID embedding + frozen static semantic content_table (saves ~8.2k params!)
            self.catalog_id_emb = nn.Embedding(NUM_CENTER_KEYS + 1, catalog_emb_dim, padding_idx=0)
            self.catalog_id_proj = _ortho_init(nn.Linear(catalog_emb_dim, d_model, bias=False))
            self.register_buffer("content_table", build_content_table())
            self.content_proj = _ortho_init(nn.Linear(D_CONTENT_TABLE, d_model, bias=False))
        else:
            self.catalog_emb = nn.Embedding(NUM_CENTER_KEYS + 1, d_model, padding_idx=0)
        # Learned categorical embeddings for playing-card rank (0=pad/hidden, 1..14)
        # and suit (0=pad/hidden, 1=Hearts, 2=Diamonds, 3=Clubs, 4=Spades)
        self.rank_emb = nn.Embedding(15, d_model, padding_idx=0)
        self.suit_emb = nn.Embedding(5, d_model, padding_idx=0)
        # Card & item modifier embeddings (edition_emb shared across cards, jokers, shop items)
        self.enhancement_emb = nn.Embedding(9, d_model, padding_idx=0)
        self.edition_emb = nn.Embedding(5, d_model, padding_idx=0)
        self.seal_emb = nn.Embedding(5, d_model, padding_idx=0)
        # Item set embedding shared across consumables & shop items (Joker/Tarot/Planet/Voucher/Booster)
        self.set_emb = nn.Embedding(10, d_model, padding_idx=0)
        # Slot position / order encoding (critical for left-to-right Joker & card ordering)
        if use_modern_backbone:
            # Explicit [is_left, is_right, rel_pos] adapts cleanly to variable hand/Joker counts
            self.hand_order_proj = _ortho_init(nn.Linear(3, d_model))
            self.joker_order_proj = _ortho_init(nn.Linear(3, d_model))
        else:
            self.hand_pos_emb = nn.Embedding(MAX_HAND, d_model)
            self.joker_pos_emb = nn.Embedding(
                MAX_JOKER_RICH if use_rich_obs else MAX_JOKER, d_model
            )
        # Learned embedding for active/upcoming Boss Blind ID (0=none/unknown, 1..30)
        self.boss_emb = nn.Embedding(NUM_BLINDS + 1, d_model, padding_idx=0)
        # v4.4: Rich Human-Visible State modules (Skip Tags, Deck summary, Per-entity econ)
        if use_rich_obs:
            self.tag_emb = nn.Embedding(NUM_TAGS + 1, d_model, padding_idx=0)
            self.tag_role_emb = nn.Embedding(2, d_model)  # 0=Small Skip Tag, 1=Big Skip Tag
            self.extra_num_proj = _ortho_init(nn.Linear(D_EXTRA_GLOBAL - 3, d_model))
            self.ent_econ_proj = _ortho_init(nn.Linear(D_ENT_ECON, d_model))
            self.entity_econ_head = _ortho_init(
                nn.Linear(D_ENT_ECON, NUM_ENTITY_ROLES), std=0.01
            )
        # Learned embedding for entity group identity (0=global .. 5=pack)
        self.entity_type_emb = nn.Embedding(6, d_model)
        self.in_norm = RMSNorm(d_model) if use_modern_backbone else nn.LayerNorm(d_model)

        # Transformer Encoder (no dropout in RL!)
        if use_modern_backbone:
            head_dim = d_model // n_heads
            self.rotary_dim = head_dim // 2
            # Match 3-matrix SwiGLU param count to 2-matrix GELU FFN (~2/3 width, rounded to 8)
            swiglu_ff = max(16, int(round((ffn_dim * 2.0 / 3.0) / 8.0)) * 8)
            self.modern_blocks = nn.ModuleList(
                [
                    ModernTransformerBlock(d_model, n_heads, swiglu_ff, self.rotary_dim)
                    for _ in range(n_layers)
                ]
            )
            cos, sin = self._precompute_grouped_rope(rope_base, self.rotary_dim, use_rich_obs)
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)
        else:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ffn_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )
        self.out_norm = RMSNorm(d_model) if use_modern_backbone else nn.LayerNorm(d_model)

        # Critic head(s): global token -> V(s)
        if use_hl_gauss_critic:
            # v4.5: Dual-Phase (Combat vs Non-Combat) 64-bin HL-Gauss Critic + win_prob_head
            self.hl_gauss = HLGaussLoss(vmin=hl_vmin, vmax=hl_vmax, num_bins=hl_num_bins)
            c_hid = max(32, d_model // 2)
            self.combat_value_head = nn.Sequential(
                _ortho_init(nn.Linear(d_model, c_hid)),
                nn.SiLU(),
                _ortho_init(nn.Linear(c_hid, hl_num_bins), std=0.01),
            )
            self.non_combat_value_head = nn.Sequential(
                _ortho_init(nn.Linear(d_model, c_hid)),
                nn.SiLU(),
                _ortho_init(nn.Linear(c_hid, hl_num_bins), std=0.01),
            )
            self.win_prob_head = nn.Sequential(
                _ortho_init(nn.Linear(d_model, c_hid)),
                nn.SiLU(),
                _ortho_init(nn.Linear(c_hid, 1), std=0.01),
            )
        else:
            self.value_head = nn.Sequential(
                _ortho_init(nn.Linear(d_model, d_model)),
                nn.Tanh(),
                _ortho_init(nn.Linear(d_model, 1), std=1.0),
            )

        # Factored Actor heads (small init std=0.01 keeps initial policy near-uniform)
        self.type_head = _ortho_init(nn.Linear(d_model, NUM_ACTION_TYPES), std=0.01)
        self.entity_head = _ortho_init(nn.Linear(d_model, NUM_ENTITY_ROLES), std=0.01)
        self.card_head = _ortho_init(nn.Linear(d_model, NUM_CARD_CTX), std=0.01)
        # Full 5-position ordered play bonus (1st..5th scored card: Lucky/Mult before Glass/Bloodstone,
        # Face card 1st for Photochad, etc.)
        self.play_pos_head = _ortho_init(nn.Linear(d_model, 5), std=0.01)
        # Candidate poker-hand type preference (0..11) + bilinear gate on obs["global"][30:90]
        # (level, chips, mult, played_this_round, played_total) -> solves The Eye / The Mouth directly!
        self.hand_type_head = _ortho_init(nn.Linear(d_model, 12), std=0.01)
        self.hand_lvl_gate = _ortho_init(nn.Linear(d_model, 5), std=0.01)
        self.card_count_head = _ortho_init(nn.Linear(d_model, NUM_CARD_CTX * 5), std=0.01)

        # v4.3: Context-gated live preview_play scorer (+1,136 active params)
        if use_cand_preview:
            self.preview_mlp = nn.Sequential(
                _ortho_init(nn.Linear(D_CAND_PREVIEW, 32)),
                nn.SiLU(),
                _ortho_init(nn.Linear(32, 8)),
            )
            self.preview_gate = _ortho_init(nn.Linear(d_model, 8), std=0.01)

        # v4.6: Zero-initialized Boss DPS Threat Meter (+609 active params, 0 shock on warmstart!)
        if use_dps_threat:
            self.threat_proj = nn.Linear(D_THREAT, d_model)
            nn.init.zeros_(self.threat_proj.weight)
            nn.init.zeros_(self.threat_proj.bias)
            self.threat_type_bias = nn.Linear(D_THREAT, NUM_ACTION_TYPES)
            nn.init.zeros_(self.threat_type_bias.weight)
            nn.init.zeros_(self.threat_type_bias.bias)

        # Auxiliary score-prediction head (trained ONLY during SFT, zero PPO overhead!)
        # Predicts [log1p(score), debuffed_or_zero_logit] from h_global + 1st..5th slots + hand level row
        self.aux_global_proj = _ortho_init(nn.Linear(d_model, d_model))
        self.aux_slot_projs = nn.ModuleList(
            [_ortho_init(nn.Linear(d_model, d_model)) for _ in range(5)]
        )
        self.aux_hl_proj = _ortho_init(nn.Linear(5, d_model))
        self.aux_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            _ortho_init(nn.Linear(d_model, 2), std=1.0),
        )

        # Precomputed constants for fast bit-unpacking and mask construction
        self.register_buffer("_bit_shifts", torch.arange(MAX_HAND, dtype=torch.uint8))
        self.register_buffer("_slot_idx_8", torch.arange(MAX_HAND))
        self.register_buffer("_slot_idx_5", torch.arange(MAX_JOKER))
        self.register_buffer("_slot_idx_j8", torch.arange(MAX_JOKER_RICH))
        self.register_buffer("_slot_idx_2", torch.arange(MAX_CONS))
        self.register_buffer("_slot_idx_10", torch.arange(MAX_SHOP))
        tok_types = (
            [0]
            + [1] * MAX_HAND
            + [2] * MAX_JOKER
            + [3] * MAX_CONS
            + [4] * MAX_SHOP
            + [5] * MAX_PACK
            + ([2] * (MAX_JOKER_RICH - MAX_JOKER) if use_rich_obs else [])
        )
        self.register_buffer("_token_type_ids", torch.tensor(tok_types, dtype=torch.long))

    def model_config(self) -> dict:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "ffn_dim": self.ffn_dim,
            "use_modern_backbone": self.use_modern_backbone,
            "rope_base": self.rope_base,
            "use_content_table": self.use_content_table,
            "catalog_emb_dim": self.catalog_emb_dim,
            "use_cand_preview": self.use_cand_preview,
            "use_rich_obs": self.use_rich_obs,
            "use_hl_gauss_critic": self.use_hl_gauss_critic,
            "hl_num_bins": self.hl_num_bins,
            "hl_vmin": self.hl_vmin,
            "hl_vmax": self.hl_vmax,
            "use_dps_threat": self.use_dps_threat,
        }

    @classmethod
    def from_config(cls, cfg: dict | None) -> "BalatroTransformer":
        c = cfg or {}
        d_model = int(c.get("d_model", 64))
        return cls(
            d_model=d_model,
            n_heads=int(c.get("n_heads", 4)),
            n_layers=int(c.get("n_layers", 2)),
            ffn_dim=int(c.get("ffn_dim", d_model * 2)),
            use_modern_backbone=bool(c.get("use_modern_backbone", False)),
            rope_base=float(c.get("rope_base", 100.0)),
            use_content_table=bool(c.get("use_content_table", False)),
            catalog_emb_dim=int(c.get("catalog_emb_dim", 24)),
            use_cand_preview=bool(c.get("use_cand_preview", False)),
            use_rich_obs=bool(c.get("use_rich_obs", False)),
            use_hl_gauss_critic=bool(c.get("use_hl_gauss_critic", False)),
            hl_num_bins=int(c.get("hl_num_bins", 64)),
            hl_vmin=float(c.get("hl_vmin", -5.0)),
            hl_vmax=float(c.get("hl_vmax", 65.0)),
            use_dps_threat=bool(c.get("use_dps_threat", False)),
        )

    def critic_parameters(self) -> list[nn.Parameter]:
        if self.use_hl_gauss_critic:
            return (
                list(self.combat_value_head.parameters())
                + list(self.non_combat_value_head.parameters())
                + list(self.win_prob_head.parameters())
            )
        return list(self.value_head.parameters())

    def predict_value_dist(
        self, h_global: torch.Tensor, obs_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return `(value_scalar, cat_logits_or_None, win_logit_or_None)`."""
        if not self.use_hl_gauss_critic:
            return self.value_head(h_global).squeeze(-1), None, None
        # Phase::SelectingHand is obs["global"][:, 1] == 1.0 (Combat vs Non-Combat)
        is_combat = (obs_global[:, 1] > 0.5).unsqueeze(-1)
        c_logits = self.combat_value_head(h_global)
        nc_logits = self.non_combat_value_head(h_global)
        cat_logits = torch.where(is_combat, c_logits, nc_logits)
        val = self.hl_gauss.expected_value(cat_logits)
        win_logit = self.win_prob_head(h_global).squeeze(-1)
        return val, cat_logits, win_logit

    @staticmethod
    def _precompute_grouped_rope(
        rope_base: float, rotary_dim: int, use_rich_obs: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute Grouped Partial RoPE tables for Hand (1..8) and Joker tokens."""
        n_tok = NUM_TOKENS_RICH if use_rich_obs else NUM_TOKENS
        half = rotary_dim // 2
        cos = torch.ones((1, 1, n_tok, half), dtype=torch.float32)
        sin = torch.zeros((1, 1, n_tok, half), dtype=torch.float32)
        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        freqs_h = torch.outer(torch.arange(MAX_HAND, dtype=torch.float32), inv_freq)
        cos[:, :, OFF_HAND : OFF_HAND + MAX_HAND, :] = freqs_h.cos()
        sin[:, :, OFF_HAND : OFF_HAND + MAX_HAND, :] = freqs_h.sin()
        n_j = MAX_JOKER_RICH if use_rich_obs else MAX_JOKER
        freqs_j = torch.outer(torch.arange(n_j, dtype=torch.float32), inv_freq)
        cos[:, :, OFF_JOKER : OFF_JOKER + MAX_JOKER, :] = freqs_j[:MAX_JOKER].cos()
        sin[:, :, OFF_JOKER : OFF_JOKER + MAX_JOKER, :] = freqs_j[:MAX_JOKER].sin()
        if use_rich_obs:
            cos[:, :, OFF_EXTRA_JOKER : OFF_EXTRA_JOKER + (MAX_JOKER_RICH - MAX_JOKER), :] = freqs_j[MAX_JOKER:].cos()
            sin[:, :, OFF_EXTRA_JOKER : OFF_EXTRA_JOKER + (MAX_JOKER_RICH - MAX_JOKER), :] = freqs_j[MAX_JOKER:].sin()
        return cos, sin

    @staticmethod
    def _build_order_features(
        slot_idx: torch.Tensor, counts: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute explicit [is_left, is_right, rel_pos] per slot for variable entity counts."""
        idx = slot_idx.to(dtype).unsqueeze(0).expand(counts.size(0), -1)
        cnt = counts.to(dtype).unsqueeze(1)
        valid = idx < cnt
        is_left = ((idx == 0) & valid).to(dtype)
        is_right = ((idx == (cnt - 1.0)) & valid).to(dtype)
        denom = (cnt - 1.0).clamp(min=1.0)
        rel_pos = torch.where(valid, idx / denom, torch.zeros_like(idx))
        return torch.stack([is_left, is_right, rel_pos], dim=-1)

    def _catalog_ids(self, arr: torch.Tensor, col: int = 0) -> torch.Tensor:
        ids = torch.round(arr[..., col] * NUM_CENTER_KEYS).long()
        return ids.clamp(0, NUM_CENTER_KEYS)

    def _encode_catalog(self, ids: torch.Tensor) -> torch.Tensor:
        if self.use_content_table:
            return self.catalog_id_proj(self.catalog_id_emb(ids)) + self.content_proj(
                self.content_table[ids]
            )
        return self.catalog_emb(ids)

    def _card_categorical_emb(self, arr: torch.Tensor) -> torch.Tensor:
        # feat[0] = rank/14, feat[1] = suit/3 (0=Hearts..3=Spades), feat[3] = enhancement/8,
        # feat[4] = edition/4, feat[5] = seal/4, feat[7] = face_down.
        # Shift valid suits to 1..4 so Hearts != padding!
        rank_ids = torch.round(arr[..., 0] * 14.0).long().clamp(0, 14)
        valid = (rank_ids > 0) & (arr[..., 7] < 0.5)
        zeros = torch.zeros_like(rank_ids)
        rank_ids = torch.where(valid, rank_ids, zeros)
        suit_ids = torch.where(valid, torch.round(arr[..., 1] * 3.0).long().clamp(0, 3) + 1, zeros)
        enh_ids = torch.where(valid, torch.round(arr[..., 3] * 8.0).long().clamp(0, 8), zeros)
        ed_ids = torch.where(valid, torch.round(arr[..., 4] * 4.0).long().clamp(0, 4), zeros)
        seal_ids = torch.where(valid, torch.round(arr[..., 5] * 4.0).long().clamp(0, 4), zeros)
        return (
            self.rank_emb(rank_ids)
            + self.suit_emb(suit_ids)
            + self.enhancement_emb(enh_ids)
            + self.edition_emb(ed_ids)
            + self.seal_emb(seal_ids)
        )

    def encode_state(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Entity Transformer and return ``(tokens, value)``."""
        g = torch.nan_to_num(obs["global"], nan=0.0, posinf=10.0, neginf=-10.0)
        hand = torch.nan_to_num(obs["hand_card"], nan=0.0, posinf=10.0, neginf=-10.0)
        joker = torch.nan_to_num(obs["joker"], nan=0.0, posinf=10.0, neginf=-10.0)
        cons = torch.nan_to_num(obs["consumable"], nan=0.0, posinf=10.0, neginf=-10.0)
        shop = torch.nan_to_num(obs["shop_item"], nan=0.0, posinf=10.0, neginf=-10.0)
        pack = torch.nan_to_num(obs["pack_card"], nan=0.0, posinf=10.0, neginf=-10.0)
        counts = obs["entity_counts"].long()  # (B, 5)

        B = g.shape[0]
        cons_set = torch.round(cons[..., 1] * 9.0).long().clamp(0, 9)
        shop_set = torch.round(shop[..., 1] * 9.0).long().clamp(0, 9)
        shop_ed = torch.round(shop[..., 5] * 4.0).long().clamp(0, 4)

        boss_ids = torch.round(g[:, 5] * float(NUM_BLINDS)).long().clamp(0, NUM_BLINDS)
        g_vec = self.global_proj(g) + self.boss_emb(boss_ids)
        if self.use_dps_threat and "threat" in obs:
            th = torch.nan_to_num(obs["threat"], nan=0.0, posinf=5.0, neginf=-5.0).to(g.dtype)
            g_vec = g_vec + self.threat_proj(th)
        if self.use_rich_obs:
            eg = torch.nan_to_num(obs["extra_global"], nan=0.0, posinf=10.0, neginf=-10.0)
            sm_tag = torch.round(eg[:, 0]).long().clamp(0, NUM_TAGS)
            bg_tag = torch.round(eg[:, 1]).long().clamp(0, NUM_TAGS)
            fool_cid = torch.round(eg[:, 2]).long().clamp(0, NUM_CENTER_KEYS)
            sm_mask = (sm_tag > 0).unsqueeze(-1).to(g.dtype)
            bg_mask = (bg_tag > 0).unsqueeze(-1).to(g.dtype)
            fool_mask = (fool_cid > 0).unsqueeze(-1).to(g.dtype)
            g_vec = (
                g_vec
                + (self.tag_emb(sm_tag) + self.tag_role_emb.weight[0]) * sm_mask
                + (self.tag_emb(bg_tag) + self.tag_role_emb.weight[1]) * bg_mask
                + self._encode_catalog(fool_cid) * fool_mask
                + self.extra_num_proj(eg[:, 3:])
            )
            joker_in = torch.nan_to_num(obs["joker_rich"], nan=0.0, posinf=10.0, neginf=-10.0)  # (B, 8, 19)
            n_j_total = torch.round(eg[:, 3] * float(MAX_JOKER_RICH)).long().clamp(0, MAX_JOKER_RICH)
            # Ensure at least counts[:, 1]
            n_j_total = torch.maximum(n_j_total, counts[:, 1])
        else:
            joker_in = joker  # (B, 5, 15)
            n_j_total = counts[:, 1]

        t_global = g_vec.unsqueeze(1)  # (B, 1, D)
        joker_ed = torch.round(joker_in[..., 2] * 4.0).long().clamp(0, 4)
        if self.use_modern_backbone:
            h_pos = self.hand_order_proj(
                self._build_order_features(self._slot_idx_8, counts[:, 0], g.dtype)
            )
            j_slots_idx = self._slot_idx_j8 if self.use_rich_obs else self._slot_idx_5
            j_pos = self.joker_order_proj(
                self._build_order_features(j_slots_idx, n_j_total, g.dtype)
            )
        else:
            h_pos = self.hand_pos_emb(self._slot_idx_8).unsqueeze(0)
            j_slots_idx = self._slot_idx_j8 if self.use_rich_obs else self._slot_idx_5
            j_pos = self.joker_pos_emb(j_slots_idx).unsqueeze(0)

        t_hand = self.hand_proj(hand) + self._card_categorical_emb(hand) + h_pos
        t_joker_all = (
            self.joker_proj(joker_in)
            + self._encode_catalog(self._catalog_ids(joker_in, 0))
            + self.edition_emb(joker_ed)
            + j_pos
        )
        t_joker = t_joker_all[:, :MAX_JOKER, :]
        t_cons = (
            self.cons_proj(cons)
            + self._encode_catalog(self._catalog_ids(cons, 0))
            + self.set_emb(cons_set)
        )
        t_shop = (
            self.shop_proj(shop)
            + self._encode_catalog(self._catalog_ids(shop, 0))
            + self.set_emb(shop_set)
            + self.edition_emb(shop_ed)
        )
        t_pack = (
            self.pack_proj(pack)
            + self._card_categorical_emb(pack)
            + self._encode_catalog(self._catalog_ids(pack, 14))
        )

        if self.use_rich_obs:
            t_joker_extra = t_joker_all[:, MAX_JOKER:MAX_JOKER_RICH, :]  # (B, 3, D) -> tokens 31..33
            tokens = torch.cat(
                [t_global, t_hand, t_joker, t_cons, t_shop, t_pack, t_joker_extra], dim=1
            )
            ent_econ = torch.nan_to_num(obs["ent_econ"], nan=0.0, posinf=10.0, neginf=-10.0)
            tokens = tokens + self.ent_econ_proj(ent_econ)
        else:
            tokens = torch.cat([t_global, t_hand, t_joker, t_cons, t_shop, t_pack], dim=1)

        tokens = self.in_norm(tokens + self.entity_type_emb(self._token_type_ids).unsqueeze(0))

        # Attention padding mask: True = padded (ignored), False = active entity
        pad_global = torch.zeros((B, 1), dtype=torch.bool, device=g.device)
        pad_hand = self._slot_idx_8.unsqueeze(0) >= counts[:, 0:1]
        pad_joker = self._slot_idx_5.unsqueeze(0) >= n_j_total.unsqueeze(1)
        pad_cons = self._slot_idx_2.unsqueeze(0) >= counts[:, 2:3]
        pad_shop = self._slot_idx_10.unsqueeze(0) >= counts[:, 3:4]
        pad_pack = self._slot_idx_5.unsqueeze(0) >= counts[:, 4:5]
        if self.use_rich_obs:
            pad_joker_extra = self._slot_idx_j8[MAX_JOKER:].unsqueeze(0) >= n_j_total.unsqueeze(1)
            pad_mask = torch.cat(
                [pad_global, pad_hand, pad_joker, pad_cons, pad_shop, pad_pack, pad_joker_extra],
                dim=1,
            )
        else:
            pad_mask = torch.cat(
                [pad_global, pad_hand, pad_joker, pad_cons, pad_shop, pad_pack], dim=1
            )

        if self.use_modern_backbone:
            keep_mask = (~pad_mask)[:, None, None, :]  # (B, 1, 1, S): True = attend
            cos = self._rope_cos.to(tokens.dtype)
            sin = self._rope_sin.to(tokens.dtype)
            x = tokens
            for blk in self.modern_blocks:
                x = blk(x, cos, sin, keep_mask)
            h = self.out_norm(x)
        else:
            h = self.out_norm(self.encoder(tokens, src_key_padding_mask=pad_mask))
        value, _, _ = self.predict_value_dist(h[:, 0], g)  # (B,)
        return h, value

    def score_candidates(
        self,
        h: torch.Tensor,
        cands: dict[str, torch.Tensor],
        obs: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute masked logits over candidate actions: shape ``(B, K)``."""
        B, K = cands["cand_type"].shape
        device = h.device
        h_global = h[:, 0]  # (B, D)
        h_hand = h[:, OFF_HAND : OFF_HAND + MAX_HAND]  # (B, 8, D)

        # 1. Action-type logits: (B, 23) -> (B, K)
        type_logits = self.type_head(h_global)
        if self.use_dps_threat and obs is not None and "threat" in obs:
            th = torch.nan_to_num(obs["threat"], nan=0.0, posinf=5.0, neginf=-5.0).to(h.dtype)
            type_logits = type_logits + self.threat_type_bias(th)
        scores = torch.gather(type_logits, 1, cands["cand_type"].long())

        # 2. Entity-target pointer logits: (B, S, 4) -> (B, K)
        ent_logits = self.entity_head(h)  # (B, 31 or 34, 4)
        if self.use_rich_obs and obs is not None and "ent_econ" in obs:
            ent_econ = torch.nan_to_num(obs["ent_econ"], nan=0.0, posinf=10.0, neginf=-10.0)
            ent_logits = ent_logits + self.entity_econ_head(ent_econ.to(h.dtype))
        ent_tok = cands["cand_ent_tok"].long()  # (B, K), 0 = no entity
        ent_role = cands["cand_ent_role"].long()  # (B, K), 0..3
        max_tok = h.shape[1]
        has_ent = ((ent_tok > 0) & (ent_tok < max_tok)).float()
        ent_tok_safe = ent_tok.clamp(0, max_tok - 1)
        batch_idx = torch.arange(B, device=device).unsqueeze(1)
        ent_scores = ent_logits[batch_idx, ent_tok_safe, ent_role] * has_ent
        scores = scores + ent_scores

        # 3. Card-selection logits: unpack uint8 bitmask (B, K) -> (B, K, 8)
        card_cnt = cands["cand_card_cnt"].long()  # (B, K), 0..5
        has_cards = (card_cnt > 0).float()
        if torch.any(card_cnt > 0):
            # (B, 8, 3) per-card scores across contexts [Play, Discard, Consumable]
            card_logits = self.card_head(h_hand)
            # Unpack 8-bit mask -> float32 (B, K, 8)
            sel_cards = (
                (cands["cand_card_bits"].unsqueeze(-1) >> self._bit_shifts) & 1
            ).float()
            # (B, K, 8) @ (B, 8, 3) -> (B, K, 3), then pick the action's context
            all_ctx_card_scores = torch.bmm(sel_cards, card_logits)
            card_ctx = cands["cand_card_ctx"].long()  # (B, K)
            card_scores = torch.gather(all_ctx_card_scores, 2, card_ctx.unsqueeze(-1)).squeeze(-1)

            # Full 5-position ordered play bonus (1st..5th scored card left-to-right!)
            pos_cum = sel_cards.cumsum(dim=-1)  # (B, K, 8)
            sel_bool = sel_cards > 0.5
            play_pos_logits = self.play_pos_head(h_hand)  # (B, 8, 5)
            pos_scores = torch.zeros((B, K), dtype=h.dtype, device=device)
            for p in range(5):
                p_mask = ((pos_cum == (p + 1)) & sel_bool).float()  # (B, K, 8)
                pos_scores = pos_scores + torch.bmm(
                    p_mask, play_pos_logits[:, :, p : p + 1]
                ).squeeze(-1)
            is_play = (card_ctx == CARD_CTX_PLAY).float()
            card_scores = card_scores + pos_scores * is_play

            # Non-linear poker-hand type & bilinear hand_levels gate (solves The Eye / The Mouth!)
            if obs is not None and torch.any(card_ctx == CARD_CTX_PLAY):
                hand_rows = classify_play_hands_torch(obs["hand_card"], sel_cards)  # (B, K) in 0..11
                ht_logits = self.hand_type_head(h_global)  # (B, 12)
                ht_scores = torch.gather(ht_logits, 1, hand_rows)  # (B, K)
                hand_levels = torch.nan_to_num(
                    obs["global"][:, 30:90], nan=0.0, posinf=10.0, neginf=-10.0
                ).view(B, 12, 5)
                cand_hl = hand_levels[batch_idx, hand_rows]  # (B, K, 5)
                hl_gate = self.hand_lvl_gate(h_global)  # (B, 5)
                hl_scores = (cand_hl * hl_gate.unsqueeze(1)).sum(dim=-1)  # (B, K)
                card_scores = card_scores + (ht_scores + hl_scores) * is_play

            # Add cardinality preference (1..5 cards)
            cnt_logits = self.card_count_head(h_global).view(B, NUM_CARD_CTX, 5)
            cnt_idx = (card_cnt - 1).clamp(min=0)
            cnt_scores = cnt_logits[batch_idx, card_ctx, cnt_idx]

            scores = scores + (card_scores + cnt_scores) * has_cards

        # 4. Live candidate PlayHand score preview features (v4.3)
        if self.use_cand_preview and cands.get("cand_preview") is not None:
            prev = cands["cand_preview"]  # (B, K_p, 10)
            k_p = min(K, prev.shape[1])
            if k_p > 0:
                p_feat = self.preview_mlp(prev[:, :k_p, :].to(h.dtype))  # (B, k_p, 8)
                p_gate = self.preview_gate(h_global).unsqueeze(1)  # (B, 1, 8)
                p_scores = (p_feat * p_gate).sum(dim=-1)  # (B, k_p)
                is_play_p = (
                    (cands["cand_type"][:, :k_p] == int(ActionType.PlayHand))
                    & (cands["cand_card_cnt"][:, :k_p] > 0)
                ).to(h.dtype)
                scores = scores.clone()
                scores[:, :k_p] = scores[:, :k_p] + p_scores * is_play_p

        # Mask out padded candidate slots (k >= n_legal)
        k_idx = torch.arange(K, device=device).unsqueeze(0)
        valid = k_idx < cands["n_legal"].long().unsqueeze(1)
        scores = scores.masked_fill(~valid, -1e9)
        return scores

    def predict_play_aux(
        self,
        h: torch.Tensor,
        aux_card_bits: torch.Tensor,
        obs: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Auxiliary SFT head: predict ``(log1p_score, debuffed_logit)`` for ``(B, M)`` plays.

        Preserves exact 1st..5th left-to-right played card order AND candidate poker-hand level
        features so the encoder learns order-sensitive and Boss-Blind-sensitive scoring.
        Not called during PPO rollouts or inference (zero RL overhead!).
        """
        h_global = h[:, 0]  # (B, D)
        h_hand = h[:, OFF_HAND : OFF_HAND + MAX_HAND]  # (B, 8, D)
        # Unpack uint8 bitmasks (B, M) -> (B, M, 8)
        sel = ((aux_card_bits.unsqueeze(-1) >> self._bit_shifts) & 1).float()
        pos_cum = sel.cumsum(dim=-1)
        sel_bool = sel > 0.5

        fused = self.aux_global_proj(h_global).unsqueeze(1)  # (B, 1, D)
        for p in range(5):
            p_mask = ((pos_cum == (p + 1)) & sel_bool).float()  # (B, M, 8)
            slot_h = torch.bmm(p_mask, h_hand)  # (B, M, D)
            fused = fused + self.aux_slot_projs[p](slot_h)
        if obs is not None:
            B = h.shape[0]
            batch_idx = torch.arange(B, device=h.device).unsqueeze(1)
            hand_rows = classify_play_hands_torch(obs["hand_card"], sel)  # (B, M)
            hand_levels = torch.nan_to_num(
                obs["global"][:, 30:90], nan=0.0, posinf=10.0, neginf=-10.0
            ).view(B, 12, 5)
            cand_hl = hand_levels[batch_idx, hand_rows]  # (B, M, 5)
            fused = fused + self.aux_hl_proj(cand_hl)
        out = self.aux_head(fused)  # (B, M, 2)
        return out[..., 0], out[..., 1]

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        _, value = self.encode_state(obs)
        return value

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        cands: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(action, log_prob, entropy, value)`` for PPO rollouts & updates."""
        h, value = self.encode_state(obs)
        logits = self.score_candidates(h, cands, obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value
