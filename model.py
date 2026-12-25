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
from torch.distributions import Categorical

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
                elif t == ActionType.SwapJokersRight:
                    role = ROLE_SWAP_RIGHT
                    if 0 <= ent < MAX_JOKER:
                        tok = OFF_JOKER + ent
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


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class BalatroTransformer(nn.Module):
    """Small Entity Transformer Actor-Critic for Balatro."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_dim: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Per-entity input projections
        self.global_proj = nn.Sequential(
            _ortho_init(nn.Linear(D_GLOBAL, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.hand_proj = _ortho_init(nn.Linear(D_PLAYING_CARD, d_model))
        self.joker_proj = _ortho_init(nn.Linear(D_JOKER, d_model))
        self.cons_proj = _ortho_init(nn.Linear(D_CONSUMABLE, d_model))
        self.shop_proj = _ortho_init(nn.Linear(D_SHOP, d_model))
        self.pack_proj = _ortho_init(nn.Linear(D_PLAYING_CARD, d_model))

        # Learned embedding for Balatro center keys (jokers, tarots, planets, vouchers, boosters)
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
        # Learned slot position embeddings (critical for left-to-right Joker ordering & card order)
        self.hand_pos_emb = nn.Embedding(MAX_HAND, d_model)
        self.joker_pos_emb = nn.Embedding(MAX_JOKER, d_model)
        # Learned embedding for entity group identity (0=global .. 5=pack)
        self.entity_type_emb = nn.Embedding(6, d_model)
        self.in_norm = nn.LayerNorm(d_model)

        # Pre-LN Transformer Encoder (no dropout in RL!)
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
        self.out_norm = nn.LayerNorm(d_model)

        # Critic head: global token -> V(s)
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(d_model, d_model)),
            nn.Tanh(),
            _ortho_init(nn.Linear(d_model, 1), std=1.0),
        )

        # Factored Actor heads (small init std=0.01 keeps initial policy near-uniform)
        self.type_head = _ortho_init(nn.Linear(d_model, NUM_ACTION_TYPES), std=0.01)
        self.entity_head = _ortho_init(nn.Linear(d_model, NUM_ENTITY_ROLES), std=0.01)
        self.card_head = _ortho_init(nn.Linear(d_model, NUM_CARD_CTX), std=0.01)
        self.card_count_head = _ortho_init(nn.Linear(d_model, NUM_CARD_CTX * 5), std=0.01)

        # Precomputed constants for fast bit-unpacking and mask construction
        self.register_buffer("_bit_shifts", torch.arange(MAX_HAND, dtype=torch.uint8))
        self.register_buffer("_slot_idx_8", torch.arange(MAX_HAND))
        self.register_buffer("_slot_idx_5", torch.arange(MAX_JOKER))
        self.register_buffer("_slot_idx_2", torch.arange(MAX_CONS))
        self.register_buffer("_slot_idx_10", torch.arange(MAX_SHOP))
        self.register_buffer(
            "_token_type_ids",
            torch.tensor(
                [0]
                + [1] * MAX_HAND
                + [2] * MAX_JOKER
                + [3] * MAX_CONS
                + [4] * MAX_SHOP
                + [5] * MAX_PACK,
                dtype=torch.long,
            ),
        )

    def _catalog_ids(self, arr: torch.Tensor, col: int = 0) -> torch.Tensor:
        ids = torch.round(arr[..., col] * NUM_CENTER_KEYS).long()
        return ids.clamp(0, NUM_CENTER_KEYS)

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
        joker_ed = torch.round(joker[..., 2] * 4.0).long().clamp(0, 4)
        cons_set = torch.round(cons[..., 1] * 9.0).long().clamp(0, 9)
        shop_set = torch.round(shop[..., 1] * 9.0).long().clamp(0, 9)
        shop_ed = torch.round(shop[..., 5] * 4.0).long().clamp(0, 4)

        t_global = self.global_proj(g).unsqueeze(1)  # (B, 1, D)
        t_hand = (
            self.hand_proj(hand)
            + self._card_categorical_emb(hand)
            + self.hand_pos_emb(self._slot_idx_8).unsqueeze(0)
        )
        t_joker = (
            self.joker_proj(joker)
            + self.catalog_emb(self._catalog_ids(joker, 0))
            + self.edition_emb(joker_ed)
            + self.joker_pos_emb(self._slot_idx_5).unsqueeze(0)
        )
        t_cons = (
            self.cons_proj(cons)
            + self.catalog_emb(self._catalog_ids(cons, 0))
            + self.set_emb(cons_set)
        )
        t_shop = (
            self.shop_proj(shop)
            + self.catalog_emb(self._catalog_ids(shop, 0))
            + self.set_emb(shop_set)
            + self.edition_emb(shop_ed)
        )
        t_pack = (
            self.pack_proj(pack)
            + self._card_categorical_emb(pack)
            + self.catalog_emb(self._catalog_ids(pack, 14))
        )

        tokens = torch.cat([t_global, t_hand, t_joker, t_cons, t_shop, t_pack], dim=1)
        tokens = self.in_norm(tokens + self.entity_type_emb(self._token_type_ids).unsqueeze(0))

        # Attention padding mask: True = padded (ignored), False = active entity
        pad_global = torch.zeros((B, 1), dtype=torch.bool, device=g.device)
        pad_hand = self._slot_idx_8.unsqueeze(0) >= counts[:, 0:1]
        pad_joker = self._slot_idx_5.unsqueeze(0) >= counts[:, 1:2]
        pad_cons = self._slot_idx_2.unsqueeze(0) >= counts[:, 2:3]
        pad_shop = self._slot_idx_10.unsqueeze(0) >= counts[:, 3:4]
        pad_pack = self._slot_idx_5.unsqueeze(0) >= counts[:, 4:5]
        pad_mask = torch.cat(
            [pad_global, pad_hand, pad_joker, pad_cons, pad_shop, pad_pack], dim=1
        )

        h = self.out_norm(self.encoder(tokens, src_key_padding_mask=pad_mask))
        value = self.value_head(h[:, 0]).squeeze(-1)  # (B,)
        return h, value

    def score_candidates(
        self, h: torch.Tensor, cands: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Compute masked logits over candidate actions: shape ``(B, K)``."""
        B, K = cands["cand_type"].shape
        device = h.device
        h_global = h[:, 0]  # (B, D)
        h_hand = h[:, OFF_HAND : OFF_HAND + MAX_HAND]  # (B, 8, D)

        # 1. Action-type logits: (B, 23) -> (B, K)
        type_logits = self.type_head(h_global)
        scores = torch.gather(type_logits, 1, cands["cand_type"].long())

        # 2. Entity-target pointer logits: (B, 31, 4) -> (B, K)
        ent_logits = self.entity_head(h)  # (B, 31, 4)
        ent_tok = cands["cand_ent_tok"].long()  # (B, K), 0 = no entity
        ent_role = cands["cand_ent_role"].long()  # (B, K), 0..3
        has_ent = (ent_tok > 0).float()
        batch_idx = torch.arange(B, device=device).unsqueeze(1)
        ent_scores = ent_logits[batch_idx, ent_tok, ent_role] * has_ent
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

            # Add cardinality preference (1..5 cards)
            cnt_logits = self.card_count_head(h_global).view(B, NUM_CARD_CTX, 5)
            cnt_idx = (card_cnt - 1).clamp(min=0)
            cnt_scores = cnt_logits[batch_idx, card_ctx, cnt_idx]

            scores = scores + (card_scores + cnt_scores) * has_cards

        # Mask out padded candidate slots (k >= n_legal)
        k_idx = torch.arange(K, device=device).unsqueeze(0)
        valid = k_idx < cands["n_legal"].long().unsqueeze(1)
        scores = scores.masked_fill(~valid, -1e9)
        return scores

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
        logits = self.score_candidates(h, cands)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value
