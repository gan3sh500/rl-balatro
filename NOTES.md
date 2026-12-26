# Future RL Ideas & Experiments

## 1. Auxiliary Score-Prediction Head (Train during SFT, Zero PPO Overhead)

**Problem:**
Currently, the 117k-param `BalatroTransformer` has to implicitly learn Balatro's scoring arithmetic (chips × mult × enhancements × seals × editions × 150 Joker triggers × retriggers × Boss Blind debuffs) purely from sparse end-of-blind/end-of-run rewards and SFT action labels. Because `score_candidates` only sums per-card logits, it cannot easily represent order-sensitive or multi-card/Joker interactions (e.g., placing a Face card leftmost instead of an Ace for `Photograph` + `Hanging Chad`).

**Idea:**
Add a lightweight **auxiliary score-prediction head** trained *only during SFT* (zero runtime overhead during PPO rollouts or inference!):

- **Target:** During SFT data generation in `teacher.py`, we *already* call `game.preview_play(cards)` for candidate `PlayHand` actions. Record the exact `log1p(score)` (and optionally `one_shot_flag` / `is_debuffed`) for the played hand (or a sampled batch of candidate `PlayHand` actions per `selecting_hand` step).
- **Auxiliary Head:** Predict $\widehat{\log(1 + \text{score})}$ for a candidate hand from the Transformer's contextual token representations `(h_global, h_hand, h_jokers)` + candidate card mask (including **leftmost scoring card** token so it can learn Photochad!).
- **Joint SFT Loss:**
  $$\mathcal{L}_{\text{SFT}} = \mathcal{L}_{\text{CE}}(\pi_\theta, a^*) + \lambda_{\text{aux}} \, \mathcal{L}_{\text{Huber}}(\hat{y}_{\text{score}}, \log(1 + \text{score}))$$
- **Why this works (Auxiliary Task / World-Model Pretraining):**
  - Forces the Transformer encoder and `catalog_emb` / `rank_emb` / `suit_emb` / `joker_pos_emb` to internalize what every Joker, card modifier, and card position *actually does mathematically* to the score.
  - Because it is only an auxiliary training loss during SFT, **PPO rollouts run at full speed** (no `preview_play` calls needed in the RL loop!).
  - Optionally, the learned score-prediction head can even stay attached as a fast learned feature inside `score_candidates` (a learned neural "Balatro Calculator" with microsecond GPU/CPU cost instead of calling the Rust simulator).

---

## 2. Frozen Card-Description / Mechanical Embeddings

- Initialize or augment `catalog_emb` with precomputed semantic embeddings of all ~340 Balatro center descriptions (Jokers, Tarots, Planets, Spectrals, Vouchers, Boosters) + a small learnable residual.
- Gives zero-shot transfer for rare Jokers (`Blueprint`, `Brainstorm`, `Triboulet`, `Baron`, `The Tribe`, etc.) that appear infrequently even across millions of RL steps.

---

## 3. Photochad & Expert Tactical Upgrades for Teacher / SFT

- **Endless-mode Rejection Sampling (Ante 10–11+):** Filter SFT trajectories using `end_on_win=False` and keep runs that survive into Ante 10 or 11+, guaranteeing every training trajectory demonstrates true exponential `xMult` / Planet / economy scaling rather than scraping past Ante 8.
- **Photochad Hand Reordering (`SwapHand`):** Allow `teacher.py` to swap a Face card left of an Ace when holding `j_photograph` + `j_hanging_chad`, so SFT demonstrations include optimal leftmost-card positioning.
