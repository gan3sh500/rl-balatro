# RL-Balatro: Experimental Log, Failure Analysis & Mini-Zenith v4 Ablation Plan

> **Goal:** Systematically learn Reinforcement Learning while pushing the **single-pass performance ceiling** of a tiny **~120k active-parameter** Entity Transformer (`BalatroTransformer`) on **Balatro — Checkered Deck (`b_checkered`), White Stake (`stake=1`)** using `jackdaw-balatro` (`1.3.0`) on a CPU-only laptop (AMD Ryzen 5 PRO 7530U, 14 GB RAM).

---

## 1. Evaluation Protocol & Fixed Constraints

- **Benchmark:** 100 completely unseen seeds (`1000..1099`), greedy argmax, **single neural forward pass per step** (no test-time tree search unless explicitly labeled as Beam Search).
- **Model Budget:** `~120k` active Actor-Critic parameters (`d_model=64, n_heads=4, n_layers=2, ffn_dim=128`; current v3 = `120,772` active + `25,602` SFT-only aux params).
- **Primary Metrics:** Ante-8+ Win Rate (%), Mean Rounds Beaten (out of 24; Ante 8 Boss cleared = 24), Mean Ante Reached (win = 9), Mean Shaped Return, and Held-Out SFT Validation CE (`va_ce`).

---

## 2. Complete Benchmark Progression (Phases 0 – 5)

| Phase | Model / Experiment | Method & Data | Active Params | Val CE | Win Rate (100 seeds) | Mean Rounds (Med) | Mean Ante | Mean Return |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **0** | Random Baseline | Uniform legal actions | — | — | `0.0%` | `0.06` | — | — |
| **0** | Lookahead Teacher (`teacher.py`) | Hand-coded 1-step `preview_play` heuristic | — | — | `22.0%` | `15.83` | `5.84` | — |
| **0** | Pure PPO (2M steps) | `balatro_ppo.pt` (from scratch, full emb + econ reward) | ~117k | — | `2.0%` | `12.75` | — | — |
| **1** | v1 SFT — All 15 Decks (100k) | `balatro_sft.pt` (Teacher wins, all decks) | ~117k | — | `7.0%` | `11.74` | — | — |
| **1** | v1 SFT — Checkered Ante ≥ 9 (100k) | `balatro_sft_a9.pt` | ~117k | — | `10.0%` | `12.69` | — | — |
| **1** | v1 SFT — Checkered Ante ≥ 10 (100k) | `balatro_sft_a10.pt` | ~117k | — | `9.0%` | `12.98` | — | — |
| **1** | v1 SFT — Checkered Ante ≥ 11 (100k) | `balatro_sft_a11.pt` (incl. Endless) | ~117k | — | `6.0%` | `12.07` | — | — |
| **1** | v1 SFT — Checkered Ante ≥ 11 No-Endless (77k) | `balatro_sft_a11_no_endless.pt` | ~117k | — | `9.0%` | `12.03` | — | — |
| **1** | v1 SFT → PPO 1.5M (All 15 Decks) | `balatro_sft_ppo.pt` (`kl=0.005`) | ~117k | — | `25.0%` | `17.75` | — | — |
| **1** | v1 SFT → PPO 1.5M (Checkered A9) | `balatro_sft_a9_ppo.pt` | ~117k | — | `22.0%` | `17.12` | — | — |
| **1** | **v1 SFT → PPO 1.5M (Checkered A10)** | `balatro_sft_a10_ppo.pt` | ~117k | — | **`28.0%`** | `18.02` | `6.58` | — |
| **1** | v1 SFT → PPO 1.5M (Checkered A11) | `balatro_sft_a11_ppo.pt` | ~117k | — | `19.0%` | `16.82` | — | — |
| **2** | v3 SFT (Checkered A10, 100k) | `balatro_sft_v3_a10.pt` (Boss + 5-slot + hand clf + aux) | `120.8k` | `0.5859` | `10.0%` | `13.40` | — | — |
| **2** | v3 SFT → PPO 3.0M | `balatro_sft_v3_a10_ppo_3m.pt` (`kl=0.005`, swap fix) | `120.8k` | — | `27.0%` | `18.71` (`20.0`) | `6.79` | `+42.86` |
| **3** | ExIt v1 Round 1 SFT | `balatro_exit_r1_sft.pt` (Beam `51.2%`, 100k) | `120.8k` | — | `33.0%` | `18.82` | `6.86` | `+44.62` |
| **3** | ExIt v1 Round 1 PPO | `balatro_exit_r1_ppo_best.pt` (uncalibrated Critic) | `120.8k` | — | `23.0%` | `18.17` | `6.58` | `+40.88` |
| **3** | ExIt v1 Round 2 PPO Best | `balatro_exit_r2_ppo_best.pt` | `120.8k` | — | `29.0%` | `19.09` | `6.91` | `+44.50` |
| **3** | ExIt v1 Pooled 400k SFT | `balatro_exit_400k_sft.pt` (400k steps + calibrated Critic) | `120.8k` | `0.4866` | `29.0%` | `18.60` | `6.75` | `+43.30` |
| **3** | ExIt v2 Round 1 SFT → PPO | `balatro_exit2_r1_sft.pt` → `ppo_best.pt` (Beam `54.2%`) | `120.8k` | — | `27.0%` → `21.0%` | `18.54` → `17.36` | `6.74` → `6.31` | `+42.68` → `+38.53` |
| **4** | *Search Oracle:* Upgraded Beam Search (`W=12, B=4`) | Guided by `balatro_exit_400k_sft.pt` + tactical refine | `120.8k` + search | — | **`90.0%`** (20s) / **`88.6%`** (592s) | — | `8.90` | — |
| **4** | **NEW 120k RECORD — Pure SFT on Beam90** | **`balatro_120k_beam90_sft.pt`** (100k steps, 514 wins, 15 ep, zero PPO) | **`120.8k`** | **`0.8163`** | **`35.0%`** | **`19.22` (`20.0`)** | **`7.00`** | **`+45.71`** |
| **5** | External Grandmaster SFT (`zenith-3` s1) | `balatro_120k_zenith3_s1_sft.pt` (113.6k steps, 480/490 `98.0%` wins) | `120.8k` | **`2.1638`** | `7.0%` | `11.26` (`9.0`) | `4.22` | `+20.04` |

---

## 3. What Did NOT Work — and Why

Every major setback taught us a concrete RL/architecture lesson:

### 3.1 Pure PPO from Scratch (`2.0%` win rate after 2M steps)
- **What happened:** Even with full card/catalog embeddings, Go-Explore high-Ante archive states, and dense economy/blind rewards, pure PPO plateaued around Ante 4–5 (`12.75` rounds, `2.0%` wins).
- **Why:** Balatro has a ~200-step horizon with combinatorial action spaces (~200–400 legal actions/step) and severe delayed credit assignment (a Joker bought in Ante 1 decides an Ante 8 Boss fight 180 steps later). Without an initial SFT prior, random exploration almost never stumbles into coherent multi-Joker scaling builds.

### 3.2 Over-Filtering Teacher SFT (`Ante ≥ 11` Inverted-U: `19%` vs. `28%` for `Ante ≥ 10`)
- **What happened:** Filtering the same lookahead teacher strictly to `Ante ≥ 11` produced *worse* SFT (`6%` vs `9%`) and *much worse* SFT→PPO (`19%` vs `28%`) than `Ante ≥ 10`.
- **Why (two compounding biases):**
  1. **Endless dilution:** 23% of transitions occurred in Ante 9–10 Endless mode, wasting capacity on states never evaluated in Ante 1–8.
  2. **High-roll survivorship bias:** Only `3.95%` of seeds cleared Ante 11 with the heuristic teacher — selecting for unusually lucky shops (early Blueprint/Brainstorm/Photochad) rather than scraping out tough Ante 2–6 seeds cleanly.

### 3.3 Annealing the SFT KL Penalty to `0.0`
- **What happened:** Letting `sft_kl_coef` decay from `0.01 → 0.0` during PPO caused late-run collapse — Booster Pack opens plunged (`1,197 → 824` per 100 runs) and win rate fell.
- **Why:** Opening a Booster Pack costs immediate `$4–$8` (hurting short-term money reward) for a delayed, high-variance payoff. Without a constant KL anchor (`sft_kl_coef = 0.005`), PPO's noisy policy gradients drifted toward hoarding cash and skipping packs.

### 3.4 Tiny Free-Move Penalty (`0.005`) Without Revisit Detection
- **What happened:** Allowing `max_free_moves = 10` with a flat `-0.005` penalty led PPO to spam `SwapJokers` **942 times per 100 runs**!
- **Why:** With 5 Jokers there are $5! = 120$ distinct permutations. Swapping Jokers back and forth gave the policy easy entropy bonus (`ent_coef`) at negligible penalty. Tracking per-episode `game.state_hash()` revisits (`--revisit-free-penalty 0.15 --novel-free-penalty 0.025`) eliminated degenerate loops while preserving genuine `Blueprint`/`Brainstorm` ordering swaps.

### 3.5 Hidden Boss Blinds & Additive Card Scoring (*The Eye* / *The Mouth* Bug)
- **What happened:** v1/v2 models repeatedly played a Flush into *The Eye* (which bans repeat hand types → 0 score) and failed to adapt to *The Plant* / *Verdant Leaf*.
- **Why:** (1) `jackdaw` v1's `obs["global"][122:130]` only encoded the 4 suit-debuff Boss Blinds — all other 26 Boss Blinds looked identical (`0`). (2) Additive per-card logits ($\sum_{c \in S} s_c$) cannot express the non-linear XOR rule "all 5 cards same suit = Flush = banned, change 1 card = High Card = legal."
- **Fix (in v3):** `BossBlindCache` → `boss_emb`, plus pure-PyTorch 12-hand classifier (`classify_play_hands_torch`) + bilinear `hand_lvl_gate` reading `obs["global"][30:90]` (`played_this_round`).

### 3.6 ExIt Stagnation & PPO Regressing Sharp SFT Checkpoints (`33% → 23%`, `27% → 21%`)
- **What happened:** Across ExIt v1 (4 rounds) and ExIt v2 (1 round), pure SFT on Beam Search jumped cleanly (`27% → 33%` in R1; `35.0%` on Beam90), **yet every PPO stage afterward lowered 100-seed greedy win rate** (`33% → 23%`, `31% → 29%`, `27% → 21%`).
- **Why (three compounding causes):**
  1. **Uncalibrated Critic (fixed in v2):** Initially, SFT left `value_head` randomly initialized, hurting both Beam Search (`51.2% → 41.3%`) and early PPO advantages. Adding detached `value_head` calibration during SFT (`v_mae = 0.44`) fixed the cold start, **but PPO still regressed `27% → 21%`!**
  2. **Single MSE Value Head across two totally different regimes (Blind vs. Shop):** Value variance is huge across Blind scoring vs. Shop investment decisions; a single scalar MSE head produces noisy advantages that push a sharp SFT policy off good actions.
  3. **Reward-shaping / Entropy mismatch on a strong policy:** Dense intermediate shaping (`money`, `hands_left`, `blind_clear`) plus PPO's entropy bonus (`ent_coef`) helps a weak `9%` SFT policy climb to `28%`, but actively *corrupts* a sharper `33–35%` policy (trading long-term Ante-8 win probability for safer Ante 2–4 shaped rewards).

### 3.7 Naive Dirichlet Exploration in Beam Search (`60%` Cap)
- **What happened:** Adding uniform AlphaZero-style Dirichlet noise across all legal Shop actions capped Beam Search at `60%`.
- **Why:** Random noise in Shop frequently fired `SellJoker` or `SkipPack` — destroying winning builds. Restricting Dirichlet noise to constructive actions (`BuyCard`, `OpenBooster`, `Reroll`, `RedeemVoucher`) and adding a targeted 5/5 Joker upgrade proposer jumped Beam Search from `60% → 88.6%` (`90.0%` on unseen `1000..1019`).

### 3.8 Distilling `zenith-3` (`98.0%`) into Current 120k v3 (`7.0%`, `va_ce = 2.16`)
- **What happened:** On the exact same ~100–113k step budget, `beam90` (`88.6%`) distilled to **`35.0%` (`va_ce = 0.8163`, `top1 = 76.5%`)**, while `zenith-3` (`98.0%`) distilled to only **`7.0%` (`va_ce = 2.1638`, `top1 = 49.4%`, `tr_acc = 53.6%`)**. Together with `exit_400k` (`51%` beam → `va_ce = 0.4866`, `29.0%` wins), this reveals a clean **inverted-U of Teacher Strength vs. Student Learnability**: stronger teachers raise the ceiling *only* up to the point where the student can still observe and represent their decisions.
- **Why (Teacher–Student Capacity & Observability Mismatch):**
  - `zenith-3` (`BalatroV4PointerNet`, **5.77M params**, 48× larger) plays Gold-Stake-style **Pair / High Card scaling builds** (`Pair: 1178`, `Flush: 645`, `High Card: 644`), cycling Jokers ~5.9×/run and rerolling ~13.5×/run.
  - Crucially, `zenith-3` relies on **privileged inputs our v3 model cannot see**:
    1. **Live deterministic score previews (`preview_play(..., rolls="low")`)** on card selection.
    2. **19-dim Joker features** splitting dynamic `extra_chips`, `extra_mult`, `extra_xmult`, and `counter/econ` (critical for scaling Jokers like *Green Joker*, *Ride the Bus*, *Constellation*, *Hologram*).
    3. **Variable-length Joker slots** (our v3 truncates at `MAX_JOKER = 5`, hiding Negative Jokers in slots 6–8).
    4. **Static `content_table` (`299 × 34`)** encoding Joker/Tarot/Planet/Voucher semantics from step 0.
    5. **Skip Tags & *The Fool*** (`extra_global`) + **cross-step memory (`prev_ctx`)**.
  - Without those observations (especially live score previews and dynamic Joker scaling), our 120k student cannot tell *why* `zenith-3` played a specific 5-card Pair+kicker or sold slot 2 for a shop Joker — so it underfits (`tr_ce = 1.83`) and averages across incompatible strategies.

### 3.9 Remaining Tactical Bottlenecks Observed in 200-Seed Diagnostics
- **`Blueprint` vs. `Brainstorm`:** `Blueprint` won `5/7 (71.4%)` runs (only wasted rightmost `12%`), whereas `Brainstorm` won only `2/11 (18%)` — the model leaves flat commons (*Banner*, *Drunkard*, *Lusty*) in slot 0 instead of swapping its best `xMult` Joker leftmost.
- **Negative Jokers:** Bought `17/21 (81%)` in Shop, `0/76` Negative Tag skips (Skip Tags were completely invisible in obs!), and slots 6–8 are truncated from `obs["joker"]`.

---

## 4. Mini-Zenith v4 (~120k Params) Controlled Ablation Plan

To keep our ablations **100% clean and scientific**, we will test **one isolated architectural/feature upgrade at a time**, keeping the active parameter count pinned around **`~120k–125k`** (`d_model=64, n_heads=4, n_layers=2`).

### Dual Controlled Benchmark for Every Step
Every ablation is trained with the **exact same SFT recipe** (`epochs=15, batch_size=512, lr=1e-3, seed=42`) and evaluated on the **exact same 100 unseen Checkered White Stake seeds (`1000..1099`, greedy)** across **two datasets**:

1. **Benchmark A — On-Manifold (`data/beam90_checkered_100k.npz`, 100k steps, 514 wins)**
   - *v3 Baseline:* `va_ce = 0.8163` (`top1 = 76.5%`), **`35.0%` win rate**, `19.22` rounds, `7.00` Ante, `+45.71` return.
   - *Measures:* Does this upgrade raise the ceiling on an already-learnable Flush/scaling policy?
2. **Benchmark B — Grandmaster / High-Complexity (`data/arena_zenith3_checkered_s1.npz`, 113.6k steps, 480 wins)**
   - *v3 Baseline:* `va_ce = 2.1638` (`top1 = 49.4%`), **`7.0%` win rate**, `11.26` rounds, `4.22` Ante, `+20.04` return.
   - *Measures:* Does this upgrade close the **Teacher–Student Observability & Capacity Gap** on a 98%-win-rate grandmaster?

*(Why two benchmarks? Some upgrades — like `preview_play` or dynamic Joker channels — may modestly boost `beam90` while dramatically unlocking `zenith-3`! Testing both tells us **why** an upgrade works, not just whether a single number moved.)*

---

### Sequential Ablation Roadmap (v4.1 → v4.5)

| Step | Isolated Change | Net Param Budget | Requires Re-recording `.npz`? | Hypothesis & What It Tests |
|---|---|---:|---|---|
| **v4.0 (Baseline)** | Current v3 `BalatroTransformer` | `120,772` | No | Reference: `35.0%` (`beam90`) / `7.0%` (`zenith-3`). |
| **v4.1 — Modern Backbone** | Replace `nn.TransformerEncoderLayer` with Zenith-3's **Pre-RMSNorm + QK-Norm + SwiGLU + Grouped Partial RoPE** (hand & Joker groups) + `[is_left, is_right, rel_pos]` order features (bias-free). | `~122k` | **No** (tests directly on existing `.npz`!) | Cleaner relative Joker/hand positioning (*Blueprint*/*Brainstorm*/Photochad) and lower `va_ce` at equal params. |
| **v4.2 — Static `content_table` + Factorized `catalog_emb`** | Replace `Embedding(300, 64)` (`19.2k`) with factorized `Embedding(300, 24) → Linear(24, 64)` + **frozen `content_table` (`300 × 32`)** built from Jackdaw's `centers.json` (rarity, cost, chips/mult/xmult/econ/hand-type tags). | **`~114k`** (`-8k` freed!) | **No** (tests directly on existing `.npz`!) | Zero-shot semantic sharing across all 300 items (especially rare Jokers/Tarots/Vouchers) while freeing ~8k params. |
| **v4.3 — Live `preview_play(..., rolls="low")` Candidate Features** | Compute an 8-dim worst-case score preview vector per `PlayHand` candidate (`log1p(total/chips/mult)`, `total/rem_chips`, `clears_blind`, `is_debuffed`, `dollars_delta`, `gap_to_best`) fed into a tiny context-gated MLP (`+0.8k` params). Zero RNG leakage (`rolls="low"`). | `~115k` | **Yes** (fast re-replay of `beam90` + `zenith-3`, ~45s each!) | **Expected largest leap.** Removes arithmetic & Boss-debuff burden from 120k params so capacity goes to economy, discards, and strategy. Should sharply drop `zenith-3` `va_ce` and boost both benchmarks! |
| **v4.4 — Rich Human-Visible State** | Add **Small & Big Skip Tag IDs** + ***The Fool*'s last Tarot/Planet** (zero extra `player_view` calls — cached with Boss Blind), **4 explicit dynamic Joker scaling channels** (`extra_chips/mult/xmult/counter` from `joker.ability`), and **8 Joker slots** (`MAX_JOKER = 8` for Negatives). | `~119k` | **Yes** (bundle dataset format cleanly with v4.3 or separate flag so v4.3 vs v4.4 stays isolated!) | Fixes invisible Negative Jokers, makes scaling Jokers (*Green Joker*, *Constellation*, *Hologram*) readable, and unlocks Skip Tag / *The Fool* decisions. |
| **v4.5 — Dual-Phase + HL-Gauss Distributional Critic (+ PPO Stability Test)** | Replace single MSE `value_head` with **Combat vs. Non-Combat** value heads + **64-bin HL-Gauss** categorical critic + auxiliary `win_prob_head`. Run controlled **PPO fine-tuning** (`lr=3e-5, kl=0.005`, plus reduced/terminal-focused reward ablation) on the best v4.4 SFT checkpoint. | `~124k` | No (uses v4.4 `.npz`!) | Directly tests whether separating Blind/Shop value heads + HL-Gauss eliminates the ExIt PPO regression (`33% → 23%`, `27% → 21%`) and lets PPO climb *above* SFT! |

---

### Execution Rules (Protecting Ablation Integrity)
1. **Modular feature flags in `model.py`:** Keep v3 compatibility (or clean architecture flags like `--arch v4` / `--use-modern-block`, `--use-content-table`, `--use-preview`, `--use-rich-obs`, `--use-hl-gauss`) so every prior checkpoint still loads with `eval_play.py` and every v4.x step can be toggled independently.
2. **One dataset pass, zero contamination:** When we reach v4.3/v4.4, we can record the enriched `.npz` once containing *both* the v4.3 preview arrays and v4.4 rich-obs arrays, and mask out v4.4 channels during the v4.3 run — guaranteeing **exact seed-for-seed, step-for-step identity** between v4.3 and v4.4!
3. **Log every run** into this file (`EXPERIMENTS.md`) with exact param count, val CE, 100-seed win rate, mean rounds, mean Ante, and failure notes before moving to the next step.

---

## 5. Mini-Zenith v4 Ablation Results Log

### Dual Benchmark Summary (`15 epochs, bs=512, lr=1e-3, seed=42`, 100 Unseen Seeds `1000..1099` Greedy)

| Run | Active Params | Beam90 `va_ce` (`top1`) | **Beam90 Win%** (`rounds`, `ante`, `ret`) | Zenith-3 `va_ce` (`top1`) | **Zenith-3 Win%** (`rounds`, `ante`, `ret`) | Verdict |
|---|---:|---:|---|---:|---|---|
| **v4.0 (v3 Baseline)** | `120,772` | `0.8163` (`76.5%`) | `35.0%` (`19.22r`, `7.00A`, `+45.71`) | `2.1638` (`49.4%`) | `7.0%` (`11.26r`, `4.22A`, `+20.04`) | Baseline |
| **v4.1 (`--modern-backbone`)** | `120,196` (`-576`) | `0.8493` (`75.6%`) | `32.0%` (`18.66r`, `6.81A`, `+43.69`) | `2.1553` (`48.8%`) | `13.0%` (`11.97r`, `4.36A`, `+23.48`) | **Mixed / Secondary** |
| **v4.2 (`--content-table`)** | **`112,612`** (`-8,160`) | `0.8404` (`76.0%`) | `29.0%` (`18.72r`, `6.80A`, `+43.49`) | `2.1481` (`49.1%`) | `16.0%` (`13.13r`, `4.77A`, `+26.79`) | **Big Zenith-3 Win (`2.3×` wins, `-8.2k` params!)** |
| **v4.3 (`--cand-preview`)** | `121,908` (`+1,136`) | **`0.7863`** (`76.8%`) | **`35.0%`** (`19.22r`, **`7.01A`**, **`+45.79`**) | **`2.1358`** (`49.1%`) | **`28.0%`** (**`15.43r`**, **`5.44A`**, **`+34.05`**) | **MASSIVE WIN (`4×` Zenith-3 wins + best `va_ce` on both!)** |
| **v4.4 (`--rich-obs`)** | `124,440` (`+3,668`) | `0.8535` (`75.4%`) | `33.0%` (`18.61r`, `6.80A`, `+44.12`) | `2.1907` (`48.6%`) | `8.0%` (`10.24r`, `3.85A`, `+18.81`) | **Negative (64-dim noise/fingerprint overfitting)** |
| **mz4 (`v4.2(32) + v4.3 + v4.5`)** | `122,932` (`+2,160`) | `0.8052` (`76.8%`) | `29.0%` (`18.47r`, `6.71A`, `+42.95`) | **`2.1040`** (`49.7%`) | `16.0%` (`14.74r`, med **`14.0`**, `+29.99`) | **Best `zenith-3` `va_ce`/`v_mae` (`0.47`/`0.58`), but `catalog_emb` compression hurt wins** |
| **v4.5 SFT (`v4.3 + v4.5`, full 64-dim catalog)** | `128,180` | **`0.7781`** (`77.0%`) | **`35.0%`** (`19.25r`, `7.04A`, `+45.88`) | — | — | **All-time best `beam90` SFT (`va_ce=0.7781`, `v_mae=0.47`)** |
| **v4.5 PPO Final (`262k` steps, HL-Gauss)** | `128,180` | — | `30.0%` (`19.08r`, `6.97A`, `+44.44`) | — | — | Stable (no collapse), slight over-rerolling |
| **v4.5 PPO EMA (`decay=0.995`, `262k` steps)** | `128,180` | — | `30.0%` (**`19.66r`**, **`7.15A`**, **`+46.22`**) | — | — | **ALL-TIME HIGH rounds (`19.66`), Ante (`7.15`), & return (`+46.22`)! Fixed PPO collapse!** |
| **v4.5 Win-Heavy PPO Best (`287k` steps, EMA)** | `128,180` | — | `32.0%` (`19.49r`, `7.10A`, `+46.07`) | — | — | **Fixed over-rerolling (`Reroll < 739`, `OpenBooster = 1,049`), beat SFT rounds/Ante/ret** |
| **v4.5 SFT on `zenith-3` S1–4 (`460k` steps, 1,830 wins)** | **`128,180`** | — | — | **`1.9243`** (`51.8%`) | `56.0%` (`20.64r`, med `24.0`, `7.19A`, `+52.03`) | **8× over v4.0 (`+21%` over `beam90`!)** |
| **v4.5 Win-Heavy PPO Final (`328k` steps, `zenith-3` S1–4)** | **`128,180`** | — | — | — | **`61.0%`** (**`22.94r`**, med `24.0`, **`7.95A`**, `+58.57`) | **PPO beat SFT by `+5%` wins & `+2.30` rounds!** |
| **v4.5 Win-Heavy PPO EMA (`0.995`, `328k` steps)** | **`128,180`** | — | — | — | **`62.0%`** (`22.90r`, med `24.0`, `7.91A`, `+58.68`) | **New 128k win% record (`+6%` over SFT)** |
| **v4.6 Threat + Regret + `T=256` + `emb_fix` PPO EMA (`+524k`)** | **`128,789`** | — | — | — | `61.0%` (**`22.98r`**, med `24.0`, **`7.95A`**, **`+59.27`**) | **All-time high rounds (`22.98`), Ante (`7.95`), return (`+59.27`), sampled win% `44.0%`!** |
| **v4.6 Threat + Regret + `T=256` + `emb_fix` PPO Best** | **`128,789`** | — | — | — | **`62.0%`** (`22.62r`, med `24.0`, `7.86A`, `+58.61`) | **Slashed swaps, `+165` packs (`1,434`), `+96` buys (`1,179`)** |

#### Analysis of v4.6 (`BossBlindCache` fix + Zero-Init Boss DPS Threat Meter + Pre-Boss Regret Archive + `T=256` + `emb_fix` + `vf_coef=0.167` + `econ=0`)
- **What worked:**
  - Sampled fresh PPO win rate jumped from `38%` peak (v4.5) to **`44.0%`** (v4.6), and `balatro_v46_threat_ppo_ema.pt` set **all-time 128k highs on mean rounds (`22.98`), mean Ante (`7.95`), and mean return (`+59.27`)** while slashing sloppy High Card plays in half again (`885 → 487`)!
  - **Every single sign learned by the zero-init Boss DPS Threat Meter (`threat_type_bias`) matched grandmaster Balatro logic purely from RL:**
    - `NextRound`: **negative** on `deficit (-0.0037)`, `panic_$ (-0.0025)`, `empty_j (-0.0023)` (stay in Shop & spend when behind!)
    - `OpenBooster`: **positive** on `deficit (+0.0047)`, `panic_$ (+0.0043)`
    - `Reroll`: **positive** on `deficit (+0.0022)`, `empty_j (+0.0030)`
    - `BuyCard`: **positive** on `pre_boss (+0.0054)`, `empty_j (+0.0037)`
    - `RerollBoss`: **positive** on `panic_$ (+0.0009)`
    - `SwapJokersLeft`: **negative** on `deficit (-0.0032)`, `panic_$ (-0.0025)`
- **Why greedy win% plateaued around `~61–62%` (two clear findings):**
  1. Because `threat_proj` & `threat_type_bias` started at `0.0` with the same tiny trunk LR (`2e-5`), their max weight only reached `~0.005` after 256 updates — right signs, but too small in magnitude yet to flip big Shop/Boss logits! Giving zero-init threat layers a dedicated `10×–20×` LR (or training them from step 0 in SFT) will let them reach full `±0.5–2.0` logit strength.
  2. At `128k` active params (`d_model=64, 2 layers`, 45× smaller than `zenith-3`), we have climbed from `0% → 2% → 28% → 35% → 56% → 62%` (`22.98` rounds, `7.95` Ante, `+59.27` return) — approaching the true representational ceiling of a 2-layer 64-dim Transformer on `zenith-3`'s multi-synergy Pair/High-Card meta.

#### Analysis of Stage 3 (`balatro_v45_wh_zenith3_s14_ppo_ema.pt` — `62.0%` Win Rate, `22.90–22.94` Rounds, `7.95` Ante!)
- **Complete RL Breakthrough:** Starting from our `56.0%` `zenith-3` S1–4 SFT model, **all three** Win-Heavy HL-Gauss PPO checkpoints beat SFT decisively on 100 unseen seeds (`58.0%`, `61.0%`, **`62.0%`**), lifting mean rounds by **`+2.30`** (`20.64 → 22.94`), mean Ante by **`+0.76`** (`7.19 → 7.95` — nearly Ante 8 *on average*!), and mean return by **`+6.65`** (`+52.03 → +58.68`) in just **`328k` CPU PPO steps (~45 min)**!
- **What PPO actually learned on top of SFT:**
  - Cut sloppy High Card plays (`1,454 → 885`) and sharpened disciplined Pair scaling (`2,520 → 3,280`).
  - Increased Booster Pack opens (`1,048 → 1,269`) and pack picks (`926 → 1,093`) while keeping rerolls disciplined (`1,394 → ~1,050`).
  - Sampled rollout win rate climbed steadily (`20% → 38%` fresh, `aWin%` up to `74%` on Ante 4–8 archive runs) and was **still improving** at step `328k` — meaning `128k` params has NOT even plateaued yet!
  - *(Minor note: `SwapJokersLeft` ticked up to ~13/run in `ppo_ema.pt`; bumping `novel_free_penalty` from `0.025 → 0.04` in a longer 1M-step run will keep it tight.)*

#### Analysis of Scaling `zenith-3` Data (`480 → 1,830` Wins, `113k → 460k` Steps) on `128k` `v4.3 + v4.5`
- **MASSIVE BREAKTHROUGH — `56.0%` Single-Pass Win Rate at `128,180` Active Params!**
  - Scaling from 480 White Stake runs (`113k` steps) to 1,830 Checkered Stakes 1–4 wins (`460k` steps, zero hindsight bias, same 3-discard / non-rental rules) cut `va_ce` dramatically (**`2.1358 → 1.9243`**, `va_top1 = 51.8%`, `va_type = 74.5%`, `aux_mae = 0.436`) and **doubled win rate again (`28.0% → 56.0%`, `20.64` mean rounds, MEDIAN `24.0` rounds = winning run, `7.19` Ante, `+52.03` return)** — completely shattering our `35.0%` `beam90` record with **zero PPO yet!**
  - Our tiny `128k` Transformer (45× smaller than `zenith-3`) mastered `zenith-3`'s **Pair (`2520`) / High Card (`1454`)** scaling meta once we both **closed the observability gap (`v4.3 cand_preview`)** AND **fed enough trajectories (`460k` steps)**!
  - Full `zenith-3` 128k progression: **`7.0%` (v4.0) → `16.0%` (v4.2) → `28.0%` (v4.3) → `56.0%` (v4.5 + 4× data)**!
- **Next:** Run **Win-Heavy HL-Gauss + EMA PPO** directly on `balatro_v45_zenith3_s14_sft.pt` (`56.0%`) to fix residual SFT covariate shift and see the true `128k` RL ceiling!

#### Analysis of v4.5 (Dual-Phase 64-bin HL-Gauss Critic + `win_prob_head` + `cand_preview` + EMA PPO)
- **Solved the ExIt PPO collapse!** Whereas old MSE PPO regressed sharp SFT policies badly (`18.82r → 18.17r` and `18.54r → 17.36r`), **v4.5 HL-Gauss + `cand_preview` + EMA (`0.995`) PPO climbed ABOVE SFT on every shaped objective**:
  - Mean rounds: `19.25 → 19.66` (`+0.41` rounds — **new all-time 120k single-pass record!**)
  - Mean Ante: `7.04 → 7.15` (`+0.11` Antes — **first time ever > 7.1!**)
  - Mean Return: `+45.88 → +46.22` (**new all-time record!**)
  - EMA smoothing (`0.995`) alone added **`+0.58` rounds and `+1.78` return** over raw final PPO weights (`19.08r → 19.66r`).
- **Reward alignment discovery (why `19.66r / 7.15A` still had `30%` vs `35%` wins):**
  - PPO genuinely maximized our dense reward (`+46.22 > +45.88`) by rerolling aggressively in mid-game (`Reroll: <821 → 1,267`) to guarantee surviving to Ante 7–8, sometimes running dry at Ante 8 Boss.
  - Because `make_reward()` gives ~`+38` cumulative points for surviving Antes 1–7 vs only ~`+8` for clearing Ante 8 Boss, a 5% gain in Ante 5–7 survival outweighs a 5% drop in Ante 8 win rate!
  - **Fix for future RL:** Shift toward **win-heavy / sparse terminal reward** (just like `zenith-3`, which trains on sparse Ante-8 win reward with `vmin=-2, vmax=12`) once the model already beats ~19 rounds!

---

## 6. Overall Mini-Zenith v4 Verdict (What Worked vs. What Didn't at ~120k Params)

| Zenith-3 Feature | Kept? | Measured Impact at ~120k Params |
|---|---|---|
| **Live `preview_play` (`rolls="low"` + our `"high"` ceiling)** (`v4.3`) | **YES (Must-have)** | **4× win rate on `zenith-3` (`7% → 28%`)**, best `va_ce` on both benchmarks (`0.7781` on `beam90`). Only `+1,136` params! |
| **Dual-Phase 64-bin HL-Gauss Critic + `win_prob_head` + EMA** (`v4.5`) | **YES (Must-have for RL)** | Best Critic `v_mae` (`0.47` / `0.58`), stopped PPO collapse, set **all-time high `19.66` rounds / `7.15` Ante / `+46.22` return** (`EMA` gave `+0.58r` free!). |
| **Static `content_table`** (`v4.2`) | **Conditional** | Doubled `zenith-3` wins (`7% → 16%`) at `-8.2k` params on diverse Jokers, **but** compressing `catalog_emb` below 64 dims hurt `beam90` (`35% → 29%`). Use *additively* with full 64-dim `catalog_emb` if scaling up! |
| **Modern Block (RMSNorm + QK-Norm + SwiGLU + RoPE)** (`v4.1`) | **Optional** | Helped `zenith-3` (`7% → 13%`), slightly overfit `beam90` (`35% → 32%`), `1.6×` slower on CPU. |
| **Un-gated Rich Obs (Skip Tags + Deck + Econ)** (`v4.4`) | **NO at `d=64` / 500 runs** | Diluted 64-dim global token and caused run-fingerprint overfitting (`va_ce` worse on both benchmarks). Needs wider `d_model` + zero-init adapters + millions of steps. |

#### Analysis of Stacked `mz4` (`content_table(32) + cand_preview + HL-Gauss Critic`)
- **Dual-Phase 64-bin HL-Gauss Critic (`v4.5`) immediately beat MSE Critic accuracy on BOTH datasets:** `v_mae` hit all-time bests (`0.49 → 0.47` on `beam90`, `0.63 → 0.58` on `zenith-3`), and `zenith-3` `va_ce` hit a brand-new low (`2.1040`, `va_type = 72.7%`, median rounds `14.0`!).
- **Key pattern confirmed:** Shrinking `catalog_emb` below `64` dims (`24` in v4.2, `32` in mz4) consistently lowered greedy Ante-8 win rate vs. full `64`-dim `catalog_emb + cand_preview` (`v4.3`: **`35.0%`** on `beam90` and **`28.0%`** on `zenith-3`).
- **Next step (`v4.5` PPO Stability Test):** Keep **full `64`-dim `catalog_emb` + `v4.3 cand_preview` + `v4.5 Dual-Phase HL-Gauss Critic + win_prob_head`** (`128,180` active params), train SFT on `beam90`, then run controlled PPO (`250k` steps, `critic_warmup=15`, `lr=3e-5`, `ent_coef=0.004→0.001`, `sft_kl=0.008`, `ema=0.995`) to test whether HL-Gauss + `cand_preview` + EMA finally makes PPO climb *above* SFT instead of regressing!

#### Analysis of v4.4 (Rich Human-Visible State: Skip Tags, *The Fool*, 16-dim Deck, 8×19 Jokers, `ent_econ`)
- **What happened:** Regressed `va_ce` on **both** benchmarks (`beam90: 0.8163 → 0.8535`, `zenith-3: 2.1638 → 2.1907`) and barely moved `zenith-3` (`7% → 8%`, `10.24r` vs `11.26r`), proving why isolated ablations matter!
- **Why it failed (diagnosed):**
  1. **64-dim signal dilution:** Injecting 5 full-scale random-init projections (24 Small Skip Tags + 24 Big Skip Tags + 17 deck/count floats + per-entity econ) directly onto our tiny 64-dim `g_vec` / token stream before `in_norm` drowned out core `global_proj` & `catalog_emb` signal (epoch-1 `tr_ce` started worse on both datasets!).
  2. **Spurious run-fingerprint overfitting on 500 runs:** With only ~500 training runs, `(sm_tag, bg_tag, remaining_deck)` acts as a unique per-run fingerprint (and on `beam90`, Skip Tags were *never* used, making `tag_emb` 100% pure noise!). By contrast, `zenith-3` had a **4× wider 256-dim stream**, **zero-initialized residual adapters**, and **hundreds of millions of RL steps**.
- **Decision:** **Drop un-gated `--rich-obs` from the stacked 120k Mini-Zenith v4** (keep it optional for future large-data/larger-`d_model` runs). Carry forward the proven winners: **v4.3 (`--cand-preview`) + v4.2 (`--content-table`, with wider `catalog_emb_dim=32`) → into v4.5 (`--hl-gauss-critic`)!**

#### Analysis of v4.3 (Live `preview_play` with `rolls="low"` Floor + `rolls="high"` Ceiling, `+1,136` params)
- **Biggest breakthrough so far:** With only **`+1,136` parameters**, **`zenith-3` win rate QUADRUPLED (`7.0% → 28.0%`, `+4.17` rounds, `+1.22` Ante, `+14.01` return)** and hit a new best `va_ce` on **both** benchmarks (`beam90: 0.8163 → 0.7863`, `zenith-3: 2.1638 → 2.1358`) while matching/edging our all-time `beam90` record (`35.0%`, `7.01` Ante, `+45.79` return).
- **Why `zenith-3` jumped `+21%` while `beam90` stayed at `35%`:**
  - `beam90` already plays ~90% Checkered Flushes; its remaining failures are in **Shop / Economy / Joker-scaling / Discard** decisions, not hand-scoring math.
  - `zenith-3` plays **Pair (`1686`) / High Card (`1187`)** builds where knowing exact lethal thresholds, debuffs, held-in-hand Steel/Gold preservation, and *Bloodstone/Lucky* upside is impossible without `preview_play`. For the first time, our 121k Transformer wins `28%` of Checkered runs using `zenith-3`'s Pair/High-Card meta (pure SFT on just 480 runs, zero PPO!).
- **Why `zenith-3` `va_ce` stays near `~2.13` even at `28%` wins:** Playing a Pair or High Card with 3–4 junk kickers has ~20 equivalent score-tied 5-card combinations, creating a high irreducible action-label entropy floor — so even a `-0.028` drop in `va_ce` concentrating probability onto lethal/high-score plays produced a **4× win-rate jump**!
- **Next bottlenecks exposed:** Now that hand-scoring math is solved (`v4.3`), the remaining gap on *both* `beam90` (`35%`) and `zenith-3` (`28%`) sits in **Shop / Joker scaling / Negative Jokers / Skip Tags / Discard digging** (**v4.4**) and **PPO Critic stability** (**v4.5**).

#### Analysis of v4.2 (Frozen 36-dim `content_table` + Factorized `catalog_emb (300×24 → 64)`)
- **What worked:** Even with **8,160 fewer active parameters** (`112.6k` vs `120.8k`), **`zenith-3` win rate more than doubled (`7.0% → 16.0%`, `+1.87` rounds, `+0.55` Ante, `+6.75` return)** and hit a new best `va_ce` (`2.1638 → 2.1481`). Because `zenith-3` cycles hundreds of diverse Jokers/Tarots/Vouchers across only 480 runs, static mechanical tags (`xMult`, `Scaling`, `Econ`, `Retrigger`, `Synergy`, `Rarity`, `Cost`) give massive zero-shot transfer for rare cards.
- **Trade-off on `beam90`:** Compressing learned `catalog_id_emb` from `64 → 24` dims cost a bit of per-Joker precision on the narrower Flush-focused `beam90` set (`0.8163 → 0.8404`, `35% → 29%`). When stacking winners later, keeping a wider `catalog_id_emb` (e.g. `40–48` dims) + `content_table` should get the best of both worlds.
- **Note:** `zenith-3` `va_ce` is still `2.148` — confirming the primary observability bottleneck (`preview_play` score calculator) is still untouched. Proceeding to **v4.3**.

#### Analysis of v4.1 (Pre-RMSNorm + QK-Norm + SwiGLU `d_ff=88` + Grouped Partial RoPE + `[is_left, is_right, rel_pos]`)
- **What worked:** Nearly **doubled** `zenith-3` win rate (`7.0% → 13.0%`, `+0.71` rounds, `+3.44` return) and slightly improved `zenith-3` `va_ce` (`2.1638 → 2.1553`) with 576 fewer active parameters — likely thanks to `[is_left, is_right, rel_pos]` + Grouped Partial RoPE helping variable-length Joker/hand ordering.
- **What didn't:** Slightly regressed `beam90` (`35.0% → 32.0%`, `va_ce 0.8163 → 0.8493`), overfitting earlier (val CE bottomed at epoch 8 vs. epoch 15 in v3; `tr_ce=0.6796` vs `va_ce=0.8493`), and runs ~1.6× slower on CPU (`66.8 ms` vs `39.8 ms` per 512 batch) due to losing PyTorch's fused C++ `TransformerEncoderLayer` kernels.
- **Key Takeaway:** Backbone swaps alone barely move `zenith-3` `va_ce` (`2.164 → 2.155`) — confirming the real bottleneck is **missing information/features** (`content_table`, live `preview_play`, dynamic Joker scaling), not attention block plumbing. Keep `--modern-backbone` as an optional flag, and test **v4.2–v4.5** directly against the clean v3 baseline (stacking only proven winners at the end!).

