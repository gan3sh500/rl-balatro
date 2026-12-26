# rl-balatro

Training a tiny **~128k active-parameter Entity Transformer** (`d_model=64, 2 layers`) on a **CPU-only laptop** to play **Balatro** using [`jackdaw-balatro`](https://github.com/TylerFlar/jackdaw-balatro) via **Supervised Fine-Tuning (SFT)**, **Expert Iteration (Beam Search)**, **Grandmaster Distillation (`zenith-3`)**, and **HL-Gauss PPO** with **Pre-Boss Regret Replay** and **EMA weights**.

> **Current 128k Single-Pass Record (Checkered Deck, White Stake — 100 Unseen Seeds `1000..1099`, Greedy, Zero Search):**
> **`62.0%` Ante-8+ Win Rate (`62/100`)** · **`22.90–22.98` Mean Rounds (`24.0` Median = Win!)** · **`7.91–7.95` Mean Ante** · **`+58.68–59.27` Mean Return**
> *(45× fewer active parameters than `zenith-3`'s 5.77M Transformer!)*

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete ablation ledger, failure autopsies, and research notes.

---

## Benchmark Progression (Checkered Deck, White Stake — 100 Unseen Seeds `1000..1099`, Greedy, Single Pass)

| Milestone | Active Params | Method & Data | Win Rate | Mean Rounds (Med) | Mean Ante | Mean Return |
|---|---:|---|---:|---:|---:|---:|
| Random Baseline | — | Uniform legal actions | `0.0%` | `0.06` | `1.00` | — |
| Pure PPO from Scratch (2M steps) | `~117k` | `balatro_ppo.pt` (Go-Explore + full emb + econ) | `2.0%` | `12.75` | — | — |
| Lookahead Teacher (`teacher.py`) | — | Hand-coded 1-step `preview_play` heuristic | `22.0%` | `15.83` | `5.84` | — |
| v1 SFT → PPO (1.5M steps) | `~117k` | Checkered Ante ≥ 10 Teacher SFT + KL-anchored PPO | `28.0%` | `18.02` | `6.58` | — |
| v3 ExIt `beam90` Pure SFT | `120.8k` | 100k steps from `88.6%`-win Policy-Guided Beam Search (`W=12, B=4`) | `35.0%` | `19.22` (`20.0`) | `7.00` | `+45.71` |
| Naive `zenith-3` SFT (v4.0) | `120.8k` | 480 `zenith-3` (`98%`) White Stake wins — *observability gap!* | `7.0%` | `11.26` (`9.0`) | `4.22` | `+20.04` |
| + v4.2 Static `content_table` | `112.6k` | 36-dim frozen center metadata + factorized `catalog_emb` (480 wins) | `16.0%` | `13.13` (`11.0`) | `4.77` | `+26.79` |
| + v4.3 Live `preview_play` | `121.9k` | Deterministic `rolls="low"` floor + `rolls="high"` ceiling (480 wins) | `28.0%` | `15.43` (`13.0`) | `5.44` | `+34.05` |
| + v4.5 HL-Gauss + 4× `zenith-3` S1–4 SFT | `128.2k` | 1,830 verified Checkered Stakes 1–4 wins (`460k` steps, zero PPO) | `56.0%` | `20.64` (`24.0`) | `7.19` | `+52.03` |
| **+ v4.5 Win-Heavy HL-Gauss + EMA PPO** | **`128.2k`** | **`328k` steps Win-Heavy HL-Gauss PPO (`ema=0.995`)** | **`62.0%`** | **`22.90`** (`24.0`) | **`7.91`** | **`+58.68`** |
| **+ v4.6 Threat + Regret + `T=256` + `emb_fix`** | **`128.8k`** | **`+524k` steps (EMA: `61%` / Best: `62%`, sampled PPO win% `44%`)** | **`61–62%`** | **`22.98`** (`24.0`) | **`7.95`** | **`+59.27`** |

---

## Key Technical Highlights

- **Tiny Entity Transformer (`model.py`, `128.8k` active Actor-Critic params):**
  - 2-layer Pre-LN Transformer (`d_model=64, n_heads=4, ffn_dim=128`) over 31 entity tokens (`1` global + `8` hand + `5` jokers + `2` consumables + `10` shop + `5` pack), with `BossBlindCache` (all 30 Boss Blinds + automatic `RerollBoss` invalidation), booster-pack catalog ID enrichment, 5-slot left-to-right play order (`play_pos_head`), pure-PyTorch 12-hand classifier (`classify_play_hands_torch`) + bilinear `hand_lvl_gate` (*The Eye* / *The Mouth*), and SFT-only auxiliary score world-model.
  - **v4.3 Live Deterministic Score Previews (`--cand-preview`, `+1,136` params):** Context-gated MLP over 10 zero-peeking `preview_play(rolls="low" + "high")` features per legal `PlayHand` (guaranteed floor, lucky ceiling, blind progress, lethal flag, debuff trap, cash delta, gap-to-best). Quadrupled `zenith-3` distillation (`7% → 28%`).
  - **v4.5 Dual-Phase 64-Bin HL-Gauss Critic + `win_prob_head` + EMA (`--hl-gauss-critic`):** Splits Combat (`SelectingHand`) vs. Non-Combat (Shop/Pack/BlindSelect) 64-bin distributional value heads, eliminating MSE gradient spikes and PPO regression.
  - **v4.6 Zero-Init Boss DPS Threat Meter (`--enable-dps-threat`, `+609` params):** Tracks empirical single-hand DPS vs. upcoming visible Boss chip target (*Violet Vessel* 300k, *The Wall* 2×, *The Needle* 1-hand) and surplus cash (`>$25`).
  - **Optional ablated modules** (all behind flags, backwards-compatible): `--modern-backbone` (Pre-RMSNorm + QK-Norm + SwiGLU + Grouped Partial RoPE), `--content-table` (36-dim frozen `centers.json` semantics), `--rich-obs` (8×19 Jokers, Skip Tags, *The Fool*, 16-dim remaining deck, `ent_econ`).
- **PPO & Exploration Stack (`train_ppo.py`, `archive_env.py`):**
  - **Win-Heavy HL-Gauss PPO** (`+36` Ante-8 win / `-3` loss), **Pre-Boss Failure Regret Archive** (replays fatal pre-Boss Shop/BlindSelect states), **`emb_fix`** (`Adam eps=1e-8, wd=0.0` for embeddings), **`T=256`** full-episode rollouts (`gae_lambda=0.985`, `vf_coef=0.167`), `state_hash()` revisit free-move penalties, constant reference-policy KL anchor, and EMA weights (`decay=0.995`).

---

## Project Files

- `model.py` — `BalatroTransformer` (v1–v4.6), `HLGaussLoss`, `BossBlindCache` + Boss DPS Threat Meter, `compute_cand_previews`, `build_content_table`, `classify_play_hands_torch`.
- `train_sft.py` — Low-RAM (`float16` + sparse preview) masked Cross-Entropy SFT with joint auxiliary score/debuff + detached Critic (MSE or HL-Gauss) calibration.
- `train_ppo.py` — From-scratch PPO with HL-Gauss + `win_prob_head`, `emb_fix`, live `cand_preview`, `--win-heavy-reward`, SFT KL anchor, revisit swap penalties, and EMA checkpoints.
- `archive_env.py` — `HighAnteArchive` + **Pre-Boss Failure Regret Archive** + `HybridBalatroVecEnv` (fresh Ante-1 Rust `BalatroVectorEnv` + cloned high-Ante/regret restarts).
- `convert_arena_tapes.py` — Bit-exact replay converter for [`jackdaw-arena-archive`](https://github.com/TylerFlar/jackdaw-arena-archive) JSONL.GZ tapes (`state_hash()` verified) with 8× aux labels & sparse v4.3 previews.
- `beam_search.py` & `run_exit_loop.py` — Policy-guided Beam Search (`88.6%` Checkered White Stake win rate) and automated Expert Iteration loop.
- `enrich_preview_dataset.py` — Bit-exact dataset enricher attaching sparse v4.3 previews / v4.4 rich obs to existing `.npz` datasets.
- `diagnose_model.py` — 100-seed failure-mode autopsy tool (killer Bosses, unspent `$`, missed lethals, held Blue Seal/Gold/Steel, Joker synergy discipline).
- `eval_play.py` & `export_replay.py` — Terminal playback, multi-seed greedy/sampled benchmark, and standalone interactive HTML replay viewer (`replay.html`).
- `teacher.py` & `explore_env.py` — Heuristic 1-step lookahead teacher and environment inspector.
- `EXPERIMENTS.md` & `NOTES.md` — Full ablation results table, diagnosed failure modes, and future RL notes.

---

## Quickstart

```bash
uv sync

# 1. Convert verified winning runs from Jackdaw Arena tapes (e.g. zenith-3 Checkered Stakes 1-4)
uv run python convert_arena_tapes.py \
  --input data/arena/tapes-zenith-3.jsonl.gz \
  --deck b_checkered --stakes 1,2,3,4 --with-preview --workers 6 \
  --out data/arena_zenith3_checkered_s14_prev.npz

# 2. Train 128k v4.5 SFT (live preview_play + Dual-Phase 64-bin HL-Gauss Critic)
uv run python train_sft.py \
  --data data/arena_zenith3_checkered_s14_prev.npz \
  --epochs 15 --batch-size 512 --lr 1e-3 --torch-threads 6 \
  --cand-preview --hl-gauss-critic \
  --save-path checkpoints/balatro_v45_zenith3_s14_sft.pt

# 3. Win-Heavy HL-Gauss + EMA PPO with DPS Threat Meter, Regret Archive, T=256 & emb_fix
uv run python train_ppo.py \
  --resume checkpoints/balatro_v45_zenith3_s14_sft.pt \
  --enable-dps-threat --win-heavy-reward --econ-reward-coef 0.0 \
  --deck b_checkered --stake 1 --total-steps 524288 \
  --num-envs 8 --num-steps 256 --archive-envs 2 --min-archive-ante 4 \
  --gae-lambda 0.985 --vf-coef 0.167 --critic-warmup 15 \
  --lr 2e-5 --ent-coef 0.002 --ent-coef-end 0.0004 \
  --sft-kl-coef 0.008 --sft-kl-end 0.006 --ema-decay 0.995 \
  --revisit-free-penalty 0.25 --novel-free-penalty 0.05 \
  --save-path checkpoints/balatro_v46_ppo.pt

# 4. Evaluate on 100 unseen seeds, run failure autopsy, or export HTML replay
uv run python eval_play.py --checkpoint checkpoints/balatro_v46_ppo_ema.pt --episodes 100 --seed 1000 --quiet
uv run python diagnose_model.py --checkpoint checkpoints/balatro_v46_ppo_ema.pt --episodes 100 --seed 1000
uv run python export_replay.py --checkpoint checkpoints/balatro_v46_ppo_ema.pt --best-of 20 --out replay.html
```
