# rl-balatro

Training a tiny **117k-parameter Entity Transformer** from scratch on CPU to play **Balatro** using [`jackdaw-balatro`](https://github.com/TylerFlar/jackdaw-balatro) via **PPO**, **Go-Explore**, and **SFT → RL** (Critic warmup + reference-policy KL anchor).

## Highlights (Checkered Deck, White Stake — 50 Unseen Seeds, Greedy)

| Stage (~113k–117k params, CPU-only) | Ante 9 Win Rate | Mean Rounds | Median | Mean Ante |
|---|---:|---:|---:|---:|
| Random Baseline | `0.0%` | `0.03` | `0.0` | `1.00` |
| `jackdaw` built-in `smart_agent` | `0.0%` | `9.70` | — | `3.26` |
| Vanilla PPO (639k steps) | `0.0%` | `7.86` | `8.0` | `3.20` |
| + Rank & Suit Embeddings + Go-Explore (1M steps) | `0.0%` | `11.50` | `11.0` | `4.10` |
| + Full Embeddings + Pack Visibility + Economy Reward (2M steps) | `2.0%` | `13.44` | `14.0` | `4.94` |
| Lookahead `preview_play()` Teacher (`teacher.py`) | `18.8%` | `15.61` | `14.0` | `5.79` |
| Pure SFT on 100k multi-deck winning steps (6m) | `10.0%` | `12.16` | `11.0` | `4.52` |
| **SFT → PPO + Critic Warmup + SFT KL Anchor (1.5M steps)** | **`30.0%` (`15/50`)** | **`17.76`** | **`17.0`** | **`6.48`** |

## Project Files

- `model.py` — 2-layer Pre-LN Entity Transformer (`d_model=64`, 4 heads, 31 tokens: global + hand + jokers + consumables + shop + pack) with categorical embeddings (`catalog_emb`, `rank_emb`, `suit_emb`, `enhancement_emb`, shared `edition_emb`, `seal_emb`, shared `set_emb`, slot position embeddings), booster-pack ID enrichment, and vectorized factored candidate-action scoring.
- `archive_env.py` — Go-Explore High-Ante state archive (`HighAnteArchive`) + `HybridBalatroVecEnv` combining fresh Ante-1 Rust `BalatroVectorEnv` workers with archived Ante 3–8 `Game.clone()` restarts.
- `train_ppo.py` — From-scratch PPO with GAE, clipped policy/value losses, free-move penalties, anti-hack economy & `hands_left` shaping, Critic warmup, optional SFT reference-policy KL penalty, and TensorBoard logging.
- `teacher.py` — Multi-deck lookahead teacher (`Game.preview_play()` + \$25 economy + Joker upgrading/ordering + Booster picks) and parallel winning-trajectory generator.
- `train_sft.py` — Masked Cross-Entropy supervised pretraining (Behavior Cloning) on winning trajectories with TensorBoard logging.
- `eval_play.py` — Step-by-step terminal playback and multi-seed benchmark evaluator.
- `export_replay.py` — Exports a standalone interactive HTML visual replay viewer (`replay.html`) with cards, Jokers, shop tiles, top-3 policy probabilities, Critic $V(s)$ timeline, and training curves.
- `explore_env.py` — Quick environment inspector and vectorized random-policy baseline.

## Quickstart

```bash
uv sync

# 1. Inspect environment & random baseline
uv run python explore_env.py

# 2. Generate winning SFT trajectories (all 15 White Stake decks)
uv run python teacher.py --deck all --target-steps 100000 --out data/sft_all_decks_100k.npz

# 3. Supervised pretraining (SFT)
uv run python train_sft.py --data data/sft_all_decks_100k.npz --epochs 15

# 4. SFT -> PPO fine-tuning with Critic warmup, Go-Explore archive & SFT KL anchor
uv run python train_ppo.py \
  --resume checkpoints/balatro_sft.pt \
  --deck b_checkered \
  --total-steps 1500000 \
  --critic-warmup 15 \
  --sft-kl-coef 0.005 \
  --lr 1e-4 \
  --save-path checkpoints/balatro_sft_ppo.pt

# 5. View TensorBoard curves, benchmark, or export a visual HTML replay
uv run tensorboard --logdir runs
uv run python eval_play.py --checkpoint checkpoints/balatro_sft_ppo.pt --episodes 50 --quiet
uv run python export_replay.py --checkpoint checkpoints/balatro_sft_ppo.pt --best-of 20 --out replay.html
```
