"""Go-Explore High-Ante State Archive + Hybrid Vector Environment for Balatro RL.

Combines:
- `n_fresh` fast Rust environments (`BalatroVectorEnv`) that always start from Ante 1
  (preventing catastrophic forgetting and feeding newly discovered builds into the archive)
- `n_archive` archive-reset environments (`BalatroGymnasiumEnv` + `ArchiveAdapter`) that
  reset directly into cloned Ante 3–8 states sampled from `HighAnteArchive` (weighted
  toward higher Antes), giving the agent 10x more practice on late-game shops & Boss Blinds.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from gymnasium.vector import AutoresetMode

from jackdaw.core import Game
from jackdaw.engine.actions import GamePhase
from jackdaw.env import BalatroGymnasiumEnv, BalatroVectorEnv, RewardFn
from jackdaw.env.game_interface import game_state

from model import enrich_pack_cards_inplace

SNAPSHOT_PHASES = (GamePhase.ROUND_EVAL, GamePhase.SHOP, GamePhase.BLIND_SELECT)


class HighAnteArchive:
    """Rolling per-Ante ring buffer of cloned Balatro `Game` states (Antes 3..8)."""

    def __init__(
        self,
        min_ante: int = 3,
        max_ante: int = 8,
        cap_per_ante: int = 48,
        ante_power: float = 1.5,
    ) -> None:
        self.min_ante = min_ante
        self.max_ante = max_ante
        self.cap_per_ante = cap_per_ante
        self.ante_power = ante_power
        self.buckets: dict[int, deque[Game]] = {
            a: deque(maxlen=cap_per_ante) for a in range(min_ante, max_ante + 1)
        }
        self.total_added = 0

    def add(self, ante: int, game: Game) -> None:
        if self.min_ante <= ante <= self.max_ante:
            self.buckets[ante].append(game.clone())
            self.total_added += 1

    def sample(self, rng: np.random.Generator) -> tuple[int, Game] | None:
        non_empty = [a for a, buf in self.buckets.items() if len(buf) > 0]
        if not non_empty:
            return None
        weights = np.array(
            [(a - self.min_ante + 1) ** self.ante_power for a in non_empty], dtype=np.float64
        )
        probs = weights / weights.sum()
        chosen_ante = int(rng.choice(non_empty, p=probs))
        buf = self.buckets[chosen_ante]
        idx = int(rng.integers(0, len(buf)))
        return chosen_ante, buf[idx].clone()

    def summary(self) -> str:
        parts = [f"A{a}:{len(self.buckets[a])}" for a in range(self.min_ante, self.max_ante + 1) if len(self.buckets[a]) > 0]
        return " ".join(parts) if parts else "empty"


class _ArchiveAdapter:
    """GameAdapter that resets into a cloned Game from HighAnteArchive when available."""

    def __init__(self, archive: HighAnteArchive, rng: np.random.Generator) -> None:
        self._archive = archive
        self._rng = rng
        self._game: Game | None = None
        self.started_from_archive: bool = False
        self.start_ante: int = 1

    def reset(
        self,
        back_key: str,
        stake: int,
        seed: str,
        *,
        challenge: dict[str, Any] | str | None = None,
    ):
        sampled = self._archive.sample(self._rng)
        if sampled is not None:
            self.start_ante, self._game = sampled
            self.started_from_archive = True
        else:
            challenge_id = challenge.get("id") if isinstance(challenge, dict) else challenge
            self._game = Game.new(back_key, stake, seed, challenge_id)
            self.start_ante = 1
            self.started_from_archive = False
        return game_state(self._game)

    def step(self, action):
        assert self._game is not None
        self._game.step(action)
        return game_state(self._game)

    def get_legal_actions(self):
        assert self._game is not None
        return self._game.legal_actions()

    @property
    def game(self) -> Game:
        assert self._game is not None
        return self._game

    @property
    def done(self) -> bool:
        assert self._game is not None
        return self._game.phase == GamePhase.GAME_OVER

    @property
    def won(self) -> bool:
        assert self._game is not None
        return game_state(self._game).won


class HybridBalatroVecEnv:
    """Unified vectorized environment combining fresh Ante-1 envs and Go-Explore archive envs."""

    def __init__(
        self,
        num_envs: int,
        archive_envs: int,
        back_keys: list[str],
        stakes: list[int],
        reward_fn: RewardFn,
        env_threads: int = 4,
        min_archive_ante: int = 3,
        archive_cap: int = 48,
        seed: int = 42,
    ) -> None:
        if not (0 <= archive_envs < num_envs):
            raise ValueError(f"archive_envs ({archive_envs}) must be in [0, num_envs - 1]")
        self.num_envs = num_envs
        self.n_archive = archive_envs
        self.n_fresh = num_envs - archive_envs
        self.min_archive_ante = min_archive_ante
        self._rng = np.random.default_rng(seed + 999)

        self.archive = HighAnteArchive(
            min_ante=min_archive_ante, max_ante=8, cap_per_ante=archive_cap
        )

        self._fresh = BalatroVectorEnv(
            num_envs=self.n_fresh,
            back_keys=back_keys,
            stakes=stakes,
            reward_fn=reward_fn,
            autoreset_mode=AutoresetMode.SAME_STEP,
            num_threads=env_threads,
        )
        self._fresh_last_round = np.zeros(self.n_fresh, dtype=np.int64)

        self._arch_adapters: list[_ArchiveAdapter] = []
        self._arch_envs: list[BalatroGymnasiumEnv] = []
        self._arch_obs: list[dict[str, np.ndarray]] = []
        self._arch_last_round = np.zeros(self.n_archive, dtype=np.int64)

        for idx in range(self.n_archive):
            adapter = _ArchiveAdapter(self.archive, self._rng)
            self._arch_adapters.append(adapter)
            # Capture adapter by default arg in factory
            env = BalatroGymnasiumEnv(
                adapter_factory=lambda a=adapter: a,
                back_keys=back_keys,
                stakes=stakes,
                seed_prefix=f"ARCH_{idx}",
                reward_fn=reward_fn,
            )
            self._arch_envs.append(env)

        self._obs_keys = tuple(self._fresh.single_observation_space.spaces.keys())
        self.dollars = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self, seed: int = 0) -> dict[str, np.ndarray]:
        fresh_obs, _ = self._fresh.reset(seed=seed)
        self._fresh_last_round.fill(0)
        for i in range(self.n_fresh):
            self.dollars[i] = self._fresh.state(i).dollars
        self._arch_obs = []
        for j, env in enumerate(self._arch_envs):
            obs_j, _ = env.reset(seed=seed + 10_000 + j)
            self._arch_obs.append(obs_j)
            self._arch_last_round[j] = env.game.round
            self.dollars[self.n_fresh + j] = env.game.dollars
        return self._merge_obs(fresh_obs)

    def action_tables(self) -> list[list[tuple[int, int | None, list[int] | None]]]:
        tables: list[list[tuple[int, int | None, list[int] | None]]] = [
            self._fresh._core.action_table(i) for i in range(self.n_fresh)
        ]
        for env in self._arch_envs:
            tables.append(
                [
                    (
                        int(fa.action_type),
                        fa.entity_target,
                        list(fa.card_target) if fa.card_target is not None else None,
                    )
                    for fa in env._action_table
                ]
            )
        return tables

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        nf = self.n_fresh
        fresh_obs, fresh_rew, fresh_term, fresh_trunc, fresh_info = self._fresh.step(actions[:nf])
        fresh_done = fresh_term | fresh_trunc

        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminated = np.empty(self.num_envs, dtype=np.bool_)
        truncated = np.empty(self.num_envs, dtype=np.bool_)
        rewards[:nf] = fresh_rew
        terminated[:nf] = fresh_term
        truncated[:nf] = fresh_trunc

        finished: list[dict[str, Any]] = []
        if np.any(fresh_done):
            finfo = fresh_info.get("final_info", fresh_info)
            for i in np.flatnonzero(fresh_done):
                finished.append(
                    {
                        "env_idx": int(i),
                        "is_archive": False,
                        "start_ante": 1,
                        "ante": int(finfo["balatro/ante_reached"][i]),
                        "rounds": int(finfo["balatro/rounds_beaten"][i]),
                        "won": bool(finfo["balatro/won"][i]),
                    }
                )
                self._fresh_last_round[i] = 0

        # Update current dollars and snapshot high-Ante states from surviving fresh envs
        for i in range(nf):
            st = self._fresh.state(i)
            self.dollars[i] = st.dollars
            if (
                self.n_archive > 0
                and not fresh_done[i]
                and st.ante >= self.min_archive_ante
                and st.round > self._fresh_last_round[i]
                and st.phase in SNAPSHOT_PHASES
            ):
                self.archive.add(st.ante, self._fresh.game(i))
                self._fresh_last_round[i] = st.round

        # Step archive envs (SAME_STEP auto-reset semantics)
        for j, env in enumerate(self._arch_envs):
            env_idx = nf + j
            obs_j, rew_j, term_j, trunc_j, info_j = env.step(int(actions[env_idx]))
            rewards[env_idx] = float(rew_j)
            terminated[env_idx] = bool(term_j)
            truncated[env_idx] = bool(trunc_j)

            if term_j or trunc_j:
                adapter = self._arch_adapters[j]
                finished.append(
                    {
                        "env_idx": env_idx,
                        "is_archive": adapter.started_from_archive,
                        "start_ante": adapter.start_ante,
                        "ante": int(info_j.get("balatro/ante_reached", adapter.start_ante)),
                        "rounds": int(info_j.get("balatro/rounds_beaten", 0)),
                        "won": bool(info_j.get("balatro/won", False)),
                    }
                )
                obs_j, _ = env.reset()
                self._arch_last_round[j] = env.game.round
                self.dollars[env_idx] = env.game.dollars
            else:
                g = env.game
                self.dollars[env_idx] = g.dollars
                if (
                    g.ante >= self.min_archive_ante
                    and g.round > self._arch_last_round[j]
                    and g.phase in SNAPSHOT_PHASES
                ):
                    self.archive.add(g.ante, g)
                    self._arch_last_round[j] = g.round

            self._arch_obs[j] = obs_j

        return self._merge_obs(fresh_obs), rewards, terminated, truncated, finished

    def _enrich_pack_obs(self, fresh_obs: dict[str, np.ndarray]) -> None:
        fresh_pack_counts = fresh_obs["entity_counts"][:, 4]
        for i in np.flatnonzero(fresh_pack_counts > 0):
            enrich_pack_cards_inplace(fresh_obs["pack_card"][i], self._fresh.game(int(i)))
        for j, env in enumerate(self._arch_envs):
            if self._arch_obs[j]["entity_counts"][4] > 0:
                enrich_pack_cards_inplace(self._arch_obs[j]["pack_card"], env.game)

    def _merge_obs(self, fresh_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self._enrich_pack_obs(fresh_obs)
        if self.n_archive == 0:
            return fresh_obs
        merged: dict[str, np.ndarray] = {}
        for k in self._obs_keys:
            arch_stack = np.stack([o[k] for o in self._arch_obs], axis=0)
            merged[k] = np.concatenate([fresh_obs[k], arch_stack], axis=0)
        return merged
