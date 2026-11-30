"""A human-style opponent built from the Swords and Ravens frequency prior.

The archive does not record the hidden order choices, but it records the
revealed orders and every public action. ``tools/build_human_prior.py`` turns
those into frequency tables; this policy blends them with the greedy score and
samples, so it reproduces human habits instead of one deterministic heuristic.

It is a *style* prior, not a clone: the frequencies are marginal (house, round,
region, action), because the log has no intermediate board states. The greedy
fallback keeps it legal and competent when the prior has no observation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agot.agents.base import one_hot_target
from agot.agents.greedy_agent import GreedyPolicy
from agot.engine.actions import Action, ActionKind
from agot.engine.game import Game


def canonical_order(key: str | None) -> str | None:
    """Collapse the two one-strength tokens onto the family the log records."""
    if key in ("defend_1a", "defend_1b"):
        return "defend_1"
    if key in ("support_a", "support_b"):
        return "support"
    if key in ("raid_a", "raid_b"):
        return "raid"
    if key in ("consolidate_a", "consolidate_b"):
        return "consolidate"
    return key


def _ratio(counts: dict, key: str) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return counts.get(key, 0) / total


class HumanPrior:
    """The frequency tables plus their fallback chain."""

    def __init__(self, payload: dict) -> None:
        if payload.get("version") != 1:
            raise ValueError("unsupported human prior version")
        self.source = payload.get("source", {})
        self.orders = payload.get("orders", {})
        self.orders_by_round = payload.get("orders_by_round", {})
        self.orders_by_house = payload.get("orders_by_house", {})
        self.orders_global = payload.get("orders_global", {})
        self.actions = payload.get("actions", {})
        self.actions_by_round = payload.get("actions_by_round", {})
        self.actions_by_house = payload.get("actions_by_house", {})

    @classmethod
    def load(cls, path: str | Path) -> HumanPrior:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def load_default(cls) -> HumanPrior:
        """The prior shipped in ``agot/data`` (derived from the local archive)."""
        from importlib import resources

        path = resources.files("agot.data") / "human_prior.json"
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def order_prior(self, house: str, round_number: int, region: str, key: str) -> float:
        canonical = canonical_order(key)
        if canonical is None:
            return 0.0
        region_counts = (
            self.orders.get(house, {})
            .get(str(round_number), {})
            .get(region, {})
        )
        if region_counts:
            return _ratio(region_counts, canonical)
        round_counts = self.orders_by_round.get(str(round_number), {})
        if round_counts:
            return _ratio(round_counts, canonical)
        house_counts = self.orders_by_house.get(house, {})
        if house_counts:
            return _ratio(house_counts, canonical)
        return _ratio(self.orders_global, canonical)

    def action_prior(self, kind: str, house: str, round_number: int, key: str) -> float:
        house_round = self.actions.get(kind, {}).get(house, {}).get(str(round_number), {})
        if house_round:
            return _ratio(house_round, key)
        house_counts = self.actions_by_house.get(kind, {}).get(house, {})
        if house_counts:
            return _ratio(house_counts, key)
        round_counts = self.actions_by_round.get(kind, {}).get(str(round_number), {})
        if round_counts:
            return _ratio(round_counts, key)
        return 0.0


class HumanPriorPolicy(GreedyPolicy):
    """Greedy scores + a human-frequency prior, sampled with a temperature."""

    name = "human-prior"

    def __init__(
        self,
        prior: HumanPrior,
        seed: int | None = None,
        *,
        temperature: float = 0.8,
        prior_weight: float = 1.5,
    ) -> None:
        super().__init__(seed, noise=0.0)
        self.prior = prior
        self.temperature = temperature
        self.prior_weight = prior_weight

    def _prior(self, game: Game, action: Action) -> float:
        house = action.house or game.current_player() or ""
        round_number = int(game.state.round)
        kind = action.kind
        if kind is ActionKind.PLACE_ORDER and action.region and action.order:
            return self.prior.order_prior(house, round_number, action.region, action.order)
        if kind is ActionKind.MARCH and action.region and action.target:
            key = f"{action.region}>{action.target}"
            return self.prior.action_prior("march", house, round_number, key)
        if kind is ActionKind.RESOLVE_RAID and action.region:
            key = f"{action.region}>{action.target or ''}"
            return self.prior.action_prior("raid", house, round_number, key)
        if kind is ActionKind.RESOLVE_CONSOLIDATE and action.region:
            return self.prior.action_prior("consolidate", house, round_number, action.region)
        if kind in (ActionKind.MUSTER, ActionKind.UPGRADE) and action.region:
            key = f"{action.region}>{action.unit or ''}"
            return self.prior.action_prior("muster", house, round_number, key)
        return 0.0

    def decide(self, game: Game) -> tuple[Action, np.ndarray]:
        actions = game.legal_actions()
        if not actions:  # pragma: no cover - defensive
            raise RuntimeError("no legal actions to choose from")
        scores = np.asarray([self._score(game, action) for action in actions], dtype=np.float64)
        spread = float(scores.std())
        if spread > 1e-9:
            scores = (scores - scores.mean()) / spread
        else:
            scores = scores - scores.mean()
        prior = np.asarray([self._prior(game, action) for action in actions], dtype=np.float64)
        combined = scores + self.prior_weight * prior
        if self.temperature <= 0:
            best = int(np.argmax(combined))
        else:
            shifted = combined / self.temperature
            shifted -= shifted.max()
            weights = np.exp(shifted)
            best = int(self.rng.choices(range(len(actions)), weights=weights)[0])
        return actions[best], one_hot_target(best, len(actions))


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Exposed for tests and future blend experiments."""
    if temperature <= 0:
        result = np.zeros_like(scores, dtype=np.float64)
        result[int(np.argmax(scores))] = 1.0
        return result
    shifted = scores / temperature
    shifted -= shifted.max()
    weights = np.exp(shifted)
    return weights / weights.sum()
