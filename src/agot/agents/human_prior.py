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
        self.actions_context = payload.get("actions_context", {})
        self.actions_by_round = payload.get("actions_by_round", {})
        self.actions_by_house = payload.get("actions_by_house", {})
        self.actions_global = payload.get("actions_global", {})

    @classmethod
    def load(cls, path: str | Path) -> HumanPrior:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def load_default(cls) -> HumanPrior:
        """The prior shipped in ``agot/data`` (derived from the local archive)."""
        from importlib import resources

        path = resources.files("agot") / "data" / "human_prior.json"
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

    def order_cell(self, house: str, round_number: int, region: str) -> dict:
        return self.orders.get(house, {}).get(str(round_number), {}).get(region, {})

    def order_count(self, house: str, round_number: int, region: str) -> int:
        return sum(self.order_cell(house, round_number, region).values())

    def order_book(
        self,
        house: str,
        round_number: int,
        region: str,
        *,
        min_count: int = 100,
        min_share: float = 0.6,
    ) -> str | None:
        """The deterministic round-1/2 opening order when the cell is dense."""
        if round_number > 2:
            return None
        cell = self.order_cell(house, round_number, region)
        total = sum(cell.values())
        if total < min_count:
            return None
        best, count = max(cell.items(), key=lambda item: item[1])
        if count / total < min_share:
            return None
        return best

    def action_count(self, kind: str, house: str, round_number: int) -> int:
        cell = self.actions.get(kind, {}).get(house, {}).get(str(round_number), {})
        return sum(cell.values())

    def action_key_count(self, kind: str, house: str, round_number: int, key: str) -> int:
        cell = self.actions.get(kind, {}).get(house, {}).get(str(round_number), {})
        return int(cell.get(key, 0))

    def action_context_key_count(
        self, kind: str, house: str, round_number: int, key: str
    ) -> int:
        cell = self.actions_context.get(kind, {}).get(house, {}).get(str(round_number), {})
        return int(cell.get(key, 0))

    def action_context_prior(
        self, kind: str, house: str, round_number: int, key: str
    ) -> float | None:
        """The prior for a board-conditioned key, or ``None`` when unseen.

        The key is ``origin>target|family`` where ``family`` is the order family
        on the target region at the reveal (``none`` for an empty area).
        """
        cell = self.actions_context.get(kind, {}).get(house, {}).get(str(round_number), {})
        if key in cell:
            return _ratio(cell, key)
        return None

    def action_prior(self, kind: str, house: str, round_number: int, key: str) -> float:
        house_round = self.actions.get(kind, {}).get(house, {}).get(str(round_number), {})
        if key in house_round:
            return _ratio(house_round, key)
        house_counts = self.actions_by_house.get(kind, {}).get(house, {})
        if key in house_counts:
            return _ratio(house_counts, key)
        round_counts = self.actions_by_round.get(kind, {}).get(str(round_number), {})
        if key in round_counts:
            return _ratio(round_counts, key)
        global_counts = self.actions_global.get(kind, {})
        if key in global_counts:
            return _ratio(global_counts, key)
        return 0.0


class HumanPriorPolicy(GreedyPolicy):
    """Greedy scores + a human-frequency prior, sampled with a temperature."""

    name = "human-prior"

    #: Prior weight per decision kind, in standard deviations of the greedy
    #: score: one prior z is worth this many greedy z. Orders are where the
    #: greedy heuristic is weakest and the archive densest; raids and
    #: consolidates are already well handled by the greedy.
    PRIOR_WEIGHTS = {
        ActionKind.PLACE_ORDER: 1.2,
        ActionKind.MARCH: 1.0,
        ActionKind.MUSTER: 0.6,
        ActionKind.UPGRADE: 0.6,
        ActionKind.RESOLVE_RAID: 0.4,
    }

    #: Per-kind sampling temperature. Kinds the greedy does not score at all
    #: (Raven, blade, consolidate-muster) stay deterministic instead of being
    #: sampled uniformly.
    TEMPERATURES = {
        ActionKind.PLACE_ORDER: 0.45,
        ActionKind.MARCH: 0.3,
        ActionKind.RESOLVE_RAID: 0.3,
        ActionKind.MUSTER: 0.3,
        ActionKind.UPGRADE: 0.3,
    }

    #: Keep the sampled tail short; with 15-45 candidates the softmax tail is
    #: mostly noise.
    TOP_K = 4

    #: A conditioned march/raid key needs this many observations before it
    #: overrides the marginal table; otherwise a singleton context would get
    #: full weight.
    CONTEXT_MIN_COUNT = 10

    def __init__(
        self,
        prior: HumanPrior,
        seed: int | None = None,
        *,
        temperature: float | None = None,
        prior_scale: float = 1.0,
    ) -> None:
        super().__init__(seed, noise=0.0)
        self.prior = prior
        self.temperature = temperature
        self.prior_scale = prior_scale

    def _temperature_for(self, actions: list[Action]) -> float:
        if self.temperature is not None:
            return self.temperature
        # Every order decision carries a PASS alternative; it must not make the
        # decision look mixed and silently disable the per-kind temperature.
        kinds = {action.kind for action in actions if action.kind is not ActionKind.PASS}
        if len(kinds) != 1:
            return 0.0
        return self.TEMPERATURES.get(next(iter(kinds)), 0.0)

    def _weight_for(self, action: Action) -> float:
        return self.prior_scale * self.PRIOR_WEIGHTS.get(action.kind, 0.0)

    def _target_family(self, game: Game, target: str | None) -> str:
        region = game.state.regions.get(target) if target else None
        order = region.order if region is not None else None
        return canonical_order(order) or "none"

    def _prior(self, game: Game, action: Action) -> float:
        house = action.house or game.current_player() or ""
        round_number = int(game.state.round)
        kind = action.kind
        if kind is ActionKind.PLACE_ORDER and action.region and action.order:
            book = self.prior.order_book(house, round_number, action.region)
            if book is not None:
                if canonical_order(action.order) == book:
                    return 1.0
                # The book's top order may be illegal (a starred token already
                # used); keep the marginal signal instead of zeroing the rest.
                return self.prior.order_prior(
                    house, round_number, action.region, action.order
                )
            return self.prior.order_prior(house, round_number, action.region, action.order)
        if kind is ActionKind.MARCH and action.region and action.target:
            base = f"{action.region}>{action.target}"
            family = self._target_family(game, action.target)
            context_key = f"{base}|{family}"
            context_count = self.prior.action_context_key_count(
                "march", house, round_number, context_key
            )
            if context_count >= self.CONTEXT_MIN_COUNT:
                return self.prior.action_context_prior(
                    "march", house, round_number, context_key
                )
            return self.prior.action_prior("march", house, round_number, base)
        if kind is ActionKind.RESOLVE_RAID and action.region:
            base = f"{action.region}>{action.target or ''}"
            family = self._target_family(game, action.target)
            context_key = f"{base}|{family}"
            context_count = self.prior.action_context_key_count(
                "raid", house, round_number, context_key
            )
            if context_count >= self.CONTEXT_MIN_COUNT:
                return self.prior.action_context_prior(
                    "raid", house, round_number, context_key
                )
            return self.prior.action_prior("raid", house, round_number, base)
        if kind is ActionKind.RESOLVE_CONSOLIDATE and action.region:
            return self.prior.action_prior("consolidate", house, round_number, action.region)
        if kind in (ActionKind.MUSTER, ActionKind.UPGRADE) and action.region:
            key = f"{action.region}>{action.unit or ''}"
            table = "muster" if kind is ActionKind.MUSTER else "upgrade"
            return self.prior.action_prior(table, house, round_number, key)
        return 0.0

    def _prior_count(self, game: Game, action: Action) -> int:
        house = action.house or game.current_player() or ""
        round_number = int(game.state.round)
        kind = action.kind
        if kind is ActionKind.PLACE_ORDER and action.region:
            return self.prior.order_count(house, round_number, action.region)
        if kind is ActionKind.MARCH:
            family = self._target_family(game, action.target)
            key = f"{action.region}>{action.target}|{family}"
            count = self.prior.action_context_key_count("march", house, round_number, key)
            if count >= self.CONTEXT_MIN_COUNT:
                return count
            return self.prior.action_count("march", house, round_number)
        if kind is ActionKind.RESOLVE_RAID:
            family = self._target_family(game, action.target)
            key = f"{action.region}>{action.target or ''}|{family}"
            count = self.prior.action_context_key_count("raid", house, round_number, key)
            if count >= self.CONTEXT_MIN_COUNT:
                return count
            return self.prior.action_count("raid", house, round_number)
        if kind is ActionKind.RESOLVE_CONSOLIDATE:
            return self.prior.action_count("consolidate", house, round_number)
        if kind in (ActionKind.MUSTER, ActionKind.UPGRADE):
            table = "muster" if kind is ActionKind.MUSTER else "upgrade"
            return self.prior.action_count(table, house, round_number)
        return 0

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

        raw = np.asarray([self._prior(game, action) for action in actions], dtype=np.float64)
        if raw.sum() > 0:
            raw = raw / raw.sum()
            spread = float(raw.std())
            if spread > 1e-9:
                raw = (raw - raw.mean()) / spread
            else:
                raw = np.zeros_like(raw)
        counts = np.asarray(
            [self._prior_count(game, action) for action in actions], dtype=np.float64
        )
        top = float(counts.max())
        confidence = top / (top + 10.0) if top > 0 else 0.0
        weights = np.asarray([self._weight_for(action) for action in actions], dtype=np.float64)
        combined = scores + weights * confidence * raw

        temperature = self._temperature_for(actions)
        if temperature <= 0:
            best = int(np.argmax(combined))
            # All-zero unscored decisions (Raven) would otherwise always pick
            # the first legal action; sample reproducibly among the ties.
            if combined.max() - combined.min() < 1e-9 and not np.any(weights):
                best = int(self.rng.randrange(len(actions)))
        else:
            shifted = combined / temperature
            shifted -= shifted.max()
            probs = np.exp(shifted)
            probs /= probs.sum()
            k = min(self.TOP_K, len(actions))
            top_indices = np.argsort(probs)[-k:]
            tail = probs[top_indices]
            tail = tail / tail.sum()
            best = int(self.rng.choices(top_indices.tolist(), weights=tail.tolist())[0])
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
