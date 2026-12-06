"""Tests for self-play data, the replay buffer and evaluation."""

from __future__ import annotations

import numpy as np

from agot.agents import RandomPolicy
from agot.engine.game import GameConfig
from agot.engine.observation import HOUSE_ORDER
from agot.training.evaluate import evaluate_match, evaluate_vs_field, wilson_interval
from agot.training.replay import Example, ReplayBuffer
from agot.training.selfplay import (
    DEFAULT_TEMPERATURE_SCHEDULE,
    play_game,
    scheduled_temperature,
    self_play,
)


def test_replay_buffer_is_structured_arrays_and_drops_the_oldest() -> None:
    from agot.engine.observation import ACTION_DIM, N_HOUSES, STATE_DIM

    buffer = ReplayBuffer(capacity=4)
    for player in range(6):
        count = 2 + player
        buffer.add(
            Example(
                state=np.full(STATE_DIM, player, dtype=np.float32),
                actions=np.full((count, ACTION_DIM), player, dtype=np.float32),
                policy=np.full(count, 1.0 / count, dtype=np.float32),
                player=player,
                outcome=np.zeros(N_HOUSES, dtype=np.float32),
            )
        )

    assert len(buffer) == 4
    examples = buffer.all()
    # capacity 4 with a quarter-drop keeps the last four entries: 2,3,4,5.
    assert [example.player for example in examples] == [2, 3, 4, 5]
    assert all(example.actions.shape[1] == ACTION_DIM for example in examples)
    assert all(example.state.shape == (STATE_DIM,) for example in examples)
    # The examples are views into the buffer, not per-example allocations.
    assert examples[0].actions.base is not None


def test_temperature_schedule_sharpens_after_the_opening() -> None:
    """The recorded self-play target is built from the temperature.

    A flat ``1.0`` for a whole game, with only a handful of visits per candidate,
    trains the network to imitate something close to noise: hence a schedule.
    """
    schedule = ((3, 1.0), (10_000, 0.25))
    assert scheduled_temperature(schedule, 1) == 1.0
    assert scheduled_temperature(schedule, 3) == 1.0
    assert scheduled_temperature(schedule, 4) == 0.25
    assert scheduled_temperature(schedule, 99) == 0.25
    # Past the last band the final temperature holds, rather than raising.
    assert scheduled_temperature(DEFAULT_TEMPERATURE_SCHEDULE, 10_000) == 0.25
    assert scheduled_temperature(((1, 0.5),), 7) == 0.5


def test_phase_budget_presets_reach_the_driver_spec() -> None:
    """``--phase-budgets default`` is a per-decision cap table, ``off`` is None."""
    from agot.training import rust_engine
    from agot.training.parallel import SelfPlayPlan

    assert rust_engine.resolve_phase_budgets("off") is None
    assert rust_engine.resolve_phase_budgets(None) is None
    preset = rust_engine.resolve_phase_budgets("default")
    assert preset["planning"] == 32
    assert preset["wildling_attack"] == 16
    assert preset["action"] == 32
    assert preset["combat"] == 64
    # A caller gets a copy: mutating it must not corrupt the shared preset.
    preset["planning"] = 1
    assert rust_engine.PHASE_BUDGETS["default"]["planning"] == 32

    plan = SelfPlayPlan(games=2, simulations=128)
    assert plan.phase_budgets is None
    assert rust_engine.spec_for(plan)["phase_budgets"] is None
    spec = rust_engine.spec_for(
        plan, phase_budgets=rust_engine.resolve_phase_budgets("default")
    )
    assert spec["phase_budgets"]["planning"] == 32
    assert spec["simulations"] == 128


def _factory(house: str, seed: int) -> RandomPolicy:
    return RandomPolicy(seed=seed)


def test_self_play_labels_every_example_with_the_outcome() -> None:
    record = self_play(_factory, GameConfig(seed=0))
    assert record.examples
    assert record.winner in GameConfig().houses
    for example in record.examples:
        assert example.state.ndim == 1
        assert example.actions.ndim == 2
        assert example.policy.shape == (len(example.actions),)
        np.testing.assert_allclose(example.policy.sum(), 1.0, atol=1e-6)
        assert 0 <= example.player < len(HOUSE_ORDER)
        assert example.outcome[example.player] in (-1.0, 1.0)


def test_play_game_accepts_one_policy_per_house() -> None:
    config = GameConfig(seed=1)
    policies = {house: RandomPolicy(seed=i) for i, house in enumerate(config.houses)}
    record = play_game(policies, config)
    assert record.steps > 0


def test_replay_buffer_round_trips(tmp_path) -> None:
    record = self_play(_factory, GameConfig(seed=2))
    buffer = ReplayBuffer(capacity=10_000)
    buffer.extend(record.examples)
    path = str(tmp_path / "replay.npz")
    buffer.save(path)

    loaded = ReplayBuffer.load(path)
    assert len(loaded) == len(buffer)
    original = buffer.all()[0]
    restored = loaded.all()[0]
    np.testing.assert_allclose(original.state, restored.state)
    np.testing.assert_allclose(original.actions, restored.actions)
    np.testing.assert_allclose(original.policy, restored.policy)
    assert original.player == restored.player
    np.testing.assert_allclose(original.outcome, restored.outcome)


def test_evaluate_match_splits_the_wins() -> None:
    result = evaluate_match(_factory, _factory, games=2, seed=0)
    assert result.games == 2
    assert result.wins_a + result.wins_b == 2
    assert 0.0 <= result.win_rate_a <= 1.0
    assert result.average_steps > 0


def test_model_vs_factory_swaps_three_seats_each(monkeypatch) -> None:
    from agot.training import evaluate as evaluate_module
    from agot.training.evaluate import evaluate_model_vs_factory

    captured = {}

    def fake_play(models, seat_models, scripted, **kwargs):
        captured["models"] = models
        captured["seat_models"] = seat_models
        captured["scripted"] = scripted
        return ["baratheon", "stark"], [10, 10]

    monkeypatch.setattr(evaluate_module, "_play_model_games", fake_play)

    houses = GameConfig().houses
    result = evaluate_model_vs_factory(
        object(), lambda house, seed: object(), games=2, seed=0
    )

    # Game 0: A takes the first half, B the second; game 1 swaps.
    assert captured["seat_models"][0] == [0, 0, 0, None, None, None]
    assert captured["seat_models"][1] == [None, None, None, 0, 0, 0]
    assert list(captured["scripted"][0]) == list(houses[3:])
    assert list(captured["scripted"][1]) == list(houses[:3])
    # Baratheon is A in game 0; Stark is B in game 1.
    assert result.wins_a == 1
    assert result.wins_b == 1
    assert result.draws == 0
    assert result.win_rate_a == 0.5


def test_summarize_plan_exposes_the_eval_win_rate_and_interval() -> None:
    from agot.training.evaluate import (
        GameOutcome,
        MatchGame,
        MatchPlan,
        summarize_plan,
    )

    houses = GameConfig().houses
    plan = MatchPlan(
        houses=houses,
        seed=0,
        games=(
            MatchGame(index=0, seed=0, swap=False),
            MatchGame(index=1, seed=1, swap=True),
        ),
    )
    result = summarize_plan(
        [
            GameOutcome(index=0, winner=houses[0], steps=10),
            GameOutcome(index=1, winner=houses[0], steps=10),
        ],
        plan,
        houses,
    )

    assert result.wins_a == 1 and result.wins_b == 1
    assert result.win_rate == result.win_rate_a == 0.5
    assert result.ci_low < 0.5 < result.ci_high


def test_summarize_plan_counts_a_step_limit_draw() -> None:
    from agot.training.evaluate import (
        GameOutcome,
        MatchGame,
        MatchPlan,
        summarize_plan,
    )

    houses = GameConfig().houses
    plan = MatchPlan(
        houses=houses,
        seed=0,
        games=(MatchGame(index=0, seed=0, swap=False),),
    )
    result = summarize_plan(
        [GameOutcome(index=0, winner=None, steps=1234)], plan, houses
    )
    assert result.games == 1
    assert result.draws == 1
    assert result.wins_a == 0
    assert result.wins_b == 0
    assert result.win_rate_a == 0.0


def test_wilson_interval_brackets_the_mean() -> None:
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_evaluate_vs_field_rotates_the_candidate_seat() -> None:
    result = evaluate_vs_field(_factory, {"random": _factory}, games=6, seed=0)
    assert result.games == 6
    assert 0 <= result.wins <= 6
    assert result.wins + result.draws <= 6
    assert 0.0 <= result.win_rate <= 1.0
    assert result.ci_low <= result.win_rate <= result.ci_high
    assert len(result.per_seat) == 6  # every seat was used across six games
