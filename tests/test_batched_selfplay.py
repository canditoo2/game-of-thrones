"""Tests for stepwise MCTS and batched (lockstep) self-play."""

from __future__ import annotations

import random

import numpy as np
import pytest

from agot.agents import GreedyPolicy
from agot.agents.mcts import MCTS, UniformEvaluator
from agot.engine.game import Game, GameConfig
from agot.engine.observation import N_HOUSES
from agot.training.selfplay import batched_self_play, play_game


def _stepwise_search(mcts: MCTS, game: Game, simulations: int):
    """Drive ``mcts`` one simulation at a time, as the batched driver does."""
    root = mcts.open_search(game)
    assert root is not None
    for _ in range(simulations):
        simulation = mcts.prepare_simulation(root)
        if simulation.leaf is None:
            mcts.finish_simulation(simulation)
        else:
            priors, value = mcts.evaluator(
                simulation.leaf.game, simulation.actions
            )
            mcts.finish_simulation(simulation, priors, value)
    return mcts.result_from_root(root)


def test_stepwise_search_matches_plain_search() -> None:
    game = Game.new(GameConfig(seed=11))
    plain = MCTS(UniformEvaluator(), simulations=16, seed=3).search(game)
    stepwise = _stepwise_search(
        MCTS(UniformEvaluator(), simulations=16, seed=3), game, 16
    )
    assert stepwise.actions == plain.actions
    assert (stepwise.visits == plain.visits).all()


def test_batched_selfplay_produces_one_record_per_game() -> None:
    configs = [GameConfig(seed=seed, max_rounds=2) for seed in (0, 1, 2)]
    records = batched_self_play(
        UniformEvaluator(), configs, simulations=4, seed=0
    )
    assert len(records) == 3
    for record in records:
        assert record.examples, "every game should record decisions"
        for example in record.examples:
            assert example.outcome.shape == (N_HOUSES,)
            assert example.policy.sum() > 0


def test_batched_sequential_westeros_does_not_truncate() -> None:
    config = GameConfig(seed=6, max_rounds=4, sequential_westeros=True)

    records = batched_self_play(
        UniformEvaluator(), [config], simulations=2, seed=0
    )

    assert records[0].rounds > 2, "the sequential reveal must not end the game"
    assert records[0].examples


def test_batched_selfplay_forwards_batch_games(monkeypatch) -> None:
    from agot.training import rust_engine

    captured: dict = {}

    def fake(evaluator, configs, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(rust_engine, "try_batched_self_play", fake)
    records = batched_self_play(
        UniformEvaluator(),
        [GameConfig(seed=1)],
        simulations=1,
        batch_games=12,
    )

    assert records == []
    assert captured["batch_games"] == 12


def test_worker_chunking_keeps_every_game_seed() -> None:
    """Round-robin chunks must not replay a neighbour's seed.

    The Rust driver used to derive ``seed..seed+n-1`` from the first config in
    a chunk, so two workers could overlap and some planned seeds were never
    played. Explicit per-game seeds are the invariant this test pins.
    """
    from agot.training.rust_engine import game_seeds

    configs = [GameConfig(seed=1000 + index) for index in range(8)]
    expected = game_seeds(configs, 0)
    assert len(set(expected)) == len(configs)

    for workers in (2, 3, 5):
        chunks = [configs[index::workers] for index in range(workers)]
        played = [
            seed
            for chunk in chunks
            if chunk
            for seed in game_seeds(chunk, 0)
        ]
        assert sorted(played) == sorted(expected)
        assert len(set(played)) == len(configs)


def test_automatic_worker_count_fills_the_batch() -> None:
    from agot.training.parallel import SelfPlayPlan, worker_count

    plan = SelfPlayPlan(games=48, batch_games=4)
    automatic = worker_count(plan, 48)
    assert automatic <= 12, "more workers than full batches only slows the run"
    # An explicit --workers is an override, not a suggestion.
    explicit = SelfPlayPlan(games=48, batch_games=4, workers=21)
    assert worker_count(explicit, 48) == 21


def test_batched_selfplay_matches_single_game_example_count() -> None:
    """A pure-self-play batched game records roughly what play_game records."""
    config = GameConfig(seed=4, max_rounds=2)
    single = play_game(
        {
            house: MCTS(UniformEvaluator(), simulations=4, seed=i)
            for i, house in enumerate(config.houses)
        },
        config,
    )
    batched = batched_self_play(
        UniformEvaluator(), [config], simulations=4, seed=0
    )[0]
    assert len(batched.examples) == len(single.examples)


def test_scripted_seats_are_not_imitated_by_default() -> None:
    config = GameConfig(seed=7, max_rounds=2)
    opponent_house = config.houses[0]
    opponents = [{opponent_house: GreedyPolicy(seed=0)}]
    records = batched_self_play(
        UniformEvaluator(),
        [config],
        simulations=4,
        seed=0,
        opponents=opponents,
    )
    record = records[0]
    assert record.examples
    assert all(example.player != 0 for example in record.examples), (
        "decisions from the scripted seat should be skipped"
    )


def test_batched_selfplay_keeps_targets_unsharpened() -> None:
    """The schedule moves the sampled action, not the recorded target.

    Sharpening the target with the sampling temperature turned one- and
    two-visit differences into near one-hot labels, which taught the network
    certainty the search did not have. The recorded policy must stay the raw
    visit distribution whatever the schedule is.
    """
    configs = [GameConfig(seed=seed, max_rounds=3) for seed in (0, 1)]
    hot = batched_self_play(
        UniformEvaluator(),
        configs,
        simulations=6,
        seed=0,
        temperature_schedule=((10_000, 1.0),),
    )
    cold = batched_self_play(
        UniformEvaluator(),
        configs,
        simulations=6,
        seed=0,
        temperature_schedule=((10_000, 0.0),),
    )

    def mean_top(records) -> float:
        policies = [
            example.policy for record in records for example in record.examples
        ]
        assert policies
        return float(np.mean([p.max() for p in policies]))

    hot_top = mean_top(hot)
    cold_top = mean_top(cold)
    assert abs(hot_top - cold_top) < 0.25, (
        f"the target must not follow the sampling temperature: "
        f"cold={cold_top:.3f} hot={hot_top:.3f}"
    )
    assert cold_top < 0.999, "a cold schedule must not record a one-hot target"


def test_batched_selfplay_with_pimc() -> None:
    configs = [GameConfig(seed=seed, max_rounds=2) for seed in (0, 1)]
    records = batched_self_play(
        UniformEvaluator(),
        configs,
        simulations=8,
        determinizations=4,
        seed=0,
    )
    assert len(records) == 2
    assert all(record.examples for record in records)


def test_scripted_seats_can_be_recorded_on_request() -> None:
    config = GameConfig(seed=7, max_rounds=2)
    opponent_house = config.houses[0]
    records = batched_self_play(
        UniformEvaluator(),
        [config],
        simulations=4,
        seed=0,
        opponents=[{opponent_house: GreedyPolicy(seed=0)}],
        record_opponents=True,
    )
    assert any(example.player == 0 for example in records[0].examples)


def test_parallel_self_play_in_process() -> None:
    pytest.importorskip("torch")
    from agot.nn.model import PolicyValueNet
    from agot.training.parallel import SelfPlayPlan, parallel_self_play

    model = PolicyValueNet(hidden=16).eval()
    plan = SelfPlayPlan(
        games=2, max_rounds=2, simulations=4, workers=1, batch_games=2, seed=0
    )
    records = parallel_self_play(model, plan)
    assert len(records) == 2
    assert all(record.examples for record in records)


def test_parallel_self_play_against_scripted_opponents() -> None:
    pytest.importorskip("torch")
    from agot.nn.model import PolicyValueNet
    from agot.training.parallel import SelfPlayPlan, parallel_self_play

    model = PolicyValueNet(hidden=16).eval()
    plan = SelfPlayPlan(
        games=2,
        max_rounds=2,
        simulations=4,
        workers=1,
        batch_games=2,
        opponent_rate=0.5,
        seed=0,
    )
    records = parallel_self_play(model, plan)
    assert len(records) == 2


def test_scripted_seat_mix_uses_both_opponents() -> None:
    from agot.agents.human_prior import HumanPriorPolicy
    from agot.training.parallel import _WORKER, _scripted_seats

    config = GameConfig()
    options = {
        "opponent_rate": 1.0,
        "opponent_human_prior": 0.5,
        "greedy_noise": 0.0,
    }
    _WORKER.pop("human_prior", None)
    kinds = set()
    for seed in range(20):
        seats = _scripted_seats(config, options, random.Random(seed))
        assert set(seats) == set(config.houses)
        kinds.update(type(policy) for policy in seats.values())
    assert GreedyPolicy in kinds
    assert HumanPriorPolicy in kinds

    prior = _WORKER["human_prior"]
    recycled = [
        policy
        for seed in range(5)
        for policy in _scripted_seats(config, options, random.Random(seed)).values()
        if isinstance(policy, HumanPriorPolicy)
    ]
    assert recycled
    assert all(policy.prior is prior for policy in recycled)


def test_scripted_seat_mix_off_stays_greedy_only() -> None:
    from agot.training.parallel import _scripted_seats

    config = GameConfig()
    options = {
        "opponent_rate": 1.0,
        "opponent_human_prior": 0.0,
        "greedy_noise": 0.0,
    }
    for seed in range(5):
        seats = _scripted_seats(config, options, random.Random(seed))
        assert seats
        assert all(type(policy) is GreedyPolicy for policy in seats.values())


def test_parallel_self_play_with_human_prior_seats() -> None:
    pytest.importorskip("torch")
    from agot.nn.model import PolicyValueNet
    from agot.training.parallel import SelfPlayPlan, parallel_self_play

    model = PolicyValueNet(hidden=16).eval()
    plan = SelfPlayPlan(
        games=2,
        max_rounds=2,
        simulations=4,
        workers=1,
        batch_games=2,
        opponent_rate=0.5,
        opponent_human_prior=1.0,
        seed=0,
    )
    records = parallel_self_play(model, plan)
    assert len(records) == 2


def test_planning_teacher_picks_one_order_teacher() -> None:
    from agot.agents.human_prior import HumanPriorPolicy
    from agot.training.parallel import _planning_teacher_seats

    config = GameConfig()
    seats, kinds = _planning_teacher_seats(
        config, {"planning_teacher_rate": 1.0}, random.Random(0)
    )
    assert len(seats) == 1
    (house, policy), = seats.items()
    assert house in config.houses
    assert isinstance(policy, HumanPriorPolicy)
    assert kinds == {house: ["place_order"]}
    assert _planning_teacher_seats(
        config, {"planning_teacher_rate": 0.0}, random.Random(0)
    ) == ({}, {})


def test_parallel_self_play_with_planning_teacher() -> None:
    pytest.importorskip("torch")
    from agot.nn.model import PolicyValueNet
    from agot.training.parallel import SelfPlayPlan, parallel_self_play

    model = PolicyValueNet(hidden=16).eval()
    plan = SelfPlayPlan(
        games=2,
        max_rounds=2,
        simulations=4,
        workers=1,
        batch_games=2,
        planning_teacher_rate=1.0,
        seed=0,
    )
    records = parallel_self_play(model, plan)
    assert len(records) == 2
    assert all(record.examples for record in records)


def test_opponent_mix_and_teacher_can_share_a_plan() -> None:
    pytest.importorskip("torch")
    from agot.nn.model import PolicyValueNet
    from agot.training.parallel import SelfPlayPlan, parallel_self_play

    model = PolicyValueNet(hidden=16).eval()
    plan = SelfPlayPlan(
        games=2,
        max_rounds=2,
        simulations=4,
        workers=1,
        batch_games=2,
        opponent_rate=1.0,
        opponent_human_prior=0.5,
        planning_teacher_rate=1.0,
        seed=0,
    )
    records = parallel_self_play(model, plan)
    assert len(records) == 2
    # Every scripted seat is greedy except the teacher; only the teacher's own
    # decisions reach the buffer (one player per record).
    assert all(
        len({example.player for example in record.examples}) == 1
        for record in records
    )


def test_worker_count_respects_the_plan_and_the_machine() -> None:
    from agot.training.parallel import SelfPlayPlan, worker_count

    assert worker_count(SelfPlayPlan(workers=3), games=10) == 3
    # Never more workers than games, and never zero.
    assert worker_count(SelfPlayPlan(workers=0), games=1) == 1
    assert worker_count(SelfPlayPlan(workers=8), games=5) == 5
