"""Parallel self-play across CPU processes.

The rules engine, search and encoder are Rust, and the pointer net is small, so
on a many-core CPU the largest throughput win comes from running whole games in
separate processes: each core gets its own interpreter and its own pending
forward passes instead of sharing one.

A worker rebuilds the network from a state dict — once via a pool initializer for
a short-lived pool, or per task for a long-lived one (see :func:`create_executor`,
which lets a training run reuse its workers instead of paying process spawn and
``torch`` import every iteration) — then plays a chunk of games with
:func:`agot.training.selfplay.batched_self_play` so that its own games are still
batched together. ``opponent_rate`` hands a random fraction of the seats to a
scripted baseline, which keeps the self-play from chasing only its own style;
``opponent_human_prior`` splits those seats between the greedy baseline and the
human-prior opponent (0 = all greedy).
"""

from __future__ import annotations

import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from agot.agents import GreedyPolicy
from agot.engine.game import GameConfig
from agot.training.selfplay import GameRecord, batched_self_play

#: Populated in each worker process by :func:`_initialise`.
_WORKER: dict = {}


@dataclass
class SelfPlayPlan:
    """How to generate one iteration of self-play data."""

    games: int = 16
    max_rounds: int = 10
    simulations: int = 32
    determinizations: int = 1
    temperature: float = 1.0
    seed: int = 0
    #: 0 picks one process per usable CPU, minus one. Each is single-threaded
    #: on purpose: many small nets are faster as N processes than as one
    #: multi-threaded run.
    workers: int = 0
    #: Games advanced in lockstep inside a worker (amortises the forward pass).
    batch_games: int = 4
    #: Probability that any single seat is filled by a scripted baseline.
    opponent_rate: float = 0.0
    #: Share of those scripted seats given to the human-prior opponent; the
    #: rest stay greedy. Needs a positive ``opponent_rate``.
    opponent_human_prior: float = 0.0
    #: Probability that a game gives one seat's PLACE_ORDER decisions to the
    #: human prior and records them as training targets. The rest of that seat
    #: is searched normally, so this is a planning teacher, not a scripted seat.
    #: It can be combined with ``opponent_rate``: only the teacher is recorded.
    planning_teacher_rate: float = 0.0
    greedy_noise: float = 0.05
    #: Rounds played at ``temperature`` before dropping to ``final_temperature``.
    #: The opening needs exploration; the rest of the game needs a target sharp
    #: enough to be worth imitating (see ``selfplay.DEFAULT_TEMPERATURE_SCHEDULE``).
    temperature_rounds: int = 3
    final_temperature: float = 0.25
    #: Per-phase simulation caps for the Rust driver (``rust_engine.PHASE_BUDGETS``).
    #: ``None`` is the fixed budget; any table is a per-decision cap that the
    #: driver divides by ``determinizations`` like ``simulations``.
    phase_budgets: dict[str, int] | None = None
    #: Which engine scores the search's leaves: "torch" (default) or one of the
    #: ONNX backends (see ``rust_engine.leaf_evaluator``). It travels to the
    #: workers, and into the driver spec, so a plan and its games agree.
    leaf_backend: str = "torch"
    #: Checkpoint whose directory holds the ONNX graph cache. Workers only get a
    #: state dict, so they need the path explicitly to share one graph.
    leaf_checkpoint: str | None = None
    #: The Rust driver's cross-pass leaf evaluation cache. Exact for a pure
    #: row-wise evaluator (torch, onnx-fp32 in practice); with int8 a cached
    #: leaf keeps the scores of the batch it was first quantized in.
    leaf_cache: bool = True
    #: Keep-sets of the compact leaf graph (``onnx_backend.calibrate_keep``),
    #: calibrated by the training parent, which has the replay buffer. Workers
    #: have none, so they receive the sets and open the parent's graph. ``None``
    #: is the full graph.
    leaf_keep: tuple[tuple[int, ...], ...] | None = None

    def temperature_schedule(self) -> tuple[tuple[int, float], ...]:
        """``(last_round, temperature)`` bands handed to the self-play loop."""
        return (
            (self.temperature_rounds, self.temperature),
            (1 << 30, self.final_temperature),
        )


def _options(plan: SelfPlayPlan) -> dict:
    return {
        "simulations": plan.simulations,
        "determinizations": plan.determinizations,
        "temperature": plan.temperature,
        "temperature_schedule": plan.temperature_schedule(),
        "seed": plan.seed,
        "batch_games": max(1, plan.batch_games),
        "opponent_rate": plan.opponent_rate,
        "opponent_human_prior": plan.opponent_human_prior,
        "planning_teacher_rate": plan.planning_teacher_rate,
        "greedy_noise": plan.greedy_noise,
        "phase_budgets": plan.phase_budgets,
        "leaf_backend": plan.leaf_backend,
        "leaf_checkpoint": plan.leaf_checkpoint,
        "leaf_cache": plan.leaf_cache,
        "leaf_keep": plan.leaf_keep,
    }


def _initialise(payload: dict) -> None:
    """Build the worker's network once, then reuse it for every task."""
    import torch

    from agot.nn.model import NeuralEvaluator, PolicyValueNet

    torch.set_num_threads(1)
    model = PolicyValueNet(**payload["model_config"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    _WORKER["evaluator"] = NeuralEvaluator(model)


def _human_prior():
    """Load the packaged prior once per process (workers build seats per game)."""
    from agot.agents.human_prior import HumanPrior

    if "human_prior" not in _WORKER:
        _WORKER["human_prior"] = HumanPrior.load_default()
    return _WORKER["human_prior"]


def _scripted_seats(
    config: GameConfig, options: dict, rng: random.Random
) -> dict:
    seats = {}
    share = min(1.0, max(0.0, float(options.get("opponent_human_prior", 0.0))))
    for house in config.houses:
        if rng.random() < options["opponent_rate"]:
            # One extra draw only when the mix is on, so a greedy-only plan
            # consumes the same random stream as before this option existed.
            if share > 0 and rng.random() < share:
                from agot.agents.human_prior import HumanPriorPolicy

                seats[house] = HumanPriorPolicy(
                    _human_prior(), rng.randrange(1 << 30)
                )
            else:
                seats[house] = GreedyPolicy(
                    rng.randrange(1 << 30), noise=options["greedy_noise"]
                )
    return seats


def _planning_teacher_seats(
    config: GameConfig, options: dict, rng: random.Random
) -> tuple[dict, dict]:
    """One game's order teacher: one seat, PLACE_ORDER only, recorded target."""
    rate = min(1.0, max(0.0, float(options.get("planning_teacher_rate", 0.0))))
    if rate <= 0 or rng.random() >= rate:
        return {}, {}
    house = config.houses[rng.randrange(len(config.houses))]
    from agot.agents.human_prior import HumanPriorPolicy

    policy = HumanPriorPolicy(_human_prior(), rng.randrange(1 << 30))
    return {house: policy}, {house: ["place_order"]}


def _play_chunk(configs: list[GameConfig], options: dict) -> list[GameRecord]:
    evaluator = _WORKER["evaluator"]
    batch = options["batch_games"]
    teacher_rate = options.get("planning_teacher_rate", 0.0)
    records: list[GameRecord] = []
    for start in range(0, len(configs), batch):
        chunk = configs[start : start + batch]
        opponents = None
        scripted_kinds = None
        record_scripted = [] if teacher_rate > 0 else None
        if options["opponent_rate"] > 0 or teacher_rate > 0:
            # Seed each draw from the game, not the worker: with one shared
            # stream every worker scripted the same seats in the same pattern,
            # which correlated the data across processes. The teacher gets its
            # own stream so its rate does not depend on the opponent mix.
            opponents = []
            scripted_kinds = []
            for offset, config in enumerate(chunk):
                seed = (
                    config.seed
                    if config.seed is not None
                    else options["seed"] + start + offset
                )
                seats = (
                    _scripted_seats(config, options, random.Random(seed))
                    if options["opponent_rate"] > 0
                    else {}
                )
                teacher, kinds = _planning_teacher_seats(
                    config, options, random.Random(seed + 0x5EED)
                )
                seats.update(teacher)
                opponents.append(seats)
                scripted_kinds.append(kinds)
                if record_scripted is not None:
                    record_scripted.append(list(teacher))
        records.extend(
            batched_self_play(
                evaluator,
                chunk,
                simulations=options["simulations"],
                determinizations=options["determinizations"],
                temperature=options["temperature"],
                temperature_schedule=options["temperature_schedule"],
                seed=options["seed"] + start,
                opponents=opponents,
                record_scripted=record_scripted,
                scripted_kinds=scripted_kinds,
                batch_games=batch,
                phase_budgets=options["phase_budgets"],
                leaf_backend=options.get("leaf_backend", "torch"),
                leaf_checkpoint=options.get("leaf_checkpoint"),
                leaf_keep=options.get("leaf_keep"),
                # One thread per worker process, matching `torch.set_num_threads(1)`.
                leaf_threads=1,
                leaf_cache=options.get("leaf_cache", True),
            )
        )
    return records


def _apply_model(state: dict, model_config: dict) -> None:
    """Install (or refresh) the worker's network from a state dict.

    Used with a long-lived pool: the weights change every training iteration, so
    they are shipped with each task instead of being fixed at pool creation. The
    module is rebuilt only when its configuration changes, which keeps the
    per-iteration update cheap.
    """
    import torch

    from agot.nn.model import NeuralEvaluator, PolicyValueNet

    torch.set_num_threads(1)
    model = _WORKER.get("model")
    if model is None or _WORKER.get("model_config") != model_config:
        model = PolicyValueNet(**model_config)
        _WORKER["model"] = model
        _WORKER["model_config"] = model_config
    model.load_state_dict(state)
    model.eval()
    _WORKER["evaluator"] = NeuralEvaluator(model)


def _play_with_state(
    state: dict, model_config: dict, configs: list[GameConfig], options: dict
) -> list[GameRecord]:
    _apply_model(state, model_config)
    return _play_chunk(configs, options)


def _usable_cpus() -> int:
    """How many CPUs this process may actually use.

    ``os.cpu_count`` reports the host's cores, which inside a container (Colab,
    CI, cgroups) can be far more than the process is allowed to use; the
    affinity mask is the honest number wherever the platform has one.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # Windows has no affinity mask
        return max(1, os.cpu_count() or 1)


def worker_count(plan: SelfPlayPlan, games: int | None = None) -> int:
    """How many processes :func:`parallel_self_play` would use.

    The automatic count is capped so every worker can fill ``batch_games``:
    with 48 games and batches of 4, 12 workers is the point where the batch is
    full, and going to 21 only shrinks each batch and slows the run down.
    An explicit ``plan.workers`` is honoured as an override.
    """
    total = plan.games if games is None else games
    if plan.workers:
        return max(1, min(plan.workers, max(1, total)))
    automatic = max(1, _usable_cpus() - 1)
    batch = max(1, plan.batch_games)
    # At least one worker, even when there are fewer games than a batch.
    fill = max(1, total // batch)
    return max(1, min(automatic, fill, total))


def create_executor(workers: int) -> ProcessPoolExecutor:
    """A reusable worker pool, so iterations do not pay spawn + torch import each.

    Pass the result as ``executor`` to :func:`parallel_self_play` and shut it
    down once the training run is over.
    """
    return ProcessPoolExecutor(max_workers=max(1, workers))


def _model_config(model) -> dict:
    return {
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "hidden": model.hidden,
        "trunk_layers": model.trunk_layers,
        "n_houses": model.n_houses,
        "value_context": model.value_context,
    }


def configs_for(plan: SelfPlayPlan, base: GameConfig) -> list[GameConfig]:
    """The per-game configs for a plan, preserving every option.

    Copies must list every field explicitly: a new `GameConfig` flag silently
    falls back to its default here otherwise, which is how training once lost
    the desktop-only choice switches. Keep this in step with `GameConfig`.
    """
    return [
        GameConfig(
            houses=base.houses,
            max_rounds=plan.max_rounds,
            victory_castles=base.victory_castles,
            seed=plan.seed + index,
            use_westeros_decks=base.use_westeros_decks,
            deferred_battles=base.deferred_battles,
            sequential_westeros=base.sequential_westeros,
            doran_choice=base.doran_choice,
            wildling_tie_choice=base.wildling_tie_choice,
            bid_tie_choice=base.bid_tie_choice,
            choice_choices=base.choice_choices,
            lannister_port_ship=base.lannister_port_ship,
        )
        for index in range(plan.games)
    ]


def parallel_self_play(
    model,
    plan: SelfPlayPlan,
    *,
    base_config: GameConfig | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> list[GameRecord]:
    """Generate ``plan.games`` self-play games, using several processes.

    ``executor`` is optional. When given, it is reused across calls (the model
    state is shipped per task), which avoids re-spawning workers and re-importing
    torch on every training iteration. When omitted, a short-lived pool is built
    for this call exactly as before.
    """
    base = base_config or GameConfig()
    configs = configs_for(plan, base)
    if not configs:
        return []

    workers = worker_count(plan, len(configs))
    options = _options(plan)

    if workers == 1:
        from agot.nn.model import NeuralEvaluator

        _WORKER["evaluator"] = NeuralEvaluator(model)
        return _play_chunk(configs, options)

    # Round-robin so every worker sees a spread of game seeds, not a contiguous
    # block that could correlate their data.
    chunks = [configs[index::workers] for index in range(workers)]
    chunks = [chunk for chunk in chunks if chunk]
    model_config = _model_config(model)

    records: list[GameRecord] = []
    if executor is not None:
        state = model.state_dict()
        futures = [
            executor.submit(_play_with_state, state, model_config, chunk, options)
            for chunk in chunks
        ]
        for future in futures:
            records.extend(future.result())
        return records

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialise,
        initargs=({"model_state": model.state_dict(), "model_config": model_config},),
    ) as pool:
        futures = [pool.submit(_play_chunk, chunk, options) for chunk in chunks]
        for future in futures:
            records.extend(future.result())
    return records
