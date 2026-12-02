# Human games (Swords and Ravens)

A second data source next to self-play: the finished six-player base games
logged on [Swords and Ravens](https://swordsandravens.net). The archive is
local; the site and the replays are not redistributed here.

## What was downloaded

The statistics filter is **2nd Edition Base Game (3-6p), 6 players, 6
human-controlled seats, no Tides of Battle, no vassals**: 965 finished games
(the site counts 710 with a known winner; the rest ended without one).

The replay protocol, discovered from the client bundle:

1. `GET /play/<game-id>` embeds a small JSON blob
   `{userId, requestUserId, gameId, authToken}`. The token is per user, not per
   game.
2. Connect to `wss://play.swordsandravens.net`, send
   `{"type":"authenticate","authData":{...}}` compressed with zlib and base64.
3. The first reply, `authenticate-response`, carries the **whole game**:
   metadata, players, settings, the full log (all events), and the final state.

The token is a session credential and is passed to the downloader at runtime
(`--token` or `SAR_TOKEN`); it is never stored in the repository.

`tools/download_human_games.py` drives the protocol. The server rate-limits
bursts (new handshakes start timing out after about a hundred quick
connections), so the defaults are deliberately slow: two workers, a delay
between games, a cooldown on failure, and a stop after a few consecutive
failures. Resuming is safe: the output is one gzip member per line, so a killed
run cannot corrupt the games already written.

## Archive format

`checkpoints/human-games/games.ndjson.gz` is gzipped NDJSON, one game per line.
Each line is the server's `game` object unchanged:

- `gameSettings`: `setupId` (`base-game`), `playerCount`, `pbem`;
- `users` and the first log entry's `user-house-assignments`;
- `childGameState.game`: the final board, Houses, power, Supply, tracks,
  Westeros decks, Wildling deck and strength;
- `childGameState.gameLogManager.logs`: the full event stream (about 950
  entries per game) with types such as `player-action`, `orders-revealed`,
  `player-mustered`, `raid-done`, `march-resolved`, `attack`,
  `combat-house-card-chosen`, `retreat-region-chosen`,
  `consolidate-power-order-resolved`, `clash-of-kings-bidding-done`,
  `westeros-card-executed`;
- `childGameState.childGameState`: the end state, `{type: "game-ended",
  winner}`.

## Round snapshots

`tools/analyze_human_games.py` writes
`checkpoints/human-games/rounds.ndjson.gz`, one line per `orders-revealed`
event: the moment after planning, when every order is face up and before the
action phase starts. Each line carries

- `game`, `winner`, `round`, `full`;
- `tracks`: Iron Throne, Fiefdoms, King's Court;
- `wildling`: the Wildling threat;
- `houses`: supply, power, land areas, victory points and House-card states;
- `regions`: units (`[type, house]`), the placed order, the garrison.

`full` marks the games that also logged `gameSnapshot` (tracks and Houses);
older games carry the board only. Across the full archive that is roughly 8,700
reveals, but only the 2023+ games are complete (see below); the first 347
downloaded games yield 640 full snapshots.

The Lannister port Ship from the FAQ v2.0 errata is present in every round-1
snapshot the archive can check, which is why the Python `GameConfig` now
enables it.

## House balance

The 740 downloaded games with a known winner are representative of the site's
own table (which uses 710 games): Greyjoy 23.6%, Stark 23.4%, Baratheon 17.0%,
Martell 13.6%, Lannister 11.6%, Tyrell 10.7%.

Lannister is the interesting one because the port Ship arrives only in the
modern rules. Before 2023 (no Ship, 575 games) Lannister won 11.1%; from 2023
(Ship, 165 games) 13.3%. That is a +2.2 pp difference with a standard error of
about 2.9 pp — not distinguishable from zero, and confounded by the era's
players and meta. The archive can describe the ship's effect; it cannot isolate
it.

## What the log does and does not give

- **Value labels are reliable**: every position has the eventual winner.
- **The board at each reveal is complete**: units, orders, garrisons, plus
  tracks, power, Supply and House cards when `gameSnapshot` exists.
- **Public actions are logged** with region and unit detail: mustering, raids,
  marches, attacks, casualties, retreats, consolidates, bids, House cards.
- **Order placement is not logged**: orders are secret until the reveal, so the
  archive gives the joint revealed set, not the sequential decisions that
  produced it.
- **Intermediate states are not logged**. Reconstructing the board between two
  events means replaying the events with Swords and Ravens' own rules (their
  engine is open source, GPL-3.0, in TypeScript) or writing a tracker. The
  reveals alone are already a usable value dataset.

## From a snapshot to an engine state

`Game.from_snapshot(line)` (on `agot.engine.rust.RustGame`) builds a read-only
engine position from one exported line. It fills what the state encoder reads:
regions, units, controllers, orders and garrisons, each House's power, Supply
and available cards, the three tracks, the round and the Wildling threat. It
then picks the first real Action-Phase decision (Raid, then March, then
Consolidate) so `legal_actions()` and `encode_state()` work and the value head
sees the same action context it was trained with. It is not a simulator: the
position is for evaluation, not for stepping.

The import is in `rust/crates/agot-core/src/snapshot.rs`, exposed as
`Game.from_snapshot` in the extension and wrapped by the Python facade.

## First benchmark

`tools/benchmark_human_value.py` scores a checkpoint on the full snapshots:
state encoder, real legal actions at the first decision, `value_context`
pooling exactly as in training.

On the 164 games with full snapshots downloaded so far (1,315 positions),
run 7:

| metric | value |
|---|---|
| winner argmax | **28.3%** (chance 16.7%) |
| castle-count baseline | 29.9% |
| MSE (targets ±1) | 0.792 |
| Brier | 0.198 |
| mean value, eventual winner | −0.478 |
| mean value, eventual loser | −0.719 |

The values are absolute per-House values with five losers per winner, so a
negative mean is expected; the winner–loser gap is the signal. The ranking is
the finding: the network beats chance but does **not** beat counting castles,
and it is strongly House-biased (Greyjoy winners are recognised 69.8% of the
time, Lannister 48.3%, Baratheon 28.8%, Stark/Tyrell/Martell 0%). By round the
accuracy is 21–27% in rounds 1–4 and rises to 29–37% from round 5.

That is the case for using the human positions as an auxiliary value target:
the archive is large, the labels are clean, and the current value head does not
transfer to human play.

## What the archive actually covers

The log format changed over the site's life, and the difference matters:

- **2020–2021**: no `orders-revealed` entries at all. The log is a complete
  event stream, but it never records a full board, so no round snapshots.
- **2022**: a few `orders-revealed` entries, board only (`gameSnapshot` absent).
- **2023 and later**: every reveal carries the board plus the round snapshot
  (tracks, power, Supply, House cards), which is the dataset used here.

So the complete-snapshot set is the 2023+ subset, not all 965 games. In the 740
games downloaded so far that is 164 games with at least one full reveal
(1,315 full snapshots, 162 of them at round 1). The rest of the archive is still
useful for outcomes, House win rates and the action-event stream, but not for
board-state training.

The Lannister port Ship is present in **162 of 162** round-1 full snapshots; in
older games the first logged reveal can already be mid-game, so the port has
sometimes changed hands and cannot answer the question.

## Training integration

`tools/export_human_value.py` writes `checkpoints/human-games/values.npz`: one
row per full snapshot with the encoded state, the concatenated legal-action
rows and the ±1 outcome. `agot train --human-value <npz>` runs one value-only
pass over it after every self-play iteration (`--human-value-lr-scale`, default
0.1). The pass trains only the value head and the shared trunk — there is no
policy target, because the archive does not record the orders during planning —
and it scales the learning rate instead of the loss weight, since AdamW
normalises away a small weight but not a small learning rate.
`--human-value-head-only` freezes the trunk and trains only the value head.

The pass is off by default. Run 8 stays a pure self-play run; the human value
target is an opt-in experiment until a game-level A/B shows it helps.

The A/B (`tools/ab_human_value.py`, 164 games split 131/33 by game) says the
pass calibrates but does not rank better. Twenty epochs lower the held-out MSE
from 0.848 to 0.700 and move winner argmax from 23.5% to 24.8% on 294 snapshots
from 33 games — inside noise. A hundred epochs push the training-game ranking
from 29.7% to 37.7% while the held-out ranking stays at 24.1%: that is
overfitting, not transfer. The head-only variant behaves the same way.

So the pass stays off for run 8. The archive's training value is limited by
what the log exposes: full board snapshots only for 2023+ games and no
order-placement decisions at all. It remains a good benchmark and a House
balance study; the next training idea would have to reconstruct action-phase
states, which means replaying Swords and Ravens' open-source engine.

## Human-prior opponent

`tools/build_human_prior.py` turns the archive into frequency tables:
`checkpoints/human-games/human_prior.json` (1.1 MB; **62,026** order
observations from 1,666 reveals — 1,289 full, including the 2022 board-only
logs — and **137,966** public-action observations from 740 games; 15 vassal
games are excluded). The same file ships as `src/agot/data/human_prior.json`,
so `human-prior` works out of the box; regenerate it from a newer archive with
the tool. Orders are keyed by house, round and region; marches and raids by
house, round and region/target, additionally conditioned on the target's
revealed order family (raids without a reveal use the logged `orderRaided`
enum); consolidates and new units by house, round and region/target; upgrades
have their own table.

`agot/agents/human_prior.py` implements `human-prior[:<json>]`: the greedy
score is z-normalised, the prior is normalised over the legal actions and
z-scored, and the two are combined with per-decision-kind weights (orders 1.2,
marches 1.0, musters 0.6, raids 0.4), confidence shrinkage (`n/(n+10)`) and
per-kind temperatures (orders 0.45, marches 0.3). Marches and raids use the
target-order-family table when it has the key and fall back to the marginal
`origin>target` one. Kinds the greedy does not score at all — Raven, blade,
consolidate-muster — are deterministic instead of uniformly sampled, and
sampling keeps only the top four candidates. Round-1/2 cells with at least 100
observations and a 0.6 top order become an opening book.

```
agot gauntlet --candidate human-prior --opponents greedy --games 300 --seed 7
```

## Human-prior results

All arms are one candidate seat against five greedy seats, on Colab. Seed 7 is
the block the policy versions were selected on; seed 11 is the fresh check.

| block | version | win rate | 95% CI |
|---|---|---|---|
| seed 7, 300 games | greedy candidate | 14.3% | 10.8–18.8 |
| seed 1, 200 games | initial prior | 17.5% | 12.9–23.4 |
| seed 7, 300 games | initial prior | 18.3% | 14.4–23.1 |
| seed 7, 300 games | per-kind fixes, old prior | 20.3% | 16.2–25.3 |
| seed 7, 300 games | per-kind fixes + 2022 reveals | 25.7% | 21.1–30.9 |
| **seed 11, 600 games** | **shipped prior (commit 27a8ba7)** | **39.0%** | **35.2–43.0** |
| seed 11, 600 games | greedy candidate, same runtime | 13.7% | 11.2–16.7 |

The historical "23.3% greedy baseline" is **n=60** and not a valid comparison;
the paired 300-game greedy run is 14.3% and the fresh 600-game one is 13.7%.
The 1v5-greedy field is a directional screen, not a strength metric: the
decisive test is a 3v3 paired match against run7 (`evaluate_models_match`),
which is also what the run8 gate uses.

The 39.0% row is not one of the seed-7 screens: it is a fresh block, run at
commit `27a8ba7` with the shipped prior and the audits `9cfad81` and `59aef90`
applied, in the same notebook and runtime as its greedy arm. It is +25.3 pp
over that arm. The gain over the selected 25.7% row is large enough that the old
"selected maximum" caveat no longer explains the result; what still limits the
claim is the field, not the selection.

The 25.7% row predates the conditioned march/raid tables, the vassal filter, the
muster/upgrade split and the key-level confidence; the 39.0% row includes them.
Per-seat counts are 100 games per house: Lannister 53% and Tyrell 48% lead,
Martell 31% trails (χ²=11.0, df=5, p≈0.05), which is borderline and not a house
claim.

The 2022 board-only reveals are about 22% of the order observations and predate
the Lannister port Ship; they are a different meta. The book cells are unchanged
by them, but a sensitivity run with and without 2022 is overdue.

The honest claim today is: on a fresh 600-game seed-11 block with a fixed
5×greedy field, the shipped prior wins 39.0% (95% CI 35.2–43.0) against 13.7%
(11.2–16.7) for the greedy candidate on the same block. That is a strong screen
against one field; the 3v3 below is the head-to-head.

### 3v3 against run7

Three run7 seats searched with MCTS (128 simulations, one determinization,
onnx-fp32 leaves) against three scripted human-prior seats, sides swapped every
game. 120 games in three chunks (seeds 401–403), commit `b5a5ab5`,
`colab/agot-duel.ipynb`:

| side | wins | win rate | 95% CI |
|---|---|---|---|
| human-prior | 84/120 | **70.0%** | 61.3–77.5 |
| run7 | 36/120 | 30.0% | 22.5–38.7 |

No draws; the chunks agree (70%, 65%, 75%). The scripted side wins without any
search, so this is playing strength at a fixed net budget, not a compute-matched
comparison, and the prior samples while run7 plays temperature 0. It is still
the first head-to-head that puts the human prior above run7, the strongest
existing checkpoint.

The scripted side sees the same masked snapshot as the network. Orders are
public from the action phase on (only planning hides them, and the prior's order
table uses only its own house, round and region); the prior does not read
opponent House cards or bids, and its fallbacks for those decisions use the
greedy score. The result is not a hidden-information artefact.

The result changes the planned use. The prior is not only a diversity opponent:
planning is the phase where the network is weakest and the archive densest, so
the natural use is a **phase-limited planning teacher** in run9 — record
PLACE_ORDER decisions from the prior, leave every other phase to search. It is
still not a full-game BC teacher.

### Planning teacher (run9)

The teacher lives in the Rust driver. `--planning-teacher-rate` picks that
fraction of games and gives one seat's PLACE_ORDER decisions to the packaged
prior; the driver sends only those decisions across the Python boundary
(`scripted_kinds`) and searches every other decision of that seat natively.
Those order decisions are recorded with the prior's one-hot target and the
game outcome; `record_scripted` names that seat, so the fully scripted greedy
seats of the `--opponent-rate` mix are not imitated. The two options can share
a run.

Run9 is the first run with it: run8's recipe (128 simulations, one
determinization, phase budgets, 64 games, fp32 leaves, 80k buffer) warm-started
from run7, plus `--planning-teacher-rate 0.5`. Half the games carry one teacher
seat; its order rows are roughly 1.5-2% of the buffer. The teacher is
phase-limited by construction — there is no full-game behaviour cloning. Run9
was launched on 2026-12-02 and runs at ~2.1 min/iteration on a 2-vCPU runtime;
the log shows the fp32 backend and the compact graph active. A kernel restart
killed the launch-cell child at iteration 9; the run resumed from the saved
state and replay and was relaunched detached (output in `run9/train.out`), so a
kernel restart no longer stops it.

Success criteria, in order:

1. the gate against run7 (the seeded `agot-best.pt`) climbs above 50%;
2. a 3v3 of run9-best against run7 beats the prior's 70.0%;
3. a 3v3 of run9-best against the prior itself is above 50%.

The 1v5-greedy gauntlet stays a directional check (the prior's baseline is
39.0%); the 3v3 blocks are the comparison.

It is a **style prior**, not a clone: the frequencies are marginal, because the
log has no intermediate board states. Use it as a varied curriculum opponent
(at a low seat rate) and as a calibration cross-check, not as the main teacher.
Training mixes it into the scripted seats with `--opponent-rate 0.15
--opponent-human-prior 0.333` (15% of seats scripted, 2:1 greedy:human-prior);
both flags default off, so existing runs and recipes are unchanged. The
phase-limited teacher above (`--planning-teacher-rate`) is the stronger use and
the one run9 takes.
The next data lever is the remaining action tables (muster by port/fortification,
House cards, bids) and the smoothing/previous-order state; the next policy
lever is the mixture blend and the per-region planning normalisation.

## Planned use

1. **Value benchmark**: encode the reveal positions and measure how well the
   current network predicts the eventual winner, by round and by House. This
   says whether the network's evaluation transfers to human play.
2. **Auxiliary value target**: add the human positions to training with a small
   weight, so the value head learns from human outcomes without touching the
   policy target.
3. **Behaviour cloning**, if it earns its place: action-phase decisions
   (mustering, raids, marches, retreats) are logged with enough detail to
   reconstruct state-action pairs; order placement is not.
