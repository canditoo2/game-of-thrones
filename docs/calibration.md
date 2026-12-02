# Causal asset weights

The reward shaping needs the marginal value of each board asset. The
correlational fit over self-play states (run6 buffer, 76,926 examples) gives the
orders of magnitude, not causal effects: forts correlate with winning because
winners end with forts, not only because forts cause wins. This calibration
measures the effects directly.

## Design

One seed is a block. The same game is played twice, once on the packaged data
and once on a copy whose only change is one asset for one house. Both arms use
the same seed, the same greedy policy seeds and the same rules, so the setup
draws are shared and the difference in the treated house's win rate is the
effect of that one asset.

- The **control is common**: one control game per seed serves every condition.
  With nine conditions a seed costs ten games, not eighteen.
- The **rules include the Lannister port Ship** from the FAQ v2.0 errata, so the
  control already has it and every effect is measured against the setup our
  games use.
- The **treated house rotates** with the seed (`seed % 6`), so the pooled
  estimate is not one house's geography. `weights.json` also reports each
  house separately.
- The perturbations are **data-only**: the data directory is copied and one
  JSON field is changed (`map_base_6p.json` for icons, `houses.json` for power,
  supply and units). The engine is untouched and the RNG stream is identical;
  a pairing check verifies that the post-setup state is byte-equal for map-only
  changes.

| condition | change | what it measures |
|---|---|---|
| `castle_capture` | a footman on the neutral castle at Crackclaw Point (M1, no icons) | positive control: taking a castle, ~1/7 |
| `stronghold_capture` | a footman on the neutral stronghold at Oldtown (M2, no icons) | taking a stronghold, same action and icons |
| `power_icon` | +1 printed crown on the home region | one Consolidate/Game of Thrones icon |
| `supply_icon` | +1 printed supply icon on the home region | the Supply-track icon |
| `power_token` | +1 starting Power | one Power token |
| `supply_step` | +1 starting Supply level | one Supply step |
| `footman` | +1 starting Footman at home | one unit (1 muster point) |
| `knight` | +1 starting Knight at home | one unit (2 muster points) |
| `placebo` | identical copy | must be exactly 0 |

The two captures are the clean contrast the earlier design lacked. Crackclaw
Point and Oldtown are both neutral, unowned, have no neutral force and print no
icons; the treated house starts with one Footman there, so it controls the
region. The only difference is the class: a castle (mustering 1) versus a
stronghold (mustering 2, which also wins the stronghold tiebreak). Both are
normal captures of an empty fortification, not a home-region downgrade. The
difference between the two effects is the stronghold premium; no in-game
fortress → castle transition is modelled anywhere.

## Results (2000 seeds, calibration-castles)

| capture | Δ P(win) | 95% CI | victory units |
|---|---|---|---|
| castle_capture (Crackclaw Point, M1) | **+16.2 pp** | [+13.6, +18.7] | 1.13 |
| stronghold_capture (Oldtown, M2) | **+14.4 pp** | [+11.8, +17.0] | 1.01 |
| stronghold − castle, paired | **−1.75 pp** | [−4.5, +1.0] | p = 0.23 |

The placebo is exactly 0 and the pairing check passed. The castle capture is
**consistent with** the rules' 1/7 (14.3 pp) — a sanity check, not a validation
of the design; the victory-unit ratio is a linearisation, not a causal
conversion.

The surprise is the stronghold: at capture it is **not** worth more than a
castle. This is a **null result**, not equivalence: the paired CI [−4.5, +1.0]
excludes a premium larger than about 1 pp, it does not prove the premium is
zero. The two regions are neutral, iconless and ungarrisoned, but they sit in
different positions with different adjacency, so the class contrast is
confounded with the site; a region-swap (castle at Oldtown, stronghold at
Crackclaw) would separate the two. The extra mustering point and the stronghold
tiebreak are not converted by the greedy policy in a remote neutral region.
By house the difference has no consistent sign: Tyrell is the only Wald interval
that excludes zero (−7.2 pp), but its exact McNemar p is 0.058 and Holm over six
houses leaves it at 0.35, so it is not significant.

The earlier `calibration-ship` `castle` condition (home stronghold → castle,
−11.5 pp) measured a **bundle** — the home's mustering, its class and the
stronghold tiebreak — not a generic stronghold's class. It must not be used as a
per-region stronghold premium. For the per-square table, a fortification is
worth about 1/7 regardless of class; the mustering value is position-dependent
and needs its own measurement if it is to be priced.

## Estimator

For seed `i`: `Y_i(0), Y_i(1) ∈ {0,1}`, `D_i = Y_i(1) − Y_i(0) ∈ {−1,0,+1}`,
`Δ = (b − c)/N` with `b`/`c` the discordant pairs, `q = (b + c)/N`,
`SE = sqrt(q − Δ²)/sqrt(N)`, Wilson-style 95% interval, exact McNemar p. Holm
over the seven substantial conditions; `castle_capture` (positive control) and
`placebo` are validation.

`q` is the central diagnostic: if the perturbation makes the games diverge
immediately, `q` approaches `2p(1−p)` and the paired design buys nothing. The
script prints it for every condition.

## Running

The Colab notebook is `colab/agot-calibra.ipynb`; the runner is
`tools/calibrate_weights.py`:

```bash
python tools/calibrate_weights.py --data-dir src/agot/data \
    --out /content/drive/MyDrive/agot/calibration-castles \
    --seeds 800 --max-seeds 2000 --workers 2 --target-half-width 0.02
```

The rules include the FAQ v2.0 Lannister opening (one Ship in Lannisport Port),
so every game in the run uses the current setup. The output directory is
**separate** from the earlier `calibration-ship` one: that run had only the
castle capture and a home-downgrade counterfactual, and mixing its rows with
the new games would compare different designs.

The runner writes `design.json` (rules, conditions, capture regions, houses and
a hash of the data files) and refuses to resume when it does not match,
including a `seeds.jsonl` that predates the guard. A resume is safe; a changed
design needs a new `--out`.

It resumes from `seeds.jsonl` after a disconnect and stops extending once every
substantial condition has a 95% half-width below the target (or at the cap).
On two Colab vCPUs the measured cost is 0.52 s per game, so 800 seeds (ten
games each) take roughly 40 minutes.

## Output

`weights.json` has, per condition: `n`, `p_control`, `p_treated`, `delta`,
`b`, `c`, `q`, `se`, `ci95`, `p_mcnemar`, `p_holm`,
`victory_units_rules` (delta ÷ 1/7) and `ratio_to_castle_capture` (delta ÷
measured castle-capture effect, bootstrapped over seeds), plus a per-house
breakdown.

## Validation

- **Pairing check** (runs automatically): a map-only perturbation must leave the
  post-setup state byte-identical.
- **Placebo**: an identical data copy must give exactly 0, otherwise the engine
  or the loop is not deterministic.
- **Positive control**: taking the neutral castle should land near +14.3 pp. If
  it is near 0 the perturbation is not reaching the rules. This is a sanity
  check, not a validation of the design.
- **Stronghold contrast**: the stronghold capture did **not** sit above the
  castle in this run; the paired difference is the estimate, but the two regions
  differ in position/adjacency, so the class contrast is confounded with the
  site. A region-swap (castle at Oldtown, stronghold at Crackclaw) is the clean
  follow-up.

## Known limits

- The policy is the greedy heuristic, not the networked agent. It is fast and
  fixed, which is what the design needs, but an asset a smart policy would
  convert better (a printed crown) is undervalued. Re-run the key conditions
  with the net on a subsample before treating the icon weights as final.
- In the greedy probe every game ended at the round-10 tiebreak and no house
  reached seven fortifications. The win rate is then partly a tiebreak weight
  (castles first, then strongholds, supply, power), which is exactly why the
  output also reports the final castles/strongholds/supply/power deltas: read
  them together with the win delta.
- The estimate is a local derivative at the setup position, not a global value:
  +1 supply with a saturated army is not the same as +1 early.
- The castle is always `crackclaw_point`; its position is a fixed ingredient of
  the positive control and not of the other weights.
