"""Build a human-play prior from the Swords and Ravens archive.

The archive does not record the hidden order choices, but it does record the
revealed orders (2023+ snapshots) and every public action. This tool turns those
into frequency tables the ``human-prior`` policy samples from: orders by house,
round and region; marches, raids, consolidates and musters by house, round and
region/target.

Usage::

    python tools/build_human_prior.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_human_games import translate_region  # noqa: E402

DEFAULT_GAMES = ROOT / "checkpoints" / "human-games" / "games.ndjson.gz"
DEFAULT_OUT = ROOT / "checkpoints" / "human-games" / "human_prior.json"

#: The site's order ids to the engine's token families. The two one-strength
#: Defend/Support/Raid/Consolidate tokens share one family in the prior because
#: the log does not say which physical token was placed.
ORDER_FAMILIES = {
    "march": "march",
    "march-minus-one": "march_minus",
    "march-plus-one": "march_plus",
    "defense-plus-one": "defend_1",
    "defense-plus-two": "defend_2",
    "support": "support",
    "support-plus-one": "support_plus",
    "raid": "raid",
    "special-raid": "raid_star",
    "consolidate-power": "consolidate",
    "special-consolidate-power": "consolidate_star",
}

UNIT_NAMES = {
    "footman": "footman",
    "knight": "knight",
    "ship": "ship",
    "siege-engine": "siege",
    "siege": "siege",
}

#: The site logs the raided order as an integer; it maps onto the same order
#: families as the reveal (the two one-strength tokens share a family).
RAID_FAMILIES = {
    1: "march_minus",
    2: "march",
    3: "march_plus",
    4: "defend_1",
    5: "defend_1",
    6: "defend_2",
    7: "support",
    8: "support",
    9: "support_plus",
    10: "consolidate",
    11: "consolidate",
    12: "consolidate_star",
    13: "raid",
    14: "raid",
    15: "raid_star",
}


def read_lines(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        try:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
        except EOFError:
            return


def order_family(name: str | None) -> str | None:
    if not name:
        return None
    return ORDER_FAMILIES.get(name)


def bump(table: dict, *keys: str) -> None:
    node = table
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = node.get(keys[-1], 0) + 1


def build(games_path: Path) -> dict:
    orders: dict = {}
    orders_by_round: dict = {}
    orders_by_house: dict = {}
    orders_global: Counter = Counter()
    actions: dict = {}
    actions_context: dict = {}
    actions_by_round: dict = {}
    actions_by_house: dict = {}
    actions_global: dict = {}
    games = reveals = full_reveals = 0
    context_marches = context_raids = context_raids_enum = context_skipped = 0
    vassal_games = 0

    for game in read_lines(games_path):
        logs = (game.get("childGameState") or {}).get("gameLogManager", {}).get("logs") or []
        if not logs:
            continue
        games += 1
        if any(
            (entry.get("data") or {}).get("type") == "planning-phase-began"
            and (entry.get("data") or {}).get("forVassals")
            for entry in logs
        ):
            vassal_games += 1
            continue
        turn = 1
        revealed_turn: int | None = None
        current_orders: dict[str, str] = {}
        for entry in logs:
            data = entry.get("data") or {}
            kind = data.get("type")
            if kind == "turn-begin":
                turn = int(data.get("turn", turn))
                continue
            game_round = str(turn)
            if kind == "orders-revealed":
                # Every reveal carries the board and the orders, including the
                # 2022 logs that have no gameSnapshot. The turn is the real
                # round, unlike the ordinal fallback of the compact export.
                reveals += 1
                if data.get("gameSnapshot"):
                    full_reveals += 1
                current_orders = {}
                for region in data.get("worldState") or []:
                    order = region.get("order")
                    if isinstance(order, dict):
                        order = order.get("type")
                    name = order_family(order)
                    if not name:
                        continue
                    units = region.get("units") or []
                    if not units:
                        continue
                    first = units[0]
                    house = first.get("house") if isinstance(first, dict) else first[1]
                    region_id = translate_region(region.get("id"))
                    if not house or not region_id:
                        continue
                    current_orders[region_id] = name
                    bump(orders, house, game_round, region_id, name)
                    bump(orders_by_round, game_round, name)
                    bump(orders_by_house, house, name)
                    orders_global[name] += 1
                revealed_turn = turn
                continue
            house = data.get("house") or data.get("raider") or data.get("attacker")
            if not house:
                continue
            if kind == "march-resolved":
                origin = translate_region(data.get("startingRegion"))
                for move in data.get("moves") or []:
                    target = translate_region(move[0]) if move else None
                    if origin and target:
                        key = f"{origin}>{target}"
                        bump(actions, "march", house, game_round, key)
                        bump(actions_by_round, "march", game_round, key)
                        bump(actions_by_house, "march", house, key)
                        bump(actions_global, "march", key)
                        if revealed_turn == turn:
                            family = current_orders.get(target, "none")
                            bump(actions_context, "march", house, game_round, f"{key}|{family}")
                            context_marches += 1
                        else:
                            context_skipped += 1
            elif kind == "raid-done":
                origin = translate_region(data.get("raiderRegion"))
                target = translate_region(data.get("raidedRegion"))
                if origin and target:
                    key = f"{origin}>{target}"
                    bump(actions, "raid", house, game_round, key)
                    bump(actions_by_round, "raid", game_round, key)
                    bump(actions_by_house, "raid", house, key)
                    bump(actions_global, "raid", key)
                    if revealed_turn == turn:
                        family = current_orders.get(target, "none")
                    else:
                        # Without a reveal the log still records the raided
                        # order as an enum; use it instead of a false "none".
                        code = data.get("orderRaided")
                        if isinstance(code, str) and code.isdigit():
                            code = int(code)
                        family = RAID_FAMILIES.get(code) if isinstance(code, int) else None
                    if family is not None:
                        bump(actions_context, "raid", house, game_round, f"{key}|{family}")
                        context_raids += 1
                        if revealed_turn != turn:
                            context_raids_enum += 1
                    else:
                        context_skipped += 1
            elif kind == "consolidate-power-order-resolved":
                region = translate_region(data.get("region"))
                if region:
                    bump(actions, "consolidate", house, game_round, region)
                    bump(actions_by_round, "consolidate", game_round, region)
                    bump(actions_by_house, "consolidate", house, region)
                    bump(actions_global, "consolidate", region)
            elif kind == "player-mustered":
                for region, entries in data.get("musterings") or []:
                    region = translate_region(region)
                    for spec in entries or []:
                        unit = UNIT_NAMES.get(spec.get("to"))
                        if region and unit:
                            key = f"{region}>{unit}"
                            # An upgrade (``from`` set) is a different decision
                            # from a new unit; keep the tables apart.
                            table = "upgrade" if spec.get("from") else "muster"
                            bump(actions, table, house, game_round, key)
                            bump(actions_by_round, table, game_round, key)
                            bump(actions_by_house, table, house, key)
                            bump(actions_global, table, key)

    return {
        "version": 1,
        "source": {
            "games": games,
            "reveals": reveals,
            "full_reveals": full_reveals,
            "context_marches": context_marches,
            "context_raids": context_raids,
            "context_raids_enum": context_raids_enum,
            "context_skipped": context_skipped,
            "vassal_games": vassal_games,
        },
        "orders": orders,
        "orders_by_round": orders_by_round,
        "orders_by_house": orders_by_house,
        "orders_global": dict(orders_global),
        "actions": actions,
        "actions_context": actions_context,
        "actions_by_round": actions_by_round,
        "actions_by_house": actions_by_house,
        "actions_global": actions_global,
    }


def total_counts(node) -> int:
    if isinstance(node, dict):
        return sum(total_counts(value) for value in node.values())
    return int(node)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    prior = build(args.games)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(prior, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    size = args.out.stat().st_size / 1e6
    print(
        f"games {prior['source']['games']}, reveals {prior['source']['reveals']} "
        f"({prior['source']['full_reveals']} full), {size:.1f} MB -> {args.out}"
    )
    for key in ("orders", "actions"):
        print(f"  {key}: {total_counts(prior[key])} observations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
