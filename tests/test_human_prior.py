"""The human frequency prior and its policy hooks (no engine run needed)."""

from __future__ import annotations

import json

import numpy as np

from agot.agents.human_prior import HumanPrior, HumanPriorPolicy, canonical_order
from agot.engine.actions import Action


def payload() -> dict:
    return {
        "version": 1,
        "orders": {
            "stark": {
                "1": {
                    "winterfell": {"march": 3, "defend_1": 1},
                }
            }
        },
        "orders_by_round": {"1": {"march": 10, "support": 10}},
        "orders_by_house": {"stark": {"march": 10, "raid": 10}},
        "orders_global": {"march": 20, "support": 20},
        "actions": {
            "march": {
                "stark": {
                    "1": {
                        "winterfell>white_harbor": 3,
                        "winterfell>moat_cailin": 1,
                    }
                }
            },
            "muster": {"stark": {"1": {"winterfell>knight": 2}}},
        },
        "actions_context": {
            "march": {
                "stark": {
                    "1": {
                        "winterfell>white_harbor|support": 12,
                        "winterfell>white_harbor|none": 4,
                        "winterfell>moat_cailin|none": 3,
                    }
                }
            }
        },
        "actions_by_round": {},
        "actions_by_house": {},
    }


class StubGame:
    class State:
        round = 1
        regions = {
            "white_harbor": type("Region", (), {"order": "support_a"})(),
            "moat_cailin": type("Region", (), {"order": None})(),
        }

    state = State()

    def current_player(self) -> str:
        return "stark"


def test_order_prior_and_token_families():
    prior = HumanPrior(payload())
    assert prior.order_prior("stark", 1, "winterfell", "march") == 0.75
    assert prior.order_prior("stark", 1, "winterfell", "defend_1a") == 0.25
    # Unknown region: fall back to the round mix.
    assert prior.order_prior("stark", 1, "moat_cailin", "march") == 0.5
    assert canonical_order("defend_1b") == "defend_1"
    assert canonical_order("consolidate_b") == "consolidate"


def test_action_prior():
    prior = HumanPrior(payload())
    assert prior.action_prior("march", "stark", 1, "winterfell>white_harbor") == 0.75
    assert prior.action_prior("march", "stark", 1, "winterfell>moat_cailin") == 0.25
    assert prior.action_prior("march", "stark", 1, "nowhere>x") == 0.0
    assert prior.action_prior("muster", "stark", 1, "winterfell>knight") == 1.0


def test_opening_book_needs_a_dense_cell():
    data = payload()
    data["orders"]["stark"]["1"]["winterfell"] = {"march": 110, "defend_1": 10}
    prior = HumanPrior(data)
    assert prior.order_book("stark", 1, "winterfell") == "march"
    assert prior.order_count("stark", 1, "winterfell") == 120
    # Not in the first two rounds.
    assert prior.order_book("stark", 3, "winterfell") is None
    # Too thin.
    assert prior.order_book("stark", 1, "moat_cailin") is None


def test_action_context_prior():
    prior = HumanPrior(payload())
    assert abs(
        prior.action_context_prior("march", "stark", 1, "winterfell>white_harbor|support")
        - 12 / 19
    ) < 1e-9
    assert abs(
        prior.action_context_prior("march", "stark", 1, "winterfell>white_harbor|none")
        - 4 / 19
    ) < 1e-9
    assert prior.action_context_prior("march", "stark", 1, "nowhere>x|none") is None
    assert (
        prior.action_context_key_count("march", "stark", 1, "winterfell>white_harbor|support")
        == 12
    )


def test_policy_confidence_uses_the_context_cell():
    policy = HumanPriorPolicy(HumanPrior(payload()), seed=7, temperature=0.0)
    game = StubGame()
    march = Action.march("stark", "winterfell", "white_harbor")
    # The conditioned key has 12 observations, above the minimum; that, not
    # the table total, is the confidence denominator.
    assert policy._prior_count(game, march) == 12


def test_context_below_min_count_falls_back_to_the_marginal():
    policy = HumanPriorPolicy(HumanPrior(payload()), seed=7, temperature=0.0)
    game = StubGame()
    march = Action.march("stark", "winterfell", "moat_cailin")
    # The context key has 3 observations (< CONTEXT_MIN_COUNT), so the marginal
    # 1/4 of the base table is used instead of the singleton context.
    assert policy._prior(game, march) == 0.25
    assert policy._prior_count(game, march) == 4


def test_temperature_ignores_the_always_legal_pass():
    from agot.engine.actions import ActionKind

    policy = HumanPriorPolicy(HumanPrior(payload()), seed=1)
    actions = [Action.pass_("stark"), Action.march("stark", "winterfell", "white_harbor")]
    assert policy._temperature_for(actions) == policy.TEMPERATURES[ActionKind.MARCH]


def test_all_zero_decision_does_not_crash():
    from agot.engine.actions import ActionKind

    class ZeroGame:
        state = StubGame.State()

        def legal_actions(self):
            return [Action.pass_("stark"), Action.pass_("stark")]

        def current_player(self):
            return "stark"

    policy = HumanPriorPolicy(HumanPrior(payload()), seed=3)
    action, target = policy.decide(ZeroGame())
    assert action.kind is ActionKind.PASS
    assert float(target.sum()) == 1.0


def test_policy_prior_reads_the_action_fields():
    policy = HumanPriorPolicy(HumanPrior(payload()), seed=7, temperature=0.0)
    game = StubGame()
    order = Action.place_order("stark", "winterfell", "march")
    defend = Action.place_order("stark", "winterfell", "defend_2")
    march = Action.march("stark", "winterfell", "white_harbor")
    assert policy._prior(game, order) == 0.75
    assert policy._prior(game, defend) == 0.0
    assert abs(policy._prior(game, march) - 12 / 19) < 1e-9


def test_load(tmp_path):
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(payload()), encoding="utf-8")
    prior = HumanPrior.load(path)
    assert prior.order_prior("stark", 1, "winterfell", "march") == 0.75


def test_packaged_prior_loads():
    prior = HumanPrior.load_default()
    assert prior.source.get("games", 0) > 0
    assert prior.orders


def test_missing_version_is_rejected():
    try:
        HumanPrior({"orders": {}})
    except ValueError as error:
        assert "version" in str(error)
    else:  # pragma: no cover - defensive
        raise AssertionError("an unversioned prior must be rejected")


def test_softmax_is_normalised():
    from agot.agents.human_prior import softmax

    weights = softmax(np.array([1.0, 2.0, 3.0]), temperature=1.0)
    assert abs(float(weights.sum()) - 1.0) < 1e-9
    assert weights[2] > weights[1] > weights[0]
