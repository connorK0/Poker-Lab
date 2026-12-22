import random

import pytest

from experiments import holdem_qualification as qual
from experiments.holdem_value_audit import HERO, VILLAIN, pot_odds
from poker_lab.bots.adaptive_holdem import AdaptiveHoldemBot
from poker_lab.engine.agent import Agent, Decision


def test_cohorts_draw_balanced_new_opponents():
    stationary = qual.draw_cohort(98, "stationary", 2)
    adapting = qual.draw_cohort(98, "adapting", 2)
    assert [j[1] for j in stationary].count("nit") == 2
    assert len(stationary) == 10
    assert {j[1] for j in adapting} == {"maniac_to_calling_station", "lag_to_tag"}
    assert all(len(j[2]) == 2 for j in adapting)
    assert len(adapting) == 4
    assert len({j[3] for j in stationary + adapting}) == 14
    assert qual.draw_cohort(98, "stationary", 2) == stationary
    assert qual.draw_cohort(99, "stationary", 2) != stationary


def test_adapting_villain_watches_the_hero():
    params = qual.draw_cohort(98, "adapting", 1)[0][2]
    villain = qual.villain_factory("adapting", params)()
    assert isinstance(villain, AdaptiveHoldemBot)
    assert villain.hero_id == "hero"
    assert qual.villain_factory("adapting", params)() is not villain


class Recorder(Agent):
    def __init__(self):
        self.completed = 0

    def act(self, view, rng):
        return Decision.check_call()

    def hand_completed(self, hand):
        self.completed += 1


@pytest.mark.parametrize("hero_stack_bb", [5, 30, 100])
def test_logged_counts_decisions_and_passes_completed_hands(hero_stack_bb):
    counts, inner = qual.new_counts(), Recorder()
    logged = qual.Logged(inner, counts)
    stacks = {HERO: hero_stack_bb * 2, VILLAIN: 200 * 2}
    sim = qual.table(logged, pot_odds(1), 1, button=0, starting_stacks=stacks)
    sim.play_hand()
    assert inner.completed == 1
    total = sum(row[0] for row in counts.values())
    assert total >= 1
    assert all(row[2] == row[3] == row[4] == 0 for row in counts.values())
    bucket = next(label for limit, label in qual.DEPTHS if hero_stack_bb < limit)
    assert f"preflop|{bucket}" in counts  # later streets count the stack behind


def test_a_match_conserves_chips_and_ends():
    win, hands, capped = qual.play_match(pot_odds(1), pot_odds(2), 5, 0)
    assert win in (0.0, 0.5, 1.0)
    assert 1 <= hands <= qual.HAND_CAP
    assert isinstance(capped, bool)
    assert hands == qual.HAND_CAP or not capped


def test_match_seeds_are_fixed_and_distinct():
    seeds = qual.match_seeds(7, 4)
    assert seeds[0] == 7
    assert len(set(seeds)) == 4
    assert qual.match_seeds(7, 4) == seeds
    assert random.Random(seeds[1]).random() != random.Random(seeds[2]).random()


def test_decision_needs_all_four_questions():
    def cell(lower):
        return {"estimate": lower + 0.05, "lower": lower, "upper": lower + 0.1}

    def report(adapting, duel_computed, duel_pot_odds, stationary):
        return {
            "cohorts": {
                "stationary": {"gaps": {"risk_minus_computed": cell(stationary)}},
                "adapting": {"gaps": {"risk_minus_computed": cell(adapting)}},
            },
            "duels": {
                "share_minus_half": {
                    "risk_vs_computed": cell(duel_computed),
                    "risk_vs_pot_odds": cell(duel_pot_odds),
                }
            },
        }

    assert qual.decide(report(0.01, 0.01, 0.01, 0.01)) == (
        {"Q1": True, "Q2": True, "Q3": True, "Q4": True},
        True,
    )
    checks, qualified = qual.decide(report(0.01, -0.01, 0.01, 0.01))
    assert not qualified
    assert checks["Q2"] is False
