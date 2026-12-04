from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.decision_agent import CURRENT, SCENARIOS, DecisionAgent

ROOT = Path(__file__).resolve().parents[1]


class DecisionAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = DecisionAgent(ROOT)

    def test_scenario_recommendations_pass_every_gate(self):
        selected = []
        for scenario in SCENARIOS:
            result = self.agent.decide(scenario)
            row = result.recommendation
            self.assertTrue(row.feasible and row.constrained_frontier)
            self.assertEqual(row.violations, "")
            self.assertLessEqual(row.staffing_cost, scenario.budget)
            self.assertLessEqual(row.peak_floats, scenario.max_float_shift)
            selected.append(row.candidate_id)
        self.assertEqual(len(set(selected)), len(SCENARIOS))

    def test_cap_boundaries_and_no_feasible_plan(self):
        base = self.agent.decide(CURRENT)
        floor = int(base.audit.staffing_cost.min())
        at = self.agent.decide(replace(CURRENT, budget=floor))
        self.assertGreater(len(at.ranking), 0)
        self.assertEqual(at.recommendation.staffing_cost, floor)
        below = self.agent.decide(replace(CURRENT, budget=floor - 1))
        self.assertIsNone(below.recommendation)
        self.assertIn("Escalate", self.agent.explanation(below))
        self.assertTrue(self.agent.what_if(below).empty)

    def test_priorities_reuse_feasibility_and_rank_by_policy(self):
        result = self.agent.decide(CURRENT)
        choices = self.agent.what_if(result).set_index("rule")
        self.assertEqual(choices.loc["cost", "staffing_cost"], result.ranking.staffing_cost.min())
        self.assertEqual(choices.loc["coverage", "coverage_pct"], result.ranking.coverage_pct.max())
        self.assertEqual(choices.loc["equity", "weaker_coverage"], result.ranking.weaker_coverage.max())
        self.assertGreaterEqual(choices.candidate_id.nunique(), 3)

    def test_constraint_can_rescue_a_globally_dominated_plan(self):
        # An under-budget plan dominates another on cost/coverage, but exceeds float capacity.
        from src.engine import OBJECTIVES, pareto_mask
        mini = pd.DataFrame({"staffing_cost": [100, 110], "coverage_pct": [90, 80], "floats": [2, 1]})
        self.assertEqual(pareto_mask(mini[OBJECTIVES]).tolist(), [True, False])
        self.assertEqual(pareto_mask(mini.loc[mini.floats <= 1, OBJECTIVES]).tolist(), [True])

    def test_independent_simulation_seed(self):
        a = self.agent.outcomes(CURRENT, seed=2042, draws=30)
        self.assertEqual(a.shape, (100, 30, 28))
        self.assertTrue(np.array_equal(a, self.agent.outcomes(CURRENT, seed=2042, draws=30)))
        self.assertFalse(np.array_equal(a, self.agent.outcomes(CURRENT, seed=1042, draws=30)))

    def test_invalid_policy_and_limits_are_rejected(self):
        for changes in ({"rule": "unknown"}, {"budget": -1}, {"max_float_shift": 3},
                        {"absence_probability": 1.1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(CURRENT, **changes)
