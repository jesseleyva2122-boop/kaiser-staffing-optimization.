"""Scenario-aware policy selection for the synthetic Phase 1 staffing catalogue."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.engine import BUDGET, OBJECTIVES, brute_pareto, cost_parts, pareto_mask

RULES = {
    "cost": "Minimize planned spending, then prefer more coverage.",
    "coverage": "Maximize modeled coverage, then prefer lower spending.",
    "balanced": "Weight coverage 55%, cost 30%, day/night parity 10%, and overtime 5%.",
    "equity": "Maximize coverage for the weaker shift group, then prefer a smaller gap and lower cost.",
}
GATES = {
    "forecast": "Add the ratio floor, forecast acuity and one relief nurse on each planned shift.",
    "credentials": "Require modeled license, med-surg competency and approved availability.",
    "rest_hours": "Require 12 hours of modeled rest and at most 48 scheduled hours per core RN/week.",
    "budget": "Apply the approved scenario ceiling to planned 14-day cost.",
    "floats": "Apply both a per-shift float ceiling and a total reservation limit.",
    "overtime": "Apply the scenario's total modeled overtime-hours ceiling.",
}


@dataclass(frozen=True)
class Scenario:
    name: str
    reason: str
    budget: int = BUDGET
    max_float_shift: int = 2
    max_float_total: int = 22
    overtime_cap: int = 204
    census_increase: int = 0
    acuity_probability: float = .35
    absence_probability: float = .05
    rule: str = "balanced"

    def __post_init__(self):
        caps = (self.budget, self.max_float_shift, self.max_float_total,
                self.overtime_cap, self.census_increase)
        if any(type(v) is not int or v < 0 for v in caps) or self.max_float_shift > 2:
            raise ValueError("Caps and census increase must be nonnegative integers, with at most two floats per shift.")
        if not 0 <= self.acuity_probability <= 1 or not 0 <= self.absence_probability <= 1:
            raise ValueError("Probabilities must be in [0, 1].")
        if self.rule not in RULES:
            raise ValueError(f"Unknown decision rule: {self.rule}")


CURRENT = Scenario("Current planning case", "Kaiser and Risant reported a 1.4% Q3 2026 operating margin and emphasized efficiency; the March 2026 union announcement emphasized staffing protections.", max_float_total=14)
SCENARIOS = (
    CURRENT,
    Scenario("Budget cut", "Tighter cost authority and stricter overtime approval.",
             budget=116_000, max_float_total=8, overtime_cap=168, rule="cost"),
    Scenario("Demand surge", "Higher census, acuity and absences with temporary budget headroom.",
             budget=140_000, census_increase=2, acuity_probability=.50,
             absence_probability=.08, rule="coverage"),
    Scenario("Float shortage", "Competing units limit available reserves. Protect the weaker shift group.",
             max_float_shift=1, max_float_total=8, absence_probability=.07, rule="equity"),
)


@dataclass
class Decision:
    scenario: Scenario
    audit: pd.DataFrame
    ranking: pd.DataFrame

    @property
    def recommendation(self):
        return None if self.ranking.empty else self.ranking.iloc[0]


class DecisionAgent:
    """Rank the scenario-efficient plans only after checking mandatory gates."""

    def __init__(self, root):
        data = Path(root) / "data"
        self.plans = pd.read_csv(data / "candidate_plans.csv")
        self.shifts = pd.read_csv(data / "shifts.csv")
        self.nurses = pd.read_csv(data / "nurses.csv")
        assignments = pd.read_csv(data / "assignments.csv", dtype={"nurse_ids": str})
        with np.load(data / "simulation_inputs.npz", allow_pickle=False) as arrays:
            self.rosters = arrays["rosters"]
            self.reserves = arrays["reserves"]
            self.available = arrays["available"]
        self._validate_inputs(assignments)
        self.nights = self.shifts.kind.eq("Night").to_numpy()
        self.cost = self.plans.staffing_cost.to_numpy()
        self.ot = self.plans.overtime_hours.to_numpy()
        self._fixed_gates = self._roster_gates()
        self.phase1 = self.plans.pareto.to_numpy()

    def _validate_inputs(self, assignments):
        p, s, n = len(self.plans), len(self.shifts), len(self.nurses)
        if (p, s, n) != (100, 28, 22) or self.plans.isna().any().any():
            raise ValueError("Expected complete Phase 1 inputs with 100 plans, 28 shifts and 22 nurses.")
        if (not self.plans.candidate_id.is_unique or
                self.shifts.shift_id.tolist() != list(range(s)) or
                self.nurses.nurse_id.tolist() != list(range(n)) or
                self.shifts.kind.tolist() != ["Day", "Night"] * 14):
            raise ValueError("Candidate, nurse or shift keys are inconsistent.")
        if (self.rosters.shape != (p, n, s) or self.reserves.shape != (p, s)
                or self.available.shape != (n, s) or not np.isin(self.rosters, [0, 1]).all()
                or not np.isin(self.reserves, [0, 1, 2]).all()
                or not np.isin(self.available, [0, 1]).all()):
            raise ValueError("Roster or float arrays have invalid dimensions or values.")
        keys = pd.MultiIndex.from_product([self.plans.candidate_id, self.shifts.shift_id],
                                          names=["candidate_id", "shift_id"])
        ledger = assignments.set_index(["candidate_id", "shift_id"])
        if not ledger.index.is_unique or len(ledger) != len(keys) or not keys.isin(ledger.index).all():
            raise ValueError("Assignment ledger must contain each candidate/shift exactly once.")
        ledger = ledger.reindex(keys)
        expected_ids = [";".join(map(str, np.flatnonzero(row)))
                        for roster in self.rosters for row in roster.T]
        if (ledger.nurse_ids.tolist() != expected_ids
                or not np.array_equal(ledger.float_rns.to_numpy(), self.reserves.ravel())):
            raise ValueError("Assignment ledger and simulation arrays disagree.")
        costs = np.array([cost_parts(r, f) for r, f in zip(self.rosters, self.reserves)])
        cols = ["regular_hours", "overtime_hours", "float_hours", "staffing_cost"]
        if (not np.array_equal(costs, self.plans[cols].to_numpy())
                or not self.plans.coverage_pct.between(0, 100).all()
                or not np.array_equal(self.plans.pareto, pareto_mask(self.plans[OBJECTIVES]))):
            raise ValueError("Phase 1 objectives or cost components do not reconcile.")

    def _roster_gates(self):
        expected = ((self.shifts.forecast_census.to_numpy() + 4) // 5
                    + self.shifts.forecast_acuity.to_numpy() + 1)
        if not np.array_equal(expected, self.shifts.required_rns):
            raise ValueError("Forecast demand and required staff disagree.")
        qualified = (self.nurses.licensed.eq(True) & self.nurses.competent.eq(True)).to_numpy()
        eligible = self.available.astype(bool) & qualified[:, None]
        return {
            "forecast": (self.rosters.sum(axis=1) >= expected).all(axis=1),
            "credentials": (self.rosters <= eligible).all(axis=(1, 2)),
            "rest_hours": (
                (self.rosters.reshape(-1, 22, 2, 14).sum(axis=3) <= 4).all(axis=(1, 2))
                & ((self.rosters[:, :, :-1] + self.rosters[:, :, 1:]) <= 1).all(axis=(1, 2))
            ),
        }

    def outcomes(self, scenario, seed=1042, draws=100):
        """Evaluate every plan on shared seeded disturbances; floats assumed available."""
        rng = np.random.default_rng(seed)
        census = np.clip(np.rint(18 + scenario.census_increase +
                                 rng.normal(0, 2, (draws, 14)).repeat(2, axis=1) +
                                 rng.normal(0, 1.5, (draws, 28))), 12, 24).astype(int)
        acuity = rng.random((draws, 28)) < scenario.acuity_probability
        present = rng.random((draws, 22, 28)) >= scenario.absence_probability
        need = (census + 4) // 5 + acuity + 1
        supply = np.einsum("pns,rns->prs", self.rosters, present) + self.reserves[:, None, :]
        return supply >= need

    def decide(self, scenario):
        success = self.outcomes(scenario)
        audit = self.plans[["candidate_id", "staffing_cost", "overtime_hours", "float_rn_shifts"]].copy()
        audit["coverage_pct"] = 100 * success.mean(axis=(1, 2))
        audit["day_coverage"] = 100 * success[:, :, ~self.nights].mean(axis=(1, 2))
        audit["night_coverage"] = 100 * success[:, :, self.nights].mean(axis=(1, 2))
        audit["weaker_coverage"] = audit[["day_coverage", "night_coverage"]].min(axis=1)
        audit["day_night_gap"] = (audit.day_coverage - audit.night_coverage).abs()
        audit["peak_floats"] = self.reserves.max(axis=1)
        audit["phase1_frontier"] = self.phase1
        audit["scenario_frontier"] = pareto_mask(audit[OBJECTIVES])
        flags = pd.DataFrame({
            **self._fixed_gates,
            "budget": self.cost <= scenario.budget,
            "floats": ((audit.peak_floats <= scenario.max_float_shift) &
                       (audit.float_rn_shifts <= scenario.max_float_total)),
            "overtime": self.ot <= scenario.overtime_cap,
        })
        audit[["pass_" + k for k in GATES]] = flags
        audit["feasible"] = flags.all(axis=1)
        audit["violations"] = flags.apply(lambda row: ", ".join(row.index[~row]), axis=1)
        audit["constrained_frontier"] = False
        feasible = audit.loc[audit.feasible, OBJECTIVES]
        if not feasible.empty:
            skyline = pareto_mask(feasible)
            if not np.array_equal(skyline, brute_pareto(feasible)):
                raise RuntimeError("Constrained skyline disagrees with independent oracle.")
            audit.loc[feasible.index, "constrained_frontier"] = skyline
        return Decision(scenario, audit, self._rank(audit, scenario.rule))

    @staticmethod
    def _rank(audit, rule):
        rank = audit[audit.constrained_frontier].copy()
        spread = audit.staffing_cost.max() - audit.staffing_cost.min()
        savings = (audit.staffing_cost.max() - rank.staffing_cost) / spread if spread else 1.
        overtime = rank.overtime_hours / max(1, audit.overtime_hours.max())
        rank["balanced_score"] = (55 * ((rank.coverage_pct - 50) / 40).clip(0, 1) + 30 * savings
                                  + 10 * (1 - rank.day_night_gap / 100)
                                  + 5 * (1 - overtime))
        orders = {
            "cost": (["staffing_cost", "coverage_pct"], [True, False]),
            "coverage": (["coverage_pct", "staffing_cost"], [False, True]),
            "balanced": (["balanced_score", "coverage_pct", "staffing_cost"], [False, False, True]),
            "equity": (["weaker_coverage", "day_night_gap", "staffing_cost"], [False, True, True]),
        }
        keys, ascending = orders[rule]
        return rank.sort_values(keys + ["candidate_id"], ascending=ascending + [True])

    def what_if(self, decision):
        """Hold assumptions and feasibility fixed and change only the policy rule."""
        rows = []
        for rule in RULES:
            ranking = self._rank(decision.audit, rule)
            if not ranking.empty:
                rows.append(ranking.iloc[0][["candidate_id", "staffing_cost", "coverage_pct",
                                             "weaker_coverage", "day_night_gap"]].to_dict() | {"rule": rule})
        return pd.DataFrame(rows, columns=["rule", "candidate_id", "staffing_cost", "coverage_pct",
                                          "weaker_coverage", "day_night_gap"])

    def explanation(self, decision):
        s, r = decision.scenario, decision.recommendation
        if r is None:
            failures = ", ".join(f"{gate}: {int((~decision.audit['pass_' + gate]).sum())}"
                                 for gate in GATES if not decision.audit["pass_" + gate].all())
            return (f"{s.name}\n\nNo candidate passes all modeled gates. Escalate to staffing leadership "
                    "to obtain qualified coverage or rebuild the roster. Keep coverage and staffing gates active. "
                    f"Candidate failures by gate (counts can overlap): {failures}.\n")
        ix = int(r.name)
        holdout = self.outcomes(s, seed=2042, draws=300)[ix]
        intervals = 100 * holdout.mean(axis=1)
        err = 1.96 * intervals.std(ddof=1) / np.sqrt(len(intervals))
        alternative = decision.ranking.iloc[1] if len(decision.ranking) > 1 else None
        if alternative is None:
            comparison = "Only one plan is efficient within these limits."
        else:
            comparison = (f"Runner-up {alternative.candidate_id} costs ${alternative.staffing_cost:,.0f} "
                          f"and covers {alternative.coverage_pct:.1f}% in the selection simulation. "
                          f"The recommendation changes planned cost by ${r.staffing_cost-alternative.staffing_cost:+,.0f} "
                          f"and coverage by {r.coverage_pct-alternative.coverage_pct:+.1f} percentage points.")
        highest = self._rank(decision.audit, "coverage").iloc[0]
        failures = len(decision.audit) - int(decision.audit.feasible.sum())
        reserve_slots = ", ".join(f"day {slot // 2 + 1} {'night' if slot % 2 else 'day shift'} ×{count}"
                                  for slot, count in enumerate(self.reserves[ix]) if count) or "none"
        return f"""KAISER PERMANENTE CASE STUDY | {s.name}
Synthetic California medical-surgical unit. 14-day planning exercise.

RECOMMENDED ACTION
Review plan {r.candidate_id} with nursing operations and finance. It contains {int(self.rosters[ix].sum())} core RN assignments, {int(r.float_rn_shifts)} paid float reservations and {int(r.overtime_hours)} hours of modeled overtime.
Float reservations by shift: {reserve_slots}.

EXPECTED OUTCOMES
Planned cost is ${r.staffing_cost:,.0f}. The plan covers {r.coverage_pct:.1f}% of simulated shifts without unplanned call-ins (day {r.day_coverage:.1f}%, night {r.night_coverage:.1f}%). A separate 300-replication check estimates {holdout.mean()*100:.1f}% (Monte Carlo interval {max(0,intervals.mean()-err):.1f}%–{min(100,intervals.mean()+err):.1f}%). The interval describes simulation precision under these assumptions.

WHY THIS PLAN
{s.reason} {RULES[s.rule]} The plan passes forecast coverage, credentials, availability and rest checks. It costs ${s.budget-r.staffing_cost:,.0f} less than the ${s.budget:,.0f} ceiling. It uses up to {int(r.peak_floats)} of {s.max_float_shift} floats per shift, {int(r.float_rn_shifts)} of {s.max_float_total} reservations, and {int(r.overtime_hours)} of {s.overtime_cap} overtime hours. {failures} of 100 plans fail at least one gate.

ALTERNATIVES AND TRADEOFFS
{comparison}
The most coverage-focused eligible plan is {highest.candidate_id} at ${highest.staffing_cost:,.0f} and {highest.coverage_pct:.1f}% coverage. See results/phase2_priority_what_if.csv for all four policies with the same limits.

RISKS AND NEXT STEP
Coverage means avoiding an unplanned call-in in this simulation. A shortfall triggers escalation to obtain qualified staffing before proceeding. The simulated holdout uses independent random draws from the same model, with no external operational data. Confirm actual census, acuity, meal and break relief, licensure, contract rules, pay rates, and float availability before using an operational schedule. Emergency labor and actual patient outcomes are outside the model.
"""
