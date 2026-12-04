"""Generate reproducible Phase 2 exhibits and executive decision materials."""
from dataclasses import asdict, replace
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.decision_agent import CURRENT, GATES, SCENARIOS, DecisionAgent

INK, BLUE, GREEN, ORANGE, GREY = "#182F43", "#1263A0", "#007B67", "#A94722", "#9AA9B4"
MARKERS = ("o", "s", "^", "D")
COLORS = (BLUE, ORANGE, GREEN, "#754894")


def save(fig, root, name):
    fig.savefig(root / "images" / name, dpi=145, facecolor="white")
    plt.close(fig)


def scatter(ax, decision):
    audit = decision.audit
    subsets = (
        (~audit.feasible & ~audit.scenario_frontier, "Other rejected plans", GREY, ".", .33),
        (~audit.feasible & audit.scenario_frontier, "Rejected scenario frontier", ORANGE, "x", .9),
        (audit.feasible & ~audit.constrained_frontier, "Feasible, dominated", BLUE, ".", .4),
        (audit.constrained_frontier, "Feasible frontier", GREEN, "o", .85),
    )
    for mask, label, color, marker, alpha in subsets:
        g = audit[mask]
        ax.scatter(g.staffing_cost / 1000, g.coverage_pct, c=color, marker=marker,
                   alpha=alpha, label=label, s=28)
    frontier = audit[audit.constrained_frontier].sort_values("staffing_cost")
    ax.plot(frontier.staffing_cost / 1000, frontier.coverage_pct, color=GREEN, alpha=.28)
    ax.axvline(decision.scenario.budget / 1000, color=INK, linestyle=":", linewidth=1)
    ax.set(xlabel="14-day planned cost ($k)", ylabel="Shifts covered without call-in (%)")
    ax.grid(alpha=.13)
    ax.set_axisbelow(True)


def constraint_plot(root, decision):
    fig, (ax, stats) = plt.subplots(1, 2, figsize=(11.8, 5.0),
                                    gridspec_kw={"width_ratios": (1.7, 1)}, layout="constrained")
    scatter(ax, decision)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("Budget and operating gates remove some efficient plans", loc="left", fontsize=11)
    frontier = decision.audit.query("scenario_frontier")
    any_rejected = int((~frontier.feasible).sum())
    labels = ["Forecast", "Credentials", "Rest / hours", "Budget", "Float limits", "Overtime"]
    counts = [int((~frontier["pass_" + k]).sum()) for k in GATES]
    bars = stats.barh(labels[::-1], counts[::-1], color=[ORANGE if v else GREY for v in counts[::-1]])
    stats.bar_label(bars, padding=4)
    stats.set_xlim(0, max(counts + [1]) * 1.22)
    stats.set(xlabel="Frontier plans failing each gate", title=f"{any_rejected} of {len(frontier)} frontier plans rejected")
    stats.grid(axis="x", alpha=.13)
    fig.suptitle("Which plans survive the current operating limits?", fontsize=17, fontweight="bold", color=INK)
    save(fig, root, "phase2_constraint_filter.png")


def scenario_plot(root, decisions):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
    for ax, decision, marker, color in zip(axes.flat, decisions, MARKERS, COLORS):
        scatter(ax, decision)
        r = decision.recommendation
        ax.scatter(r.staffing_cost / 1000, r.coverage_pct, marker=marker, s=120, color=color,
                   edgecolor="white", linewidth=1.2, zorder=5)
        ax.annotate(f"{r.candidate_id}  {r.coverage_pct:.1f}%", (r.staffing_cost / 1000, r.coverage_pct),
                    xytext=(8 if r.staffing_cost < 110_000 else 0, 12), textcoords="offset points",
                    ha="left" if r.staffing_cost < 110_000 else "center", fontsize=9,
                    fontweight="bold", color=INK)
        ax.set_title(f"{decision.scenario.name}  /  {decision.scenario.rule.title()}", loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.suptitle("The agent chooses different plans as conditions change", fontsize=17, fontweight="bold", color=INK)
    save(fig, root, "phase2_scenario_frontiers.png")


def architecture_plot(root):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.03, .86, "How the staffing agent makes a decision", color=INK, fontsize=20, weight="bold")
    cards = [
        ("1  Evaluate tradeoffs", "Rescore 100 rosters under the scenario. Identify the cost–coverage frontier."),
        ("2  Apply hard limits", "Check budget, staffing and reserve limits. Recompute the frontier among plans that pass."),
        ("3  Rank and explain", "Apply the selected priority. Show the tradeoff, runner-up and independent simulation check."),
    ]
    for i, (title, detail) in enumerate(cards):
        x = .03 + i * .325
        card = FancyBboxPatch((x, .24), .29, .46, boxstyle="round,pad=.012,rounding_size=.015",
                              facecolor="#E9F2F5", edgecolor="none")
        ax.add_patch(card)
        ax.text(x + .015, .58, title, color=INK, fontsize=14, weight="bold")
        ax.text(x + .015, .50, textwrap.fill(detail, 31), color=INK, fontsize=11, va="top", linespacing=1.5)
        if i < 2:
            ax.annotate("", (x + .324, .46), (x + .296, .46), arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.text(.03, .10, "When every candidate fails, return an escalation with the failed gates.", color=ORANGE, fontsize=12)
    save(fig, root, "phase2_agent_architecture.png")


def priorities_plot(root, choices):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for i, (_, group) in enumerate(choices.groupby("candidate_id", sort=False)):
        row = group.iloc[0]
        policies = " + ".join(group.rule.str.title())
        ax.scatter(row.staffing_cost / 1000, row.coverage_pct, marker=MARKERS[i],
                   color=COLORS[i], edgecolor="white", linewidth=1.2, s=110,
                   label=f"{policies} · {row.candidate_id}")
    ax.set(xlim=(104, 128), ylim=(50, 73), xlabel="14-day planned cost ($k)",
           ylabel="Shifts covered without call-in (%)")
    ax.grid(alpha=.14)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("A change in priorities can change the plan without changing its limits",
                 loc="left", fontsize=13, fontweight="bold", color=INK)
    save(fig, root, "phase2_priority_what_if.png")


def executive_plot(root, agent, decision):
    r = decision.recommendation
    s = decision.scenario
    holdout = 100 * agent.outcomes(s, seed=2042, draws=300)[int(r.name)].mean()
    fig, ax = plt.subplots(figsize=(10, 6.3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.03, .94, "KAISER PERMANENTE  /  SYNTHETIC CASE STUDY", color=BLUE, fontsize=11, weight="bold")
    ax.text(.03, .84, f"Advance {r.candidate_id} to staffing review", color=INK, fontsize=25, weight="bold")
    ax.text(.03, .77, "The balanced policy trades some coverage for room in the 14-day budget.",
            color=INK, fontsize=12)
    for i, (metric, label) in enumerate((
        (f"${r.staffing_cost:,.0f}", "Planned labor cost"),
        (f"{r.coverage_pct:.1f}%", "Selection coverage"),
        (f"{holdout:.1f}%", "Independent simulation"),
    )):
        x = .03 + i * .325
        ax.add_patch(FancyBboxPatch((x, .52), .30, .17, boxstyle="round,pad=.008",
                                    facecolor="#E9F2F5", edgecolor="none"))
        ax.text(x + .013, .605, metric, color=INK, fontsize=20, weight="bold")
        ax.text(x + .013, .552, label, color=BLUE, fontsize=10)
    most = agent._rank(decision.audit, "coverage").iloc[0]
    ax.text(.03, .426, "Operating limits", color=INK, fontsize=12, weight="bold")
    ax.text(.03, .375, f"${s.budget-r.staffing_cost:,.0f} below budget · {int(r.float_rn_shifts)} of {s.max_float_total} float reservations · "
            f"{int(r.overtime_hours)} of {s.overtime_cap} overtime hours", color=INK, fontsize=11)
    ax.text(.03, .293, "Alternative", color=INK, fontsize=12, weight="bold")
    ax.text(.03, .244, f"{most.candidate_id} raises modeled coverage by {most.coverage_pct-r.coverage_pct:.1f} points "
            f"for ${most.staffing_cost-r.staffing_cost:,.0f} more.", color=INK, fontsize=11)
    ax.text(.03, .16, "Before deployment", color=INK, fontsize=12, weight="bold")
    ax.text(.03, .067, "Confirm actual acuity, break relief, qualified float capacity and labor terms.\n"
            "Escalate every predicted shortfall. Coverage measures shifts avoiding unplanned call-ins.",
            color=INK, fontsize=11, linespacing=1.4)
    save(fig, root, "phase2_executive_summary.png")


def run(root):
    root = Path(root)
    agent = DecisionAgent(root)
    decisions = [agent.decide(s) for s in SCENARIOS]
    if any(d.recommendation is None for d in decisions):
        raise RuntimeError("Exhibit scenarios require at least one feasible plan.")
    stress = agent.decide(replace(CURRENT, name="Extreme budget stress", budget=100_000))
    if stress.recommendation is not None:
        raise RuntimeError("The intended no-feasible-plan stress test unexpectedly had a selection.")
    current = decisions[0]
    comparisons, filters = [], []
    for d in decisions:
        audit, r, s = d.audit, d.recommendation, d.scenario
        comparisons.append(asdict(s) | r[["candidate_id", "staffing_cost", "coverage_pct", "day_coverage",
                                         "night_coverage", "float_rn_shifts", "overtime_hours"]].to_dict())
        raw = audit[audit.scenario_frontier]
        filters.append(dict(scenario=s.name, scenario_frontier=len(raw), frontier_rejected=int((~raw.feasible).sum()),
                            all_feasible=int(audit.feasible.sum()), constrained_frontier=len(d.ranking),
                            recovered=int((audit.constrained_frontier & ~audit.scenario_frontier).sum()),
                            **{f"{k}_failures": int((~raw[f"pass_{k}"]).sum()) for k in GATES}))
    comparison, filtering = pd.DataFrame(comparisons), pd.DataFrame(filters)
    choices = agent.what_if(current)
    for name, data in (("scenarios", comparison), ("filter_audit", filtering), ("priority_what_if", choices)):
        data.to_csv(root / "results" / f"phase2_{name}.csv", index=False, float_format="%.8f")
    (root / "FINAL_RECOMMENDATION.txt").write_text(agent.explanation(current), encoding="utf-8")
    with plt.rc_context(plt.rcParamsDefault):
        architecture_plot(root)
        constraint_plot(root, current)
        scenario_plot(root, decisions)
        priorities_plot(root, choices)
        executive_plot(root, agent, current)
    return agent, current, comparison, filtering, choices, stress


if __name__ == "__main__":
    print(run(Path(__file__).resolve().parents[1])[2].to_string(index=False))
