# Staffing dataset and sources

The model uses **100 synthetic candidate plans** for a hypothetical 24-bed California medical-surgical unit with 22 RNs and 28 twelve-hour shifts. No Kaiser employee, patient, payroll, or unit records are present. [Phase 1 provenance and generator specification](../docs/data_provenance.md) describes the original sources, AI generation prompt, seeds and limitations.

| File | Rows or shape | Meaning |
|---|---|---|
| candidate_plans.csv | 100 | Candidate descriptors, cost components, Phase 1 coverage and frontier flags |
| assignments.csv | 2,800 | One row per plan and shift with semicolon-delimited synthetic core RN IDs and reserved float counts |
| nurses.csv | 22 | Synthetic nurse ID, day/night cohort, assumed license and unit competency |
| shifts.csv | 28 | Forecast census, acuity supplement and one-nurse break allowance used in planning |
| scenarios.csv | 2,800 | Phase 1's 100 replications across 28 shifts |
| simulation_inputs.npz | NumPy arrays | Exact candidate × nurse × shift rosters, reserve counts and original simulated inputs |

Phase 2 cross-checks the assignment ledger against the roster arrays, recalculates costs, validates plan IDs and independently compares each constrained frontier with a quadratic oracle. New scenario banks are generated in memory from seed 1042, with a separate seed 2042 and 300 draws for the final recommendation's simulation check. Each bank shares random draws across candidates, preserves day-level census shocks, and changes scenario assumptions in code. Scenario parameters and outcomes are in [phase2_scenarios.csv](../results/phase2_scenarios.csv). The 100 candidate plans and Phase 1 source dataset are retained.

## Phase 2 constraint rationale

| Gate or context | Numeric rule in this case | Evidence and calibration |
|---|---|---|
| Forecast coverage | Core RNs cover ceil(census/5) plus 0–1 forecast acuity RN and one relief RN per shift | [California § 70217](https://www.law.cornell.edu/regulations/california/Cal-Code-Regs-Tit-22-SS-70217) and [CDPH AFL 07-26](https://www.cdph.ca.gov/Programs/CHCQ/LCP/Pages/AFL-07-26.aspx) support the med-surg licensed-nurse floor of 1:5 at all times and staffing based on patient classification. RN-only staffing and a one-RN break allowance are modeling choices. A shift-level check cannot certify the all-times requirement. |
| License, competency, availability | All assigned core RNs must qualify and be available | [AHRQ Nursing and Patient Safety](https://psnet.ahrq.gov/primer/nursing-and-patient-safety) identifies acuity, skill mix and expertise as staffing inputs. Synthetic availability is explicit. Reserved floats are assumed qualified and available. |
| Rest and hours | No adjacent 12-hour slots and four shifts per model week at most. Premium pay above three shifts per nurse/week. | [UNAC/UHCP’s March 2026 Kaiser ratification](https://www.unacuhcp.org/news/kaiser_ratification/) describes stronger staffing protections. The modeled 12-hour rest gap, 48-hour cap and 36-hour premium rule come from the Unit 9 proposal. Verify applicable agreements before operational use. |
| Planned budget | $125,000 current; $116,000 cut; $140,000 surge | [Kaiser and Risant Q3 2026](https://about.kaiserpermanente.org/news/kaiser-permanente-and-risant-health-q3-2026-financial-update) reported a 1.4% consolidated operating margin and emphasized operational efficiency. This supports a spending gate. The base amount is from Unit 9, the cut is $9,000 and the surge adds $15,000 in illustrative spending authority. |
| Float capacity | 2 per shift by proposal; 14 total current; 8 in cut/shortage; 22 in surge; shortage also drops to 1 per shift | The [Kaiser bargaining summary](https://www.unacuhcp.org/news/kaiser_ratification/) and [AHRQ staffing primer](https://psnet.ahrq.gov/primer/nursing-and-patient-safety) motivate reserving finite qualified relief. The 14-reservation test allows an average of one reservation per day and the shortage stress case reduces that to eight over 14 days. Totals are scenario assumptions, with no claim about a Kaiser float pool. |
| Total overtime | 204 hours current/surge/shortage; 168 in budget cut | The base makes up to 17 premium 12-hour shifts eligible and the tighter gate removes three premium shifts. These spending/workload controls supplement the nurse-specific modeled weekly cap. The thresholds are stress-test choices. |

[HCAI hospital utilization](https://hcai.ca.gov/data/healthcare-utilization/hospital-utilization/) provides annual facility utilization and occupancy. Annual facility data do not resolve this unit's shift-level census, acuity or absences, so none were used to fit the simulated inputs. The surge increases central census from 18 to 20 and raises acuity/absence probabilities to 50%/8%. The shortage raises absence probability to 7% and shrinks float capacity. These are plausible perturbations for the study, with no claim that a specific Kaiser unit is experiencing them. No health outcome, union compliance, or dollar savings is established by the simulation.
