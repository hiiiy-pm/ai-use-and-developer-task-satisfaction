# Reported Organizational AI Use and Within-Developer Differences in Task Satisfaction

Yijia Zhang, Yongye Huang, Yiting Guo and Zhining Wang

Code and aggregate results for the within-developer analysis of the 2026 Stack Overflow Developer Survey.

## Run the analysis

This repository contains the analysis code and aggregate results. The original survey is distributed by Stack Exchange. For a full model run, download the [unmodified public CSV](https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/2026/survey_results_public.csv) and save it as `data/survey_results_public.csv`. Preserve the original line endings.

Clone the repository or extract its ZIP file. Open a terminal in the directory containing `code`, `data` and `results`. Use a clean Python 3.12 environment.

```text
python -m pip install -r requirements.txt
python code/reproduce.py
```

The script checks the survey checksum, independently recounts the samples, fits the models and produces the figures and tables. All paths are relative to the extracted package. The analysis runs offline after the dependencies are installed. No TeX installation is needed to generate the table sources.

| Command | Purpose |
| --- | --- |
| `python code/reproduce.py --check-only` | Verify the CSV and inspect the sample counts using only the Python standard library. |
| `python code/reproduce.py --analysis-only` | Refit the statistical models without plotting. |
| `python code/reproduce.py --assets-only` | Generate figures and table sources from the supplied estimates without reading individual responses. |

## Results in the paper

We distinguish the [US employee analysis](https://reissirdas.com/blog/stack-overflow-2026-survey) and [interactive task rates](https://reissirdas.com/stack-overflow-2026#ai-useful-less-satisfied-title) by Reis Sirdas from the paired estimates in this study.

- `contrasts/dashboard_rates.csv` reconstructs the numerator and denominator of the decline rate for each task, overall and under each context filter (42 cells). Within the working sample, select US employees and exclude reported annual pay above USD 2 million. Omit conflicting no-use responses from the task counts. These rules match the public counts as viewed on 19 December 2026. The dashboard supplies aggregates only, so the reconstruction cannot establish the identity of individual records in the original dashboard.
- `contrasts/dashboard_coverage.csv` reports how many observations in each analysis meet the reconstructed filters. The main model includes 1,333 such people among 6,364 respondents. The main eligibility rules are unchanged.
- `contrasts/matched_tasks.csv` pairs implementation with each named reference among people eligible for both. The four counts are mutually exclusive. The paired difference is 100 times the difference between the two discordant counts divided by the number of pairs. Intervals use the standard error of the person-level differences and a two-sided 95% t critical value. The rows marked `any` include people without a recorded context. The 5,619 implementation and debugging pairs therefore differ from the sample for the adjusted model with a fixed debugging reference. The dashboard rows use the reconstructed filters and include a breakdown for this pair by context.
- For each comparison, `marginal_gap_pp` subtracts the rates using their separate denominators. With `n` people in common, an activity with D declines among N respondents can have between max(0, D − (N − n)) and min(n, D) declines in the common sample. Subtract the upper bound for the reference from the lower bound for implementation to obtain the smallest possible difference. Reverse the bounds for the largest. Multiply both differences by 100/n. Columns `possible_min_pp` and `possible_max_pp` express these arithmetic constraints given only the totals and overlap. They are distinct from the sampling intervals `lo_pp` and `hi_pp`.
- `contrasts/us_benchmark.csv` uses study eligibility for all US employees and for everyone else, without the dashboard-specific filters. The `outside_us_employee_benchmark` specification in `contrasts/task_sensitivity.csv` refits the adjusted gap model on the latter group, including US independent workers. These are disjoint subsets of the same survey.

The two reference directories are `results/main` and `results/contrasts`. Each run writes to `output` inside the extracted package and leaves the reference estimates unchanged. Repeating a run replaces the generated files. Small floating-point differences can arise across numerical libraries.

The main outcome is one person's implementation decline indicator minus the fraction of that person's other eligible tasks with a decline. Each person has equal total weight. Optional use is the comparison category. The two primary tests compare expected and evaluated use with optional use. The other analyses are exploratory. Sensitivity analyses in `main/composition_checks.csv` were specified after the primary estimates were known.

| Manuscript item | Selected result files | Interpretation |
| --- | --- | --- |
| Table 2 and Figure 1 | `main/sample_flow.csv`, `main/task_gap.csv`, `contrasts/satisfaction_by_task.csv`, `contrasts/matched_tasks.csv` | The eligibility branches differ. Of 6,734 eligible implementation responses, 1,077 indicate decline, 794 no change and 4,863 improvement. |
| Tables 5–6 | `contrasts/coverage_and_satisfaction.csv`, `main/descriptive_by_context.csv`, `contrasts/paired_responses.csv` | In 6,364 paired records, 919 gaps are positive, 273 negative and 5,172 zero. The 560 implementation-only declines form a subset of the 919. |
| Figures 2–3 and Table 7 | `main/primary_contrasts.csv`, `contrasts/holm.csv`, `contrasts/task_sensitivity.csv`, `contrasts/standardized_components.csv` | Multiply the first two files' coefficients by 100. The primary differences are 5.21 and 5.87 percentage points. Standardized rates are proportions. The ratio of ratios compares the relative changes in the two rates. |
| Table 8 and Figure 4 | `contrasts/contrasts.csv`, `contrasts/reference_changes.csv`, `contrasts/fixed_reference_sample_changes.csv` | Reference changes hold people fixed. Population changes hold the named task fixed. Holm columns identify the family sizes. |
| Table 9 | `main/composition_checks.csv`, `contrasts/task_sensitivity.csv`, `contrasts/reference_sets.csv` | Set membership replaces comparator count. The rating analysis uses 5,880 people with at least one equal-rating comparison. The change uses the same people and covariates. |
| Figure 5 and Tables 10–11 | `contrasts/background_overlap.csv`, `contrasts/score_distribution.csv`, `contrasts/shared_range_estimates.csv`, `main/ipw_context_response.csv`, `main/leave_one_country_out.csv` | Overlap estimates use background adjustment in each two-group comparison. Response weighting concerns only missing organizational context among otherwise eligible records. |
| Tables 12–13 | `contrasts/holm.csv`, `contrasts/contrasts.csv` | Six exploratory contrasts form a separate family. Alternative eligibility definitions change the comparison population. |
| Table 14 and Figure 3c | `contrasts/pattern_estimates.csv`, `contrasts/proportional_benchmark.csv` | See the exploratory comparisons below for samples, models and uncertainty. |
| Tables A.1–A.2 | `main/task_within_person.csv`, `main/main_models.csv`, `main/sensitivity_summary.csv`, `main/skill_concern.csv`, `main/coding_role_contrast.csv`, `main/missing_bounds.csv`, `main/task_gap.csv` | The five-category score runs from −2 to +2. Item-missingness bounds apply to rates for a single task. |
| Table A.3 | `contrasts/eligibility_components.csv`, `contrasts/eligibility_interactions.csv` | Separate fits for two to six versus seven eligible tasks allow all slopes to differ. The pooled interaction instead shares covariate slopes. |

Columns ending in `_pp` and the estimates in `contrasts/contrasts.csv` and `contrasts/fixed_reference_sample_changes.csv` are in percentage points. The paired-response file contains both counts of people and shares of differently rated task pairs, normalized within person. Standardized ratios are dimensionless. In the aggregate results, `harm` denotes a reported decline and `pressure` encodes the expected or evaluated categories. Neither is a direct measure of harm or pressure. Only the additional trend checks impose numerical scores (0, 1, 1, 2, 3). The main models use the five categories separately.

The script generates five vector PDFs in `output/figures` and thirteen editable table fragments (Tables 5–14 and A.1–A.3) plus `estimates.tex` in `output/tables`. To recompile the paper with regenerated assets, place these files next to `main.tex` from the LaTeX source archive and run pdfLaTeX three times. Tables 1–4 describe prior work, sampling, measures and analytical comparisons and are authored in the main source. Use the counts above to check the output before interpreting the models.

## Paired estimates and sensitivity analyses

### What the task denominators change

In `contrasts/matched_tasks.csv`, select `group = all`, `context = any` and `reference = Communication`. Subtracting the two task rates (1,077/6,734 for implementation and 85/2,827 for communication) gives 12.99 percentage points. Among the 2,520 developers eligible for both, 202 reported a decline only for implementation, 32 only for communication, 40 for both and 2,246 for neither. The paired gap is 100 × (202 − 32)/2,520 = 6.75 points (95% CI 5.59 to 7.91). Each separate rate describes the eligible population for that task. Pairing restricts the comparison to their intersection and reveals how many developers reported a decline on just one task. It does not eliminate selection into that intersection.

### Bounded predictions for the two components of the gap

The main model estimates differences in mean gaps. Its linear component models can yield individual predictions outside the unit interval. When all 6,364 developers were assigned the optional-use category for standardization, 753 implementation and 966 other-task predictions fell below zero, allowing a numerical tolerance of 10⁻¹⁰.

We fitted a binary logit model for the implementation decline indicator and a fractional logit model for each developer's share of other eligible tasks with a decline. Both use the original covariates and give each developer equal weight. Three sparse covariate levels had no declines on at least one outcome, leading to separation. For this check we excluded two respondents missing organization size, five missing work setting and one reporting the literal category `None` for `AIDaily`. The last is a valid response. Missing daily-use responses remained eligible. We refitted the linear models on the same 6,356 people to distinguish changes in sample from changes in model.

We assigned each context in turn to every developer, held their other covariates fixed and averaged each model's predictions. We subtracted the other-task mean from the implementation mean, then subtracted the optional-use gap. The table reports differences in percentage points with pointwise 95% intervals.

| Component models | Developers | Expected vs. optional | Evaluated vs. optional |
| --- | ---: | ---: | ---: |
| Linear, full sample | 6,364 | 5.21 [2.54, 7.88] | 5.87 [2.82, 8.93] |
| Linear, restricted sample | 6,356 | 5.18 [2.51, 7.85] | 5.83 [2.78, 8.89] |
| Binary and fractional logit, restricted sample | 6,356 | 5.22 [2.56, 7.89] | 5.96 [2.75, 9.16] |

In `contrasts/link_sensitivity.csv`, `implementation` and `reference` are standardized proportions. The two `outside_` columns count predictions outside [0, 1]. `gap_pp` is the difference within a context and `estimate_pp` is its change from optional use. The optional row compares the gap with itself. With the empirical covariates held fixed, we used the delta method and combined each developer's HC1 influence contributions across both outcomes and contexts before calculating the standard error. The t critical value uses sample size minus model rank. The two sets of restricted estimates are close, and all logit predictions lie within [0, 1].

### Explicit expectations for both workflows

Of the 5,428 eligible implementation and debugging pairs in the five contexts, 5,012 supplied usable answers for both familiar code generation and debugging. For 2,747, both answers indicated current use alone. Another 858 specified a direction for one workflow. The remaining 1,407 selected more or less use for each workflow, with or without a current-use selection. The exclusions for contradictory or inapplicable responses are the same as in Table 14. Current use alone leaves direction unknown.

We refitted the Table 14 model for greater use in these 1,407 respondents. The outcome subtracts the debugging indicator from the familiar-generation indicator. The contrast compares 139 developers with a decline only for implementation in this pair against 1,184 with neither decline. The model retains both other decline patterns, the organizational contexts, the original covariates and the debugging usefulness indicator.

| Responses included | Developers | Adjusted contrast in percentage points [95% CI] |
| --- | ---: | ---: |
| All usable pairs, including current use alone | 5,012 | 0.54 [−3.42, 4.51] |
| Explicit direction for both workflows | 1,407 | −4.87 [−10.82, 1.08] |

The first estimate is in `contrasts/pattern_estimates.csv` (`familiar_more`, `delta`). The second is in `contrasts/workflow_direction.csv` with the selection counts, model rank, HC1 standard error and unadjusted two-sided p value. With two explicit directions, the contrast for less use is exactly the negative of the contrast for more use. The sign changes across samples, both intervals include zero and the restricted interval allows a sizeable negative difference. Selection on willingness to specify a direction limits generalization. Neither estimate establishes equivalence or predicts actual use. The descriptive count of 156 out of 555 refers to all usable pairs with an implementation-only decline.

These sensitivity analyses were exploratory. They leave the primary estimates and the Holm families in Tables 7 and 14 unchanged.

## Interpreting the exploratory comparisons

The two primary organizational contrasts are unchanged. The following analyses examine observable implications of different explanations. They were developed with access to the responses, including the binary avoidance interaction. They do not establish temporal ordering, psychological mediation or policy effects.

- **Figure 3c.** `contrasts/proportional_benchmark.csv` uses the ratio of standardized decline rates on the other tasks between each reported context and optional use. Multiplying the optional-use gap by this ratio minus one gives the increase predicted by a common multiplier. The departure is the fitted increase minus that prediction. HC1 influence contributions for both outcomes and both contexts enter the delta calculation together. All computations precede rounding.
- **Reasons for avoidance.** `contrasts/avoidance_cells.csv` contains unadjusted counts and rates for 6,306 AIAvoid respondents. The reported reason combines losing skills with training AI to replace oneself. Other reasons include privacy, ethics, environment, training difficulties and other answers. The third group explicitly reports no avoidance. The five context main effects in the gap model are retained, with interactions between the reason indicators and membership in either the expected or evaluated group. `skills_vs_other_level` averages the adjusted difference between two groups of avoiders at the observed context distribution. The other three contrasts in that model compare interaction coefficients. `binary` uses everyone else as the comparison for concern. The component estimates use identical design matrices.
- **Checks on the reason comparison.** `same_rating_debug` uses implementation minus debugging/refactoring among people rating usefulness identically and averages over this subset's contexts. `concurrent` adds categorical AI sentiment, trust, job difficulty and overall job satisfaction, including missing categories. Three indicators denote running output locally, comparing it with the codebase and checking tests or security implications, with an additional missing-item flag. The actions do not measure verification time.
- **Expected use.** `contrasts/workflow_flow.csv` and `contrasts/workflow_cells.csv` count linked responses. Start with the 5,428 members of the organizational sample eligible for both implementation and debugging/refactoring. Link them to [AIWork](https://survey.stackoverflow.co/2026/ai/data/ai-work), using generation in a familiar area and debugging, troubleshooting or refactoring. The [item schema](https://github.com/StackExchange/Survey/blob/releases/2026/questions/ai/AIWork.yaml) permits multiple selections despite the single-choice wording. Require current use, more use or less use on both workflows. Exclude a workflow if both opposite expectations, no intention to use, or not part of the workflow is selected. A current-only answer contributes zero for each expectation flag. This does not assert stable use. A missing workflow is excluded.

- **Two definitions of decline confined to implementation.** In `workflow_cells.csv`, `implementation_only` refers to the implementation and debugging pair. For familiar code generation, 555 respondents met this definition and 156 expected greater use. The subgroup already using both workflows contains 439 of the 555, of whom 104 expected greater use for generation. In `workflow_flow.csv`, `impl_only_all_eligible` also requires no decline on any other eligible task. The familiar-code row thus counts the intersection of the 555 and the 560 who reported a decline only for implementation across all their eligible tasks. Among the 398 in this intersection, 111 expected greater use (`code_more_impl_only_all_eligible`). This is a descriptive subset of the same respondents.
- **Workflow outcomes.** Fit separate models for expecting more and less. The outcome `delta` is the generation flag minus the debugging flag. The predictors include the three nonreference paired decline patterns, context indicators, the original covariates and a very-useful debugging flag. The coefficient of interest compares implementation-only decline with neither decline. The other two patterns remain in the model. Sensitivity analyses require equal usefulness ratings, require reported current use on both workflows, or replace familiar code with unfamiliar code. Each restriction starts from the eligible pairs.
- **Table 14.** `contrasts/pattern_estimates.csv` contains all estimates, HC1 standard errors, pointwise t intervals and unadjusted two-sided tests. The `holm_7` column is populated only for the seven reported exploratory comparisons. These are the standardized difference among avoiders, three interaction contrasts, the original binary interaction and the two familiar-code expectation contrasts. Other rows cover component estimates and sensitivity analyses. All outcomes and their input mappings are implemented in `code/patterns.py`.

## Survey variables

- `Employment` and `CodeMain` identify employed or independent respondents who primarily write code.
- `AIUse` distinguishes optional use, team encouragement, approved tools and guidance, expected use and performance evaluation.
- `AIImpact_1` through `AIImpact_7` measure usefulness. The main comparison requires a rating of Useful or Very useful and an observed satisfaction response for implementation and at least one comparator.
- `AISat_1` through `AISat_7` measure satisfaction changes. Both levels of decrease count as a decline. The seven tasks, in order, are design, implementation, review, debugging or refactoring, documentation, architecture exploration and communication.

The [survey questionnaire](https://github.com/StackExchange/Survey/blob/releases/2026/questions/survey.yaml) documents item routing. The literal response `None` is a valid category. See `code/models.py` for the response mappings and covariates.

## Data source

Stack Overflow Developer Survey, Stack Exchange Inc., 2026. The [public response file](https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/2026/survey_results_public.csv) is 122,407,316 bytes. Its SHA-256 digest is `ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c`.

The survey database is licensed under ODbL 1.0 and the individual contents under DbCL 1.0. See [the survey license notice](data/DATA_LICENSE.txt).
