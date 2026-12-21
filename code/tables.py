import pandas as pd

LAYOUT = {
    "14": (
        r"""\begin{table}[!htbp]\centering\small
\caption{Exploratory comparisons of avoidance reasons and next-year expectations. Estimates are percentage points with pointwise 95\% intervals.}
\label{tab:patterns}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}
\toprule Quantity & Comparison & Estimate [95\% CI] & $p$ & Holm $p$\\\midrule
""",
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright
Concern combines losing skills with training AI to replace oneself. Other denotes other stated reasons for avoidance. None denotes no avoidance. Interactions compare the increment under expected or evaluated use across groups. Workflow rows compare implementation-only decline with neither task declining. Holm adjustment covers all seven rows.
\end{table}
""",
    ),

    "A3": (
        r"""\begin{table}[!htbp]\centering\small
\caption{How the two components of the gap vary with eligibility. Each estimate compares the reported context with optional use in percentage points [95\% CI].}
\label{tab:strata}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}
\toprule Context & Eligible tasks & Implementation & Other tasks & Gap\\\midrule
""",
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright Separate fits allow adjustment coefficients to vary between respondents eligible on two to six tasks ($n=@partial@$) and those eligible on seven ($n=@complete@$). Change subtracts the former contrast from the latter using unrounded values. Intervals are pointwise.
\end{table}
""",
    ),
    "5": (
        r"""\begin{table}[!htbp]\centering\small\caption{Task eligibility by reported organizational context. The final column uses the main analysis sample as its denominator.}\label{tab:coverage}\begin{tabular}{@{}lrrrr@{}}\toprule Context & Context $n$ & Implementation & Main $n$ & All seven\\\midrule
""",
        r"""\bottomrule\end{tabular}\end{table}""",
    ),
    "6": (
        r"""\begin{table}[!htbp]\centering\small
\caption{Observed declines and direction of the within-person comparison by context.}
\label{tab:context}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Context & $n$ & Implementation & Other tasks & $D>0$ & $D=0$ & $D<0$\\
\midrule
""",
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright The two task columns show the percentage reporting decline for implementation and the mean of each person's percentage for other eligible tasks. The last three columns count people. A tie includes both universal decline and no decline among eligible tasks.
\end{table}
""",
    ),
    "7": (
        r"""\begin{table}[!htbp]\centering\small
\caption{Adjusted gaps on the absolute and relative scales. Both contrasts use optional use as the reference.}
\label{tab:primary}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule Context & Gap (pp) & Difference (pp) [95\% CI] & Holm $p$ & Ratio of ratios [95\% CI]\\\midrule
""",
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright pp denotes percentage points. Holm adjustment applies to the two primary differences. Intervals are pointwise. The exploratory ratio compares the two task components' relative changes across contexts. The direct evaluated minus expected difference was @contrast@ pp.
\end{table}""",
    ),
    "8": (
        r"""\begin{table}[!htbp]\centering\small
\caption{Separating a change in reference task from a change in respondent eligibility. Entries are adjusted differences from optional use in percentage points.}
\label{tab:switch}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule Task & Context & Pair $n$ & Personal mean & Fixed task & Fixed, all seven\\\midrule
""",
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright Personal mean and fixed task use the same respondents within each row. The last column retains the named task as reference and uses @complete@ respondents eligible on all seven tasks in every row.
\end{table}
""",
    ),
    "9": (
        r"""\begin{table}[!htbp]\centering\small
\caption{Sensitivity to the reference set, usefulness level and study population. Estimates compare each context with optional use in percentage points [95\% CI].}
\label{tab:composition}
\begin{tabularx}{\linewidth}{@{}Xrll@{}}
\toprule Specification & $n$ & Expected use & Evaluated use\\\midrule
""",
        r"""\bottomrule\end{tabularx}
\par\smallskip\footnotesize\raggedright Shared sets occur in all five contexts. The two rows for matched ratings hold people and covariates fixed. The restricted employee sample requires a reported employee count category, selection of coding tools and no conflicting response. Intervals are pointwise.
\end{table}""",
    ),
    "10": (
        r"""\begin{table}[!htbp]\centering\small\caption{Exploratory two-context background-adjusted comparisons (percentage points, pointwise intervals).}\label{tab:shared}\begin{tabularx}{\linewidth}{@{}lXX@{}}\toprule Context & Full pair & Shared score range\\\midrule
""",
        r"""\bottomrule\end{tabularx}\end{table}""",
    ),
    "11": (
        r"""\begin{table}[!htbp]\centering\small\caption{Adjustment, response weighting and geographic influence on differences from optional use (percentage points).}\label{tab:weighting}\begin{tabularx}{\linewidth}{@{}Xll@{}}\toprule Specification & Expected use & Evaluated use\\\midrule """,
        r"""\bottomrule\end{tabularx}\par\smallskip\footnotesize\raggedright Brackets are 95\% intervals. The final row gives the range of estimates across 15 country omissions. IPW intervals condition on fitted response weights. \end{table}
""",
    ),
    "12": (
        r"""\begin{table}[!htbp]\centering\small\caption{Additional exploratory direct contrasts (percentage points).}\label{tab:exploratory}\begin{tabularx}{\linewidth}{@{}Xlll@{}}\toprule Contrast & Estimate & 95\% CI & Holm $p$\\\midrule """,
        r"""\bottomrule\end{tabularx}\par\smallskip\footnotesize\raggedright Six additional contrasts form a separate family. The two primary tests are unchanged.\end{table}""",
    ),
    "13": (
        r"""\begin{table}[!htbp]\centering\small\caption{Differences from optional use by eligibility and adjustment (percentage points with pointwise 95\% intervals).}\label{tab:elig}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule Eligibility & Adjustment & $n$ & Expected & Evaluated\\\midrule """,
        r"""\bottomrule\end{tabular*}
\par\smallskip\footnotesize\raggedright Useful requires one of the two favorable usefulness responses. Rated allows any scored usefulness response. Satisfaction requires only the satisfaction item. Expanded models add measures of AI use, usefulness and task coverage.
\end{table}""",
    ),
    "A1": (
        r"""\begin{table}[!htbp]\centering\normalsize\caption{Supplementary estimates and diagnostics.}\label{tab:diagnostics}\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X@{}}\toprule Analysis & Result & Comparison and interpretation\\\midrule """,
        r"""\bottomrule\end{tabularx}\par\smallskip pp denotes percentage points. BH denotes Benjamini--Hochberg adjustment. Brackets indicate 95\% intervals unless stated otherwise. These results do not redefine the two primary context contrasts.\end{table}
""",
    ),
    "A2": (
        r"""\begin{table}[!htbp]\centering\normalsize\caption{Bounds for missing satisfaction ratings.}\label{tab:bounds}\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X@{}}\toprule Analysis & Bounds & Scope\\\midrule """,
        r"""\bottomrule\end{tabularx}\par\smallskip Bounds reflect missing answers only.\end{table}""",
    ),
}


def make_tables(results, tabdir):
    fixed = results / "main"
    r = results / "contrasts"
    d = pd.read_csv(r / "contrasts.csv")
    coverage = pd.read_csv(r / "coverage_and_satisfaction.csv").query("task=='Implementation'")
    omissions = pd.read_csv(fixed / "leave_one_country_out.csv")
    regional = pd.read_csv(r / "geography.csv").set_index("context")

    def omitted_range(context):
        values = 100 * omissions[context]
        assert len(values.dropna()) == 15
        return f"{values.min():.2f} to {values.max():.2f}"

    task = pd.read_csv(fixed / "task_gap.csv").set_index("task")
    holm = pd.read_csv(r / "holm.csv")
    eligibility = pd.read_csv(r / "eligibility_interactions.csv").set_index(["analysis", "context"])
    employed = (
        pd.read_csv(fixed / "robustness.csv").query("check=='Employees only'").set_index("context")
    )
    tasks = [
        "Design",
        "Review",
        "Debugging/refactoring",
        "Documentation",
        "Architecture exploration",
        "Communication",
    ]

    primary = d[d.test.eq("D")].set_index("context")
    base = holm[holm.family.eq("primary")]
    direct = holm[holm.family.eq("exploratory")].iloc[4]
    severe = d[d.test.eq("greatly decreased")].set_index("context")
    macros = {
        "CDirect": f"{100 * direct.coef:.2f}",
        "CDirectP": f"{direct.p:.3f}",
        "COnlyEvaluatedLow": f"{eligibility.loc[('only_all7', 'evaluated'), 'lo_pp']:.2f}",
        "COnlyEvaluatedHigh": f"{eligibility.loc[('only_all7', 'evaluated'), 'hi_pp']:.2f}",
    }
    for context in ("expected", "evaluated"):
        name = context.title()
        macros["CLoo" + name] = omitted_range(context)
        geo = 100 * regional.loc[context]
        macros["CGeo" + name] = (
            f"${geo.direct_US_minus_other:.2f}$ [${geo.lo:.2f}$, ${geo.hi:.2f}$]"
        )
        macros["CPrimary" + name] = f"{primary.loc[context, 'estimate']:.2f}"
        for endpoint, column in [("Low", "lo"), ("High", "hi")]:
            macros["CPrimary" + name + endpoint] = f"{primary.loc[context, column]:.2f}"
        macros["CEmployed" + name] = f"{100 * employed.loc[context, 'coef']:.2f}"
        estimate = severe.loc[context]
        macros["CSevere" + name] = f"{estimate.estimate:.2f} [{estimate.lo:.2f}, {estimate.hi:.2f}]"
        for analysis, prefix in [
            ("all7", "CAllSeven"),
            ("count", "CCount"),
            ("only_all7", "COnly"),
            ("exclude_all7", "CExclude"),
        ]:
            row = eligibility.loc[(analysis, context)]
            macros[prefix + name] = f"{row.estimate_pp:.2f}"
            if analysis in ("all7", "count"):
                decimals = 4 if analysis == "all7" else 3
                macros[prefix + name + "P"] = f"{row.p:.{decimals}f}"
            if analysis == "all7":
                macros[prefix + name + "Low"] = f"{row.lo_pp:.2f}"
                macros[prefix + name + "High"] = f"{row.hi_pp:.2f}"
    sat = pd.read_csv(r / "satisfaction_by_task.csv").set_index("task").loc["Implementation"]
    paired = pd.read_csv(r / "paired_responses.csv").set_index("context").loc["all"]
    checks = pd.read_csv(r / "task_sensitivity.csv").set_index(["spec", "context"])
    changes = pd.read_csv(r / "reference_changes.csv")
    macros.update({
        "ImplTotal": f"{int(sat.n):,}",
        "ImplLower": f"{int(sat.greatly_decreased + sat.somewhat_decreased):,}",
        "ImplHigher": f"{int(sat.greatly_improved + sat.somewhat_improved):,}",
        "ImplSame": f"{int(sat.unchanged):,}",
        "HigherRate": rf"{sat.improved_pct:.2f}\%",
        "LowerRate": rf"{sat.decreased_pct:.2f}\%",
        "ImplAlone": str(int(paired.implementation_alone)),
        "AloneRate": rf"{100*paired.implementation_alone/paired.n:.2f}\%",
        "ReferenceMin": f"{changes.query('family == \"reference\"').holm_12.min():.3f}",
        "PopulationMin": f"{changes.query('family == \"population\"').holm_12.min():.3f}",
        "OverallMin": f"{changes.holm_24.min():.3f}",
    })
    for key, tag in [("task_sets", "Sets"), ("rating_matched", "Matched"),
                     ("implementation_only_in_pair", "Forward"),
                     ("reference_only_in_pair", "Reverse")]:
        for c in ("expected", "evaluated"):
            macros[tag + c.title()] = f"{checks.loc[(key, c), 'estimate_pp']:.2f}"
    evidence = pd.read_csv(r / "pattern_estimates.csv")
    active = evidence.query("model == 'avoidance' and outcome == 'gap' and contrast == 'skills_vs_other_level'").iloc[0]
    intentions = pd.read_csv(r / "workflow_cells.csv")
    flow = pd.read_csv(r / "workflow_flow.csv").set_index("area").loc["familiar"]
    strict_n = int(flow.impl_only_all_eligible)
    strict_more = int(flow.code_more_impl_only_all_eligible)
    linked = intentions.query("model == 'familiar' and group == 'implementation_only'").iloc[0]
    macros.update({"ConcernGap": f"{active.estimate_pp:.2f}", "ConcernLo": f"{active.lo_pp:.2f}",
                   "ConcernHi": f"{active.hi_pp:.2f}", "ConcernHolm": f"{active.holm_7:.4f}",
                   "WorkflowN": str(int(linked.n)), "WorkflowMore": str(int(linked.code_more)),
                   "WorkflowLess": str(int(linked.code_less)),
                   "WorkflowPct": f"{100*linked.code_more/linked.n:.1f}",
                   "WorkflowStrictN": str(strict_n), "WorkflowStrictMore": str(strict_more),
                   "WorkflowStrictPct": f"{100*strict_more/strict_n:.1f}"})
    comm = pd.read_csv(r / "matched_tasks.csv").query(
        "group == 'all' and context == 'any' and reference == 'Communication'"
    ).iloc[0]
    link = pd.read_csv(r / "link_sensitivity.csv").query("model == 'logit_subset'").set_index("context")
    direction = pd.read_csv(r / "workflow_direction.csv").iloc[0]
    macros.update({
        "CommMarginal": f"{comm.marginal_gap_pp:.2f}",
        "CommPaired": f"{comm.gap_pp:.2f}",
        "CommN": f"{int(comm.n):,}",
        "LinkN": f"{int(link.loc['expected', 'n']):,}",
        "LinkExpected": f"{link.loc['expected', 'estimate_pp']:.2f}",
        "LinkEvaluated": f"{link.loc['evaluated', 'estimate_pp']:.2f}",
        "CurrentOnly": f"{int(direction.current_only_both):,}",
        "DirectionN": f"{int(direction.n):,}",
        "DirectionDelta": f"{direction.estimate_pp:.2f}",
        "DirectionLo": f"{direction.lo_pp:.2f}",
        "DirectionHi": f"{direction.hi_pp:.2f}",
    })
    (tabdir / "estimates.tex").write_text(
        "".join("\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in macros.items()),
        encoding="utf8",
    )

    def table(number, rows, **notes):
        head, foot = LAYOUT[number]
        for key, value in notes.items():
            foot = foot.replace("@" + key + "@", value)
        end = r" \\" if number in ("6", "9") else r"\\"
        body = "\n".join(" & ".join(map(str, row)) + end for row in rows)
        (tabdir / f"Table_{number}.tex").write_text(head + body + foot, encoding="utf8")

    patterns = pd.read_csv(r / "pattern_estimates.csv")
    levels = patterns.query("model == 'avoidance' and outcome == 'gap'").set_index("contrast")
    rows = []

    def pattern_row(name, label, item):
        rows.append([name, label, f"{item.estimate_pp:.2f} [{item.lo_pp:.2f}, {item.hi_pp:.2f}]",
                     f"{item.p:.4f}", f"{item.holm_7:.4f}"])

    pattern_row("Mean gap", "Concern vs other", levels.loc["skills_vs_other_level"])
    for key, label in [("skills_vs_other", "Concern vs other"),
                       ("skills_vs_none", "Concern vs none"), ("other_vs_none", "Other vs none")]:
        pattern_row("Interaction", label, levels.loc[key])
    pattern_row("Interaction", "Concern vs all remaining", patterns.query("model == 'binary'").iloc[0])
    for direction in ("more", "less"):
        model = "familiar_" + direction
        item = patterns[(patterns.model == model) & (patterns.outcome == "delta")].iloc[0]
        pattern_row("Expect " + direction, "Generation minus debugging", item)
    table("14", rows)

    def interval(row):
        return f"{100 * row.coef:.2f} [{100 * row.lo95:.2f}, {100 * row.hi95:.2f}]"

    def points(row):
        return f"{row.estimate:.2f} [{row.lo:.2f}, {row.hi:.2f}]"

    contexts = ("expected", "evaluated")
    names = ["Optional", "Team encouragement", "Approved tools", "Expected", "Evaluated"]
    rows = []
    for name, x in zip(names, coverage.itertuples(), strict=True):
        rows.append(
            [
                name,
                f"{x.context_n:,}",
                rf"{x.qualified:,} ({100 * x.qualified / x.context_n:.1f}\%)",
                f"{x.main_qualified:,}",
                rf"{x.all7_main:,} ({100 * x.all7_main / x.main_qualified:.1f}\%)",
            ]
        )
    table("5", rows)

    desc = pd.read_csv(fixed / "descriptive_by_context.csv").set_index("context")
    signs = pd.read_csv(r / "paired_responses.csv").set_index("context")
    levels = pd.read_csv(r / "standardized_components.csv").set_index("context")
    checks = pd.read_csv(r / "task_sensitivity.csv").set_index(["spec", "context"])
    rows = []
    for label, key in zip(names, desc.index, strict=True):
        x, z = desc.loc[key], signs.loc[key]
        assert z.n == x.n
        rows.append([label, f"{int(x.n):,}", rf"{100*x.impl_harm:.2f}\%",
                     rf"{100*x.other_harm:.2f}\%", f"{int(z.positive):,}",
                     f"{int(z.tied):,}", f"{int(z.negative):,}"])
    table("6", rows)

    rows = [["Optional", f"{levels.loc['optional', 'difference_pp']:.2f}", "---", "---", "---"]]
    for i, c in enumerate(contexts):
        x, l = primary.loc[c], levels.loc[c]
        rows.append([c.title(), f"{l.difference_pp:.2f}", points(x),
                     f"{base.iloc[i].holm:.5f}", f"{l.ratio_of_ratios:.2f} [{l.lo:.2f}, {l.hi:.2f}]"])
    table("7", rows, contrast=f"{100*direct.coef:.2f} [{100*direct.lo:.2f}, {100*direct.hi:.2f}]")

    frame = d.set_index(["test", "context"])
    rows = []
    for name in tasks:
        for c in contexts:
            fits = [frame.loc[(name + " " + tag, c)] for tag in ("variable", "fixed", "fixed_all7")]
            assert fits[0].n == fits[1].n
            rows.append([name, c.title(), f"{int(fits[0].n):,}", *(f"{fit.estimate:.2f}" for fit in fits)])
    table("8", rows, complete=f"{int(fits[-1].n):,}")

    composition = pd.read_csv(fixed / "composition_checks.csv").set_index(["check", "context"])
    rows = []
    for label, key in [
        ("Original task average", "main"),
        ("Indicators for task sets", "task_sets"),
        ("Shared sets only", "shared_sets"),
        ("Matched sample, original mean", "rating_subset"),
        ("Matched sample, equal ratings", "rating_matched"),
        ("At least three reference tasks", "at_least_3_comparators"),
        ("At least five reference tasks", "at_least_5_comparators"),
        ("All seven tasks eligible", "all_seven"),
        ("Exclude one-person businesses", "exclude_solo"),
        ("Coding assistants or agents", "coding_tools"),
        ("Restricted employee sample", "employees_with_coding_tools"),
    ]:
        if key.startswith("at_least"):
            pair = composition.loc[key]
            values = [interval(pair.loc[c]) for c in contexts]
        else:
            pair = checks.loc[key]
            values = [f"{v.estimate_pp:.2f} [{v.lo_pp:.2f}, {v.hi_pp:.2f}]"
                      for v in (pair.loc[c] for c in contexts)]
        assert pair.loc["expected", "n"] == pair.loc["evaluated", "n"]
        rows.append([label, f"{int(pair.loc['expected', 'n']):,}", *values])
    table("9", rows)

    ranges = pd.read_csv(r / "shared_range_estimates.csv").set_index(["comparison", "scope"])

    def shared(c, scope):
        x = ranges.loc[(c, scope)]
        return f"{x.estimate_pp:.2f} [{x.lo_pp:.2f}, {x.hi_pp:.2f}], $n={int(x.n):,}$"

    table("10", [[c.title(), shared(c, "full"), shared(c, "shared")] for c in contexts])

    models = pd.read_csv(fixed / "main_models.csv")
    d_models = models.query("outcome=='D'")
    unadjusted = d_models[d_models.lo95.isna()].set_index("context")
    adjusted = d_models[d_models.lo95.notna()].set_index("context")
    ipw = pd.read_csv(fixed / "ipw_context_response.csv", index_col=0)
    table(
        "11",
        [
            ["Unadjusted", *(f"{100 * unadjusted.loc[c, 'coef']:.2f}" for c in contexts)],
            ["Fully adjusted", *(interval(adjusted.loc[c]) for c in contexts)],
            ["Context-response IPW", *(interval(ipw.loc[c]) for c in contexts)],
            ["Leave-one-country-out range", *(omitted_range(c) for c in contexts)],
        ],
    )

    names = [
        "Expected $-$ tools",
        "Evaluated $-$ tools",
        "Expected $-$ encouragement",
        "Evaluated $-$ encouragement",
        "Evaluated $-$ expected",
        "Mean expected/evaluated $-$ mean tools/encouragement",
    ]
    rows = []
    for name, x in zip(names, holm[holm.family == "exploratory"].itertuples(), strict=True):
        p = r"$<0.0001$" if x.holm < 0.0001 else f"{x.holm:.4f}"
        rows.append([name, f"{100 * x.coef:.2f}", f"[{100 * x.lo:.2f}, {100 * x.hi:.2f}]", p])
    table("12", rows)

    rows = []
    for scope in ("useful", "rated", "satisfaction"):
        for spec in ("background", "expanded"):
            pair = frame.loc[scope + " " + spec]
            estimates = [points(pair.loc[c]) for c in contexts]
            if scope == "useful" and spec == "expanded":
                for i, c in enumerate(contexts):
                    x = pair.loc[c]
                    assert abs(x.estimate - primary.loc[c, "estimate"]) < 1e-8
                    estimates[i] = r"\CPrimary" + c.title() + "{}" + f" [{x.lo:.2f}, {x.hi:.2f}]"
            rows.append([scope.capitalize(), spec.capitalize(), f"{int(pair.iloc[0].n):,}", *estimates])
    table("13", rows)

    def cluster_interval(c):
        x = adjusted.loc[c]
        lo = 100 * (x.coef - 1.96 * x.se_country_cluster)
        hi = 100 * (x.coef + 1.96 * x.se_country_cluster)
        return f"[{lo:.2f}, {hi:.2f}]"

    fe = pd.read_csv(fixed / "task_within_person.csv", index_col=0).drop(index="very_useful")
    ordinal = models[(models.outcome == "Dsat") & models.lo95.notna()].set_index("context")
    skill = pd.read_csv(fixed / "skill_concern.csv", index_col=0).loc["skill_x_pressure"]
    robustness = pd.read_csv(fixed / "sensitivity_summary.csv", index_col=0).value
    boundary = pd.read_csv(fixed / "coding_role_contrast.csv", index_col=0).value
    boundary_p = "<0.001" if boundary.p < 0.001 else f"={boundary.p:.4f}"
    task_diff = 100 * fe.coef_vs_implementation
    assert fe.q_BH.max() < 1e-80
    from sample_counts import TASK_FE_PEOPLE, TASK_FE_RECORDS

    table(
        "A1",
        [
            [
                "Person fixed-effects task contrasts",
                f"$n={TASK_FE_PEOPLE:,}$; {TASK_FE_RECORDS:,} task responses; ${task_diff.min():.2f}$ to ${task_diff.max():.2f}$ pp; BH "
                + r"$p<10^{-80}$",
                "Other six tasks versus implementation; eligible responses",
            ],
            [
                "Five-category satisfaction contrast",
                f"Expected: ${ordinal.loc['expected', 'coef']:.3f}$ ($p={ordinal.loc['expected', 'p']:.4f}$); "
                f"evaluated: ${ordinal.loc['evaluated', 'coef']:.3f}$ ($p={ordinal.loc['evaluated', 'p']:.5f}$)",
                "Units of the five-category score",
            ],
            [
                "Country-cluster intervals",
                f"Expected: {cluster_interval('expected')} pp; evaluated: {cluster_interval('evaluated')} pp",
                r"Normal-approximation 95\% intervals. Country clusters, organization identifiers unavailable",
            ],
            [
                "Omitted-variable robustness values",
                rf"Point estimate: {100 * robustness.RV_q1:.2f}\%; significance threshold: {100 * robustness.RV_q1_alpha05:.2f}\%",
                r"Evaluated versus optional use. Conventional OLS diagnostic for the point estimate and the 5\% test",
            ],
            [
                "Skill-concern interaction",
                f"{100 * skill.coef:.2f} pp [{100 * skill.lo95:.2f}, {100 * skill.hi95:.2f}], unadjusted $p={skill.p:.4f}$",
                r"Binary grouping of 6,306 respondents. See Table~\ref{tab:patterns} for the adjusted $p$ value",
            ],
            [
                "Coding-role boundary contrast",
                f"{100 * boundary.primary_minus_other:.2f} pp; $p{boundary_p}$; $n={int(boundary.n):,}$",
                "Adjusted primary-coder minus other-group contrast without a context requirement",
            ],
        ],
    )

    bounds = pd.read_csv(fixed / "missing_bounds.csv", index_col=0)

    def bound(c):
        x = bounds.loc[c]
        return f"[{100 * x.diff_vs_optional_lower:.2f}, {100 * x.diff_vs_optional_upper:.2f}]"

    impl = task.loc["Implementation"]
    others = task.drop(index="Implementation").bound_upper.max()
    table(
        "A2",
        [
            [
                "Implementation decline by context",
                f"Expected $-$ optional: {bound('expected')} pp; evaluated $-$ optional: {bound('evaluated')} pp",
                "Applies only to missing satisfaction responses for implementation",
            ],
            [
                "Within-task worst-case proportions",
                rf"Implementation: [{100 * impl.bound_lower:.1f}, {100 * impl.bound_upper:.1f}]\%; maximum upper bound for other tasks: {100 * others:.1f}\%",
                "Each task has its own denominator among useful ratings",
            ],
        ],
    )

    components = pd.read_csv(r / "eligibility_components.csv")
    split = components.set_index(["spec", "context", "outcome"]).sort_index()
    rows = []
    for c in ("expected", "evaluated"):
        for spec, label in [("partial", "2--6"), ("complete", "7"),
                            ("complete_minus_partial", "Change")]:
            row = [c.capitalize(), label]
            for term in ("implementation", "reference", "gap"):
                item = split.loc[spec, c, term]
                row.append(f"{item.estimate_pp:.2f} [{item.lo_pp:.2f}, {item.hi_pp:.2f}]")
            rows.append(row)
    sizes = components.groupby("spec").n.first()
    table("A3", rows, partial=f"{sizes['partial']:,}", complete=f"{sizes['complete']:,}")
