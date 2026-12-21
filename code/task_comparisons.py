import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t


def _holm(values):
    p = np.asarray(values)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def _fit(design, outcomes):
    """Return OLS estimates and HC1 quantities, retaining paired residuals."""
    x = design.to_numpy(dtype=float)
    y = np.asarray(outcomes, dtype=float).reshape(len(x), -1)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int((s > s[0] * max(x.shape) * np.finfo(float).eps).sum())
    left = (vt[:rank].T / s[:rank]) @ u[:, :rank].T
    j = [design.columns.get_loc(c) for c in ("expected", "evaluated")]
    assert np.allclose(left[j] @ x, np.eye(x.shape[1])[j], atol=1e-8)
    beta = left @ y
    df = len(x) - rank
    residuals = (y - x @ beta) * np.sqrt(len(x) / df)
    return beta, left, residuals, df


def _contrasts(design, outcome, label):
    beta, left, e, df = _fit(design, outcome)
    rows = []
    for c in ("expected", "evaluated"):
        j = design.columns.get_loc(c)
        b = beta[j, 0]
        se = np.linalg.norm(left[j] * e[:, 0])
        hw = t.ppf(0.975, df) * se
        rows.append(dict(spec=label, context=c, n=len(e), rank=len(e) - df,
                         n_context=int(design[c].sum()), estimate_pp=100*b, se_pp=100*se,
                         lo_pp=100*(b-hw), hi_pp=100*(b+hw), p=2*t.sf(abs(b/se), df)))
    return rows


def _component_means(frame, x, contexts, out):
    """Compare absolute differences and ratios at a common covariate distribution."""
    y = frame[["harm_impl", "harm_oth"]]
    beta, left, e, df = _fit(x, y)
    design = pd.DataFrame([x.mean()] * len(contexts), index=contexts)
    design[contexts[1:]] = np.vstack([np.zeros(len(contexts)-1), np.eye(len(contexts)-1)])
    means = design.to_numpy() @ beta
    assert np.all((means > 0) & (means < 1))
    impact = (design.to_numpy() @ left)[:, :, None] * e[None, :, :] / means[:, None, :]
    log_gap = impact[:, :, 0] - impact[:, :, 1]
    rows = []
    for i, c in enumerate(contexts):
        impl, other = means[i]
        row = dict(context=c, n=len(x), implementation=impl, reference=other,
                   difference_pp=100*(impl-other))
        if i:
            ratios = means[i]/means[0]
            ratio = ratios[0]/ratios[1]
            se = np.linalg.norm(log_gap[i]-log_gap[0])
            half = t.ppf(0.975, df) * se
            row.update(implementation_ratio=ratios[0], reference_ratio=ratios[1],
                       ratio_of_ratios=ratio, log_se=se, lo=ratio*np.exp(-half),
                       hi=ratio*np.exp(half))
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out / "standardized_components.csv", index=False)
    return result.set_index("context")


def _logit_fit(x, y):
    """Fit a logit mean for a binary outcome or a developer's fraction of declines."""
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        eta = x @ beta
        p = expit(eta)
        score = x.T @ (y - p)
        information = (x.T * (p * (1 - p))) @ x
        if np.max(np.abs(score)) < 1e-8:
            influence = np.linalg.solve(information, x.T * (y - p))
            return beta, influence * np.sqrt(len(x) / (len(x) - x.shape[1]))
        step = np.linalg.solve(information, score)
        loss = np.sum(np.logaddexp(0, eta) - y * eta)
        for _ in range(30):
            trial = x @ (beta + step)
            if np.sum(np.logaddexp(0, trial) - y * trial) <= loss + 1e-10:
                break
            step *= 0.5
        else:
            raise ArithmeticError("Logit step did not reduce the loss")
        beta += step
    raise ArithmeticError("Logit score equations did not converge")


def _link_sensitivity(a, design, contexts, out):
    # These three sparse levels have no declines on at least one outcome.
    keep = a.OrgSize.notna() & a.WorkSetting.notna() & a.AIDaily.fillna("").ne("None")
    subset = design.loc[keep]
    subset = subset.loc[:, subset.nunique().gt(1) | subset.columns.isin(["const"])]
    rows = []
    for model, d in [("linear_full", design), ("linear_subset", subset), ("logit_subset", subset)]:
        x = d.to_numpy(float)
        y = a.loc[d.index, ["harm_impl", "harm_oth"]].to_numpy(float)
        n, k = x.shape
        assert np.linalg.matrix_rank(x) == k
        if model == "logit_subset":
            fits = [_logit_fit(x, response) for response in y.T]
        else:
            beta, left, residual, _ = _fit(d, y)
            fits = [(b, left * e) for b, e in zip(beta.T, residual.T)]
        for context in ("optional", "expected", "evaluated"):
            z = x.copy()
            for name in contexts[1:]:
                z[:, d.columns.get_loc(name)] = float(name == context)
            rates, scores, outside = [], [], []
            for b, influence in fits:
                if model == "logit_subset":
                    pred = expit(z @ b)
                    gradient = (pred * (1 - pred)) @ z / n
                else:
                    pred = z @ b
                    gradient = z.mean(axis=0)
                rates.append(pred.mean())
                scores.append(gradient @ influence)
                outside.append(int(np.sum((pred < -1e-10) | (pred > 1 + 1e-10))))
            # Paired scores retain covariance across tasks and across contexts.
            gap = rates[0] - rates[1]
            score = scores[0] - scores[1]
            if context == "optional":
                baseline, base_score = gap, score
            estimate = 100 * (gap - baseline)
            se = 100 * np.linalg.norm(score - base_score)
            half = t.ppf(.975, n - k) * se
            rows.append(dict(model=model, context=context, n=n, rank=k, implementation=rates[0],
                             reference=rates[1], outside_implementation=outside[0],
                             outside_reference=outside[1], gap_pp=100*gap, estimate_pp=estimate,
                             se_pp=se, lo_pp=estimate-half, hi_pp=estimate+half))
    pd.DataFrame(rows).to_csv(out / "link_sensitivity.csv", index=False)


def _task_pairs(frame, eligibility, score, tasks, contexts, us, main_rows, out):
    # Reconstruct the public dashboard filters separately from study eligibility.
    pay = pd.to_numeric(frame.ConvertedCompYearly, errors="coerce")
    cohort = us & ~pay.gt(2_000_000).to_numpy()
    no_use = frame.AISelect.fillna("").str.contains("I don’t use AI tools", regex=False).to_numpy()
    observed = eligibility & ~no_use[:, None]
    dashboard = []
    pairs = []
    for key in ["any", *contexts]:
        group = cohort.copy()
        if key != "any":
            group &= frame.context.eq(key).to_numpy()
        for j, label in enumerate(tasks):
            use = observed[:, j] & group
            dashboard.append([key, label, int(group.sum()), int(use.sum()),
                              int((score[use, j] < 0).sum())])
    stats = pd.DataFrame(dashboard, columns=["context", "task", "cohort_n", "eligible_n",
                                             "declines"])
    stats.to_csv(out / "dashboard_rates.csv", index=False)
    all_rows = np.ones(len(frame), bool)
    for key, pop in [("all", all_rows), ("us_employees", us), ("remainder", ~us),
                     ("dashboard", cohort & ~no_use)]:
        for j in [0, 2, 3, 4, 5, 6]:
            subset = pop & eligibility[:, 1] & eligibility[:, j]
            labels = ["any"] if key != "dashboard" or j != 3 else ["any", *contexts]
            for context in labels:
                population = pop.copy()
                if context != "any":
                    population &= frame.context.eq(context).to_numpy()
                use = population & subset
                left = score[use, 1] < 0
                right = score[use, j] < 0
                code = 2 * left.astype(int) + right.astype(int)
                neither, other, implementation, both = np.bincount(code, minlength=4)
                n = len(code)
                delta = left.astype(int) - right.astype(int)
                gap = 100 * delta.mean()
                half = t.ppf(.975, n - 1) * 100 * delta.std(ddof=1) / np.sqrt(n)
                assert np.isclose(gap, 100 * (implementation-other) / n)
                assert n == neither + other + implementation + both
                # The overlap size and the two marginal totals bound the paired difference.
                margins = []
                for col in (1, j):
                    observed_task = population & eligibility[:, col]
                    count = int(observed_task.sum())
                    declines = int((score[observed_task, col] < 0).sum())
                    margins.append((count, declines, max(0, declines - (count - n)),
                                    min(n, declines)))
                (n_i, d_i, low_i, high_i), (n_j, d_j, low_j, high_j) = margins
                marginal_gap = 100 * (d_i / n_i - d_j / n_j)
                lower = 100 * (low_i - high_j) / n
                upper = 100 * (high_i - low_j) / n
                assert lower - 1e-10 <= gap <= upper + 1e-10
                pairs.append([key, context, tasks[j], n, implementation, other, both, neither,
                              gap, gap-half, gap+half, n_i, d_i, n_j, d_j, marginal_gap,
                              lower, upper])
    by_pair = pd.DataFrame(pairs, columns=[
        "group", "context", "reference", "n", "implementation_only", "reference_only",
        "both", "neither", "gap_pp", "lo_pp", "hi_pp", "implementation_n",
        "implementation_declines", "reference_n", "reference_declines", "marginal_gap_pp",
        "possible_min_pp", "possible_max_pp"])
    by_pair.to_csv(out / "matched_tasks.csv", index=False)
    main = np.zeros(len(frame), dtype=bool)
    main[main_rows] = True
    scopes = [("working", all_rows, cohort), ("implementation", eligibility[:, 1],
                cohort & ~no_use), ("debugging", eligibility[:, 3], cohort & ~no_use),
              ("both_tasks", eligibility[:, 1] & eligibility[:, 3], cohort & ~no_use),
              ("main", main, cohort & ~no_use)]
    cover = pd.DataFrame([[k, int(m.sum()), int((m & q).sum()), int((m & ~q).sum())]
                          for k, m, q in scopes],
                         columns=["scope", "n", "dashboard_eligible", "remaining"])
    cover.to_csv(out / "dashboard_coverage.csv", index=False)


def compare_tasks(g, out):
    a, p, tasks, oth = (g[k] for k in ("a", "p", "T", "oth"))
    eligible, satisfaction, useful = (g[k] for k in ("U", "S", "UV"))
    ix = p.index.get_indexer(a.index)
    assert (ix >= 0).all()
    x = pd.concat([g["one"], g["ctx"], g["cov"]], axis=1)
    contexts = g["CTX"]
    descriptions = []
    for j, task in enumerate(tasks):
        scores = satisfaction[eligible[:, j], j]
        counts = np.array([(scores == k).sum() for k in range(-2, 3)])
        n = len(scores)
        assert n == counts.sum()
        descriptions.append([task, n, *counts, *(100*np.array(
            [counts[:2].sum(), counts[2], counts[3:].sum()])/n)])
    ratings = pd.DataFrame(descriptions, columns=[
        "task", "n", "greatly_decreased", "somewhat_decreased", "unchanged",
        "somewhat_improved", "greatly_improved", "decreased_pct", "unchanged_pct",
        "improved_pct"])
    ratings.to_csv(out / "satisfaction_by_task.csv", index=False)

    us = (p.Employment.eq("Employed") & p.Country.eq("United States of America")).to_numpy()
    _task_pairs(p, eligible, satisfaction, tasks, contexts, us, ix, out)
    comparisons = []
    for group, mask in [("US employees", us), ("Remaining respondents", ~us)]:
        for j in (1, 3):
            valid = mask & eligible[:, j]
            n = int(valid.sum())
            declines = int((satisfaction[valid, j] < 0).sum())
            comparisons.append([group, tasks[j], int(mask.sum()), n, declines, 100*declines/n])
    benchmark = pd.DataFrame(comparisons, columns=[
        "group", "task", "working_n", "eligible_n", "declines", "decline_pct"])
    for j in (1, 3):
        sub = benchmark.loc[benchmark.task == tasks[j]]
        assert sub.eligible_n.sum() == ratings.n.iloc[j]
        assert sub.declines.sum() == (ratings.greatly_decreased + ratings.somewhat_decreased).iloc[j]
    benchmark.to_csv(out / "us_benchmark.csv", index=False)

    impl = a.harm_impl.to_numpy()
    other = a.harm_oth.to_numpy()
    diff = impl - other
    assert np.allclose(diff, a.D)
    # The two terms are fractions of an individual's eligible comparisons.
    forward = impl * (1-other)
    reverse = (1-impl) * other
    assert np.allclose(forward - reverse, diff)
    signs = []
    for c in ["all", *contexts]:
        mask = np.ones(len(a), bool) if c == "all" else a.context.eq(c).to_numpy()
        signs.append(dict(context=c, n=int(mask.sum()), positive=int(sum(diff[mask] > 0)),
                          negative=int(sum(diff[mask] < 0)), tied=int(sum(diff[mask] == 0)),
                          implementation_alone=int(sum(forward[mask] == 1)),
                          all_declined=int(sum((impl[mask] == 1) & (other[mask] == 1))),
                          none_declined=int(sum((impl[mask] == 0) & (other[mask] == 0))),
                          forward_share=forward[mask].mean(), reverse_share=reverse[mask].mean()))
    counts = pd.DataFrame(signs)
    assert (counts.positive + counts.negative + counts.tied == counts.n).all()
    assert (counts.all_declined + counts.none_declined == counts.tied).all()
    counts.to_csv(out / "paired_responses.csv", index=False)
    levels = _component_means(a, x, contexts, out)
    _link_sensitivity(a, x, contexts, out)
    rows = []
    for label, y in [("main", diff), ("implementation_only_in_pair", forward),
                     ("reference_only_in_pair", reverse)]:
        rows.extend(_contrasts(x, y, label))
    for main, fwd, rev in zip(rows[:2], rows[2:4], rows[4:6], strict=True):
        check = levels.loc[main["context"], "difference_pp"] - levels.loc["optional", "difference_pp"]
        assert np.isclose(main["estimate_pp"], check)
        assert np.isclose(main["estimate_pp"], fwd["estimate_pp"] - rev["estimate_pp"])

    # The task set determines its size, so set indicators replace count indicators.
    ok = eligible[ix][:, oth]
    pattern = ok.astype(int) @ (2**np.arange(len(oth)))
    cells = pd.crosstab(pattern, a.context.to_numpy()).reindex(columns=contexts)
    cells.index.name = "pattern"
    common = cells.index[cells.min(axis=1) > 0]
    shared = np.isin(pattern, common)
    cells["tasks"] = [", ".join(tasks[j] for bit, j in enumerate(oth) if value & (1 << bit))
                      for value in cells.index]
    cells.to_csv(out / "reference_sets.csv")
    set_x = pd.concat([
        x.drop(columns=x.filter(regex="^nO_").columns),
        pd.get_dummies(pd.Series(pattern, index=a.index), prefix="set", drop_first=True, dtype=float)
    ], axis=1)
    rows.extend(_contrasts(set_x, diff, "task_sets"))
    rows.extend(_contrasts(set_x.loc[shared], diff[shared], "shared_sets"))

    matched = ok & (useful[ix][:, oth] == useful[ix, 1, None])
    keep = matched.any(axis=1)
    same_rank = (matched * g["H"][ix][:, oth]).sum(axis=1)[keep] / matched.sum(axis=1)[keep]
    rows.extend(_contrasts(x.loc[keep], diff[keep], "rating_subset"))
    rows.extend(_contrasts(x.loc[keep], impl[keep] - same_rank, "rating_matched"))
    rows.extend(_contrasts(x.loc[keep], other[keep] - same_rank, "rating_change"))
    tools = a.AISelect.fillna("")
    coding = tools.str.contains("AI coding assistants or coding agents", regex=False)
    consistent = ~tools.str.contains("I don’t use AI tools", regex=False)
    solo = a.OrgSize.fillna("").str.startswith("Just me")
    staff = a.Employment.eq("Employed") & a.OrgSize.fillna("").str.endswith("employees")
    for name, mask in [("exclude_solo", ~solo), ("coding_tools", coding),
                       ("consistent_tool_use", consistent),
                       ("employees_with_coding_tools", staff & coding & consistent),
                       ("exclude_under_18", ~a.Age.eq("Under 18 years old")),
                       ("all_seven", ok.all(axis=1))]:
        rows.extend(_contrasts(x.loc[mask], diff[mask], name))
    outside = ~us[ix]
    rows.extend(_contrasts(x.loc[outside], diff[outside], "outside_us_employee_benchmark"))
    gender = pd.get_dummies(a.Gender.fillna("Missing"), prefix="gender",
                            drop_first=True, dtype=float)
    rows.extend(_contrasts(pd.concat([x, gender], axis=1), diff, "gender_adjustment"))
    # Comparing disjoint subsets allows covariate slopes to vary by eligibility.
    components = []
    for name, mask in [("partial", ~ok.all(axis=1)), ("complete", ok.all(axis=1))]:
        for measure, outcome in [("implementation", impl), ("reference", other),
                                 ("gap", diff)]:
            parts = _contrasts(x.loc[mask], outcome[mask], name)
            for row in parts:
                row.update(outcome=measure)
                components.append(row)
    groups = pd.DataFrame(components)
    wide = groups.pivot(index=["spec", "context"], columns="outcome", values="estimate_pp")
    assert np.allclose(wide.implementation - wide.reference, wide.gap)
    changes = []
    for (c, measure), d in groups.groupby(["context", "outcome"]):
        d = d.set_index("spec")
        est = d.loc["complete", "estimate_pp"] - d.loc["partial", "estimate_pp"]
        se = np.linalg.norm(d.se_pp.to_numpy())
        hw = norm.ppf(.975) * se
        changes.append(dict(spec="complete_minus_partial", context=c, outcome=measure,
                            n=int(d.n.sum()), n_context=int(d.n_context.sum()),
                            estimate_pp=est, se_pp=se, lo_pp=est-hw, hi_pp=est+hw,
                            p=2*norm.sf(abs(est/se))))
    pd.concat([groups, pd.DataFrame(changes)], ignore_index=True).to_csv(
        out / "eligibility_components.csv", index=False)
    checks = pd.DataFrame(rows)
    checks.to_csv(out / "task_sensitivity.csv", index=False)

    shifts = []
    nested = pd.read_csv(out / "fixed_reference_sample_changes.csv").set_index(["task", "context"])
    for j in oth:
        m = eligible[ix, j]
        y = other[m] - g["H"][ix[m], j]
        for r in _contrasts(x.loc[m], y, tasks[j]):
            shifts.append(dict(family="reference", task=tasks[j], context=r["context"],
                               n=r["n"], estimate_pp=r["estimate_pp"], lo_pp=r["lo_pp"],
                               hi_pp=r["hi_pp"], p=r["p"]))
            row = nested.loc[(tasks[j], r["context"])]
            se = row.se
            shifts.append(dict(family="population", task=tasks[j], context=r["context"],
                               n=r["n"], estimate_pp=row.estimate, lo_pp=row.lo,
                               hi_pp=row.hi, p=2*norm.sf(abs(row.estimate/se))))
    comparisons = pd.DataFrame(shifts)
    comparisons["holm_12"] = comparisons.groupby("family").p.transform(_holm)
    comparisons["holm_6"] = comparisons.groupby(["family", "context"]).p.transform(_holm)
    comparisons["holm_24"] = _holm(comparisons.p)
    comparisons.to_csv(out / "reference_changes.csv", index=False)
