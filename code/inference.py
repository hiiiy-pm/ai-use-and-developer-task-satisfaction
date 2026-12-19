"""Compute geographic, task and eligibility contrasts, overlap statistics and Holm adjustments."""

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import LogisticRegression


def estimate_inference(g, main, out):
    a = g["a"]
    X = pd.concat([g["one"], g["ctx"], g["cov"]], axis=1)
    us = a.Country.eq("United States of America")
    assert us.sum() == 1491
    geo = []
    for ix in [us, (~us) & a.Country.notna()]:
        design = X.loc[ix]
        keep = ["const", *g["CTX"][1:]]
        for col in design.columns.difference(keep, sort=False):
            if np.linalg.matrix_rank(design[keep + [col]]) > len(keep):
                keep.append(col)
        b, se, _, df, _ = g["ols"](a.D[ix], design[keep])
        geo.append((pd.Series(b, index=keep), pd.Series(se, index=keep), df))
    rows = []
    for c in ["expected", "evaluated"]:
        diff = geo[0][0][c] - geo[1][0][c]
        se = np.hypot(geo[0][1][c], geo[1][1][c])
        rows.append(
            [
                c,
                us.sum(),
                sum(~us & a.Country.notna()),
                a.Country.isna().sum(),
                diff,
                diff - 1.96 * se,
                diff + 1.96 * se,
            ]
        )
    pd.DataFrame(
        rows,
        columns=[
            "context",
            "US",
            "other_known",
            "missing_excluded",
            "direct_US_minus_other",
            "lo",
            "hi",
        ],
    ).to_csv(out / "geography.csv", index=False)
    x = X.to_numpy()
    b, se, _, df, e = g["ols"](a.D, x)
    bread = np.linalg.pinv(x.T @ x)
    score = x * e[:, None]
    v = bread @ (score.T @ score) @ bread * len(x) / df
    labels = ["expected", "evaluated", "team_encouraged", "approved_guidance"]
    res = []
    for name, vec in [
        ("primary", [[1, 0, 0, 0], [0, 1, 0, 0]]),
        (
            "exploratory",
            [
                [1, 0, 0, -1],
                [0, 1, 0, -1],
                [1, 0, -1, 0],
                [0, 1, -1, 0],
                [-1, 1, 0, 0],
                [0.5, 0.5, -0.5, -0.5],
            ],
        ),
    ]:
        family = []
        for co in vec:
            j = [X.columns.get_loc(k) for k in labels]
            w = np.array(co)
            est = w @ b[j]
            se = np.sqrt(w @ v[np.ix_(j, j)] @ w)
            family.append(
                [name, str(co), est, est - t.ppf(.975, df) * se, est + t.ppf(.975, df) * se, 2 * t.sf(abs(est / se), df)]
            )
        pv = np.array([r[-1] for r in family])
        order = np.argsort(pv)
        adj = np.empty_like(pv)
        adj[order] = np.minimum(1, np.maximum.accumulate(pv[order] * np.arange(len(pv), 0, -1)))
        res.extend([r + [adj[i]] for i, r in enumerate(family)])
    pd.DataFrame(
        res,
        columns=[
            "family",
            "weights_expected_evaluated_team_tools",
            "coef",
            "lo",
            "hi",
            "p",
            "holm",
        ],
    ).to_csv(out / "holm.csv", index=False)
    lp = g["lp"].dropna(subset=["context"]).copy()
    task = pd.get_dummies(lp.task, dtype=float).drop(columns="Implementation")
    columns = [task, lp[["very"]]]
    for c in g["CTX"][1:]:
        columns.append(task.mul(lp.context.eq(c), axis=0).add_prefix(c + " "))
    z = pd.concat(columns, axis=1)
    z = z - z.groupby(lp.pid).transform("mean")
    y = lp.harm - lp.harm.groupby(lp.pid).transform("mean")
    b, se, _, df, _ = g["ols"](y, z, cluster=lp.pid)
    pd.DataFrame(
        {
            "term": z.columns,
            "estimate": b,
            "lo": b - t.ppf(0.975, df) * se,
            "hi": b + t.ppf(0.975, df) * se,
            "respondents": lp.pid.nunique(),
        }
    ).to_csv(out / "task_interactions.csv", index=False)

    # Context prediction is used only to describe support in the two groups.
    # The overlap envelope is the intersection of the two central 90% ranges.
    bg = pd.concat(
        [v for k, v in g["blocks"].items() if k not in ["ai_freq", "usefulness"]], axis=1
    )
    coverage = []
    shared = []
    histogram = []
    background = []
    for label in ["expected", "evaluated"]:
        subset = a.context.isin(["optional", label])
        outcome = a.loc[subset, "context"].eq(label)
        design = bg.loc[subset]
        fit = LogisticRegression(C=1, max_iter=2000).fit(design, outcome)
        score = fit.predict_proba(design)[:, 1]
        ranges = [np.quantile(score[outcome.eq(k)], [0.05, 0.95]) for k in [False, True]]
        lo = max(r[0] for r in ranges)
        hi = min(r[1] for r in ranges)
        for k in [False, True]:
            z = score[outcome.eq(k)]
            coverage.append(
                [
                    label,
                    label if k else "optional",
                    len(z),
                    *ranges[int(k)],
                    lo,
                    hi,
                    np.mean((z >= lo) & (z <= hi)),
                ]
            )
            group = label if k else "optional"
            hist, edges = np.histogram(z, bins=np.linspace(0, 1, 21))
            histogram.extend(
                [label, group, l, h, int(count)] for l, h, count in zip(edges[:-1], edges[1:], hist)
            )
            background.extend(
                [label, group, col, value]
                for col, value in design.loc[outcome.eq(k)].mean().items()
            )
        pair = pd.concat(
            [g["one"].loc[subset], outcome.rename(label).astype(float), design], axis=1
        )
        for scope, mask in [
            ("full", np.ones(len(score), dtype=bool)),
            ("shared", (score >= lo) & (score <= hi)),
        ]:
            design_scope = pair.loc[mask]
            b, se, _, df, _ = g["ols"](a.loc[design_scope.index, "D"], design_scope)
            j = design_scope.columns.get_loc(label)
            hw = t.ppf(0.975, df) * se[j]
            shared.append(
                [
                    label,
                    scope,
                    len(design_scope),
                    int(design_scope[label].sum()),
                    100 * b[j],
                    100 * (b[j] - hw),
                    100 * (b[j] + hw),
                ]
            )
    pd.DataFrame(
        coverage,
        columns=[
            "comparison",
            "context",
            "n",
            "p05",
            "p95",
            "overlap_low",
            "overlap_high",
            "fraction_in_overlap",
        ],
    ).to_csv(out / "background_overlap.csv", index=False)
    pd.DataFrame(
        shared, columns=["comparison", "scope", "n", "context_n", "estimate_pp", "lo_pp", "hi_pp"]
    ).to_csv(out / "shared_range_estimates.csv", index=False)
    pd.DataFrame(histogram, columns=["comparison", "context", "left", "right", "n"]).to_csv(
        out / "score_distribution.csv", index=False
    )
    pd.DataFrame(background, columns=["comparison", "context", "covariate", "mean"]).to_csv(
        out / "background_distribution.csv", index=False
    )

    # The eligibility interactions use the primary model design.
    all_seven = a.n_oth.eq(6)
    rows = []
    for label, modifier in [("all7", all_seven), ("count", a.n_oth - a.n_oth.mean())]:
        ints = g["ctx"].mul(modifier, axis=0).add_suffix("_interaction")
        design = pd.concat([X, ints], axis=1)
        estimate, standard_error, statistics, df, _ = g["ols"](a.D, design)
        for context in ("expected", "evaluated"):
            j = design.columns.get_loc(context + "_interaction")
            center, spread = 100 * estimate[j], 100 * t.ppf(0.975, df) * standard_error[j]
            rows.append(
                [
                    label,
                    context,
                    len(a),
                    center,
                    center - spread,
                    center + spread,
                    2 * t.sf(abs(statistics[j]), df),
                ]
            )
    for label, eligible in [("exclude_all7", ~all_seven), ("only_all7", all_seven)]:
        design = X.loc[eligible]
        estimate, standard_error, statistics, df, _ = g["ols"](a.loc[eligible, "D"], design)
        for context in ("expected", "evaluated"):
            j = design.columns.get_loc(context)
            center, spread = 100 * estimate[j], 100 * t.ppf(0.975, df) * standard_error[j]
            rows.append(
                [
                    label,
                    context,
                    len(design),
                    center,
                    center - spread,
                    center + spread,
                    2 * t.sf(abs(statistics[j]), df),
                ]
            )
    pd.DataFrame(
        rows, columns=["analysis", "context", "n", "estimate_pp", "lo_pp", "hi_pp", "p"]
    ).to_csv(out / "eligibility_interactions.csv", index=False)

    model = pd.read_csv(main / "main_models.csv")
    model = model[
        (model.outcome == "D") & model.context.isin(["expected", "evaluated"]) & model.lo95.notna()
    ].copy()
    model["p_Holm_two_primary"] = (
        pd.read_csv(out / "holm.csv")
        .query("family=='primary'")
        .set_index(pd.Index(["expected", "evaluated"]))
        .holm.reindex(model.context)
        .to_numpy()
    )
    model.to_csv(main / "primary_contrasts.csv", index=False)
