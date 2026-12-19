"""Estimate paired changes in the reference task and sample."""

import numpy as np
import pandas as pd
from scipy.linalg import pinvh
from scipy.stats import t


def estimate_contrasts(g, out):
    p, a, U, S, H, V, oth, T = [g[k] for k in ("p", "a", "U", "S", "H", "UV", "oth", "T")]
    idx = p.index.get_indexer(a.index)
    X = pd.concat([g["one"], g["ctx"], g["cov"]], axis=1)
    rows = []
    sample_changes = []

    def estimate(frame, y, x, tag):
        arr = x.to_numpy(float)
        bread = pinvh(arr.T @ arr)
        b = bread @ arr.T @ y
        resid = y - arr @ b
        rank = np.linalg.matrix_rank(arr)
        score = arr * resid[:, None]
        v = bread @ (score.T @ score) @ bread * len(y) / (len(y) - rank)
        for label in ["expected", "evaluated"]:
            j = x.columns.get_loc(label)
            hw = t.ppf(0.975, len(y) - rank) * np.sqrt(v[j, j])
            standardized = x.mean().copy()
            standardized[g["CTX"][1:]] = 0.0
            standardized[label] = 1.0
            rows.append(
                dict(
                    test=tag,
                    context=label,
                    n=len(y),
                    group_n=sum(frame.context == label),
                    optional_n=sum(frame.context == "optional"),
                    estimate=100 * b[j],
                    lo=100 * (b[j] - hw),
                    hi=100 * (b[j] + hw),
                    adjusted_level=100 * (standardized @ b),
                )
            )

    for col in ["harm_impl", "harm_oth", "D"]:
        estimate(a, a[col].values, X, col)
    assert abs(rows[0]["estimate"] - rows[2]["estimate"] - rows[4]["estimate"]) < 1e-6
    all7 = U[idx].all(1)
    for j in oth:
        eligible = U[idx, j]
        fixed = a.harm_impl.values - H[idx, j]
        for name, mask, y in [
            ("variable", eligible, a.D.values),
            ("fixed", eligible, fixed),
            ("fixed_all7", all7, fixed),
            ("paired_change", eligible, fixed - a.D.values),
        ]:
            estimate(a[mask], y[mask], X[mask], T[j] + " " + name)
        # Align influence scores by respondent to retain covariance between the nested estimates.
        estimates = []
        influences = []
        columns = [X.columns.get_loc(c) for c in ["expected", "evaluated"]]
        for mask in [eligible, all7]:
            design = X[mask].to_numpy(float)
            bread = pinvh(design.T @ design)
            b = bread @ design.T @ fixed[mask]
            residual = fixed[mask] - design @ b
            scores = np.zeros((len(a), 2))
            hc1 = np.sqrt(len(design) / (len(design) - np.linalg.matrix_rank(design)))
            scores[mask] = (design @ bread[:, columns]) * residual[:, None] * hc1
            estimates.append(b[columns])
            influences.append(scores)
        diff = estimates[1] - estimates[0]
        se = np.linalg.norm(influences[1] - influences[0], axis=0)
        hw = 1.96 * se
        sample_changes.extend(
            [T[j], c, int(eligible.sum()), int(all7.sum()), 100 * d, 100 * (d - e), 100 * (d + e), 100 * s]
            for c, d, e, s in zip(["expected", "evaluated"], diff, hw, se)
        )
    pd.DataFrame(
        sample_changes, columns=["task", "context", "n_pair", "n_all7", "estimate", "lo", "hi", "se"]
    ).to_csv(out / "fixed_reference_sample_changes.csv", index=False)
    sat = np.isfinite(S)
    valid = sat & np.isfinite(V)
    for name, mask in [("useful", U), ("rated", valid), ("satisfaction", sat)]:
        n = mask[:, oth].sum(1)
        keep = mask[:, 1] & (n > 0) & p.context.notna().to_numpy()
        f = p.loc[keep].copy()
        comp = mask[:, oth] & np.isfinite(V[:, oth])
        nr = comp.sum(1)
        avg = np.nansum(np.where(comp, V[:, oth], np.nan), axis=1) / np.maximum(nr, 1)
        f["oth_use"] = avg[keep]
        f["n_oth"] = n[keep]
        _, blocks = g["make_cov"](f)
        y = (H[:, 1] - (H[:, oth] * mask[:, oth]).sum(1) / np.maximum(n, 1))[keep]
        bg = pd.concat(
            [
                pd.Series(1.0, index=f.index, name="const"),
                pd.get_dummies(f.context, dtype=float)[g["CTX"][1:]],
            ]
            + [v for k, v in blocks.items() if k not in ["ai_freq", "usefulness"]],
            axis=1,
        )
        estimate(f, y, bg, name + " background")
        extras = pd.DataFrame(
            {
                "no_rated_ref": nr[keep] == 0,
                "unrated_impl": ~np.isfinite(V[keep, 1]),
                "unrated_share": 1 - nr[keep] / n[keep],
            },
            index=f.index,
        )
        estimate(
            f,
            y,
            pd.concat([bg, blocks["ai_freq"], blocks["usefulness"], extras], axis=1),
            name + " expanded",
        )
    sev = S == -2
    estimate(
        a,
        (sev[:, 1] - (sev[:, oth] * U[:, oth]).sum(1) / np.maximum(U[:, oth].sum(1), 1))[idx],
        X,
        "greatly decreased",
    )
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    records = []
    for j, task in enumerate(T):
        for c in g["CTX"]:
            group = (p.context == c).to_numpy()
            m = group & U[:, j]
            records.append(
                dict(
                    task=task,
                    context=c,
                    context_n=sum(group),
                    qualified=sum(m),
                    main_qualified=sum(U[idx, j] & (a.context == c)),
                    all7_main=sum(all7 & (a.context == c)),
                    **{str(v): sum(m & (S[:, j] == v)) for v in range(-2, 3)},
                )
            )
    pd.DataFrame(records).to_csv(out / "coverage_and_satisfaction.csv", index=False)
