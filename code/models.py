"""Estimate the within-developer gap and sensitivity models."""

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression


def fit_models(survey, out):
    TASKS = {
        1: "Design",
        2: "Implementation",
        3: "Review",
        4: "Debugging/refactoring",
        5: "Documentation",
        6: "Architecture exploration",
        7: "Communication",
    }
    T = list(TASKS.values())
    USE = {
        "More impractical than useful, not useful": 0,
        "No strong opinion": 1,
        "Useful": 2,
        "Very useful": 3,
    }
    SAT = {
        "Greatly decreased": -2,
        "Somewhat decreased": -1,
        "No change": 0,
        "Somewhat improved": 1,
        "Greatly improved": 2,
    }
    ORG = {
        "AI use is mostly optional and left up to individuals": "optional",
        "Some teams actively encourage AI use, but practices vary across the organization": "team_encouraged",
        "My organization provides approved AI tools and guidance for how to use them": "approved_guidance",
        "My organization expects some employees to use AI tools for certain types of work": "expected",
        "My organization measures or evaluates AI use as part of employee or team performance": "evaluated",
    }
    CTX = list(ORG.values())
    LEVEL = {
        "optional": 0,
        "team_encouraged": 1,
        "approved_guidance": 1,
        "expected": 2,
        "evaluated": 3,
    }

    # Preserve the survey's literal None response. Genuine empty cells remain missing.
    raw = pd.read_csv(
        survey,
        low_memory=False,
        keep_default_na=False,
        na_values=["", "NA", "N/A", "NaN", "nan", "NULL", "null", "<NA>"],
    )
    assert raw.ResponseId.is_unique
    p = raw[
        raw.Employment.isin(["Employed", "Independent contractor, freelancer, or self-employed"])
        & raw.CodeMain.fillna("").str.startswith("I create code as a primary part of my job")
    ].copy()
    for i, t in TASKS.items():
        p[f"use_{t}"] = p[f"AIImpact_{i}"].map(USE)
        p[f"sat_{t}"] = p[f"AISat_{i}"].map(SAT)
    p["context"] = p.AIUse.map(ORG)

    U = np.column_stack([(p[f"use_{t}"] >= 2) & p[f"sat_{t}"].notna() for t in T])
    H = np.column_stack([p[f"sat_{t}"] < 0 for t in T]).astype(float)
    S = np.column_stack([p[f"sat_{t}"] for t in T]).astype(float)
    UV = np.column_stack([p[f"use_{t}"] for t in T]).astype(float)

    def excess(k):
        o = [m for m in range(7) if m != k]
        ho = np.where(U[:, o], H[:, o], np.nan)
        so = np.where(U[:, o], S[:, o], np.nan)
        has = U[:, o].sum(1) > 0
        with np.errstate(invalid="ignore"):
            h_o = np.where(has, np.nansum(ho, 1) / np.maximum(U[:, o].sum(1), 1), np.nan)
            s_o = np.where(has, np.nansum(so, 1) / np.maximum(U[:, o].sum(1), 1), np.nan)
        d = np.where(U[:, k] & has, H[:, k] - h_o, np.nan)
        ds = np.where(U[:, k] & has, S[:, k] - s_o, np.nan)
        return d, ds, h_o

    ii = T.index("Implementation")
    p["D"], p["Dsat"], p["harm_oth"] = excess(ii)
    p["harm_impl"] = np.where(U[:, ii], H[:, ii], np.nan)
    oth = [m for m in range(7) if m != ii]
    p["oth_use"] = np.where(
        U[:, oth].sum(1) > 0,
        np.nansum(np.where(U[:, oth], UV[:, oth], 0), 1) / np.maximum(U[:, oth].sum(1), 1),
        np.nan,
    )
    p["n_oth"] = U[:, oth].sum(1)

    a = p[p.D.notna() & p.context.notna()].copy()
    flow = pd.Series(
        {
            "public_responses": len(raw),
            "working_primary_coders": len(p),
            "five_contexts": int(p.context.notna().sum()),
            "implementation_in_five_contexts": int((U[:, ii] & p.context.notna()).sum()),
            "main_sample": len(a),
        }
    )

    def ols(y, X, cluster=None, w=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, k = X.shape
        rank = np.linalg.matrix_rank(X)
        if w is not None:
            sw = np.sqrt(np.asarray(w, float) / np.mean(w))
            X = X * sw[:, None]
            y = y * sw
        XtXi = np.linalg.pinv(X.T @ X)
        b = XtXi @ X.T @ y
        e = y - X @ b
        if cluster is None:
            s = X * e[:, None]
            V = XtXi @ (s.T @ s) @ XtXi * n / (n - rank)
            df = n - rank
        else:
            g = pd.factorize(cluster)[0]
            G = g.max() + 1
            if G < 2:
                return b, np.full(k, np.nan), np.full(k, np.nan), np.nan, e
            sc = np.zeros((G, k))
            np.add.at(sc, g, X * e[:, None])
            V = XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1) * (n - 1) / (n - rank)
            df = G - 1
        variance = np.diag(V)
        if variance.min() < -1e-10:
            raise ArithmeticError("Negative variance exceeds numerical tolerance")
        se = np.sqrt(np.maximum(variance, 0))
        statistic = np.divide(b, se, out=np.full_like(b, np.nan), where=se > 0)
        return b, se, statistic, df, e

    def rss(y, X):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        return e @ e

    def dummies(s, prefix, ref=None):
        s = s.fillna("Missing").astype(str)
        ref = ref or s.value_counts().index[0]
        return pd.get_dummies(s, prefix=prefix, dtype=float).drop(columns=f"{prefix}_{ref}")

    def bh(pvals):
        pv = np.asarray(pvals, float)
        o = np.argsort(pv)
        m = len(pv)
        q = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1].clip(max=1)
        out = np.empty(m)
        out[o] = q
        return out

    def wilson(k, n, z=1.96):
        ph = k / n
        c = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
        h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        return c - h, c + h

    rows = []
    for k, t in enumerate(T):
        useful = p[f"use_{t}"] >= 2
        obs = useful & p[f"sat_{t}"].notna()
        harm = int((obs & (p[f"sat_{t}"] < 0)).sum())
        n = int(obs.sum())
        miss = int((useful & p[f"sat_{t}"].isna()).sum())
        lo, hi = wilson(harm, n)
        rows.append(
            {
                "task": t,
                "useful_paired": n,
                "harm_share": harm / n,
                "lo": lo,
                "hi": hi,
                "no_gain_share": float((obs & (p[f"sat_{t}"] <= 0)).sum() / n),
                "bound_lower": harm / (n + miss),
                "bound_upper": (harm + miss) / (n + miss),
            }
        )
    rq1 = pd.DataFrame(rows).sort_values("harm_share", ascending=False)
    rq1.to_csv(out / "task_gap.csv", index=False)

    lp = []
    for k, t in enumerate(T):
        m = U[:, k]
        lp.append(
            pd.DataFrame(
                {
                    "pid": p.ResponseId.values[m],
                    "task": t,
                    "harm": H[m, k],
                    "very": (UV[m, k] == 3).astype(float),
                    "context": p.context.values[m],
                    "Country": p.Country.values[m],
                }
            )
        )
    lp = pd.concat(lp, ignore_index=True)
    lp = lp[lp.groupby("pid").pid.transform("size") >= 2].reset_index(drop=True)
    Xt = pd.get_dummies(lp.task, dtype=float).drop(columns="Implementation")
    Xt["very_useful"] = lp.very
    Xw = Xt - Xt.groupby(lp.pid).transform("mean")
    yw = lp.harm - lp.groupby("pid").harm.transform("mean")
    b, se, t_, df, _ = ols(yw, Xw, cluster=lp.pid)
    fe = pd.DataFrame(
        {"coef_vs_implementation": b, "se": se, "p": 2 * stats.t.sf(np.abs(t_), df)},
        index=Xw.columns,
    )
    tk = fe.index != "very_useful"
    fe.loc[tk, "q_BH"] = bh(fe.p[tk])
    fe.rename_axis("term").to_csv(out / "task_within_person.csv")

    rows = []
    for c in CTX:
        g = a[a.context == c]
        k, n = g.harm_impl.sum(), len(g)
        lo, hi = wilson(k, n)
        rows.append(
            {
                "context": c,
                "n": n,
                "impl_harm": k / n,
                "impl_lo": lo,
                "impl_hi": hi,
                "other_harm": g.harm_oth.mean(),
                "D_mean": g.D.mean(),
                "Dsat_mean": g.Dsat.mean(),
            }
        )
    desc = pd.DataFrame(rows)
    desc.to_csv(out / "descriptive_by_context.csv", index=False)

    topc = a.Country.value_counts().index[:20]

    def make_cov(f):
        f = f.copy()
        f["country_g"] = np.where(f.Country.isin(topc), f.Country, "Other")
        ex = np.log1p(pd.to_numeric(f.WorkExp, errors="coerce"))
        f["exp_miss"] = ex.isna().astype(float)
        f["logexp"] = ex.fillna(np.log1p(pd.to_numeric(a.WorkExp, errors="coerce")).median())
        f["agents"] = f.AISelect.fillna("").str.contains("AI agents or automated").astype(float)
        f["impl_very"] = (f.use_Implementation == 3).astype(float)
        bl = {
            "age": dummies(f.Age, "age"),
            "ic_pm": dummies(f.ICorPM, "ic"),
            "orgsize": dummies(f.OrgSize, "org"),
            "employment": dummies(f.Employment, "emp"),
            "worksetting": dummies(f.WorkSetting, "ws"),
            "role": dummies(
                f.Role.where(f.Role.isin(a.Role.value_counts().index[:10]), "OtherRole"), "role"
            ),
            "industry": dummies(
                f.Industry.where(f.Industry.isin(a.Industry.value_counts().index[:12]), "OtherInd"),
                "ind",
            ),
            "country": dummies(f.country_g, "cty"),
            "ai_freq": pd.concat(
                [dummies(f.AIFreq_1, "freq"), dummies(f.AIDaily, "daily"), f[["agents"]]], axis=1
            ),
            "experience": f[["logexp", "exp_miss"]],
            "usefulness": pd.concat(
                [
                    f[["impl_very", "oth_use"]],
                    pd.get_dummies(f.n_oth, prefix="nO", dtype=float).iloc[:, 1:],
                ],
                axis=1,
            ),
        }
        return f, bl

    a, blocks = make_cov(a)
    cov = pd.concat(blocks.values(), axis=1)
    ctx = pd.get_dummies(a.context, dtype=float)[CTX[1:]]
    one = pd.DataFrame({"const": 1.0}, index=a.index)

    def fit(y, extra=(), sub=None, keep=CTX[1:], X0=None, w=None):
        X = pd.concat([one, ctx if X0 is None else X0, cov, *extra], axis=1)
        if sub is not None:
            X = X.loc[sub]
        X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
        yy = a.loc[X.index, y]
        ww = None if w is None else w.loc[X.index]
        b, se, t, df, _ = ols(yy, X, w=ww)
        bc, sec, tc, dfc, _ = ols(yy, X, a.loc[X.index, "Country"].fillna("Missing"), w=ww)
        cols = list(X.columns)
        out = pd.DataFrame(
            {"coef": b, "se": se, "p": 2 * stats.t.sf(np.abs(t), df), "se_country_cluster": sec},
            index=cols,
        )
        out["p_country_cluster"] = 2 * stats.t.sf(np.abs(tc), dfc)
        out["lo95"] = out.coef - stats.t.ppf(0.975, df) * out.se
        out["hi95"] = out.coef + stats.t.ppf(0.975, df) * out.se
        return out.loc[[c for c in keep if c in cols]], len(yy)

    main = []
    for y in ["D", "Dsat"]:
        for spec, extra_cov in [("M1 unadjusted", False), ("M2 fully adjusted", True)]:
            if extra_cov:
                r, n = fit(y)
            else:
                X = pd.concat([one, ctx], axis=1)
                b, se, t, df, _ = ols(a[y], X)
                r = pd.DataFrame(
                    {"coef": b, "se": se, "p": 2 * stats.t.sf(np.abs(t), df)}, index=X.columns
                ).loc[CTX[1:]]
                n = len(a)
            r["outcome"] = y
            r["spec"] = spec
            r["n"] = n
            main.append(r)
    main = pd.concat(main).rename_axis("context").reset_index()
    main.to_csv(out / "main_models.csv", index=False)

    trend, n = fit(
        "D", X0=a.context.map(LEVEL).rename("pressure_level").to_frame(), keep=["pressure_level"]
    )
    trend.rename_axis("term").to_csv(out / "context_trend.csv")

    prof = []
    for k, tname in enumerate(T):
        d, _, _ = excess(k)
        a["_Dk"] = pd.Series(d, index=p.index).loc[a.index]
        r, n = fit("_Dk", sub=a._Dk.notna())
        r = r.loc[["expected", "evaluated"]].reset_index().rename(columns={"index": "context"})
        r["task"] = tname
        r["n"] = n
        prof.append(r)
    prof = pd.concat(prof, ignore_index=True)
    prof["q_BH"] = bh(prof.p)
    prof.to_csv(out / "task_profile.csv", index=False)

    pc = p[p.context.notna()]
    useful = pc.use_Implementation >= 2
    obs = useful & pc.sat_Implementation.notna()
    g = (
        pd.DataFrame(
            {
                "context": pc.context,
                "useful_n": useful,
                "missing_sat": useful & pc.sat_Implementation.isna(),
                "harm": obs & (pc.sat_Implementation < 0),
            }
        )
        .groupby("context")
        .sum()
        .loc[CTX]
    )
    g["lower"] = g.harm / g.useful_n
    g["upper"] = (g.harm + g.missing_sat) / g.useful_n
    for c in ["expected", "evaluated"]:
        g.loc[c, "diff_vs_optional_lower"] = g.lower[c] - g.upper["optional"]
        g.loc[c, "diff_vs_optional_upper"] = g.upper[c] - g.lower["optional"]
    g.to_csv(out / "missing_bounds.csv")

    X2 = pd.concat([one, ctx, cov], axis=1)
    b, se, t, df, _ = ols(a.D, X2)
    j = list(X2.columns).index("evaluated")
    s_e = np.sqrt(
        rss(a.D, X2) / df * np.linalg.pinv(np.asarray(X2, float).T @ np.asarray(X2, float))[j, j]
    )
    est, tt = b[j], b[j] / s_e
    f = abs(tt) / np.sqrt(df)
    rv = 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)
    fa = max(f - stats.t.ppf(0.975, df - 1) / np.sqrt(df - 1), 0)
    rva = 0.5 * (np.sqrt(fa**4 + 4 * fa**2) - fa**2)
    sens_head = pd.Series(
        {
            "estimate": est,
            "se": s_e,
            "t": tt,
            "partial_R2_YD": tt**2 / (tt**2 + df),
            "RV_q1": rv,
            "RV_q1_alpha05": rva,
        }
    )

    def adj(r2dz, r2yz):
        return est - s_e * np.sqrt(df) * np.sqrt(r2yz * r2dz / (1 - r2dz))

    others = [c for c in X2.columns if c != "evaluated"]
    bench = []
    for name, blk in blocks.items():
        cols = list(blk.columns)
        keep = [c for c in X2.columns if c not in cols]
        r2y = (rss(a.D, X2[keep]) - rss(a.D, X2)) / rss(a.D, X2[keep])
        ko = [c for c in others if c not in cols]
        r2d = (rss(X2.evaluated, X2[ko]) - rss(X2.evaluated, X2[others])) / rss(
            X2.evaluated, X2[ko]
        )
        for kk in [1, 2, 3]:
            if kk * r2d >= 1:
                continue
            r2dz = kk * r2d / (1 - r2d)
            r2zx = kk * r2d**2 / ((1 - kk * r2d) * (1 - r2d))
            r2yz = min(
                1, ((np.sqrt(kk) + np.sqrt(r2zx)) / np.sqrt(1 - r2zx)) ** 2 * (r2y / (1 - r2y))
            )
            bench.append(
                {
                    "benchmark": name,
                    "k": kk,
                    "r2_with_outcome": r2y,
                    "r2_with_treatment": r2d,
                    "r2dz": r2dz,
                    "r2yz": r2yz,
                    "adjusted_estimate": adj(r2dz, r2yz),
                }
            )
    bench = pd.DataFrame(bench)
    bench.to_csv(out / "sensitivity_benchmarks.csv", index=False)
    sens_head.rename("value").to_csv(out / "sensitivity_summary.csv", index_label="statistic")

    rob = []

    def add(label, r, n):
        for c in ["expected", "evaluated"]:
            if c in r.index:
                rob.append(
                    {
                        "check": label,
                        "context": c,
                        "coef": r.loc[c, "coef"],
                        "se": r.loc[c, "se"],
                        "p": r.loc[c, "p"],
                        "n": n,
                    }
                )

    us = a.Country.eq("United States of America")
    add("US", *fit("D", sub=us))
    add("Outside the US", *fit("D", sub=~us))
    add("Employees only", *fit("D", sub=a.Employment.eq("Employed")))
    add("Five-category satisfaction difference", *fit("Dsat"))
    for nm, col in [
        ("Adjust for AI sentiment", "AISentiment"),
        ("Adjust for AI trust", "AITrust"),
        ("Adjust for overall job satisfaction", "JobSat"),
    ]:
        add(nm, *fit("D", extra=[dummies(a[col].astype(str), nm)]))
    loo = []
    for c in topc[:15]:
        r, n = fit("D", sub=a.Country.ne(c))
        loo.append(
            {
                "dropped": c,
                "evaluated": r.loc["evaluated", "coef"],
                "expected": r.loc["expected", "coef"],
            }
        )
    loo = pd.DataFrame(loo)
    rob = pd.DataFrame(rob)
    rob.to_csv(out / "robustness.csv", index=False)
    loo.to_csv(out / "leave_one_country_out.csv", index=False)

    ans = a.AIAvoid.notna()
    a["skill_concern"] = a.AIAvoid.eq(
        "Concern over losing job skills or training an AI to replace you"
    ).astype(float)
    a["pressure"] = a.context.isin(["expected", "evaluated"]).astype(float)
    a["skill_x_pressure"] = a.skill_concern * a.pressure
    r_main, n1 = fit("D", extra=[a[["skill_concern"]]], sub=ans, keep=["skill_concern"])
    r_int, n2 = fit(
        "D",
        extra=[a[["skill_concern", "skill_x_pressure"]]],
        sub=ans,
        keep=["skill_concern", "skill_x_pressure"],
    )
    mech = pd.concat([r_main.assign(model="main effect"), r_int.assign(model="interaction")])
    cell = a[ans].groupby(["skill_concern", "pressure"]).D.agg(["mean", "size"])
    mech.rename_axis("term").to_csv(out / "skill_concern.csv")
    cell.to_csv(out / "skill_concern_cells.csv")

    roles = {
        "I create code as a primary part of my job": "Primary coding",
        "I create code occasionally": "Occasional coding",
        "I manage or support people who create code": "Managing or supporting coders",
        "I review/maintain code but rarely create it": "Review or maintenance",
        "I do not create code": "No coding",
    }
    q = raw[
        raw.Employment.isin(["Employed", "Independent contractor, freelancer, or self-employed"])
        & raw.CodeMain.isin(roles)
    ].copy()
    for i, t in TASKS.items():
        q[f"use_{t}"] = q[f"AIImpact_{i}"].map(USE)
        q[f"sat_{t}"] = q[f"AISat_{i}"].map(SAT)
    Uq = np.column_stack([(q[f"use_{t}"] >= 2) & q[f"sat_{t}"].notna() for t in T])
    Hq = np.column_stack([q[f"sat_{t}"] < 0 for t in T]).astype(float)
    UVq = np.column_stack([q[f"use_{t}"] for t in T]).astype(float)
    nq = Uq[:, oth].sum(1)
    q["D"] = np.where(
        Uq[:, ii] & (nq > 0),
        Hq[:, ii] - (Hq[:, oth] * Uq[:, oth]).sum(1) / np.maximum(nq, 1),
        np.nan,
    )
    q["oth_use"] = np.where(
        nq > 0, np.nansum(np.where(Uq[:, oth], UVq[:, oth], 0), 1) / np.maximum(nq, 1), np.nan
    )
    q["n_oth"] = nq
    q["primary"] = q.CodeMain.eq("I create code as a primary part of my job").astype(float)
    q["level"] = q.AIUse.map(ORG).map(LEVEL)
    q = q[q.D.notna()].copy()

    rows = []
    for gk, role in roles.items():
        d = q.loc[q.CodeMain == gk, "D"]
        se_ = d.std(ddof=1) / np.sqrt(len(d))
        rows.append(
            {
                "coding_role": role,
                "n": len(d),
                "D_mean": d.mean(),
                "lo": d.mean() - stats.t.ppf(0.975, len(d) - 1) * se_,
                "hi": d.mean() + stats.t.ppf(0.975, len(d) - 1) * se_,
                "p": stats.ttest_1samp(d, 0).pvalue,
            }
        )
    bd1 = pd.DataFrame(rows)

    qq, blq = make_cov(q)
    covq = pd.concat([v for k, v in blq.items()], axis=1)
    covq = covq.loc[:, covq.std() > 0]
    oneq = pd.DataFrame({"const": 1.0}, index=q.index)
    X = pd.concat([oneq, q[["primary"]], covq], axis=1)
    b, se, t_, df, _ = ols(q.D, X)
    j = list(X.columns).index("primary")
    bd2 = pd.Series(
        {"primary_minus_other": b[j], "se": se[j], "p": 2 * stats.t.sf(abs(t_[j]), df), "n": len(q)}
    )

    m = q.level.notna()
    lv = q.loc[m, "level"]
    X = pd.concat(
        [
            oneq[m],
            lv.rename("level"),
            q.loc[m, ["primary"]],
            (lv * q.loc[m, "primary"]).rename("level_x_primary"),
            covq[m],
        ],
        axis=1,
    )
    X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
    b, se, t_, df, _ = ols(q.D[m], X)
    cols = list(X.columns)
    r3 = pd.DataFrame({"coef": b, "se": se, "p": 2 * stats.t.sf(np.abs(t_), df)}, index=cols).loc[
        ["level", "level_x_primary"]
    ]
    r3.index = ["Slope for other roles", "Additional slope for primary coders"]
    k1, k2 = cols.index("level"), cols.index("level_x_primary")
    Xa = np.asarray(X, float)
    e = q.D[m].values - Xa @ b
    XtXi = np.linalg.pinv(Xa.T @ Xa)
    s_ = Xa * e[:, None]
    V = XtXi @ (s_.T @ s_) @ XtXi * len(Xa) / (len(Xa) - Xa.shape[1])
    cvec = np.zeros(len(b))
    cvec[k1] = 1
    cvec[k2] = 1
    sp = np.sqrt(cvec @ V @ cvec)
    r3.loc["Slope for primary coders"] = [
        b[k1] + b[k2],
        sp,
        2 * stats.t.sf(abs((b[k1] + b[k2]) / sp), df),
    ]
    r3["n"] = int(m.sum())
    bd1.to_csv(out / "boundary_by_group.csv", index=False)
    bd2.rename("value").to_csv(out / "coding_role_contrast.csv", index_label="statistic")
    r3.rename_axis("term").to_csv(out / "boundary_gradient.csv")

    q = lp[lp.context.notna()].copy()
    q = q[q.groupby("pid").pid.transform("size") >= 2].reset_index(drop=True)
    impl = q.task.eq("Implementation").astype(float)
    Xa = pd.get_dummies(q.task, dtype=float).drop(columns="Implementation")
    Xa["very_useful"] = q.very
    for c in CTX[1:]:
        Xa[f"impl_x_{c}"] = impl * q.context.eq(c)
    Xw = Xa - Xa.groupby(q.pid).transform("mean")
    yw = q.harm - q.groupby("pid").harm.transform("mean")
    b, se, t_, df, _ = ols(yw, Xw, cluster=q.pid)
    appA = pd.DataFrame(
        {"coef": b, "se": se, "p": 2 * stats.t.sf(np.abs(t_), df)}, index=Xw.columns
    ).filter(like="impl_x_", axis=0)
    appA.rename_axis("term").to_csv(out / "pair_fixed_effects.csv")

    pop = p[p.D.notna() & (p.AIUse.isna() | p.context.notna())]
    resp = pop.context.notna().astype(int)
    _, bl = make_cov(pop)
    Xr = pd.concat(bl.values(), axis=1).fillna(0)
    clf = LogisticRegression(max_iter=5000, C=1.0).fit(Xr, resp)
    ph = pd.Series(clf.predict_proba(Xr)[:, 1], index=pop.index)
    w = (1 / ph).loc[a.index]
    w = w.clip(upper=w.quantile(0.99))
    r_ipw, n = fit("D", w=w)
    r_ipw.rename_axis("context").to_csv(out / "ipw_context_response.csv")

    ev = main[
        (main.outcome == "D") & (main.spec == "M2 fully adjusted") & (main.context == "evaluated")
    ].iloc[0]
    ex = main[
        (main.outcome == "D") & (main.spec == "M2 fully adjusted") & (main.context == "expected")
    ].iloc[0]
    summary = {
        "analysis_n": len(a),
        "impl_harm_optional": float(desc.set_index("context").impl_harm["optional"]),
        "impl_harm_evaluated": float(desc.set_index("context").impl_harm["evaluated"]),
        "D_evaluated_M2": [float(ev.coef), float(ev.se), float(ev.p)],
        "D_expected_M2": [float(ex.coef), float(ex.se), float(ex.p)],
        "trend_per_level": [
            float(trend.coef.iloc[0]),
            float(trend.se.iloc[0]),
            float(trend.p.iloc[0]),
        ],
        "RV": float(rv),
        "RV_alpha05": float(rva),
        "bounds_evaluated_vs_optional": [
            float(g.loc["evaluated", "diff_vs_optional_lower"]),
            float(g.loc["evaluated", "diff_vs_optional_upper"]),
        ],
        "loo_evaluated_range": [float(loo.evaluated.min()), float(loo.evaluated.max())],
        "skill_x_pressure": [
            float(r_int.loc["skill_x_pressure", "coef"]),
            float(r_int.loc["skill_x_pressure", "se"]),
            float(r_int.loc["skill_x_pressure", "p"]),
        ],
        "boundary_primary_minus_other": [
            float(bd2.primary_minus_other),
            float(bd2.se),
            float(bd2.p),
        ],
        "boundary_slope_interaction": [
            float(r3.loc["Additional slope for primary coders", "coef"]),
            float(r3.loc["Additional slope for primary coders", "se"]),
            float(r3.loc["Additional slope for primary coders", "p"]),
        ],
    }
    (out / "model_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    # Post hoc sensitivity analyses vary covariate adjustment and task eligibility.
    checks = []

    def savecheck(name, r, n):
        r = r.copy()
        r["check"] = name
        r["n"] = n
        checks.append(r.reset_index(names="context"))

    pre_cov = pd.concat(
        [v for k, v in blocks.items() if k not in ["ai_freq", "usefulness"]], axis=1
    )
    full_cov = cov.copy()
    cov = pre_cov
    savecheck("background_covariates_only", *fit("D"))
    cov = full_cov
    for k in oth:
        name = T[k]
        mask = (p[f"use_{name}"] >= 2) & p[f"sat_{name}"].notna()
        a["_fixed_pair"] = a.harm_impl - (a[f"sat_{name}"] < 0).astype(float)
        savecheck("fixed_pair_" + name, *fit("_fixed_pair", sub=mask.loc[a.index]))
    mask = pd.Series(U.all(axis=1), index=p.index).loc[a.index]
    savecheck("all_seven_useful_complete", *fit("D", sub=mask))
    for threshold in [3, 5]:
        savecheck(
            "at_least_" + str(threshold) + "_comparators", *fit("D", sub=a.n_oth >= threshold)
        )
    # The evaluated-minus-expected contrast uses the covariance between both coefficients.
    X = pd.concat([one, ctx, cov], axis=1)
    b, se, t, df, e = ols(a.D, X)
    xx = np.asarray(X, float)
    bread = np.linalg.pinv(xx.T @ xx)
    score = xx * e[:, None]
    V = bread @ (score.T @ score) @ bread * len(X) / (len(X) - np.linalg.matrix_rank(xx))
    c = np.zeros(len(b))
    c[list(X.columns).index("evaluated")] = 1
    c[list(X.columns).index("expected")] = -1
    est = float(c @ b)
    err = float(np.sqrt(c @ V @ c))
    pd.DataFrame(
        [
            dict(
                contrast="evaluated_minus_expected",
                coef=est,
                se=err,
                p=2 * stats.t.sf(abs(est / err), df),
                lo95=est - stats.t.ppf(.975, df) * err,
                hi95=est + stats.t.ppf(.975, df) * err,
            )
        ]
    ).to_csv(out / "direct_contrast.csv", index=False)
    pd.concat(checks, ignore_index=True).to_csv(out / "composition_checks.csv", index=False)
    # Compare fitted values with a direct least-squares solution.
    b2 = np.linalg.lstsq(xx, a.D.to_numpy(), rcond=None)[0]
    assert np.max(np.abs(xx @ b - xx @ b2)) < 1e-7
    assert a.D.between(-1, 1).all() and a.ResponseId.is_unique
    assert len(a) == 6364
    assert np.allclose(rq1.harm_share, rq1.harm_share.clip(0, 1))
    flow.rename("n").to_csv(out / "sample_flow.csv", index_label="stage")
    (out / "model_diagnostics.json").write_text(
        json.dumps(
            {
                "sample_n": len(a),
                "OLS_predictions_crosscheck_maxerror": float(np.max(np.abs(xx @ b - xx @ b2))),
                "design_columns": X.shape[1],
                "design_rank": int(np.linalg.matrix_rank(xx)),
                "primary_contrasts": ["evaluated_vs_optional", "expected_vs_optional"],
                "selection": "useful tasks with observed satisfaction; association only",
                "IPW_ESS": float(w.sum() ** 2 / (w * w).sum()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "a": a,
        "p": p,
        "one": one,
        "ctx": ctx,
        "cov": cov,
        "blocks": blocks,
        "lp": lp,
        "CTX": CTX,
        "make_cov": make_cov,
        "ols": ols,
        "T": T,
        "U": U,
        "S": S,
        "H": H,
        "UV": UV,
        "oth": oth,
    }
