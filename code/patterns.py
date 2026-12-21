import numpy as np
import pandas as pd
from scipy.stats import t

from task_comparisons import _fit, _holm


def _contrast(x, y, tests, model, outcome):
    beta, left, residual, df = _fit(x, y)
    rows = []
    for label, factors in tests.items():
        weight = np.array([factors.get(name, 0.0) for name in x.columns])
        assert x.columns.is_unique and set(factors) <= set(x)
        assert np.allclose(weight @ left @ x.to_numpy(float), weight, atol=1e-8)
        b = float(weight @ beta[:, 0])
        se = np.linalg.norm((weight @ left) * residual[:, 0])
        half = t.ppf(0.975, df) * se
        rows.append(dict(model=model, outcome=outcome, contrast=label, n=len(x),
                         rank=len(x)-df, estimate_pp=100*b, se_pp=100*se,
                         lo_pp=100*(b-half), hi_pp=100*(b+half), p=2*t.sf(abs(b/se), df)))
    return rows


def _avoidance(a, x, out):
    selected = a.AIAvoid.notna()
    f = a.loc[selected]
    skill = f.AIAvoid.eq("Concern over losing job skills or training an AI to replace you")
    none = f.AIAvoid.eq("I do not avoid using AI at work or school")
    other = ~(skill | none)
    high = f.context.isin(["expected", "evaluated"])
    category = np.select([skill, other], ["skills", "other"], default="none")
    cells = f.assign(reason=category, expectation_or_evaluation=high.astype(int))
    cells.groupby(["reason", "expectation_or_evaluation"]).agg(
        n=("D", "size"), implementation=("harm_impl", "mean"),
        other_tasks=("harm_oth", "mean"), gap=("D", "mean")
    ).to_csv(out / "avoidance_cells.csv")
    design = x.loc[selected].assign(skills=skill.astype(float), other=other.astype(float),
                                    skill_context=(skill & high).astype(float),
                                    other_context=(other & high).astype(float))
    tests = {"skills_vs_none": {"skill_context": 1},
             "other_vs_none": {"other_context": 1},
             "skills_vs_other": {"skill_context": 1, "other_context": -1}}
    # Compare the groups at the same mix of all five organizational contexts.
    share = float(high.mean())
    tests["skills_vs_other_level"] = {"skills": 1, "other": -1,
                                      "skill_context": share, "other_context": -share}
    rows = []
    for label, outcome in [("gap", "D"), ("implementation", "harm_impl"),
                           ("other_tasks", "harm_oth")]:
        rows.extend(_contrast(design, f[outcome], tests, "avoidance", label))
    binary = x.loc[selected].assign(skills=skill.astype(float),
                                    skill_context=(skill & high).astype(float))
    rows.extend(_contrast(binary, f.D, {"skills_vs_all": {"skill_context": 1}},
                          "binary", "gap"))
    debug = f["sat_Debugging/refactoring"]
    subset = debug.notna() & f["use_Debugging/refactoring"].eq(f.use_Implementation)
    restricted = design.loc[subset]
    d = f.loc[subset, "harm_impl"] - debug[subset].lt(0).astype(float)
    fixed = {"skills_vs_other_level": {"skills": 1, "other": -1,
             "skill_context": high[subset].mean(), "other_context": -high[subset].mean()}}
    rows.extend(_contrast(restricted, d, fixed, "same_rating_debug", "gap"))
    checks = f.AIWorkNext.fillna("").str.split(";")
    extended = pd.get_dummies(f[["AISentiment", "AITrust", "JobDifficulty", "JobSat"]].astype(
                              "string").fillna("Missing"),
                              drop_first=True, dtype=float)
    for j, option in enumerate(["Run it locally", "Compare against codebase context",
                                "Inspect tests/security implications"]):
        extended[f"check_{j}"] = checks.map(lambda ans: option in ans).astype(float)
    extended["steps_missing"] = f.AIWorkNext.isna().astype(float)
    rows.extend(_contrast(pd.concat([design, extended], axis=1), f.D, tests,
                          "concurrent", "gap"))
    return rows


def _workflow(a, scenario):
    checks = [a["AIWork" + col].fillna("").str.split(";").map(lambda ans: scenario in ans)
              for col in ("CurrentlyUse", "ExpectMore", "ExpectLess", "DoNotPlanToUse",
                          "NotInWorkflow")]
    current, more, less, no_plan, outside = checks
    valid = (current | more | less) & ~(more & less) & ~no_plan & ~outside
    return valid, more.astype(float), less.astype(float), current


def _expectations(a, x, out):
    valid_d, more_d, less_d, current_d = _workflow(a, "Debugging, troubleshooting, or refactoring code")
    use_d = a["use_Debugging/refactoring"]
    sat_d = a["sat_Debugging/refactoring"]
    paired = use_d.ge(2) & sat_d.notna()
    impl, debug = a.harm_impl.eq(1), sat_d.lt(0)
    design = x.assign(debug_very=use_d.eq(3).astype(float),
                      impl_only=(impl & ~debug).astype(float),
                      debug_only=(debug & ~impl).astype(float),
                      both=(impl & debug).astype(float))
    groups = np.select([impl & ~debug, debug & ~impl, impl & debug],
                       ["implementation_only", "debugging_only", "both"], default="neither")
    tests = {"implementation_only_vs_neither": {"impl_only": 1}}
    rows, cells, flow = [], [], []
    for area in ("familiar", "unfamiliar"):
        where = "a familiar area" if area == "familiar" else "an unfamiliar area"
        ok, more_i, less_i, current_i = _workflow(a, "Generating code in " + where)
        base = paired & ok & valid_d
        masks = {area: base}
        if area == "familiar":
            masks["equal_usefulness"] = base & a.use_Implementation.eq(use_d)
            masks["current_both"] = base & current_i & current_d
            direction_i = (more_i + less_i).eq(1)
            direction_d = (more_d + less_d).eq(1)
            explicit = base & direction_i & direction_d
            current_only = base & ~direction_i & ~direction_d
            delta = (more_i - more_d).loc[explicit]
            # With explicit directions on both tasks the decrease contrast is its negative.
            assert np.array_equal(delta, (less_d - less_i).loc[explicit])
            result = _contrast(design.loc[explicit], delta, tests, "explicit_more", "delta")[0]
            result.update(eligible_n=int(base.sum()), current_only_both=int(current_only.sum()),
                          one_direction=int((base & (direction_i ^ direction_d)).sum()),
                          implementation_only=int((explicit & impl & ~debug).sum()),
                          neither=int((explicit & ~impl & ~debug).sum()))
            pd.DataFrame([result]).to_csv(out / "workflow_direction.csv", index=False)
        # Require no decline on any eligible reference task, including debugging.
        strict = base & impl & a.harm_oth.eq(0)
        assert not (strict & debug).any()
        flow.append(dict(area=area, paired=int(paired.sum()), code_valid=int((paired & ok).sum()),
                         debug_valid=int((paired & valid_d).sum()), both_valid=int(base.sum()),
                         impl_only_all_eligible=int(strict.sum()),
                         code_more_impl_only_all_eligible=int(more_i.loc[strict].sum())))
        for name, idx in masks.items():
            data = pd.DataFrame(dict(group=groups, code=more_i, debug=more_d,
                                     delta=more_i-more_d, less_code=less_i, less_debug=less_d,
                                     less_delta=less_i-less_d), index=a.index).loc[idx]
            tab = data.groupby("group").agg(n=("code", "size"), code_more=("code", "sum"),
                                            debug_more=("debug", "sum"), mean_delta=("delta", "mean"),
                                            code_less=("less_code", "sum"), debug_less=("less_debug", "sum"),
                                            mean_less_delta=("less_delta", "mean"))
            tab["model"] = name
            cells.append(tab.reset_index())
            for direction, prefix in (("more", ""), ("less", "less_")):
                for target in ("delta", "code", "debug"):
                    rows.extend(_contrast(design.loc[idx], data[prefix + target], tests,
                                          name + "_" + direction, target))
    pd.concat(cells, ignore_index=True).to_csv(out / "workflow_cells.csv", index=False)
    pd.DataFrame(flow).to_csv(out / "workflow_flow.csv", index=False)
    return rows


def _proportional_benchmark(a, x, out):
    """Apply the other-task multiplier to both optional-use component rates."""
    beta, left, e, df = _fit(x, a[["harm_impl", "harm_oth"]])
    rows = []
    def standardize(name):
        z = x.mean()
        for label in ("team_encouraged", "approved_guidance", "expected", "evaluated"):
            z[label] = float(label == name)
        v = z.to_numpy()
        return v @ beta, (v @ left)[:, None] * e

    (i0, b0), v0 = standardize("optional")
    for name in ("expected", "evaluated"):
        (ic, bc), vc = standardize(name)
        scale = bc/b0
        d_scale = (vc[:, 1] - scale*v0[:, 1])/b0
        change = (ic-bc) - (i0-b0)
        shared = (i0-b0) * (scale-1)
        departure = ic - i0*scale
        d_departure = vc[:, 0] - scale*v0[:, 0] - i0*d_scale
        d_shared = (scale-1)*(v0[:, 0]-v0[:, 1]) + (i0-b0)*d_scale
        assert np.allclose(change, shared+departure)
        assert np.allclose(d_departure+d_shared, vc[:, 0]-vc[:, 1]-v0[:, 0]+v0[:, 1])
        for term, estimate, influence in [
            ("fitted", change, d_departure+d_shared), ("common", shared, d_shared),
            ("departure", departure, d_departure)
        ]:
            se = np.linalg.norm(influence)
            half = t.ppf(0.975, df)*se
            rows.append(dict(context=name, term=term, multiplier=scale, n=len(a),
                             estimate_pp=100*estimate, se_pp=100*se, lo_pp=100*(estimate-half),
                             hi_pp=100*(estimate+half)))
    pd.DataFrame(rows).to_csv(out / "proportional_benchmark.csv", index=False)


def examine_patterns(g, out):
    a = g["a"]
    x = pd.concat([g["one"], g["ctx"], g["cov"]], axis=1)
    _proportional_benchmark(a, x, out)
    rows = _avoidance(a, x, out) + _expectations(a, x, out)
    estimates = pd.DataFrame(rows)
    include = ((estimates.model.isin(["avoidance", "binary"]) & estimates.outcome.eq("gap"))
               | (estimates.model.isin(["familiar_more", "familiar_less"]) & estimates.outcome.eq("delta")))
    assert include.sum() == 7
    estimates.loc[include, "holm_7"] = _holm(estimates.loc[include, "p"].to_numpy())
    for name, sub in estimates.groupby(["model", "contrast"]):
        if len(sub) == 3:
            v = sub.estimate_pp.to_numpy()
            assert np.isclose(v[0], v[1] - v[2])
    estimates.to_csv(out / "pattern_estimates.csv", index=False)
