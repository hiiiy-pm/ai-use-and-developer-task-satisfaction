"""Generate publication figures from aggregate survey counts and fitted estimates."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

# Physical dimensions are in points. All five figures have a 190 mm design width.
W = 190 * 72 / 25.4
INK, SUB = "#142A36", "#405461"
RULE, LIGHT = "#CBD5D9", "#EEF3F5"
BLUE, COPPER, SEA = "#0B638F", "#AD471D", "#08685E"
BERRY = "#913F67"
GOLD, LAGOON = "#EDAB60", "#83CBC2"
GROUPS = [("expected", "Expected", BLUE, "o"), ("evaluated", "Evaluated", COPPER, "s")]
TITLES = {"Debugging/refactoring": "Debug / refactor",
          "Architecture exploration": "Explore architecture"}


def _page(height):
    fig = plt.figure(figsize=(W / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def _text(ax, x, y, label, size=8.8, align="left", bold=False, color=INK, **kw):
    return ax.text(x, y, label, fontsize=size, color=color, va="center", ha=align,
                   weight="bold" if bold else "normal", zorder=8, **kw)


def _line(ax, x, y, xx, yy, color=RULE, lw=.62, z=1, ls="-"):
    ax.plot([x, xx], [y, yy], color=color, lw=lw, zorder=z, ls=ls,
            solid_capstyle="butt", dash_capstyle="butt")


def _box(ax, x, y, width, height, color, z=0):
    ax.add_patch(Rectangle((x, y), width, height, edgecolor="none",
                           facecolor=color, zorder=z))


def _point(ax, x, y, color, marker="o", size=5.8, hollow=False):
    ax.plot(x, y, marker=marker, ms=size, mec=color, mew=1.12, lw=0,
            mfc="white" if hollow else color, zorder=6)


def _head(ax, x, y, letter, title):
    _text(ax, x, y-.9, letter, 11.7, bold=True)
    _text(ax, x+15, y, title, 9.45, bold=True)


def _fmt(value, sign=False):
    return (f"{value:+.2f}" if sign else f"{value:.2f}").replace("-", "−")


def _scale(x, w, low, high):
    return lambda v: x + w * (v - low) / (high - low)


def _whisker(ax, scale, y, est, lo, hi, color, marker, size=5):
    assert lo <= est <= hi
    _line(ax, scale(lo), y, scale(hi), y, color, 1.25, 4)
    for val in [lo, hi]:
        _line(ax, scale(val), y-2.45, scale(val), y+2.45, color, .89, 4)
    _point(ax, scale(est), y, color, marker, size)


def _ticks(ax, scale, ticks, start, end, baseline=True):
    for n in ticks:
        base = n == 0 and baseline
        _line(ax, scale(n), start, scale(n), end, SUB if base else RULE,
              .87 if base else .46)
        _text(ax, scale(n), end+10, str(n).replace("-", "−"), 8.4, "center", color=SUB)


def _save(fig, folder, number):
    fig.savefig(folder / f"Figure_{number}.pdf", format="pdf",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def _tasks(main, r, folder):
    names = pd.read_csv(main / "task_gap.csv").set_index("task")
    freq = pd.read_csv(r / "satisfaction_by_task.csv").set_index("task").loc[names.index]
    counts = pd.read_csv(r / "matched_tasks.csv")
    compared = counts.query("group == 'all'").set_index("reference")
    assert np.allclose(freq.decreased_pct, 100 * names.harm_share)
    assert freq.index[0] == "Implementation" and np.array_equal(freq.n, names.useful_paired)
    assert set(freq.index[1:]) == set(compared.index)
    fig, ax = _page(222)
    _head(ax, 3, 11, "a", "All eligible ratings")
    _head(ax, 311, 11, "b", "Paired with implementation")
    _line(ax, 301, 3, 301, 217)
    # Adjacent swatches distinguish both strengths of decline and improvement.
    for x, label, colors in [(4, "Decline", [COPPER, GOLD]), (88, "No change", ["#D6DFE4"]),
                             (173, "Improvement", [LAGOON, SEA])]:
        for j, c in enumerate(colors):
            _box(ax, x+8*j, 26, 7.6, 8, c)
        _text(ax, x+8*len(colors)+4, 30, label, 8.5)
    for x, m, c, name in [(315, "o", BERRY, "Implementation only"),
                           (433, "s", SEA, "Other task only")]:
        _point(ax, x, 30, c, m, 5.1)
        _text(ax, x+7, 30, name, 8.45)
    for x, name, ha in [(4,"Activity","left"), (126,"n","right"),
                        (165,"Down","right"), (292,"Up","right"), (535,"Pairs","right")]:
        _text(ax, x, 49, name, 8.5, ha, True)
    _text(ax, 399, 49, "Decline on just one task (%)", 8.5, "center", True)
    _line(ax, 4, 57, 293, 57)
    _line(ax, 310, 57, 535, 57)
    scale = _scale(321, 151, 0, 14)
    _ticks(ax, scale, [0, 4, 8, 12], 80.5, 197, False)
    _box(ax, 2, 60, 292, 18, "#F9F0E8")
    _text(ax, 311, 69, "Reference activity for every pair", 8.45, color=SUB)
    for j, (key, row) in enumerate(freq.iterrows()):
        y = 69 + 19.6*j
        _text(ax, 4, y, TITLES.get(key,key), 8.55, bold=j == 0)
        _text(ax, 126, y, f"{int(row.n):,}", 8.5, "right")
        _text(ax, 165, y, f"{row.decreased_pct:.1f}%", 8.5, "right", j == 0)
        x = 171
        values = [row.greatly_decreased, row.somewhat_decreased, row.unchanged,
                  row.somewhat_improved, row.greatly_improved]
        assert sum(values) == row.n
        for n, c in zip(values, [COPPER, GOLD, "#D6DFE4", LAGOON, SEA]):
            w = n / row.n * 81
            _box(ax, x, y-5.7, w, 11.4, c, 2)
            x += w
        _text(ax, 292, y, f"{row.improved_pct:.1f}%", 8.5, "right", j == 0)
        if not j:
            continue
        p = compared.loc[key]
        forward, reverse = 100 * p.implementation_only / p.n, 100 * p.reference_only / p.n
        assert forward > reverse
        _line(ax, scale(reverse), y, scale(forward), y, "#91A6B0", 1.35, 3)
        for v, col, marker, pad, ha in [(reverse, SEA, "s", -6, "right"),
                                         (forward, BERRY, "o", 6, "left")]:
            _point(ax, scale(v), y, col, marker, 5.5)
            _text(ax, scale(v)+pad, y, f"{v:.1f}", 8.45, ha, bbox={"fc":"white","ec":"none","pad":.2})
        _text(ax, 535, y, f"{int(p.n):,}", 8.5, "right")
    _line(ax, 4, 197, 293, 197)
    _text(ax, 4, 208, "Darker segments indicate greater reported change.", 8.4, color=SUB)
    _line(ax, 311, 197, 535, 197)
    _save(fig, folder, 1)

def _ribbon(ax, x0, x1, y0, y1, h, color, level):
    left, right = x0+.46*(x1-x0), x1-.46*(x1-x0)
    v = [(x0,y0), (left,y0), (right,y1), (x1,y1), (x1,y1+h), (right,y1+h),
         (left,y0+h), (x0,y0+h), (x0,y0)]
    c = [Path.MOVETO] + [Path.CURVE4]*3 + [Path.LINETO] + [Path.CURVE4]*3 + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v,c), facecolor=color, edgecolor="white", lw=.4, zorder=level))


def _directions(main, r, folder):
    pair = pd.read_csv(r / "paired_responses.csv").set_index("context").loc["all"]
    estimates = pd.read_csv(r / "task_sensitivity.csv").set_index(["context", "spec"])
    h = (pair.positive + pair.all_declined) / pair.n
    forward, reverse = pair.forward_share, pair.reverse_share
    both = h - forward
    other = both + reverse
    neither = 1 - h - reverse
    assert np.isclose(both+neither+forward+reverse,1)
    base = pd.read_csv(main / "descriptive_by_context.csv")
    assert np.isclose(np.average(base.other_harm, weights=base.n), other)
    fig, ax = _page(224)
    _head(ax, 3, 11, "a", "Observed pairs")
    _head(ax, 242, 11, "b", "Adjusted differences from optional use")
    _line(ax, 232, 3, 232, 219)
    _text(ax, 5, 31, "Implementation", 8.7, bold=True)
    _text(ax, 222, 31, "Other task", 8.7, "right", True)
    _text(ax, 5, 45, f"Decline  {100*h:.2f}%", 8.4)
    _text(ax, 222, 45, f"Decline  {100*other:.2f}%", 8.4, "right")
    x0, x1, top, length, space = 12, 215, 54, 121, 24
    for x, p in [(x0-5,h),(x1,other)]:
        _box(ax,x,top,5,length*p,INK,4)
        _box(ax,x,top+length*p+space,5,length*(1-p),"#90A3AD",4)
    yi, yr = top+length*h+space, top+length*other+space
    _ribbon(ax, x0,x1,top,top,both*length,"#879CA7",2)
    _ribbon(ax, x0,x1,yi+length*reverse,yr+length*forward,neither*length,"#E6EDF0",1)
    _ribbon(ax, x0,x1,top+both*length,yr,forward*length,BERRY,3)
    _ribbon(ax, x0,x1,yi,top+length*both,reverse*length,SEA,4)
    for i,(label,v,c) in enumerate([("Implementation only",forward,BERRY),
                                     ("Other task only",reverse,SEA),
                                     ("Both tasks",both,"#879CA7"),
                                     ("Neither task",neither,"#FDFEFE")]):
        y = 121+i*17
        _box(ax,30,y-3.8,8,7.6,c,4)
        if i==3:
            ax.add_patch(Rectangle((30,y-3.8),8,7.6,facecolor="#E6EDF0",edgecolor=SUB,lw=.6,zorder=5))
        _text(ax,44,y,label,8.55, bold=i<2)
        _text(ax,196,y,f"{100*v:.2f}%",8.55,"right",i<2)
    _text(ax,5,212,f"No decline  {100*(1-h):.2f}%",8.4)
    _text(ax,222,212,f"No decline  {100*(1-other):.2f}%",8.4,"right")
    for x, (_, label, col, mark) in zip([249,364], GROUPS):
        _point(ax,x,31,col,mark,5.3)
        _text(ax,x+8,31,label+" use",8.65)
    scale = _scale(348,143,-1,10)
    _box(ax,241,143,294,42,"#EEF3F5")
    _ticks(ax,scale,[0, 2, 4, 6, 8, 10],44,190)
    for j,(code,label) in enumerate([
        ("implementation_only_in_pair","Implementation\nonly"),
        ("reference_only_in_pair","Other task\nonly"),
        ("main","Net difference")]):
        y = 65 + j*49
        _text(ax,244,y,label,8.8,bold=j==2,linespacing=1.25)
        for k,(key,_,col,marker) in enumerate(GROUPS):
            yy = y + (k-.5)*15
            p = estimates.loc[key,code]
            _whisker(ax,scale,yy,p.estimate_pp,p.lo_pp,p.hi_pp,col,marker,5.15)
            _text(ax,534,yy,_fmt(p.estimate_pp,True),8.8,"right",j==2)
    _text(ax,421,215,"Percentage points",8.45,"center",color=SUB)
    _save(fig,folder,2)


def _contexts(main, r, folder):
    levels = pd.read_csv(r / "standardized_components.csv").set_index("context")
    coefficients = pd.read_csv(main / "main_models.csv")
    change = coefficients.query("outcome == 'D' and lo95 == lo95").set_index("context")
    fig, ax = _page(303)
    _head(ax, 3, 10, "a", "Standardized decline rates")
    _head(ax, 311, 10, "b", "Gap relative to optional use")
    _line(ax, 300, 3, 300, 190)
    _point(ax,9,30,SUB,"o",5,True)
    _text(ax,17,30,"Other tasks",8.5)
    _point(ax,94,30,INK,"o",5)
    _text(ax,102,30,"Implementation",8.5)
    _line(ax,197,30,216,30,"#6D838F",1.9)
    _text(ax,222,30,"Gap",8.5)
    _text(ax,311,30,"Difference (pp)",8.45,color=SUB)
    _text(ax,534,30,"Estimate [95% CI]",8.45,"right",True)
    a, b = _scale(91,193,0,26), _scale(312,119,-3,10)
    _box(ax,2,39,293,22,"#F0F4F5")
    _box(ax,305,39,231,22,"#F0F4F5")
    _ticks(ax,a,[0,5,10,15,20,25],39,160,False)
    _ticks(ax,b,[-2,0,2,4,6,8,10],39,160)
    keypairs = [("optional","Optional",SUB,"D"),("team_encouraged","Encouraged",SUB,"D"),
                ("approved_guidance","Tools + guidance",SUB,"D"),*GROUPS]
    for i,(key,name,col,mark) in enumerate(keypairs):
        y = 50+24.6*i
        p = levels.loc[key]
        left, right = p.reference*100, p.implementation*100
        _text(ax,3,y,name,8.65,bold=i>=3)
        _line(ax,a(left),y,a(right),y,col,1.55,3)
        _point(ax,a(left),y,col,"o",5.6,True)
        _point(ax,a(right),y,col,"o",5.6)
        _text(ax,a(left)-5.6,y,f"{left:.1f}",8.4,"right", bbox={"fc":"#F0F4F5" if not i else "white","ec":"none","pad":.2})
        _text(ax,a(right)+5.6,y,f"{right:.1f}",8.4, bbox={"fc":"#F0F4F5" if not i else "white","ec":"none","pad":.2})
        if key == "optional":
            _point(ax,b(0),y,SUB,"D",4.2,True)
            _text(ax,534,y,"Reference",8.55,"right",color=SUB)
            continue
        c = change.loc[key]
        est, lower, upper = 100*np.array([c.coef,c.lo95,c.hi95])
        assert np.isclose(est,p.difference_pp-levels.loc["optional","difference_pp"])
        _whisker(ax,b,y,est,lower,upper,col,mark)
        _text(ax,534,y,f"{_fmt(est)} [{_fmt(lower)}, {_fmt(upper)}]",8.4,"right",i>=3)
    _text(ax,188,185,"Reported decline (%)",8.5,"center",color=SUB)
    _text(ax,370,185,"Percentage points",8.5,"center",color=SUB)
    scale_check = pd.read_csv(r / "proportional_benchmark.csv").set_index(["context", "term"])
    _line(ax, 3, 200, 535, 200)
    _head(ax, 3, 215, "c", "Does the gap exceed a common proportional increase?")
    _text(ax, 534, 215, "Percentage points", 8.5, "right", color=SUB)
    _text(ax, 3, 236, "Context", 8.5, bold=True)
    _text(ax, 98, 236, "Fitted", 8.5, "right", True)
    _text(ax, 180, 236, "Benchmark", 8.5, "right", True)
    _text(ax, 303, 236, "Fitted minus benchmark", 8.5, "center", True)
    _text(ax, 534, 236, "Estimate [95% CI]", 8.5, "right", True)
    departures = _scale(208, 190, -10, 10)
    _box(ax, 2, 244, 534, 20, "#F0F4F5")
    _ticks(ax, departures, [-10, -5, 0, 5, 10], 244, 286)
    for i, (key, name, color, mark) in enumerate(GROUPS):
        y = 254 + 22*i
        fitted = scale_check.loc[key, "fitted"].estimate_pp
        common = scale_check.loc[key, "common"].estimate_pp
        diff = scale_check.loc[key, "departure"]
        assert np.isclose(fitted - common, diff.estimate_pp)
        _text(ax, 3, y, name, 8.65, bold=True)
        _text(ax, 98, y, _fmt(fitted), 8.55, "right")
        _text(ax, 180, y, _fmt(common), 8.55, "right")
        _whisker(ax, departures, y, diff.estimate_pp, diff.lo_pp, diff.hi_pp, color, mark)
        _text(ax, 534, y, f"{_fmt(diff.estimate_pp)} [{_fmt(diff.lo_pp)}, {_fmt(diff.hi_pp)}]",
              8.5, "right", True)
    _save(fig,folder,3)

def _changes(main, r, folder):
    changes = pd.read_csv(r / "reference_changes.csv").set_index(["family","context","task"])
    fitted = pd.read_csv(r / "contrasts.csv").set_index(["context","test"])
    tasks = ["Design", "Review", "Debugging/refactoring", "Documentation",
             "Architecture exploration", "Communication"]
    fig, ax = _page(264)
    _head(ax, 135, 10, "a", "Switch reference")
    _head(ax, 339, 10, "b", "Restrict respondents")
    _text(ax,135,26,"Same people, one named task",8.65,color=SUB)
    n_all = int(fitted.loc[("expected", "Review fixed_all7"), "n"])
    _text(ax,339,26,f"Same task, {n_all:,} eligible on all seven",8.65,color=SUB)
    _line(ax,331,3,331,238)
    _text(ax,3,46,"Reference task",8.5,bold=True)
    _text(ax,127,46,"Pair n",8.5,"right",True)
    for i, task in enumerate(tasks):
        y = 71 + i*27.6
        _text(ax,3,y,TITLES.get(task,task),8.5)
        _text(ax,127,y,f"{int(changes.loc[('reference','expected',task),'n']):,}",8.45,"right")
        _line(ax,3,y-13.8,127,y-13.8)
    _line(ax,3,222.8,127,222.8)
    for offset,family in [(135,"reference"),(339,"population")]:
        for k,(ctx,name,_,marker) in enumerate(GROUPS):
            left = offset+97.7*k
            mid = left+47.25
            _point(ax,mid-28,46,INK,marker,4.1)
            _text(ax,mid-20,46,name,8.5,bold=True)
            x = _scale(left+10,74.5,-12,12)
            for i,task in enumerate(tasks):
                row = changes.loc[family,ctx,task]
                a,b = ("variable","fixed") if family=="reference" else ("fixed","fixed_all7")
                contrast = lambda stage: fitted.loc[(ctx, task+" "+stage), "estimate"]
                assert np.isclose(contrast(b)-contrast(a),row.estimate_pp)
                assert -12 <= row.lo_pp <= row.hi_pp <= 12
                y = 71+i*27.6
                value = row.estimate_pp
                white = np.array(to_rgb("#F6F8F9"))
                tint = np.array(to_rgb("#136D9D" if value < 0 else "#D5771C"))
                mix = min(abs(value)/7,1)*.53
                _box(ax,left,y-12.8,94.5,25.6,white*(1-mix)+tint*mix)
                _text(ax,mid,y-5.1,_fmt(value,True),8.75,"center",True)
                _line(ax,x(0),y+.9,x(0),y+11.6,SUB,.68,2)
                _whisker(ax,x,y+6.4,value,row.lo_pp,row.hi_pp,INK,marker,3.75)
            for pos in [-12,0,12]:
                _text(ax,x(pos),233,str(pos).replace("-","−"),8.4,"center",color=SUB)
    _text(ax,3,253,"Change in contrast (pp)",8.5,bold=True)
    _text(ax,177,253,"Smaller",8.4,"right",color=SUB)
    for j in range(15):
        shade = np.array(to_rgb("#136D9D" if j < 7 else "#D5771C"))
        strength = abs(j-7)/7*.53
        _box(ax,184+j*6.7,249,6.7,8,(1-strength)*np.array(to_rgb("#F6F8F9"))+strength*shade)
    _text(ax,292,253,"Larger",8.4,color=SUB)
    _line(ax,385,253,410,253,INK,1.2)
    _point(ax,397.5,253,INK,"o",3.75)
    _text(ax,417,253,"Estimate and 95% CI",8.4)
    _save(fig, folder, 4)

def _support(main, r, folder):
    histogram = pd.read_csv(r / "score_distribution.csv")
    overlap = pd.read_csv(r / "background_overlap.csv").set_index(["comparison","context"])
    shared = pd.read_csv(r / "shared_range_estimates.csv").query("scope == 'shared'")
    fig, ax = _page(241)
    _line(ax,268.5,3,268.5,219)
    for i,(key,label,col,_) in enumerate(GROUPS):
        left = 3+i*273
        x = _scale(left+30,222,0,1)
        _head(ax,left,10,"ab"[i],label+" vs optional use")
        limits = overlap.loc[key,"optional"]
        low, high = limits.overlap_low, limits.overlap_high
        selected = shared.loc[shared.comparison==key].iloc[0]
        middle = 112
        _box(ax,x(low),46,x(high)-x(low),132,"#E0EEE9")
        for edge in [low,high]:
            _line(ax,x(edge),46,x(edge),178,"#39816F",.75,3,(0,(2.4,2)))
        for j, (ctx,name,color,sign) in enumerate([
            ("optional","Optional",INK,-1),(key,label,col,1)]):
            cohort = overlap.loc[key,ctx]
            series = histogram[(histogram.comparison==key)&(histogram.context==ctx)]
            assert np.isclose(series.n.sum(),cohort.n) and np.allclose(series.right-series.left,.05)
            keep = selected.n-selected.context_n if not j else selected.context_n
            assert np.isclose(keep/cohort.n,cohort.fraction_in_overlap)
            for ratio in [.10,.20]:
                y = middle+sign*ratio*288
                _line(ax,x(0),y,x(1),y,"#B8C8CE",.53)
                _text(ax,x(0)-4,y,f"{ratio:.0%}",8.4,"right",color=SUB)
            for row in series.itertuples():
                f = row.n / cohort.n
                assert f < .23
                _box(ax,x(row.left)+.55,middle,x(row.right)-x(row.left)-1.1,sign*f*288,color,2)
            yy = 31 if not j else 212
            _box(ax,left,yy-4,8,8,color)
            _text(ax,left+13,yy,name,8.75,bold=True)
            _text(ax,left+258,yy,f"{int(keep):,} of {int(cohort.n):,} retained ({keep/cohort.n:.1%})",
                  8.5,"right")
        _text(ax,x(0)-4,middle,"0",8.4,"right",color=SUB)
        _line(ax,x(0),middle,x(1),middle,"white",1.2,5)
        for v in np.linspace(0,1,6):
            _line(ax,x(v),178,x(v),181,SUB,.6,4)
            _text(ax,x(v),189,f"{v:.1f}",8.45,"center",color=SUB)
        _line(ax,x(0),178,x(1),178,SUB,.55)
    _line(ax,4,223,534,223)
    _text(ax,4,233,"Horizontal axis",8.45,bold=True)
    _text(ax,84,233,"Fitted context probability",8.45)
    _box(ax,249,229,17,8,"#E0EEE9")
    for edge in [249,266]:
        _line(ax,edge,229,edge,237,"#225B52",.85,4,(0,(2,1)))
    _text(ax,274,233,"Shared central range",8.45)
    _text(ax,533,233,"Bar height = within-group share",8.4,"right",color=SUB)
    _save(fig,folder,5)




def draw_figures(results, figdir):
    main, r = results / "main", results / "contrasts"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.8,
                         "pdf.fonttype": 42, "axes.unicode_minus": True,
                         "figure.dpi": 144, "savefig.bbox": None}):
        for draw in [_tasks, _directions, _contexts, _changes, _support]:
            draw(main, r, figdir)
