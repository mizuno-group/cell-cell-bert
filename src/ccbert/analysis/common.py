"""Statistics shared by the analyses (scripts 15-22).

Three-way ANOVA of the encoder configurations (entity representation x classifier x pre-training) with planned
contrasts, Holm adjustment, Welch comparisons between training data and a train_data x configuration ANOVA.

@Author: Mei Yoshikawa
"""

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

STRATEGIES = ["R", "B"]
METHODS = ["CLS", "ENT", "HYB"]
PRETRAINS = ["base", "CPT"]
MODELS = [f"{s}-{m}-{p}" for s in STRATEGIES for p in PRETRAINS for m in METHODS]
SUFFIX = {"R": "replacement", "B": "boundary"}

FACTORS = ("strategy", "method", "pretrain")
LEVELS = {"strategy": STRATEGIES, "method": METHODS, "pretrain": PRETRAINS}
RHS = "*".join(f"C({f},Sum)" for f in FACTORS)
TERM_ORDER = ["strategy", "method", "pretrain", "strategy:method", "strategy:pretrain",
              "method:pretrain", "strategy:method:pretrain"]
TRAIN_DATA = ["pubmed", "pubmed_semmed"]
TRAIN_LABEL = {"pubmed": "PubMed", "pubmed_semmed": "PubMed+SemMed"}
# Difference = first - second (pubmed_semmed - pubmed)
TRAIN_PAIRS = [("pubmed_semmed", "pubmed")]

COLOR_PRETRAIN = {"base": "#2a78d6", "CPT": "#eb6834"}
COLOR_INK = "#333333"
COLOR_LORA = {"pubmed": "#94d6c2", "pubmed_semmed": "#009E73"}


def norm_term(t):
    t = t.replace(" ", "")
    for f in list(FACTORS) + ["seed"]:
        t = t.replace(f"C({f},Sum)", f)
    return t

def anova(df, value):
    """Type III ANOVA of the full three-factor model (no blocking), plus p-values with seed as a block."""
    d = df.rename(columns={value: "y"})
    fit = smf.ols(f"y ~ {RHS}", data=d).fit()
    aov = sm.stats.anova_lm(fit, typ=3)
    aov.index = [norm_term(i) for i in aov.index]
    ss_res = float(aov.loc["Residual", "sum_sq"])

    fit_blk = smf.ols(f"y ~ {RHS} + C(seed,Sum)", data=d).fit()
    aov_blk = sm.stats.anova_lm(fit_blk, typ=3)
    aov_blk.index = [norm_term(i) for i in aov_blk.index]

    rows = []
    for term in TERM_ORDER:
        ss = float(aov.loc[term, "sum_sq"])
        rows.append(dict(term=term, df=int(aov.loc[term, "df"]), F=float(aov.loc[term, "F"]),
                         p=float(aov.loc[term, "PR(>F)"]),
                         # All factors are manipulated and there is no block, so generalized eta^2 = SS/(SS+SS_res)
                         eta2_G=ss / (ss + ss_res),
                         p_seed_block=float(aov_blk.loc[term, "PR(>F)"])))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out, float(fit.mse_resid), float(fit.df_resid)

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (len(p) - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj

def sign(level, a, b):
    return 1.0 if level == a else -1.0 if level == b else 0.0

def cell_contrast(cells, weights, mse, df_res, family, name):
    """Estimate, 95% CI and t-test of sum(w * cell mean), using the residual variance of the full model."""
    w = np.array([weights(c) for c in cells.index])
    if not np.isclose(w.sum(), 0.0):
        raise ValueError(f"Contrast weights must sum to 0: {name}")
    est = float((w * cells["mean"]).sum())
    se = float(np.sqrt(mse * (w ** 2 / cells["n"]).sum()))
    t = est / se
    tcrit = stats.t.ppf(0.975, df_res)
    return dict(family=family, contrast=name, diff=est, ci_lo=est - tcrit * se, ci_hi=est + tcrit * se,
                t=t, p=2 * stats.t.sf(abs(t), df_res))

def level_pairs(factor):
    """(a, b) pairs. The difference is a - b, i.e. later level minus earlier level (CPT - base, B - R, ENT - CLS)."""
    lv = LEVELS[factor]
    return [(b, a) for a, b in itertools.combinations(lv, 2)]

def contrasts(df, value, mse, df_res):
    cells = df.groupby(list(FACTORS))[value].agg(mean="mean", n="count")
    key = dict(zip(FACTORS, range(3)))
    rows = []

    # Main effects: difference between levels, averaged over the other factors
    for f in FACTORS:
        for a, b in level_pairs(f):
            k_a = sum(1 for c in cells.index if c[key[f]] == a)
            k_b = sum(1 for c in cells.index if c[key[f]] == b)
            rows.append(cell_contrast(
                cells, lambda c: (c[key[f]] == a) / k_a - (c[key[f]] == b) / k_b,
                mse, df_res, "main", f"{f}: {a}-{b}"))

    # Two-way interactions (difference of differences): how much larger the effect of f2 (a2-b2) is at f1=a1
    # than at f1=b1, averaged over the remaining factor
    for f1, f2 in [("strategy", "pretrain"), ("strategy", "method"), ("method", "pretrain")]:
        other = [f for f in FACTORS if f not in (f1, f2)][0]
        n_other = len(LEVELS[other])
        for a1, b1 in level_pairs(f1):
            for a2, b2 in level_pairs(f2):
                rows.append(cell_contrast(
                    cells, lambda c: sign(c[key[f1]], a1, b1) * sign(c[key[f2]], a2, b2) / n_other,
                    mse, df_res, "interaction",
                    f"{f2} ({a2}-{b2}) | {f1}={a1} minus {f1}={b1}"))

    # Breakdown of the three-way interaction: strategy x pretrain difference of differences per method
    for m in METHODS:
        rows.append(cell_contrast(
            cells, lambda c: (c[key["method"]] == m) * sign(c[key["strategy"]], "B", "R")
            * sign(c[key["pretrain"]], "CPT", "base"),
            mse, df_res, "interaction_by_method",
            f"pretrain (CPT-base) | strategy=B minus strategy=R, method={m}"))

    # Simple effects: effect of each factor with the other two fixed
    for f in FACTORS:
        others = [g for g in FACTORS if g != f]
        for fixed in itertools.product(*[LEVELS[g] for g in others]):
            cond = dict(zip(others, fixed))
            label = "-".join(cond[g] for g in FACTORS if g in cond)
            for a, b in level_pairs(f):
                rows.append(cell_contrast(
                    cells, lambda c: all(c[key[g]] == v for g, v in cond.items()) * sign(c[key[f]], a, b),
                    mse, df_res, f"simple_{f}", f"{f}: {a}-{b} | {label}"))

    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for idx in out.groupby("family").groups.values():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"])
    return out

def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""

def welch(x, y):
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean()
    h = stats.t.ppf(0.975, dof) * se
    return dict(diff=diff, ci_lo=diff - h, ci_hi=diff + h, t=diff / se, p=2 * stats.t.sf(abs(diff / se), dof))

def compare_train_data(df, value):
    """Welch tests between training data per configuration; Holm over the 12 configurations per comparison (a-b)."""
    rows = []
    for a, b in TRAIN_PAIRS:
        sub = []
        for model in MODELS:
            x = df[(df.train_data == a) & (df.model == model)][value].to_numpy()
            y = df[(df.train_data == b) & (df.model == model)][value].to_numpy()
            sub.append(dict(comparison=f"{a} - {b}", model=model, **welch(x, y)))
        sub = pd.DataFrame(sub)
        sub["p_holm"] = holm(sub["p"])
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)

def anova_train_data(df, value):
    """Two-way ANOVA (Type III) of train_data x configuration (12): does the training-data effect depend on it?"""
    d = df.rename(columns={value: "y"})
    fit = smf.ols("y ~ C(train_data,Sum)*C(model,Sum)", data=d).fit()
    aov = sm.stats.anova_lm(fit, typ=3)
    # Some statsmodels versions put spaces in term names ("C(train_data, Sum)"), so strip them
    aov.index = [i.replace(" ", "") for i in aov.index]
    ss_res = float(aov.loc["Residual", "sum_sq"])
    rows = []
    for term, name in (("C(train_data,Sum)", "train_data"), ("C(model,Sum)", "model"),
                       ("C(train_data,Sum):C(model,Sum)", "train_data:model")):
        ss = float(aov.loc[term, "sum_sq"])
        rows.append(dict(term=name, df=int(aov.loc[term, "df"]), F=float(aov.loc[term, "F"]),
                         p=float(aov.loc[term, "PR(>F)"]), eta2_G=ss / (ss + ss_res)))
    return pd.DataFrame(rows), float(fit.df_resid)

class _Tee:
    """Helper that writes print() output to stdout and to a file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()
