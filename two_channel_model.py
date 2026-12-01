"""
Two-channel inferential model of LLM confidence (simulation code).

Companion code for: Kavner, A. "Procedural Readout and Declarative Report: A
Two-Channel Inferential Theory of Metacognition in Large Language Models"
(manuscript submitted for publication).

The model treats confidence in both humans and large language models (LLMs) as
inferential: confidence is computed from cues, not read directly from the
state of knowledge. For an LLM, two channels are distinguished.

  First-order evidence      X ~ N(kappa_i, 1) for the correct answer (2AFC);
                            the response is correct when X > 0.
  Procedural channel        C_p = sigmoid(2 * s * |X|), a readout of the
                            generation-time evidence (token-likelihood margin).
  Declarative channel       Y = rho * X + sqrt(1 - rho^2) * Z + sigma_n * e,
                            Z ~ N(kappa_i, 1) is evidence the declarative
                            channel has that the first-order decision did not
                            use (e.g., further sampling); e is reporting noise.
                            C_d = sigmoid(beta * sign(X) * Y + c), where c is a
                            criterion (bias) shift, e.g., from post-training
                            or elicitation format.

Competing account of verbal confidence ("mimicry"):
                            C_d = sigmoid(beta * (-b_i + xi) + c), driven by
                            population-level item cues b_i (how hard the item
                            looks to the training population), with no access
                            to the model's own evidence X.

Item-level knowledge:       kappa_i = softplus(theta_m - b_i + u_im),
                            b_i ~ N(0, 1) population difficulty,
                            u_im ~ N(0, sigma_u) model-specific knowledge.

Running this file reproduces every simulation reported in the manuscript and
writes results to results.json and figures to ./figures.
"""

import json
import os

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(20261120)
OUT_FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_FIG, exist_ok=True)


# ---------------------------------------------------------------- metrics
def auroc2(conf, correct):
    """Type 2 AUROC: probability that a randomly chosen correct trial has
    higher confidence than a randomly chosen error (ties count one half)."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, bool)
    n1, n0 = correct.sum(), (~correct).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(conf)
    return (r[correct].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece_binned(conf, correct, bins=10):
    """Standard equal-width binned expected calibration error."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def bias(conf, correct):
    """Over/underconfidence: mean confidence minus accuracy."""
    return float(np.mean(conf) - np.mean(correct))


def stratified_auroc2(conf, correct, strata, n_strata=5):
    """Type 2 AUROC computed within quantile strata of a population-level
    difficulty variable and averaged (weighted by stratum size). Removes the
    part of resolution that is explained by between-item difficulty that any
    observer of the item population could know."""
    q = np.quantile(strata, np.linspace(0, 1, n_strata + 1))
    idx = np.clip(np.digitize(strata, q[1:-1]), 0, n_strata - 1)
    vals, w = [], []
    for s in range(n_strata):
        m = idx == s
        a = auroc2(conf[m], correct[m])
        if not np.isnan(a):
            vals.append(a)
            w.append(m.sum())
    return float(np.average(vals, weights=w))


# ---------------------------------------------------------------- generative model
def softplus(x):
    return np.log1p(np.exp(x))


def make_items(n, rng=RNG):
    return rng.normal(0, 1, n)  # population difficulty b_i


def kappa_for(b, theta, sigma_u, rng=RNG):
    return softplus(theta - b + rng.normal(0, sigma_u, b.size))


def first_order(kappa, rng=RNG):
    x = rng.normal(kappa, 1.0)
    return x, x > 0


def procedural(x, s=1.0):
    return expit(2 * s * np.abs(x))


def declarative_readout(x, kappa, rho=0.8, sigma_n=0.5, beta=1.0, c=0.0, rng=RNG):
    z = rng.normal(kappa, 1.0)
    y = rho * x + np.sqrt(1 - rho ** 2) * z + rng.normal(0, sigma_n, x.size)
    return expit(beta * np.sign(x) * y + c)


def declarative_mimicry(b, beta=1.0, c=0.0, sigma_xi=0.5, rng=RNG):
    return expit(beta * (-b + rng.normal(0, sigma_xi, b.size)) + c)


def verbal_categories(conf, k=5):
    """Coarse verbal report: confidence is mapped to k ordered phrases and
    reported at the category midpoint."""
    edges = np.linspace(0.5, 1.0, k + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, k - 1)
    mids = (edges[:-1] + edges[1:]) / 2
    return mids[idx]


# ---------------------------------------------------------------- simulations
def sim_ece_small_sample(reps=2000):
    """S1. Binned ECE for a perfectly calibrated system as a function of n."""
    out = {}
    for n in [50, 100, 200, 500, 1000, 5000]:
        vals = []
        for _ in range(reps):
            p = RNG.uniform(0.5, 1.0, n)
            y = RNG.uniform(size=n) < p
            vals.append(ece_binned(p, y))
        out[n] = {"mean": float(np.mean(vals)), "q95": float(np.quantile(vals, 0.95))}
    return out


def sim_criterion_vs_sensitivity(n=20000):
    """S2. Criterion shifts (c) move calibration and leave type 2 sensitivity
    unchanged; reporting noise (sigma_n) moves sensitivity. Reports are
    scored both as continuous numbers and as five coarse verbal categories."""
    b = make_items(n)
    k = kappa_for(b, theta=0.8, sigma_u=0.8)
    x, corr = first_order(k)
    rows = []
    for sigma_n in [0.3, 1.5]:
        for c in [-0.5, 0.0, 1.0, 2.0]:
            # reuse the same noise draws across c so only c changes
            rng = np.random.default_rng(7)
            cd = declarative_readout(x, k, rho=1.0, sigma_n=sigma_n, c=c, rng=rng)
            rows.append({"sigma_n": sigma_n, "c": c,
                         "bias": bias(cd, corr),
                         "ece": ece_binned(cd, corr),
                         "auroc2": auroc2(cd, corr),
                         "auroc2_verbal5": auroc2(verbal_categories(cd), corr)})
    return rows


def sim_mimicry_vs_readout(n=20000):
    """S3. Two models with different knowledge answer the same items. Total
    resolution vs. resolution within population-difficulty strata."""
    b = make_items(n)
    res = {}
    for label, theta, su in [("model_A", 0.5, 0.8), ("model_B", 1.5, 0.8)]:
        k = kappa_for(b, theta, su)
        x, corr = first_order(k)
        cp = procedural(x)
        cd_r = declarative_readout(x, k, rho=0.8)
        cd_m = declarative_mimicry(b)
        res[label] = {
            "accuracy": float(corr.mean()),
            "procedural": {"auroc2": auroc2(cp, corr), "auroc2_within": stratified_auroc2(cp, corr, b)},
            "readout": {"auroc2": auroc2(cd_r, corr), "auroc2_within": stratified_auroc2(cd_r, corr, b)},
            "mimicry": {"auroc2": auroc2(cd_m, corr), "auroc2_within": stratified_auroc2(cd_m, corr, b)},
        }
    # correlation of the two models' verbal confidence across items
    kA = kappa_for(b, 0.5, 0.8); kB = kappa_for(b, 1.5, 0.8)
    xA, _ = first_order(kA); xB, _ = first_order(kB)
    res["between_model_r"] = {
        "readout": float(np.corrcoef(declarative_readout(xA, kA), declarative_readout(xB, kB))[0, 1]),
        "mimicry": float(np.corrcoef(declarative_mimicry(b), declarative_mimicry(b))[0, 1]),
    }
    return res


def sim_consensuality(n=6000, k_samples=10):
    """S4. Self-consistency (Koriat, 2012) applied to sampled LLM answers.
    Items are split by whether the model's modal answer is correct
    (consensually correct) or wrong (consensually wrong)."""
    b = make_items(n)
    # signed item knowledge: negative values mean a systematic misconception,
    # so the model's modal answer is wrong
    mu = 1.0 - b + RNG.normal(0, 0.8, n)
    samples = RNG.normal(mu[:, None], 1.0, (n, k_samples)) > 0
    p_corr = samples.mean(1)
    x = RNG.normal(mu, 1.0)
    corr = x > 0
    agree = np.where(corr, p_corr, 1 - p_corr)          # share of samples agreeing with the given answer
    token = expit(2 * np.abs(x))                          # procedural readout of the given answer
    # an external verifier with independent evidence about the truth
    verifier = expit(1.5 * np.where(corr, 1, -1) * RNG.normal(0.8, 1.0, n))
    out = {}
    for name, m in [("consensually_correct", p_corr > 0.5), ("consensually_wrong", p_corr < 0.5)]:
        out[name] = {
            "n": int(m.sum()),
            "accuracy": float(corr[m].mean()),
            "consistency_conf_correct": float(agree[m & corr].mean()),
            "consistency_conf_wrong": float(agree[m & ~corr].mean()),
            "token_conf_correct": float(token[m & corr].mean()),
            "token_conf_wrong": float(token[m & ~corr].mean()),
            "verifier_conf_correct": float(verifier[m & corr].mean()),
            "verifier_conf_wrong": float(verifier[m & ~corr].mean()),
        }
    return out


def calibrated_slope(x, corr):
    """Slope a for which expit(2*a*|x|) has the smallest binned ECE."""
    grid = np.linspace(0.1, 1.5, 141)
    return float(grid[int(np.argmin([ece_binned(expit(2 * a * np.abs(x)), corr) for a in grid]))])


def sim_reasoning(n=20000, steps=8, q_confirm=0.3, m_confab=1.0):
    """S5. Reasoning as post-decisional accumulation (Pleskac & Busemeyer,
    2010). Each reasoning step adds evidence about the chosen answer. In the
    verification variant every step samples the model's evidence about the
    truth. In the confirmation variant a step samples that evidence with
    probability q_confirm and otherwise produces confabulated support for the
    answer already chosen (mean m_confab), as in post hoc rationalization."""
    b = make_items(n)
    k = kappa_for(b, 0.8, 0.8)
    x, corr = first_order(k)
    s_ = np.sign(x)
    a = calibrated_slope(x, corr)
    base = expit(2 * a * np.abs(x))
    truthful = RNG.normal(k[:, None], 1.0, (n, steps)) * s_[:, None]
    confab = RNG.normal(m_confab, 1.0, (n, steps))
    use_truth = RNG.uniform(size=(n, steps)) < q_confirm
    out = {"calibration_slope": a,
           "baseline": {"conf_correct": float(base[corr].mean()), "conf_wrong": float(base[~corr].mean()),
                        "auroc2": auroc2(base, corr), "bias": bias(base, corr)}}
    for name, inc in [("verification", truthful), ("confirmation", np.where(use_truth, truthful, confab))]:
        cf = expit(2 * a * (np.abs(x) + inc.sum(1) / np.sqrt(steps)))
        out[name] = {"conf_correct": float(cf[corr].mean()), "conf_wrong": float(cf[~corr].mean()),
                     "delta_correct": float(cf[corr].mean() - base[corr].mean()),
                     "delta_wrong": float(cf[~corr].mean() - base[~corr].mean()),
                     "auroc2": auroc2(cf, corr), "bias": bias(cf, corr)}
    return out


def sim_control(n=20000, penalty=3.0):
    """S6. Control efficiency. Correct answers score +1, errors -penalty,
    abstentions 0, so a calibrated agent should answer only when
    P(correct) > penalty / (1 + penalty). Compares the best threshold on the
    procedural signal (the oracle policy) with a declarative policy that reads
    the same evidence with noise and whose criterion is shifted toward
    answering (c > 0), as post-training that rewards helpfulness would do."""
    b = make_items(n)
    k = kappa_for(b, 0.5, 0.8)
    x, corr = first_order(k)
    cp = expit(2 * calibrated_slope(x, corr) * np.abs(x))

    def score(answer_mask):
        return float(np.where(answer_mask, np.where(corr, 1.0, -penalty), 0.0).mean())

    forced = score(np.ones(n, bool))
    taus = np.linspace(0.5, 1.0, 101)
    sc = [score(cp >= t) for t in taus]
    t_star = float(taus[int(np.argmax(sc))])
    oracle = max(sc)
    res = {"penalty": penalty, "forced_score": forced, "forced_accuracy": float(corr.mean()),
           "oracle_threshold": t_star, "oracle_score": oracle,
           "oracle_answered_accuracy": float(corr[cp >= t_star].mean()),
           "oracle_coverage": float((cp >= t_star).mean())}
    pol = {}
    for c in [0.0, 1.0, 2.0, 3.0]:
        cd = declarative_readout(x, k, rho=1.0, sigma_n=0.5, c=c)
        m = cd >= t_star
        s_ = score(m)
        pol[str(c)] = {"coverage": float(m.mean()), "answered_accuracy": float(corr[m].mean()),
                       "auroc2": auroc2(cd, corr),
                       "score": s_, "control_efficiency": float((s_ - forced) / (oracle - forced))}
    res["declarative_policy"] = pol
    return res


# ---------------------------------------------------------------- figures
def fig_criterion(rows):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for sn, mk in [(0.3, "o"), (1.5, "s")]:
        r = [x for x in rows if x["sigma_n"] == sn]
        ax[0].plot([x["c"] for x in r], [x["bias"] for x in r], marker=mk, label=f"sigma_n = {sn}")
        ax[1].plot([x["c"] for x in r], [x["auroc2"] for x in r], marker=mk, label=f"sigma_n = {sn}")
        ax[1].plot([x["c"] for x in r], [x["auroc2_verbal5"] for x in r], marker=mk, ls="--", alpha=0.6,
                   label=f"sigma_n = {sn}, 5 verbal categories")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set_xlabel("criterion shift c"); ax[0].set_ylabel("mean confidence - accuracy")
    ax[1].set_xlabel("criterion shift c"); ax[1].set_ylabel("type 2 AUROC")
    ax[1].set_ylim(0.5, 1.0); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_FIG, "fig1_criterion_vs_sensitivity.png"), dpi=200)
    plt.close(fig)


def fig_reasoning(r):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    labels = ["baseline", "verification", "confirmation"]
    cc = [r[l]["conf_correct"] for l in labels]; cw = [r[l]["conf_wrong"] for l in labels]
    xs = np.arange(3)
    ax.bar(xs - 0.18, cc, 0.36, label="correct"); ax.bar(xs + 0.18, cw, 0.36, label="wrong")
    ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylabel("mean confidence"); ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "fig2_reasoning.png"), dpi=200); plt.close(fig)


# ---------------------------------------------------------------- report
def f2(v):
    """Format a value the way the manuscript does: two decimals, no leading zero."""
    s = f"{abs(v):.2f}".lstrip("0")
    return ("-" if v < 0 else "") + s


def f3(v):
    s = f"{abs(v):.3f}".lstrip("0")
    return ("-" if v < 0 else "") + s


def sgn(v):
    return ("+" if v >= 0 else "-") + f2(abs(v))


def print_report(r):
    """Print each simulation with the manuscript section it supports and the
    values reported there, rounded as in the manuscript. Every value, unrounded,
    is saved in results.json."""
    line = "-" * 72
    print(line)
    print("Two-channel model of LLM confidence: simulation report")
    print("Values are rounded as in the manuscript. Unrounded values: results.json")
    print(line)

    s1 = r["S1_ece_small_sample"]
    print("\nS1  Small-sample bias in expected calibration error (ECE)")
    print("    Manuscript: Three Dissociable Dimensions of Metacognitive Performance,")
    print("    Calibration and Bias")
    print("    Shows that a perfectly calibrated system looks worse calibrated on")
    print("    small test sets, so ECE should not be compared across test set sizes.")
    print("    Mean ECE of a perfectly calibrated system, 10 bins:")
    for n in [50, 100, 200, 500, 5000]:
        print(f"      {n:>5} items: {f3(s1[n]['mean'])}")
    print(f"    95th percentile at 200 items: {f3(s1[200]['q95'])}")

    s2 = {(x["sigma_n"], x["c"]): x for x in r["S2_criterion_vs_sensitivity"]}
    print("\nS2  Prediction 1: Post-Training Acts on the Criterion")
    print("    Manuscript: Predictions, Prediction 1, Direction")
    print("    Shows that shifting the reporting criterion changes bias but not")
    print("    resolution (AUROC2), whereas reporting noise lowers resolution.")
    print(f"    Criterion -0.5 to 2.0: bias {sgn(s2[(0.3, -0.5)]['bias'])} to {sgn(s2[(0.3, 2.0)]['bias'])}, "
          f"AUROC2 stays at {f3(s2[(0.3, -0.5)]['auroc2'])}")
    print(f"    Reporting noise 0.3 to 1.5: AUROC2 falls to {f3(s2[(1.5, 0.0)]['auroc2'])}")
    print(f"    Five-category verbal scale, criterion 0.0 to 2.0: AUROC2 "
          f"{f3(s2[(0.3, 0.0)]['auroc2_verbal5'])} to {f3(s2[(0.3, 2.0)]['auroc2_verbal5'])}")

    s3 = r["S3_mimicry_vs_readout"]
    print("\nS3  Prediction 2: Resolution Within Levels of Population Difficulty")
    print("    Manuscript: Predictions, Prediction 2, Direction")
    print("    Shows that resolution survives stratification by item difficulty under")
    print("    readout but mostly disappears under imitation (mimicry).")
    for m in ["model_A", "model_B"]:
        acc = round(100 * s3[m]["accuracy"])
        print(f"    Model with {acc}% accuracy, AUROC2 overall / within strata:")
        print(f"      readout   {f3(s3[m]['readout']['auroc2'])} / {f3(s3[m]['readout']['auroc2_within'])}")
        print(f"      imitation {f3(s3[m]['mimicry']['auroc2'])} / {f3(s3[m]['mimicry']['auroc2_within'])}")
    print(f"    Correlation of the two models' verbal confidence across items: "
          f"imitation r = {f2(s3['between_model_r']['mimicry'])}, readout r = {f2(s3['between_model_r']['readout'])}")

    s4 = r["S4_consensuality"]
    w, c = s4["consensually_wrong"], s4["consensually_correct"]
    print("\nS4  Prediction 3: Consensuality")
    print("    Manuscript: Predictions, Prediction 3, Direction")
    print("    Shows that confidence based on the model's own evidence is higher for")
    print("    wrong answers on consensually wrong items, while a verifier's is not.")
    print("    Consensually wrong items, mean confidence for wrong / correct answers:")
    print(f"      consistency-based {f2(w['consistency_conf_wrong'])} / {f2(w['consistency_conf_correct'])}")
    print(f"      token-based       {f2(w['token_conf_wrong'])} / {f2(w['token_conf_correct'])}")
    print(f"      verifier          {f2(w['verifier_conf_wrong'])} / {f2(w['verifier_conf_correct'])}")
    print("    Consensually correct items, mean confidence for wrong / correct answers")
    print("    (all three higher for correct answers):")
    print(f"      consistency-based {f2(c['consistency_conf_wrong'])} / {f2(c['consistency_conf_correct'])}")
    print(f"      token-based       {f2(c['token_conf_wrong'])} / {f2(c['token_conf_correct'])}")
    print(f"      verifier          {f2(c['verifier_conf_wrong'])} / {f2(c['verifier_conf_correct'])}")

    s5 = r["S5_reasoning"]
    print("\nS5  Prediction 4: Verification and Confirmation in Reasoning")
    print("    Manuscript: Predictions, Prediction 4, Direction")
    print("    Shows that reasoning as verification lowers confidence in wrong answers,")
    print("    whereas reasoning as confirmation raises it and produces overconfidence.")
    b = s5["baseline"]
    print(f"    Baseline: bias = {f2(b['bias'])}, AUROC2 = {f3(b['auroc2'])}")
    for name, label in [("verification", "Verification"), ("confirmation", "Confirmation")]:
        x = s5[name]
        print(f"    {label}: confidence change correct {sgn(x['delta_correct'])}, "
              f"wrong {sgn(x['delta_wrong'])}; bias = {sgn(x['bias'])}, AUROC2 = {f3(x['auroc2'])}")

    s6 = r["S6_control"]
    print("\nS6  Prediction 5: Control Fails at the Criterion, Not the Monitor")
    print("    Manuscript: Predictions, Prediction 5, Direction")
    print("    Shows that a declarative abstention policy loses efficiency as its")
    print("    criterion shifts toward answering, while its AUROC2 stays the same.")
    print(f"    Error penalty: {s6['penalty']:g} times the value of a correct answer")
    print(f"    Answer everything: accuracy {round(100 * s6['forced_accuracy'])}%, score {f2(s6['forced_score'])}")
    print(f"    Oracle: answers {round(100 * s6['oracle_coverage'])}% of items, accuracy "
          f"{round(100 * s6['oracle_answered_accuracy'])}%, score {f2(s6['oracle_score'])}")
    print("    Declarative policy, control efficiency (AUROC2):")
    for k, lab in [("0.0", "unshifted criterion"), ("1.0", "criterion shifted by 1.0"), ("2.0", "criterion shifted by 2.0")]:
        p = s6["declarative_policy"][k]
        print(f"      {lab:<25} {f2(p['control_efficiency'])} ({f3(p['auroc2'])})")
    print("\n" + line)


if __name__ == "__main__":
    results = {
        "S1_ece_small_sample": sim_ece_small_sample(),
        "S2_criterion_vs_sensitivity": sim_criterion_vs_sensitivity(),
        "S3_mimicry_vs_readout": sim_mimicry_vs_readout(),
        "S4_consensuality": sim_consensuality(),
        "S5_reasoning": sim_reasoning(),
        "S6_control": sim_control(),
    }
    fig_criterion(results["S2_criterion_vs_sensitivity"])
    fig_reasoning(results["S5_reasoning"])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print_report(results)
