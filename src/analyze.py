"""Score an assessment, estimate a group gap, and fit a standard-normal logistic 2PL."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import t


def fit_2pl(scores, nodes=61):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or not np.isin(scores, [0, 1]).all():
        raise ValueError("Expected a two-dimensional binary item-response matrix.")
    proportions = scores.mean(axis=0)
    if np.any((proportions <= 0) | (proportions >= 1)):
        raise ValueError("Remove items with no variation before fitting.")
    theta, weights = hermgauss(nodes)
    theta *= np.sqrt(2)
    log_weights = np.log(weights / np.sqrt(np.pi))
    n_items = scores.shape[1]

    # Integrate the conditional likelihood over a standard-normal ability distribution.
    # Compute log probabilities for numerical stability and use an analytic gradient.
    def objective(params):
        slopes, intercepts = np.split(params, 2)
        logits = theta[:, None] * slopes + intercepts
        log_joint = scores @ logits.T - np.logaddexp(0, logits).sum(axis=1) + log_weights
        marginal = logsumexp(log_joint, axis=1)
        posterior = np.exp(log_joint - marginal[:, None])
        residual = posterior.T @ scores - posterior.sum(axis=0)[:, None] * expit(logits)
        gradient = np.r_[theta @ residual, residual.sum(axis=0)]
        return -marginal.sum(), -gradient

    initial = np.r_[np.ones(n_items), np.log(proportions / (1 - proportions))]
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-13, "gtol": 1e-6, "maxiter": 1500})
    if not fit.success:
        raise RuntimeError(fit.message)
    slopes, intercepts = np.split(fit.x, 2)
    # The latent scale has an arbitrary global sign; orient the mean slope positively.
    if slopes.mean() < 0:
        slopes *= -1
    return slopes, intercepts, -fit.fun


def cronbach_alpha(scored):
    k = scored.shape[1]
    total_variance = scored.sum(axis=1).var(ddof=1)
    if k < 2 or total_variance <= 0:
        return np.nan
    return k / (k - 1) * (1 - scored.var(ddof=1).sum() / total_variance)


def clustered_group_gap(percent, group, school):
    """Unadjusted G-minus-B difference with CR1 school-clustered covariance."""
    y = np.asarray(percent, float)
    group = np.asarray(group)
    X = np.column_stack([np.ones(len(y)), (group == "G").astype(int)])
    if set(group) != {"B", "G"}:
        raise ValueError("Both groups must be present.")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    cluster_scores = pd.DataFrame(X * (y - X @ beta)[:, None]).groupby(np.asarray(school)).sum().to_numpy()
    g, n = len(cluster_scores), len(y)
    if g < 2 or n <= 2:
        raise ValueError("At least two clusters and three observations are required.")
    bread = np.linalg.inv(X.T @ X)
    cov = (g/(g-1)) * ((n-1)/(n-2)) * bread @ (cluster_scores.T @ cluster_scores) @ bread
    se = np.sqrt(max(cov[1, 1], 0.0))
    half = t.ppf(.975, g-1) * se
    return {"group_G_minus_B_pp": beta[1], "se": se, "low95": beta[1]-half,
            "high95": beta[1]+half, "p": 2*t.sf(abs(beta[1]/se), g-1) if se else np.nan,
            "schools": g}


def score_responses(data, key):
    if data.student_id.duplicated().any() or key.item.duplicated().any():
        raise ValueError("Duplicate student or item ID.")
    if not set(key.key).issubset(set("ABCD")):
        raise ValueError("Keys must be A, B, C or D.")
    key = key.set_index("item").key
    responses = data[key.index]
    if not responses.isin(["A", "B", "C", "D", "NA"]).all().all():
        raise ValueError("Unexpected response values; missing responses must be NA.")
    return responses.eq(key, axis=1).astype(int)


def plots(scored, groups, slopes, intercepts, output):
    items = scored.columns
    k = len(items)
    theta = np.linspace(-4, 4, 321)
    probability = expit(theta[:, None] * slopes + intercepts)
    information = probability * (1-probability) * slopes**2
    count = scored.sum(axis=1).value_counts().reindex(range(k+1), fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.bar(count.index, count, color="#23746b")
    ax.set(xlabel=f"Correct answers (out of {k})", ylabel="Students", title="Synthetic score distribution")
    fig.savefig(output/"score_distribution.png", dpi=160); plt.close(fig)
    for values, label, filename in [(probability, "Probability of keyed response", "item_characteristic_curves.png"),
                                    (information, "Item information", "item_information_curves.png")]:
        cols = 4
        fig, axes = plt.subplots((k+cols-1)//cols, cols, figsize=(11, 2.15*((k+cols-1)//cols)),
                                 sharex=True, sharey=True, layout="constrained", squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i >= k: ax.axis("off"); continue
            ax.plot(theta, values[:, i], color="#186a70", lw=2)
            ax.set_title(items[i], loc="left", fontsize=9); ax.grid(alpha=.2)
        fig.supxlabel("Latent trait θ (standard deviations)"); fig.supylabel(label)
        fig.suptitle(f"{label} — synthetic data")
        fig.savefig(output/filename, dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, val, title in [(axes[0], probability.sum(axis=1), "Expected total score"),
                           (axes[1], information.sum(axis=1), "Test information")]:
        ax.plot(theta, val, lw=2, color="#1d6986")
        ax.set(xlabel="Latent trait θ", ylabel=title); ax.grid(alpha=.2)
    fig.suptitle("Whole-assessment curves — synthetic data")
    fig.savefig(output/"test_curves.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    ax.barh(items, slopes, color=np.where(slopes < 0, "#a24416", "#216889"))
    ax.axvline(0, color="black", lw=.8); ax.invert_yaxis()
    ax.set(xlabel="Discrimination (slope)", title="Estimated item discrimination — synthetic data")
    fig.savefig(output/"item_discrimination.png", dpi=150); plt.close(fig)
    pd.DataFrame({"theta": np.repeat(theta,k), "item": np.tile(items,len(theta)),
                  "icc": probability.ravel(), "iif": information.ravel()}).to_csv(output/"item_curves.csv",index=False)
    pd.DataFrame({"theta":theta, "expected_score":probability.sum(axis=1),
                  "test_information":information.sum(axis=1)}).to_csv(output/"test_curves.csv",index=False)


def analyze(responses, answer_key, output):
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(responses, dtype=str, keep_default_na=False)
    key = pd.read_csv(answer_key, dtype=str)
    scored = score_responses(data, key)
    total = scored.sum(axis=1)
    percent = total * 100 / scored.shape[1]
    observed = data[scored.columns].ne("NA").sum(axis=1)
    alpha = cronbach_alpha(scored)
    summary = pd.DataFrame({"score_percent":percent,"group":data.group,"school":data.school_id})
    statistics = summary.groupby("group").score_percent.agg(["count","mean","std"])
    statistics.loc["Overall"] = [len(total), percent.mean(), percent.std()]
    statistics.to_csv(output/"score_summary.csv")
    summary.groupby(["school","group"]).score_percent.agg(["count","mean","std"]).to_csv(output/"school_group_summary.csv")
    pd.DataFrame([{"students":len(data),"schools":data.school_id.nunique(),
                   "items":scored.shape[1],"missing_responses":int((data[scored.columns]=="NA").sum().sum()),
                   "mean_percent_missing_as_zero":percent.mean(),
                   "mean_percent_observed_only":(100*total/observed.replace(0,np.nan)).mean(),
                   "cronbach_alpha":alpha}]).to_csv(output/"scoring_checks.csv",index=False)
    pd.DataFrame([clustered_group_gap(percent,data.group,data.school_id)]).to_csv(output/"group_gap.csv",index=False)
    a,d,ll = fit_2pl(scored)
    difficulty = np.divide(-d,a,out=np.full_like(a,np.nan),where=np.abs(a)>1e-6)
    pd.DataFrame({"item":scored.columns,"proportion_correct":scored.mean().to_numpy(),
                  "discrimination":a,"difficulty":difficulty,"intercept":d,"negative_slope":a<0}).to_csv(
        output/"item_parameters.csv",index=False)
    pd.DataFrame([{"log_likelihood":ll,"positive_slopes":sum(a>0),"negative_slopes":sum(a<0),
                   "quadrature_points":61}]).to_csv(output/"model_fit.csv",index=False)
    plots(scored,data.group,a,d,output)
    return statistics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses",type=Path,default=Path("data/responses.csv"))
    parser.add_argument("--key",type=Path,default=Path("data/answer_key.csv"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    print(analyze(args.responses,args.key,args.out).round(3))
