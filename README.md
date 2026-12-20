# Psychometrics Lab

**Sourav Roy** · Python · Psychometrics · Statistical Research

A reproducible analysis pipeline for multiple-choice educational assessments. It covers response validation, descriptive statistics, subgroup comparisons with school-clustered uncertainty estimates, internal consistency, and a two-parameter logistic item response theory (2PL IRT) model implemented from first principles.

The public demonstration uses **fully synthetic responses from 1,200 simulated students, 30 simulated schools, and 28 simulated items**. It contains no original school records, student-level source data, or external answer key. All example results below are synthetic and are not claims about any real population.

## Methods

- Validate unique student and item identifiers, response codes, and answer-key values.
- Score each item as correct or incorrect. Compare missing-as-zero scoring with a sensitivity analysis excluding missing responses from each denominator.
- Summarize scores across groups and schools; compute Cronbach's alpha.
- Estimate an unadjusted group mean difference using OLS with a CR1 school-clustered covariance and a t-based 95% confidence interval.
- Fit a unidimensional logistic 2PL by marginal maximum likelihood. Integrate a standard-normal latent trait with 61-point Gauss–Hermite quadrature. Use stable log probabilities, analytic gradients and SciPy's L-BFGS-B optimizer.
- Visualize item characteristic curves (ICCs), item information functions (IIFs), and whole-assessment expected score and information curves.

The logistic model parameterization is

`P(Xᵢ = 1 | θ) = logistic(aᵢθ + dᵢ)`, with difficulty `bᵢ = −dᵢ/aᵢ` when the slope is sufficiently far from zero.

Item information is `aᵢ² Pᵢ(1 − Pᵢ)`. The mean slope is oriented positively to resolve the sign symmetry of the latent scale; negative individual slopes are retained and flagged for investigation.

## Synthetic demonstration

| Quantity | Result |
|---|---:|
| Students | 1,200 |
| Schools | 30 |
| Items | 28 |
| Mean score (missing as zero) | 36.50% |
| Mean score (observed responses only) | 37.51% |
| Cronbach's alpha | 0.828 |
| Group G minus B | +1.01 percentage points |
| School-clustered 95% CI | −1.12 to +3.14 percentage points |
| Negative estimated item slopes | 1 of 28 |

The simulation deliberately includes a reverse-discriminating item to demonstrate how the pipeline flags unusual item behavior. The group-difference interval includes zero; the comparison is descriptive, not causal.

![Estimated item discrimination on synthetic data](demo/item_discrimination.png)

![Expected score and test information curves](demo/test_curves.png)

Additional outputs: [Score distribution](demo/score_distribution.png), [all ICCs](demo/item_characteristic_curves.png), [all IIFs](demo/item_information_curves.png), [item parameters](demo/item_parameters.csv), and [model fit](demo/model_fit.csv).

## Reproduce the analysis

Requires Python 3.12 and the pinned packages in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/generate_demo.py --out data --seed 2026
python src/analyze.py --responses data/responses.csv --key data/answer_key.csv --out results
python -m unittest discover -s tests -v
```

The generated data and local outputs are ignored by Git; aggregate demonstration outputs are included in `demo/`.

## Repository layout

```
src/
  generate_demo.py     # Deterministic simulated student responses and answer key
  analyze.py           # Scoring, inference, model estimation, and visualizations
tests/
  test_analysis.py     # Scoring, alpha, clustered gap, and IRT fit checks
demo/                  # Reproduced aggregate CSVs and plots
requirements.txt       # Pinned numerical/statistical Python dependencies
```

## Limitations

The model is unidimensional and assumes local independence conditional on ability. The standard-normal reference distribution is a modeling choice. Negative slopes, near-zero discrimination, poor item fit, or inconsistent answer keys warrant investigation; parameter estimation alone does not establish assessment validity. Alpha measures internal consistency and is not proof of unidimensionality. The clustered interval does not adjust for confounding. Educational decisions about actual students would require validated, authorized data and additional psychometric checks.

## References

- F. B. Baker, *The Basics of Item Response Theory*, second edition, 2001. [Text](https://www.ime.unicamp.br/~cnaber/Baker_Book.pdf).
- Columbia University Mailman School of Public Health, [Item Response Theory](https://www.publichealth.columbia.edu/research/population-health-methods/item-response-theory).
- S. Frick, A. Krivosija and A. Munteanu, *Scalable Learning of Item Response Theory Models*, PMLR 238, 2024. [Paper](https://proceedings.mlr.press/v238/frick24a.html).
