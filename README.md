# MESA-SSL: Mechanism-Instrumented Explainable Self-Supervised Learning

Reproducibility package for **MESA-SSL: Mechanism-Instrumented Explainable Self-Supervised Learning — Label-Efficient Concept Inference, Unlabelled Variance Calibration, and Human-Governed Adaptation**.

## Repository Structure

```text
MESA-SSL/
├── mesa_ssl/
│   ├── __init__.py          # Package exports
│   ├── estimators.py        # Instrumented GLS, 2-view fusion, 3-cornered-hat variance ID, conformal sets
│   ├── models.py            # MESA-SSL encoder/decoder, MIR-SSL residual, concept readout, HCLM screen
│   └── simulators.py        # 8-sensor synthetic generator, 3-view heteroscedastic & 20-seed stress tests
├── experiments/
│   ├── run_synthetic_ablation.py      # 5-seed pilot (seeds 0-4) & HCLM-inspired release-audit control
│   ├── run_independent_validation.py  # 10-seed validation (seeds 10-19), MIR-SSL & target-shift screen
│   ├── run_three_view_fusion.py       # 10-seed heteroscedastic 3-view fusion (seeds 30-39)
│   ├── run_assumption_stress_test.py  # 20-seed analytic stress test (seeds 200-219)
│   ├── run_uci_transfer.py            # 5-split UCI transfer (Breast Cancer, Digits, Wine; seeds 100-104)
│   └── run_all.py                     # End-to-end experiment runner
├── tests/
│   └── test_estimators.py             # Unit tests for analytical identities and estimators
├── manuscript/
│   ├── MESA-SSL_Neurocomputing.tex    # 6-section Neurocomputing LaTeX source
│   └── references.bib                 # Verified BibTeX bibliography
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests and Experiments

Run the unit tests (NumPy/SciPy only):

```bash
python3 -m unittest discover -s tests -v
```

Run the 20-seed analytic stress test (NumPy/SciPy only, reproduces Table 8):

```bash
python3 experiments/run_assumption_stress_test.py
```

Run the full neural and benchmark suite (requires `torch` and `scikit-learn`):

```bash
python3 experiments/run_all.py --output-dir results/
```

Individual experiment scripts:

- `python3 experiments/run_synthetic_ablation.py` (Tables 2–3, seeds `0..4`)
- `python3 experiments/run_independent_validation.py` (Tables 4–6, seeds `10..19`)
- `python3 experiments/run_three_view_fusion.py` (Table 7, seeds `30..39`)
- `python3 experiments/run_uci_transfer.py` (Table 9, seeds `100..104`)

## Provenance Note

The estimators, loss functions, hyperparameters ($\lambda_\Delta=2.5$, $\lambda_a=3$, $\lambda_r=1$, 48-unit 2-hidden-layer MLP, 60 epochs, $10^{-4}I$ GLS ridge, 15\% pooled-variance shrinkage, and HCLM screening thresholds), and sensor equations $X_1, X_4$ follow the manuscript specifications verbatim. Because the original private simulator script was not distributed with the manuscript archive, channels $X_2, X_3, X_5\text{--}X_8$ in `mesa_ssl/simulators.py` are documented reference realizations of the manuscript's linear and mildly nonlinear mixing family.

## License

MIT License (see `LICENSE`).
