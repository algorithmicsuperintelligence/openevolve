# R Robust Regression Evolution

This example demonstrates how to use OpenEvolve with the R programming language. The example focuses on evolving robust regression algorithms that can handle outliers in data, showcasing OpenEvolve's ability to work with statistical computing languages beyond Python.

## Evaluation protocol

Each test case generates two splits from the same ground truth:

- a **training split** whose targets are contaminated with outliers — this is the only data the R program ever sees;
- a clean **held-out evaluation split** that never leaves Python.

The candidate's `robust_regression(X, y)` is called with the training split and must return `coefficients` (intercept first, then one per feature column). The evaluator scores those coefficients in Python on the held-out split (MSE, MAE, MedAE, R²) and against the true coefficients (relative coefficient error). Returned predictions and residuals are ignored, so echoing the training targets scores nothing. Held-out R² on the outlier-contaminated cases is reported as `outlier_robustness` — resistance to training outliers is exactly what that split measures.

Valid runs report an explicit `combined_score` (the fitness); failed runs return `combined_score: 0.0` with a string `error`, so a crashed R program can never outrank a working one.

## Files

- `initial_program.r`: Starting R implementation with basic least squares regression
- `evaluator.py`: Python evaluator that runs R code and scores it on held-out data
- `config.yaml`: Configuration optimized for statistical algorithm evolution
- `requirements.txt`: Dependencies for both R and Python components

## Prerequisites

### R Dependencies
Install R (version 3.6 or higher) and the required packages:

```r
install.packages(c("jsonlite"))
```

### Python Dependencies
```bash
pip install -r requirements.txt
```

## Usage

Run the evolution process:

```bash
cd examples/r_robust_regression
python ../../openevolve-run.py initial_program.r evaluator.py --config config.yaml --iterations 100
```

This example shows how OpenEvolve can evolve algorithms in R by starting with a basic least squares implementation and improving it to handle outliers through various robust regression techniques.