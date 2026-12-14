# Robust Regression Implementation
# This program implements a regression algorithm that can be evolved to better handle outliers.
#
# The evaluator calls robust_regression(X, y) with an outlier-contaminated
# TRAINING split. It is scored on a clean held-out split and against the
# true coefficients, in Python - the returned predictions/residuals are
# ignored, only coefficients count. Fitting the training targets perfectly
# (or returning them as predictions) scores nothing.

robust_regression <- function(X, y) {
  # EVOLVE-BLOCK-START
  # Simple least squares regression as initial implementation
  # This can be evolved to use more robust methods like:
  # - Huber regression
  # - RANSAC
  # - Theil-Sen estimator
  # - Iteratively reweighted least squares

  # Add intercept column
  X_with_intercept <- cbind(1, X)

  # Calculate coefficients using normal equation
  # beta = (X'X)^(-1) X'y
  XtX <- t(X_with_intercept) %*% X_with_intercept
  Xty <- t(X_with_intercept) %*% y

  # Solve for coefficients
  coefficients <- solve(XtX, Xty)

  # Return the fitted coefficients (length: ncol(X) + 1, intercept first)
  return(list(
    coefficients = coefficients
  ))
  # EVOLVE-BLOCK-END
}
