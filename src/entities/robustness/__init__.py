"""
Robustness checks for a single strategy on a single stock.

    same_exposure_benchmark   buy & hold scaled to the strategy's average exposure
    bootstrap_ci              block-bootstrap intervals for return, Sharpe, MDD, excess return
    tunable_parameters        the numeric thresholds a strategy definition contains
    sensitivity               one-at-a-time parameter changes
    walk_forward              choose parameters on a training window, judge on the next window
    classify_regimes          market regime per day from an index (causal: past data only)
    performance_by_regime     strategy vs benchmark inside each regime
"""

from .core import (  # noqa: F401
    bootstrap_ci,
    classify_regimes,
    performance_by_regime,
    same_exposure_benchmark,
    sensitivity,
    tunable_parameters,
    walk_forward,
)
