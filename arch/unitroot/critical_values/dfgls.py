"""
Contains values used to approximate the critical value and p-value from DFGLS
statistics

These have been computed using the methodology of MacKinnon (1994) and (2010)
simulation. See dfgls_critival_values_simulation for implementation.

Trend c is based on 2000 experiments of 250,000 simulations.
Trend ct is based on 2000 experiments of 250,000 simulations.
"""

from numpy import array, inf

dfgls_cv_approx = {
    "c": array(
        [
            [-2.56787599e00, -1.92769949e01, 1.91621012e02, -1.78347661e03],
            [-1.94378987e00, -2.07153722e01, 2.68580587e02, -2.28972087e03],
            [-1.62012899e00, -2.24374445e01, 3.15630990e02, -2.61828662e03],
        ]
    ),
    "ct": array(
        [
            [-3.40687723, -19.99805427, 38.08005171, -800.44826701],
            [-2.84683469, -18.23587816, 92.68268136, -787.82827498],
            [-2.55896584, -18.12204106, 124.76290241, -850.55236213],
        ]
    ),
}

dfgls_tau_max = {"c": inf, "ct": 10.48898601}

dfgls_tau_min = {"c": -20.34029715, "ct": -16.27972775}

dfgls_tau_star = {"c": -0.90779, "ct": -2.66407}

dfgls_large_p = {
    "c": [0.4999909879, 0.943221909, -0.07792485907, 0.03723122347],
    "ct": [2.596351145, 1.686613015, 0.04758088918, -0.008134254939],
}

dfgls_small_p = {
    "c": [0.6448638029, 1.231717238, 0.03027775919],
    "ct": [2.27942498, 1.506417706, 0.04626667377],
}
