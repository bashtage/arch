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
            [-2.56785294e00, -1.92557815e01, 1.89703506e02, -1.75119704e03],
            [-1.94377556e00, -2.07142135e01, 2.68593631e02, -2.28970234e03],
            [-1.62014953e00, -2.24215138e01, 3.14811980e02, -2.60694963e03],
        ]
    ),
    "ct": array(
        [
            [-3.40689577, -19.98849138, 37.7547779, -796.05048153],
            [-2.84690036, -18.22272141, 92.07516106, -779.77992497],
            [-2.55899343, -18.10950618, 124.00175469, -840.00648059],
        ]
    ),
}

dfgls_tau_max = {"c": inf, "ct": 10.29976583}

dfgls_tau_min = {"c": -20.21603375, "ct": -16.19373563}

dfgls_tau_star = {"c": -0.90809, "ct": -2.66464}

dfgls_large_p = {
    "c": [0.5000589434, 0.9429346486, -0.07798850876, 0.03725033442],
    "ct": [2.595735355, 1.684621774, 0.04656658257, -0.00830738613],
}

dfgls_small_p = {
    "c": [0.6452877771, 1.232072596, 0.03047265875],
    "ct": [2.281254794, 1.50756695, 0.04654784368],
}
