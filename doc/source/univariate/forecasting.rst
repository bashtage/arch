Forecasting
-----------

Multi-period forecasts can be easily produced for ARCH-type models using
forward recursion, with some caveats.  In particular, models that are
non-linear in the sense that they do not evolve using squared residuals
do not normally have analytically tractable multi-period forecasts available.

The available forecasting methods are:

* Analytical: models that support forecasting provide one-step analytical
  forecasts. Many models that evolve in squared residuals, such as standard
  GARCH or HARCH, also support multi-step analytical forecasts.
* Simulation: simulation-based forecasts draw shocks from the model's assumed
  distribution, such as Normal or Student's t. Simulated paths are available at
  horizon 1, where the variance forecast is already known at the origin.
* Bootstrap: bootstrap-based forecasts draw shocks from historical standardized
  residuals available at the forecast origin. This method requires enough
  observations before the first forecast.

This document will use a standard GARCH(1,1) with a constant mean to explain
the choices available for forecasting.  The model can be described as

.. math::
   :nowrap:

   \begin{eqnarray}
      r_t        & =    & \mu + \epsilon_t \\
      \epsilon_t & =    & \sigma_t e_t \\
      \sigma^2_t & =    & \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma^2_{t-1} \\
      e_t        & \sim & N(0,1)
   \end{eqnarray}

In code this model can be constructed using data from the S&P 500 using

.. code-block:: python

    from arch import arch_model
    import arch.data.sp500
    import datetime as dt
    sp500 = arch.data.sp500.load()
    sp500 = sp500.loc['2000-01-01':'2014-01-01']
    returns = 100 * sp500['Adj Close'].pct_change().dropna()
    am = arch_model(returns, vol='garch', p=1, o=0, q=1, dist='normal')

The model is fitted to returns before the split date, and forecasts are
produced over the remaining sample.

.. code-block:: python

    split_date = dt.datetime(2010, 1, 1)
    res = am.fit(last_obs=split_date, disp='off')


Analytical Forecasts
~~~~~~~~~~~~~~~~~~~~
Let :math:`E_t[\cdot]` denote expectation conditional on the information
available at forecast origin :math:`t`. The standardized shocks in this model
are independent of past information and have unit variance, so
:math:`E_t[\epsilon_{t+h}^2] = E_t[\sigma_{t+h}^2]` for :math:`h \geq 1`.
The one-step variance :math:`\sigma_{t+1}^2` is determined at the origin.
Beyond one step, future variances depend on shocks that have yet to be
observed. Taking conditional expectations gives the forecast recursion

.. math::
   :nowrap:

   \begin{eqnarray}
      \sigma_{t+1}^2 & = & \omega + \alpha \epsilon_t^2 + \beta \sigma_t^2 \\
      E_t[\sigma_{t+h}^2] & = & \omega + (\alpha + \beta) E_t[\sigma_{t+h-1}^2],
                                 \qquad h \geq 2.
   \end{eqnarray}

.. code-block:: python

   forecasts = res.forecast(horizon=5, start=split_date)
   forecasts.variance.plot()


Simulation Forecasts
~~~~~~~~~~~~~~~~~~~~
Simulation-based forecasts use the model random number generator to simulate
draws of the standardized residuals, :math:`e_{t+h}`.  These are used to
generate a pre-specified number of paths of the variances which are then
averaged to produce the forecasts.  In models like GARCH which evolve in the
squares of the residuals, there are few advantages to simulation-based
forecasting. These methods are more valuable when producing multi-step
forecasts from models that do not have closed form multi-step forecasts
such as EGARCH models.

Assume there are :math:`B` simulated paths.  A single simulated path is
generated using

.. math::
   :nowrap:

   \begin{eqnarray}
      \sigma^2_{t+h, b} & = & \omega + \alpha \epsilon_{t+h-1, b}^2 + \beta \sigma^2_{t+h-1, b} \\
      \epsilon_{t+h, b} & = & e_{t+h, b} \sqrt{\sigma^2_{t+h, b}}
   \end{eqnarray}

where the simulated shocks are
:math:`e_{t+1, b}, e_{t+2, b},\ldots, e_{t+h, b}` where :math:`b` is included
to indicate that the simulations are independent across paths. Note that the
first residual, :math:`\epsilon_{t}`, is in-sample and so is not simulated.

The mean across :math:`B` paths is a Monte Carlo estimate of
:math:`E_t[\sigma_{t+h}^2]`.

.. math::
   :nowrap:

   \begin{equation}
        \widehat{\sigma}_{t+h\mid t}^2 = \frac{1}{B}\sum_{b=1}^B \sigma_{t+h,b}^2.
   \end{equation}

At horizon one, every path starts at the same variance
:math:`\sigma_{t+1}^2`, so the estimate equals the analytical forecast.

.. code-block:: python

   simulation_forecasts = res.forecast(horizon=5, start=split_date, method='simulation')


Bootstrap Forecasts
~~~~~~~~~~~~~~~~~~~
Bootstrap-based forecasts draw shocks from historical standardized residuals.
These residuals are computed using the observed data and estimated parameters as

.. math::
   :nowrap:

   \begin{equation}
        \hat{e}_t = \frac{r_t-\hat{\mu}}{\hat{\sigma}_t}
   \end{equation}

The generation scheme is identical to the simulation-based method except that
the simulated shocks are drawn (i.i.d., with replacement) from
:math:`\hat{e}_{1}, \hat{e}_{2},\ldots, \hat{e}_{t}`, so that only
data available at time :math:`t` are used to simulate the paths.

Forecasting Options
~~~~~~~~~~~~~~~~~~~
The :meth:`~arch.univariate.base.ARCHModelResult.forecast` method is available
on a model fit result.

* ``params`` - The model parameters used to forecast the mean and variance.
  By default, the parameters from the fit are used.
* ``horizon`` - A positive integer value indicating the maximum horizon to
  produce forecasts.
* ``start`` - The first forecast origin. An integer gives a zero-based
  position, with negative values counting from the end of the input data.
  For an increasing, unique ``DatetimeIndex`` or ``PeriodIndex``, a date within
  the range of the index selects the first observation at or after that date.
  By default, forecasting starts at the last observation used in estimation
  and continues through the end of the input data. The ``forecast`` method of
  a model can have a different default, see :ref:`forecasting-append`.

  The origin can be at most one observation before the first one used in
  estimation, which is at position ``first_obs + hold_back``. The earliest
  origin is therefore ``max(0, first_obs + hold_back - 1)``, and an earlier
  ``start`` raises a ``ValueError``. By default, ``first_obs`` is 0 and
  ``hold_back`` is the largest lag of the dependent variable in the mean, or 0
  if there are none. A larger ``hold_back`` can be set when creating the model.
  The volatility process does not affect this limit, but bootstrap forecasts
  can require a later origin.
* ``align`` - With ``'origin'`` (the default), row :math:`t` contains forecasts
  made using data through observation :math:`t`. With ``'target'``, a forecast
  is placed in the row of the observation it predicts, if that row is in the
  output index. For example, a three-step forecast from row :math:`t` appears
  in row :math:`t+3`. Options are case insensitive, and ``'horizon'`` is an
  alias for ``'target'``.
* ``method`` - One of 'analytic' (default), 'simulation' or 'bootstrap' that
  describes the method used to produce the forecasts.  Not all methods are
  available for all horizons. The method also affects the forecasts of the mean
  in :class:`~arch.univariate.ARCHInMean` models, see :ref:`mean-models`.
* ``simulations`` - A positive integer giving the number of paths for
  ``'simulation'`` or ``'bootstrap'`` forecasts. This argument is also
  validated for ``'analytic'`` forecasts.
* ``reindex`` - With the default ``False``, the output index starts at
  ``start``. Set ``reindex=True`` to use the full input index and fill the
  added rows with ``NaN``.


Understanding Forecast Output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Any call to :meth:`~arch.univariate.base.ARCHModelResult.forecast` returns a
:class:`~arch.univariate.base.ARCHModelForecast` object with three core
attributes. The ``simulations`` attribute holds the simulated paths for
simulation- and bootstrap-based forecasts.

The three core attributes are

* ``mean`` - The forecast conditional mean.
* ``variance`` - The forecast conditional variance.
* ``residual_variance`` - The forecast conditional variance of residuals.
  This will differ from ``variance`` whenever the model has dynamics
  (e.g. an AR model) for horizons larger than 1.

Each attribute contains a ``DataFrame`` with a common structure.

.. code-block:: python

   print(forecasts.variance.tail())

which returns

::

                    h.1       h.2       h.3       h.4       h.5
   Date
   2013-12-24  0.489534  0.496998  0.504412  0.511775  0.519089
   2013-12-26  0.474691  0.482255  0.489768  0.497231  0.504643
   2013-12-27  0.447054  0.454805  0.462503  0.470150  0.477744
   2013-12-30  0.421528  0.429451  0.437320  0.445137  0.452900
   2013-12-31  0.407544  0.415561  0.423525  0.431434  0.439290

The values in the columns ``h.1`` are one-step ahead forecast, while values in
``h.2``, ..., ``h.5`` are 2, ..., 5-observation ahead forecasts.  The output
is aligned so that the Date column is the final data used to generate the
forecast, so that ``h.1`` in row ``2013-12-31`` is the one-step ahead forecast
made using data **up to and including** December 31, 2013.

In this example, ``start=split_date`` selects January 4, 2010, the first
observation on or after the split date. With ``reindex=True``, the earlier
rows are included and filled with ``NaN``.

.. code-block:: python

   day = dt.timedelta(1)
   padded = res.forecast(horizon=5, start=split_date, reindex=True)
   print(padded.variance.loc[split_date - 5 * day:split_date + 5 * day])

which produces

::

                   h.1       h.2       h.3       h.4       h.5
   Date
   2009-12-28       NaN       NaN       NaN       NaN       NaN
   2009-12-29       NaN       NaN       NaN       NaN       NaN
   2009-12-30       NaN       NaN       NaN       NaN       NaN
   2009-12-31       NaN       NaN       NaN       NaN       NaN
   2010-01-04  0.739303  0.745081  0.750819  0.756519  0.762181
   2010-01-05  0.695349  0.701424  0.707457  0.713450  0.719402
   2010-01-06  0.649343  0.655728  0.662070  0.668369  0.674625

Each table has one column per forecast step. The row count depends on
``start`` and ``reindex``. With target alignment, each column is shifted by
its forecast horizon within the output index, leaving ``NaN`` wherever there
is no forecast for that target and horizon.

.. _forecasting-append:

Forecasting After New Data Arrive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Models do not need to be re-estimated each time new data are available.
:meth:`~arch.univariate.HARX.append` adds observations to a model
in-place without changing any parameters, so that forecasts can be produced
from the latest observation using parameters estimated previously.

.. code-block:: python

   am = arch_model(returns[:split_date], vol='garch', p=1, o=0, q=1, dist='normal')
   res = am.fit(disp='off')
   # Observations arrive, and are added to the model
   am.append(returns[split_date + dt.timedelta(1):])
   # Forecast using the model parameters and the extended sample
   forecasts = am.forecast(res.params, horizon=5, reindex=False)

Immediately after ``fit``, ``am.forecast`` and ``res.forecast`` have the same
default origin, the last observation used in estimation, even if ``last_obs``
excluded later observations. ``append`` resets the sample of the model to all of
the data, so ``am.forecast`` then starts at the last observation added. ``res``
keeps the sample of its fit, and the default origin of ``res.forecast`` does not
change.

The type of the new data must be the same as the type used to construct the
model. If the model was constructed using a pandas ``Series``, the index of
the new data must follow the index of the existing data. Individual
observations can be appended to models that were constructed using an
``ndarray`` or a list. Models that include exogenous variables require the
values of the exogenous variables for the new observations, which are passed using
the keyword argument ``x``, for example ``am.append(y_new, x=x_new)``.

.. code-block:: python

   am = arch_model(returns.to_numpy()[:1000])
   res = am.fit(disp='off')
   am.append(returns.iloc[1000])
   forecasts = am.forecast(res.params, horizon=5, reindex=False)

Calling ``fit`` after ``append`` re-estimates the model using the extended
sample. :meth:`~arch.univariate.base.ARCHModel.fix` can be used to construct a
results object that uses the extended sample and parameters estimated
previously. Results objects produced before calling ``append`` are not changed.

Output Classes
~~~~~~~~~~~~~~
.. currentmodule:: arch.univariate.base

.. autosummary::
   :toctree: generated/

   ARCHModelForecast
   ARCHModelForecastSimulation

.. currentmodule:: arch.univariate.volatility

.. autosummary::
   :toctree: generated/

   VarianceForecast
