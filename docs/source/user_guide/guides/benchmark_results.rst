.. SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
..
.. SPDX-License-Identifier: MPL-2.0

.. _benchmark_results:

Benchmark Results
=================

How accurate are OpenSTEF's models in practice? This page reports reference
performance on the public **Liander 2024 STEF benchmark**, so you can compare models
before committing to one. Use it together with the :ref:`Model Selection Guide
<concept_models>` (which explains *why* each model behaves the way it does) and
:doc:`BEAM </user_guide/concepts/beam>` (which explains *how* these numbers are produced).

.. warning::

   **These numbers are dataset-bound.** The Liander 2024 benchmark is derived from
   Dutch grid operational data and uses a specific set of features, weather data
   providers, and signal types. Performance depends heavily on signal quality and the
   quality of your input data — your results may be better or worse.

   To understand how models perform on *your* use case, create your own benchmark
   with your own data (see :doc:`Build Your Own </benchmarks/custom/README>`).
   You can reproduce these exact numbers by running the benchmark notebooks under
   :doc:`Liander 2024 </benchmarks/liander2024/README>`.


At a Glance
-----------

.. image:: /images/guides/liander2024_rcrps_by_group.png
   :alt: Box plot of rCRPS per model and target group on the Liander 2024 benchmark.
         Chronos-2 has the lowest median rCRPS in every group, followed by Chronos-2 
         small, the ensemble model, GBLinear and XGBoost.
   :align: center

Each box shows the distribution of per-target ``rCRPS`` within a target group (one
point per target). Lower is better.

**Takeaways**

- **Chronos-3**, a zero-shot foundation model that is not trained on this data, posts
  the lowest aggregate ``rCRPS`` and ``rMAE`` on this benchmark. Every Chronos-3 size
  matches or beats both Chronos-2 sizes in every cell. ``base`` gains little over
  ``small`` and is worse on the peak-weighted solar score (0.078 vs 0.074). See the
  :ref:`Model Selection Guide <concept_models>` for the inference-cost trade-offs.
- Among the **trained** models, the **ensemble** is the strongest and most consistent
  across groups, with **GBLinear** a close, dependable second — especially where
  extrapolation beyond the training range matters (congestion).
- **XGBoost** alone trails the other trained models here. The ensemble does not use it:
  it blends GBLinear with a LightGBM learner, pairing GBLinear's linear extrapolation
  with complementary non-linear structure.
- Differences between models *widen* under the peak-weighted metric (see
  :ref:`rCRPS sample-weighted <metric_rcrps_weighted>`), most visibly for the highly
  intermittent solar and wind targets.


.. _metrics_explained:

The Metrics
-----------

All scores on this page are variants of the **Continuous Ranked Probability Score
(CRPS)**, the standard proper scoring rule for *probabilistic* forecasts. CRPS
generalizes the absolute error to a full predictive distribution: it rewards forecasts
whose quantiles are both sharp and well-calibrated, and it is expressed in the same
units as the load. A perfect forecast scores 0.

CRPS in raw load units cannot be compared across targets of different size (a feeder
peaking at 1 MW versus one at 50 MW). The benchmark therefore reports two *relative*
variants.

rCRPS
^^^^^

**Relative CRPS** normalizes the CRPS by the operating range of the observed load —
the gap between its 1st and 99th percentile:

.. math::

   \text{rCRPS} = \frac{\text{CRPS}}{P_{99}(y) - P_{1}(y)}

This makes the score **scale-invariant**: roughly, the average distributional error as
a fraction of how much the target moves. A value of ``0.05`` means the typical
probabilistic error is about 5% of the target's operating range. Every timestamp counts
equally. Lower is better.

.. _metric_rcrps_weighted:

rCRPS (sample-weighted)
^^^^^^^^^^^^^^^^^^^^^^^^^

For grid operations the moments that matter most are **high-load periods** — that is
when congestion risk is highest. The sample-weighted variant computes the same rCRPS
but weights each timestamp by its load magnitude, so peaks dominate the score and
near-zero load is de-emphasized (down to a floor weight):

.. math::

   w_i = \operatorname{clip}\!\left(
   \left| \frac{y_i}{P_{99}(|y|)} \right|,\; 0.1,\; 1.0 \right)

Use this metric when peak accuracy is the priority. Intermittent targets (solar, wind)
score noticeably *worse* here than on the unweighted metric: they sit near zero much of
the time, so up-weighting their large, hard-to-predict peaks raises the relative error.

.. tip::

   For a single, intuitive accuracy number prefer **rCRPS**. When your use case is
   congestion management or peak shaving, lead with **rCRPS (sample-weighted)**.

.. _metric_rmae:

rMAE (P50)
^^^^^^^^^^

**Relative Mean Absolute Error at P50** measures the accuracy of the **median (P50) forecast**
alone, normalized by the same operating-range denominator as rCRPS:

.. math::

   \text{rMAE} = \frac{\text{MAE}_{P50}}{P_{99}(y) - P_{1}(y)}

Use this when you care about point-forecast accuracy at the median rather than the
full probabilistic distribution.


.. _benchmark_tables:

Results by Model and Target Group
---------------------------------

Rows are models; columns are the benchmark's target groups plus the **Global** average
across all 55 targets. Each cell is the **mean metric value over the targets in that
group** (each target weighted equally). **Lower is better**; the best model per
column is in bold.

.. list-table:: rCRPS - unweighted (lower is better)
   :header-rows: 1
   :stub-columns: 1
   :widths: 18 12 12 16 14 12 12

   * - Model
     - Global
     - MV feeder
     - Station inst.
     - Transformer
     - Solar park
     - Wind park
   * - XGBoost
     - 0.070
     - 0.057
     - 0.067
     - 0.081
     - 0.056
     - 0.096
   * - GBLinear
     - 0.061
     - 0.051
     - 0.059
     - 0.071
     - 0.049
     - 0.082
   * - Ensemble
     - 0.059
     - 0.048
     - 0.057
     - 0.068
     - 0.047
     - 0.080
   * - Chronos-2 (small, 0.028B)
     - 0.053
     - 0.044
     - 0.051
     - 0.060
     - 0.046
     - 0.074
   * - Chronos-2 (base, 0.120B)
     - 0.051
     - 0.041
     - 0.049
     - 0.058
     - 0.043
     - 0.072
   * - Chronos-3 (tiny, 0.025B)
     - 0.050
     - 0.041
     - 0.049
     - 0.056
     - 0.042
     - 0.071
   * - Chronos-3 (mini, 0.046B)
     - 0.049
     - 0.040
     - 0.047
     - 0.055
     - 0.041
     - 0.069
   * - Chronos-3 (small, 0.156B)
     - **0.047**
     - 0.039
     - **0.046**
     - **0.053**
     - **0.040**
     - 0.068
   * - Chronos-3 (base, 0.473B)
     - **0.047**
     - **0.038**
     - **0.046**
     - **0.053**
     - **0.040**
     - **0.067**

.. list-table:: rCRPS - sample-weighted / peak-focused (lower is better)
   :header-rows: 1
   :stub-columns: 1
   :widths: 18 12 12 16 14 12 12

   * - Model
     - Global
     - MV feeder
     - Station inst.
     - Transformer
     - Solar park
     - Wind park
   * - XGBoost
     - 0.087
     - 0.061
     - 0.073
     - 0.091
     - 0.121
     - 0.164
   * - GBLinear
     - 0.077
     - 0.056
     - 0.066
     - 0.083
     - 0.100
     - 0.132
   * - Ensemble
     - 0.067
     - 0.049
     - 0.060
     - 0.075
     - 0.078
     - 0.109
   * - Chronos-2 (small, 0.028B)
     - 0.062
     - 0.044
     - 0.053
     - 0.064
     - 0.087
     - 0.110
   * - Chronos-2 (base, 0.120B)
     - 0.059
     - 0.042
     - 0.050
     - 0.062
     - 0.080
     - 0.109
   * - Chronos-3 (tiny, 0.025B)
     - 0.057
     - 0.041
     - 0.049
     - 0.060
     - 0.076
     - 0.098
   * - Chronos-3 (mini, 0.046B)
     - 0.056
     - 0.040
     - 0.048
     - 0.059
     - 0.076
     - 0.098
   * - Chronos-3 (small, 0.156B)
     - **0.054**
     - **0.039**
     - **0.046**
     - **0.057**
     - **0.074**
     - **0.095**
   * - Chronos-3 (base, 0.473B)
     - 0.055
     - **0.039**
     - 0.047
     - **0.057**
     - 0.078
     - 0.096

.. list-table:: rMAE (P50) - median point forecast (lower is better)
   :header-rows: 1
   :stub-columns: 1
   :widths: 18 12 12 16 14 12 12

   * - Model
     - Global
     - MV feeder
     - Station inst.
     - Transformer
     - Solar park
     - Wind park
   * - XGBoost
     - 0.082
     - 0.067
     - 0.079
     - 0.094
     - 0.067
     - 0.111
   * - GBLinear
     - 0.085
     - 0.072
     - 0.082
     - 0.098
     - 0.070
     - 0.113
   * - Ensemble
     - 0.081
     - 0.067
     - 0.078
     - 0.093
     - 0.067
     - 0.110
   * - Chronos-2 (small, 0.028B)
     - 0.075
     - 0.062
     - 0.072
     - 0.084
     - 0.065
     - 0.104
   * - Chronos-2 (base, 0.120B)
     - 0.072
     - 0.058
     - 0.069
     - 0.081
     - 0.062
     - 0.101
   * - Chronos-3 (tiny, 0.025B)
     - 0.070
     - 0.057
     - 0.068
     - 0.079
     - 0.060
     - 0.099
   * - Chronos-3 (mini, 0.046B)
     - 0.069
     - 0.056
     - 0.067
     - 0.077
     - 0.059
     - 0.097
   * - Chronos-3 (small, 0.156B)
     - **0.067**
     - 0.055
     - **0.064**
     - **0.075**
     - 0.058
     - 0.096
   * - Chronos-3 (base, 0.473B)
     - **0.067**
     - **0.054**
     - **0.064**
     - **0.075**
     - **0.057**
     - **0.094**

How These Numbers Were Produced
-------------------------------

.. list-table::
   :stub-columns: 1
   :widths: 30 70

   * - Dataset
     - `Liander 2024 STEF benchmark <https://huggingface.co/datasets/OpenSTEF/liander2024-stef-benchmark>`_
       — 55 real grid targets across 5 groups (MV feeders, station installations,
       transformers, solar parks, wind parks).
   * - Models
     - ``xgboost`` (:class:`~openstef_models.models.forecasting.xgboost_forecaster.XGBoostForecaster`),
       ``gblinear`` (:class:`~openstef_models.models.forecasting.gblinear_forecaster.GBLinearForecaster`),
       ``ensemble`` (an openstef-meta learned-weight combination of LightGBM and
       GBLinear base models), and the **zero-shot Chronos-2** (``base`` and ``small``)
       and **Chronos-3** (``tiny``, ``mini``, ``small``, ``base``) foundation models, run
       via ONNX with no training and without text steering — see
       :doc:`Foundation-Model Forecasting </tutorials/foundation_model_forecasting>`.
       The Chronos rows come from one zero-shot run; the baseline rows are unchanged.
   * - Forecast moment
     - Day-ahead, with all inputs restricted to what was available at **D-1 06:00**
       (no future data leakage).
   * - Evaluation
     - Sequential :doc:`BEAM </user_guide/concepts/beam>` backtest over 2024. rCRPS is computed per target
       from quantile forecasts using interval quantile weighting (normalization range
       :math:`P_1`–:math:`P_{99}`), then averaged within each group.

For the full methodology — how the backtest prevents leakage and how metrics are
segmented — see :doc:`BEAM </user_guide/concepts/beam>`. To benchmark your *own* model or data on the same
footing, see the :doc:`Build Your Own </benchmarks/custom/README>` benchmarks.
