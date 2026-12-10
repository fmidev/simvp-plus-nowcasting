# Pan-European precipitation nowcasting by combining a convolutional neural network with statistical post-processing

This repository contains Python codes for the article _Pan-European precipitation nowcasting by combining a convolutional neural network with statistical post-processing_ by Seppo Pulkkinen and Heikki Myllykoski submitted to _Artificial Intelligence for the Earth Systems_.

## Installation

The scripts in this repository are written in Python. The recommended way is to use conda and the environment file included in this repository:

```conda create --file environment.yml```

This will install the necessary packages from [conda-forge](https://conda-forge.org). The main dependencies and the versions the codes are tested to work with are

| package name | required version |
| ------------ | ---------------- |
| cartopy      | 0.26.0           |
| dask         | 2023.3.0         |
| h5py         | 3.16.0           |
| lightning    | 2.5.5            |
| matplotlib   | 3.11.2           |
| numpy        | 2.4.3            |
| pytorch      | 2.7.1            |
| torchmetrics | 1.9.0            |
| torchvision  | 0.24.0           |
| pysteps      | 1.21.6           |
| pyyaml       | 6.0.3            |

## Scripts with specified order

| Step | Script                                                     | Description                                                                                               |
| ---- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
|  1   | `nowcast_generation/generate_nowcasts.py`                  | Generate extrapolation, deterministic SimVP+ and STEPS ensemble nowcasts from the study dataset           |
|  2   | `nowcast_generation/calculate_nowcast_errors.py`           | Calculate errors of the nowcasts generated above                                                          |
|  3   | `nowcast_generation/generate_ensemble_nowcasts.py`         | Generate SimVP+ ensemble nowcasts by applying stochastic perturbations to SimVP+ nowcasts generated above |
|  2   | `nowcast_verification/calculate_deterministic_metrics.py`  | Calculate deterministic verification metrics: ETS, POD, FAR, BIAS and FSS                                 |
|  4   | `nowcast_verification/calculate_probabilistic_metrics.py`  | Calculate reliability diagrams, ROC curves and rank histograms of SimVP+ and STEPS ensemble nowcasts      |
|  4   | `nowcast_verification/calculate_rapsds.py`                 | Calculate RAPSD curves                                                                                    |
|  3   | `figures/verification/plot_det_cat_metrics.py`             | Plot ETS, POD, FAR and BIAS and the longest useful lead times (figures 12, 13 and A6)                     |
|  3   | `figures/verification/plot_fss.py            `             | Plot FSS curves and longest useful lead times based on FSS (figures 17 and 18)                            |
|  5   | `figures/verification/plot_pred_prob_histograms.py`        | Plot histograms of predicted exceedance probabilities (figure 15)                                         |
|  5   | `figures/verification/plot_rank_histograms.py`             | Plot rank histograms (figure 16)                                                                          |
|  5   | `figures/verification/plot_rapsds.py`                      | Plot RAPSD curves (figures 19 and A7)                                                                     |
|  5   | `figures/verification/plot_reliability_diagrams.py`        | Plot reliability diagrams (figure 15)                                                                     |
|  5   | `figures/verification/plot_roc_curves.py`                  | Plot ROC curves and areas under the curves (AUC) (figure 14)                                              |
|  4   | `figures/plot_nowcast_examples.py`                         | Plot example nowcasts and observed rain rates at a selected time (figures 6, 9 and 11)                    |
|  5   | `figures/plot_nowcast_time_series_table.py`                | Plot example time series of nowcasts and observations during the study events (figures A2-A4)             |
|  2   | `figures/plot_perturbation_examples.py`                    | Plot examples of nowcast errors and their distribution and autocorrelation, simulated errors and perturbed nowcasts (figures 7-9) |

## Scripts that can be run in any order

| Script                                                     | Description                                                                                          |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `figures/plot_study_events.py`                             | Plot the study area and regions containing the selected events (figure 2)  |
| `figures/plot_cdf_transform.py`                            | Plot CDFs of raw SimVP nowcast, post-processed SimVP+ nowcast and observed rain rates (figure A5)    |
| `figures/collect_rain_rate_values.py` -> `plot_rain_rate_distribution.py` | Collect rain rate values from the study dataset and plot distributions of original and log-transformed rain rates |

Each of the above scripts has the corresponding yaml configuration file in the [config](https://github.com/fmidev/simvp-plus-nowcasting/tree/main/config) directory. The [data source configuration file](https://github.com/fmidev/simvp-plus-nowcasting/blob/main/config/datasources.yaml) is used by all scripts.

The SimVP model used in this study is available in the [OpenSTL library](https://github.com/chengtan9907/OpenSTL). The SimVP model trained with the study dataset can be found in the [trained_models](https://github.com/fmidev/simvp-plus-nowcasting/tree/main/trained_models) directory.

See a [separate page](simvp_training/README.md) for documentation of training the SimVP model. The codes for the training are in the [simvp_training](https://github.com/fmidev/simvp-plus-nowcasting/tree/main/simvp_training) directory.