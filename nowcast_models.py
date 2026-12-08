"""Nowcast models used in the verification experiments:
- Extrapolation and STEPS: wrappers that call pySTEPS methods
- SimVP+: wrapper for the OpenSTL implementation of SimVP. This implements the
  deterministic SimVP+ with the LSS and CDF transformations.
"""

from datetime import datetime
import os

import lightning
import numpy as np
import torch

from pysteps import nowcasts
from pysteps.motion.lucaskanade import dense_lucaskanade
from pysteps.postprocessing.probmatching import nonparam_match_empirical_cdf
from pysteps.utils import transformation


class STEPSCallback:
    """Callback function that writes STEPS ensemble members to files."""

    def __init__(self, model_name, curtime, config):
        self.__t = 0
        self.__model_name = model_name
        self.__curtime = curtime
        self.__curtime_str = datetime.strftime(curtime, "%Y%m%d%H%M")
        self.__config = config

    def __call__(self, nowcast):
        nowcast = transformation.dB_transform(nowcast, threshold=-10, inverse=True)[0]
        nowcast[nowcast < self.__config["output"]["zero_rain_rate_threshold"]] = 0

        for i in range(nowcast.shape[0]):
            path = os.path.join(
                self.__config["output"]["path"],
                f"{self.__curtime.year}",
                f"{self.__curtime.month:02d}",
                f"{self.__curtime.day:02d}",
            )
            if not os.path.exists(path):
                os.makedirs(path)

            lt = (self.__t + 1) * 15
            filename = f"nowcast_{self.__model_name}_{self.__curtime_str}_{lt:03d}_{i+1:02d}.npz"
            full_filename = os.path.join(path, filename)

            np.savez_compressed(full_filename, nowcast=nowcast[i].astype(np.float32))

            print(
                f"{self.__curtime} / steps / {lt} / {i+1}: nowcast written to {filename}"
            )

        self.__t += 1


def get(model_name):
    if model_name == "extrapolation":
        return extrapolation
    elif "simvp_plus" in model_name:
        return simvp_plus
    elif model_name == "steps":
        return steps
    else:
        raise ValueError(f"nowcast model '{model_name}' not implemented")


def extrapolation(rainrate, num_timesteps, **kwargs):
    """Calls the optical flow + extrapolation nowcast method implemented in
    pySTEPS."""
    velocity = _calculate_optical_flow(rainrate, **kwargs)

    return nowcasts.extrapolation.forecast(
        rainrate[-1], velocity, num_timesteps, **kwargs["kwargs"]
    )


def simvp_plus(rainrate, num_timesteps, **kwargs):
    """Deterministic SimVP+ with the CDF transformation but without the
    stochastic perturbations."""
    if num_timesteps % 4 != 0:
        raise ValueError("SimVP: number of nowcast time steps is not divisible by 4")

    simvp_kwargs = kwargs["kwargs"]

    rainrate = rainrate.copy()
    rainrate[~np.isfinite(rainrate)] = -0.01
    rainrate = rainrate[:, np.newaxis, :]
    rainrate = _simvp_lss(
        rainrate, simvp_kwargs["c"], simvp_kwargs["mu"], simvp_kwargs["sigma"]
    )

    s = rainrate.shape
    rainrate = np.concatenate([np.zeros((s[0], 4, s[2], s[3])), rainrate], axis=1)

    model = _SimVP.load_from_checkpoint(simvp_kwargs["model_filename"])
    model.eval()

    rainrate = torch.from_numpy(rainrate).to(torch.float)
    rainrate = rainrate.unsqueeze(0)

    n_hours = int(num_timesteps / 4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        output_array = np.zeros(
            (rainrate.shape[0], n_hours * 4, 1, *rainrate.shape[3:])
        )

        input_torch = torch.clone(rainrate)

        for hour in range(n_hours):
            model_forecast = model.forward(input_torch)
            current_forecast = model_forecast.cpu().detach().numpy()

            transformed_values = np.zeros_like(current_forecast)
            for j in range(4):
                if simvp_kwargs["use_cdf_transform"]:
                    cdf_transform_target = rainrate[0, 3, 4, :, :].numpy()
                    cdf_transformed = nonparam_match_empirical_cdf(
                        current_forecast[0, j, 0, :, :],
                        cdf_transform_target,
                    )
                else:
                    cdf_transformed = current_forecast[0, j, 0, :, :]
                transformed_values[0, j, 0, :, :] = cdf_transformed
                output_array[0, hour * 4 + j, 0, :, :] = cdf_transformed

            input_torch[0, :, :, :, :] = torch.from_numpy(
                transformed_values[0, :, :, :, :]
            ).to(device)

    output_array = output_array[:, :, :1, :, :]
    new = _simvp_inv_lss(
        output_array, simvp_kwargs["c"], simvp_kwargs["mu"], simvp_kwargs["sigma"]
    )

    return new[0, :][:, 0, :]


def steps(rainrate, num_timesteps, **kwargs):
    """Calls STEPS nowcast method implemented in pySTEPS."""
    velocity = _calculate_optical_flow(rainrate, **kwargs)

    rainrate_log = transformation.dB_transform(
        rainrate[-3:], threshold=0.1, zerovalue=-15.0
    )[0]
    nowcasts.steps.forecast(
        rainrate_log,
        velocity,
        num_timesteps,
        callback=kwargs["callback"],
        return_output=False,
        **kwargs["kwargs"],
    )

    return None


class _SimVP(lightning.LightningModule):
    """PyTorch Lightning wrapper for calling a trained SimVP model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch_x):
        y_hat = self.model(batch_x[:, :, 4:, :, :])
        B, T, C, H, W = y_hat.shape

        return y_hat


def _calculate_optical_flow(rainrate, **kwargs):
    kwargs = kwargs["optical_flow"]

    if (
        "log_transform" in kwargs["preprocessing"]
        and kwargs["preprocessing"]["log_transform"]
    ):
        rainrate = rainrate.copy()
        rainrate[rainrate < 0.1] = 0
        mask = rainrate == 0
        rainrate[~mask] = np.log10(rainrate[~mask])
        rainrate[mask] = -10

    velocity = dense_lucaskanade(rainrate, **kwargs["kwargs"])

    return velocity


def _simvp_lss(rainrate, c, mu, sigma):
    """The logarithm and shifting and scaling (LSS) transformation used with
    SimVP+."""
    nz_mask = rainrate <= 0
    out = rainrate.copy()
    out[~nz_mask] = (np.log(rainrate[~nz_mask] + c) - mu) / sigma
    out[nz_mask] = 0

    return out


def _simvp_inv_lss(transformed_rainrate, c, mu, sigma):
    """Inverse of the logarithm and shifting and scaling (LSS) transformation
    used with SimVP+."""
    return np.exp(sigma * transformed_rainrate + mu) - c
