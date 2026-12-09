"""Methods to generate ensemble nowcasts by stochastic post-processing."""

from matplotlib import cm, pyplot as plt
import numpy as np
from scipy.integrate import nquad
from scipy.interpolate import interp1d
from scipy import optimize as opt
from scipy import stats

try:
    import dask

    DASK_IMPORTED = True
except ImportError:
    DASK_IMPORTED = False


def estimate_generator(errors, plot_figures=False, leadtime=None):
    """Estimate the parameters of the perturbation generator from the given
    error field."""
    if plot_figures:
        fig = plt.figure()
        im = plt.imshow(errors, cmap=cm.coolwarm, norm="log", vmin=0.1, vmax=10)
        cb = fig.colorbar(im)
        cb.set_label("Observed / nowcast rain rate", fontsize=14)
        plt.savefig(f"nowcast_errors_{leadtime:02d}.png", bbox_inches="tight", dpi=300)
        plt.close()

    mask = np.isfinite(errors)
    errors[~mask] = 1.0

    error_values = errors.flatten()
    error_values = error_values[error_values != 1]

    if plot_figures:
        fit_params = stats.fit(
            stats.lognorm, error_values, bounds=[(0.01, 10), (-10, 10)]
        ).params

        plt.figure()

        bins = np.linspace(0.01, 3, 16)
        plt.hist(
            error_values,
            bins=bins,
            density=True,
            align="left",
            color="gray",
            edgecolor="black",
            label="Empirical CDF",
        )
        x = np.linspace(0.01, 3, 100)
        plt.plot(x, stats.lognorm.pdf(x, *fit_params), "r-", label="fitted log-normal")

        plt.xlabel("Observed / forecast rain rate", fontsize=14)
        plt.ylabel("Relative frequency", fontsize=14)

        plt.savefig(
            f"nowcast_error_distribution_{leadtime}.png", bbox_inches="tight", dpi=300
        )
        plt.close()

    pert_gen = {}
    pert_gen["m"] = errors.shape[0]
    pert_gen["n"] = errors.shape[1]

    distpar = _fit_lognormal_distribution(errors, mask)
    inv_acf_mapping = _compute_inverse_acf_mapping(stats.lognorm, distpar)

    std = _weighted_std(errors, np.ones(errors.shape))

    if np.isfinite(std):
        sample_acf = _compute_sample_acf((errors - 1.0) / std)

        if plot_figures:
            fig = plt.figure()

            sample_acf_ = np.fft.ifftshift(sample_acf)
            sample_acf_[sample_acf_ < 1e-2] = 1e-2

            im = plt.imshow(sample_acf_, cmap=cm.plasma, norm="log", vmin=1e-2, vmax=1)

            cb = fig.colorbar(im)
            cb.set_label("Correlation", fontsize=14)

            plt.xticks([0, 140, 280, 420, 560], ["280", "140", "0", "140", "280"])
            plt.yticks([0, 140, 280, 420, 560], ["280", "140", "0", "140", "280"])

            plt.xlabel("Distance (km)", fontsize=14)
            plt.ylabel("Distance (km)", fontsize=14)

            plt.savefig(
                f"nowcast_error_sample_acf_{leadtime}.png", bbox_inches="tight", dpi=300
            )
            plt.close()

        acf = inv_acf_mapping(sample_acf)
        acf = _fit_acf(acf)

        if plot_figures:
            fig = plt.figure()

            fitted_acf = np.fft.ifftshift(acf)
            im = plt.imshow(fitted_acf, cmap=cm.plasma, norm="log", vmin=1e-4, vmax=1)
            cb = fig.colorbar(im)
            cb.set_label("Correlation", fontsize=14)

            plt.xticks([0, 140, 280, 420, 560], ["280", "140", "0", "140", "280"])
            plt.yticks([0, 140, 280, 420, 560], ["280", "140", "0", "140", "280"])

            plt.xlabel("Distance (km)", fontsize=14)
            plt.ylabel("Distance (km)", fontsize=14)

            plt.savefig(
                f"nowcast_error_fitted_acf_{leadtime}.png", bbox_inches="tight", dpi=300
            )
            plt.close()

        acf_fft_ampl = np.sqrt(np.abs(np.fft.rfft2(acf)))

        if plot_figures:
            fig = plt.figure()

            im = plt.imshow(acf_fft_ampl, cmap=cm.plasma)
            cb = fig.colorbar(im)

            plt.savefig(
                f"nowcast_acf_fft_ampl_{leadtime}.png", bbox_inches="tight", dpi=300
            )
            plt.close()
    else:
        distpar = None
        std = None
        acf = None

    pert_gen["distrib_param"] = [distpar]
    pert_gen["std"] = [std]
    pert_gen["acf_fft_ampl"] = [acf_fft_ampl]
    pert_gen["weights"] = np.ones((1, *errors.shape))

    return pert_gen


def generate(pert_gen, num_workers, seed=None, plot_figures=False, leadtime=None):
    """Generate stochastic perturbation field from white noise by Fourier
    filtering and transformation to log-normal distribution."""
    m, n = pert_gen["m"], pert_gen["n"]
    distrib_param = pert_gen["distrib_param"]
    stddev = pert_gen["std"]
    acf_fft_ampl = pert_gen["acf_fft_ampl"]
    weights = pert_gen["weights"]

    noise = stats.norm.rvs(size=(m, n), random_state=seed)

    if plot_figures:
        fig = plt.figure()
        ax = fig.gca()

        im = ax.imshow(noise, vmin=-2, vmax=2, cmap=cm.coolwarm)
        fig.colorbar(im)

        plt.savefig(f"white_noise_{leadtime:02d}.png", bbox_inches="tight", dpi=300)
        plt.close()

    noise_fft = np.fft.rfft2(noise)

    if plot_figures:
        fig = plt.figure()
        ax = fig.gca()

        im = ax.imshow(np.real(noise_fft), vmin=-2, vmax=2, cmap=cm.coolwarm)
        fig.colorbar(im)

        plt.savefig(
            f"white_noise_fft_re_{leadtime:02d}.png", bbox_inches="tight", dpi=300
        )
        plt.close()

        fig = plt.figure()
        ax = fig.gca()

        im = ax.imshow(np.imag(noise_fft), vmin=-2, vmax=2, cmap=cm.coolwarm)
        fig.colorbar(im)

        plt.savefig(
            f"white_noise_fft_imag_{leadtime:02d}.png", bbox_inches="tight", dpi=300
        )
        plt.close()

    out = np.zeros((m, n))

    def worker(i):
        if stddev[i] > 0.0:
            filtered_noise = np.fft.irfft2(acf_fft_ampl[i] * noise_fft, s=(m, n))
            filtered_noise /= np.std(filtered_noise)

            if plot_figures:
                fig = plt.figure()
                ax = fig.gca()

                im = ax.imshow(filtered_noise, vmin=-1, vmax=1, cmap=cm.coolwarm)
                fig.colorbar(im)

                plt.savefig(
                    f"white_noise_filtered_{leadtime:02d}.png",
                    bbox_inches="tight",
                    dpi=300,
                )
                plt.close()

            filtered_noise = stats.lognorm.ppf(
                stats.norm.cdf(filtered_noise), *distrib_param[i]
            )

            if plot_figures:
                fig = plt.figure()
                ax = fig.gca()

                im = ax.imshow(filtered_noise, vmin=0.1, vmax=6, cmap=cm.coolwarm)
                fig.colorbar(im)

                plt.savefig(
                    f"white_noise_filtered_transformed_{leadtime:02d}.png",
                    bbox_inches="tight",
                    dpi=300,
                )
                plt.close()
        else:
            filtered_noise = np.ones(weights[i].shape)

        return weights[i] * filtered_noise

    if DASK_IMPORTED and num_workers > 1:
        res = []
        for i in range(weights.shape[0]):
            res.append(dask.delayed(worker)(i))
        res = dask.compute(*res, num_workers=num_workers, scheduler="threads")
        for r in res:
            out += r
    else:
        for i in range(weights.shape[0]):
            out += worker(i)

    return out


def _compute_inverse_acf_mapping(target_dist, target_dist_params, n_intervals=10):
    phi = (
        lambda x1, x2, rho: 1.0
        / (2 * np.pi * np.sqrt(1 - rho**2))
        * np.exp(-(x1**2 + x2**2 - 2 * rho * x1 * x2) / (2 * (1 - rho**2)))
    )

    rho_1 = np.linspace(-0.9, 0.9, n_intervals)
    rho_2 = np.empty(len(rho_1))

    mu = target_dist.mean(*target_dist_params)
    sigma = target_dist.std(*target_dist_params)

    cdf_trans = lambda x: target_dist.ppf(stats.norm.cdf(x), *target_dist_params)
    int_range = (-6, 6)

    for i, rho_1_ in enumerate(rho_1):
        f = (
            lambda x1, x2: (cdf_trans(x1) - mu)
            * (cdf_trans(x2) - mu)
            * phi(x1, x2, rho_1_)
        )
        opts = {"epsabs": 1e-8, "epsrel": 1e-8, "limit": 1}
        rho_2[i] = nquad(f, (int_range, int_range), opts=opts)[0] / (sigma * sigma)

    return interp1d(rho_2, rho_1, fill_value="extrapolate")


def _compute_parametric_acf(params, m, n):
    c, phi, sigma1, sigma2 = params

    phi_r = phi / 180.0 * np.pi
    rot_inv = np.array(
        [[np.cos(phi_r), np.sin(phi_r)], [-np.sin(phi_r), np.cos(phi_r)]]
    )

    if n % 2 == 0:
        n_max = int(n / 2)
    else:
        n_max = int(n / 2) + 1
    x = np.fft.ifftshift(np.arange(-int(n / 2), n_max))
    if m % 2 == 0:
        m_max = int(m / 2)
    else:
        m_max = int(m / 2) + 1
    y = np.fft.ifftshift(np.arange(-int(m / 2), m_max))

    grid_x, grid_y = np.meshgrid(x, y)
    grid_xy = np.vstack([grid_x.flatten(), grid_y.flatten()])
    grid_xy = np.dot(rot_inv, grid_xy)

    grid_xy[0, :] = grid_xy[0, :] / sigma1
    grid_xy[1, :] = grid_xy[1, :] / sigma2

    r2 = np.reshape(
        grid_xy[0, :] * grid_xy[0, :] + grid_xy[1, :] * grid_xy[1, :], grid_x.shape
    )
    result = np.exp(-np.sqrt(r2))

    return c * result


def _compute_sample_acf(field):
    field_fft = np.fft.rfft2((field - np.mean(field)) / np.std(field))
    fft_abs = np.abs(field_fft * np.conj(field_fft))

    return np.fft.irfft2(fft_abs, s=field.shape) / (field.shape[0] * field.shape[1])


def _fit_acf(acf):
    def objf(p, *args):
        p = _get_acf_params(p)
        fitted_acf = _compute_parametric_acf(p, acf.shape[0], acf.shape[1])

        return (acf - fitted_acf).flatten()

    bounds = ((0.01, -np.inf, 0.1, 0.2), (10.0, np.inf, 10.0, 5.0))
    p_opt = opt.least_squares(
        objf,
        np.array((1.0, 0.0, 1.0, 1.0)),
        bounds=bounds,
        method="trf",
        ftol=1e-6,
        xtol=1e-4,
        gtol=1e-6,
    )

    return _compute_parametric_acf(_get_acf_params(p_opt.x), acf.shape[0], acf.shape[1])


def _fit_lognormal_distribution(errors, mask):
    func = lambda p: -np.sum(np.log(stats.lognorm.pdf(errors[mask], p, -0.5 * p**2)))
    p_opt = opt.minimize_scalar(func, bounds=(1e-3, 20.0), method="Bounded")

    return (p_opt.x, -0.5 * p_opt.x**2)


def _get_acf_params(p):
    """Get ACF function parameters from the given parameter vector."""
    return p[0], p[1], p[2], p[3] * p[2]


def _weighted_std(f, w):
    mask = np.abs(f - 1.0) > 1e-4
    n = np.count_nonzero(mask)
    if n > 0:
        c = (w[mask].size - 1.0) / n
        return np.sqrt(np.sum(w[mask] * (f[mask] - 1.0) ** 2.0) / (c * np.sum(w[mask])))
    else:
        return np.nan
