import os

import numpy as np
from astropy.io import fits

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def visualize_stars_on_iteration(new_valid_stars_list, iteration):
    n_show = min(16, len(new_valid_stars_list))
    cols = 4
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten()
    for idx in range(n_show):
        star = new_valid_stars_list[idx]
        display_data = np.copy(star.data)
        if star.mask is not None:
            display_data[star.mask] = np.nan
        axes[idx].imshow(display_data, origin="lower", cmap="viridis")
        axes[idx].axis("off")
    for ax in axes[n_show:]:
        ax.axis("off")
    plt.suptitle(f"Random Masked Cutouts - Iteration {iteration}")
    plt.tight_layout()


def visualize_valid_stars(
    valid_stars_list,
    all_sources_x_plot,
    all_sources_y_plot,
    cutout_size,
):
    # --- MONTAGE VISUALIZATION OF ALL VALID STARS ---
    print(
        f"Displaying montage of {len(valid_stars_list)} valid stars prior to iteration 0..."
    )

    cols = 10
    rows = (len(valid_stars_list) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 1.5 * rows))
    axes = axes.flatten()
    for idx, star in enumerate(valid_stars_list):
        display_data = np.copy(star.data)
        if star.mask is not None:
            display_data[star.mask] = np.nan
        axes[idx].imshow(display_data, origin="lower", cmap="viridis")

        # Mark star center in blue '+'
        cutout_x, cutout_y = star.center[0], star.center[1]
        center_x_cutout = display_data.shape[1] / 2.0 - 0.5
        center_y_cutout = display_data.shape[0] / 2.0 - 0.5
        axes[idx].plot(
            center_x_cutout,
            center_y_cutout,
            "b+",
            markersize=8,
            markeredgewidth=1.5,
        )

        # Mark neighbors in red 'x'
        for sx, sy in zip(all_sources_x_plot, all_sources_y_plot):
            dist = np.hypot(sx - cutout_x, sy - cutout_y)
            if dist < cutout_size:
                dx = sx - cutout_x
                dy = sy - cutout_y
                local_x = center_x_cutout + dx
                local_y = center_y_cutout + dy
                if (
                    0 <= local_x < display_data.shape[1]
                    and 0 <= local_y < display_data.shape[0]
                ):
                    if dist > 2.0:
                        axes[idx].plot(
                            local_x,
                            local_y,
                            "rx",
                            markersize=6,
                            markeredgewidth=1.2,
                        )

        axes[idx].axis("off")
    for ax in axes[len(valid_stars_list) :]:
        ax.axis("off")
    plt.suptitle("Initial Valid Cutouts (Before Masking)", y=1.02)
    plt.tight_layout()


def display_epsf(epsf, iteration=None, threshold_fraction=None):
    # Display initial ePSF
    plt.figure(figsize=(4, 4))
    plt.imshow(epsf, origin="lower", cmap="viridis")
    plt.title("Initial ePSF")
    if iteration and threshold_fraction:
        plt.title(f"ePSF Iter {iteration} (Thresh: {threshold_fraction})")


def plot_espf_model(epsf_data_filepath, save, outdir, galaxy, band):
    basename = os.path.basename(epsf_data_filepath)
    # Load the 2D array from the built ePSF model file
    epsf_data = fits.getdata(epsf_data_filepath)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left Panel: Linear Min-Max Scaling
    vmin_lin = np.nanmin(epsf_data)
    vmax_lin = np.nanmax(epsf_data)
    im1 = axes[0].imshow(
        epsf_data,
        origin="lower",
        cmap="viridis",
        vmin=vmin_lin,
        vmax=vmax_lin,
    )
    axes[0].set_title(f"{basename}\nLinear Min-Max Scaling")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Right Panel: Log Scaling
    # We must ensure the minimum value is strictly positive for LogNorm.
    vmax_log = vmax_lin
    vmin_log = max(vmax_log * 1e-4, 1e-8)  # Limit dynamic range safely above 0

    im2 = axes[1].imshow(
        epsf_data,
        origin="lower",
        cmap="viridis",
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )
    axes[1].set_title(f"{basename}\nLog Scaling")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save:
        plt.savefig(
            f"{outdir}/{galaxy}_{band}_epsf.png",
            dpi=200,
        )


def run_qa(builder, outdir, show=False, save=True):
    ctx = builder.plot_context
    for h in builder.history:
        if h["iteration"] == 0:
            visualize_valid_stars(
                h["stars"],
                ctx["all_sources_x"],
                ctx["all_sources_y"],
                ctx["cutout_size"],
            )
        else:
            visualize_stars_on_iteration(h["stars"], h["iteration"])
        display_epsf(h["epsf_data"], h["iteration"], h["threshold_fraction"])
        # save each figure, then close it
        if save:
            plt.savefig(
                f"{outdir}/{builder.galaxy}_{builder.band}_iter{h['iteration']}.png",
                dpi=120,
            )
    if show:
        plt.show()
