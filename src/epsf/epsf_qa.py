import os

import numpy as np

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
    fig.suptitle(f"Random Masked Cutouts - Iteration {iteration}")
    fig.tight_layout()
    return fig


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
    fig.suptitle("Initial Valid Cutouts (Before Masking)", y=1.02)
    fig.tight_layout()
    return fig


def display_epsf(epsf, iteration=None, threshold_fraction=None):
    # Display initial ePSF
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(epsf, origin="lower", cmap="viridis")
    ax.set_title("Initial ePSF")
    if iteration and threshold_fraction:
        ax.set_title(f"ePSF Iter {iteration} (Thresh: {threshold_fraction})")
    return fig


def plot_epsf_model(epsf_data, title):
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
    axes[0].set_title(f"{title}\nLinear Min-Max Scaling")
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
    axes[1].set_title(f"{title}\nLog Scaling")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def emit(fig, name, outdir=None, show=False):
    """Save and/or show a figure, then always close it."""
    if outdir:
        fig.savefig(os.path.join(outdir, name), dpi=120)
    if not show:
        plt.close(fig)


def run_qa(builder, outdir=None, show=False):
    """Make every QA figure for a built builder.

    outdir: folder for the PNGs (None: do not save).
    show: open each figure in a window (interactive runs only).
    """
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    prefix = f"{builder.galaxy}_{builder.band}"
    ctx = builder.plot_context
    for h in builder.history:
        n = h["iteration"]
        if n == 0:
            fig = visualize_valid_stars(
                h["stars"],
                ctx["all_sources_x"],
                ctx["all_sources_y"],
                ctx["cutout_size"],
            )
        else:
            fig = visualize_stars_on_iteration(h["stars"], n)
        emit(fig, f"{prefix}_iter{n}_stars.png", outdir, show)

        fig = display_epsf(h["epsf_data"], n, h["threshold_fraction"])
        emit(fig, f"{prefix}_iter{n}_epsf.png", outdir, show)

    fig = plot_epsf_model(
        builder.epsf.data, f"{builder.galaxy} {builder.band}"
    )
    emit(fig, f"{prefix}_final_epsf.png", outdir, show)
    if show:
        plt.show()
        plt.close("all")
