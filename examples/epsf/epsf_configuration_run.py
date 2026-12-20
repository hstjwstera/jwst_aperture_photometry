import os
import tarfile
import shutil
import tomllib
import argparse
import glob
import subprocess

import matplotlib.pyplot as plt

from src.epsf.epsf import CustomEPSFBuilder
from src.epsf.epsf_qa import run_qa, plot_espf_model


# TODO dangerous behavior: this will delete ePSF from a previous run
def handle_previous_run(wdir, galaxy):
    # Remove any existing epsf output files
    wipefiles = glob.glob(os.path.join(wdir, f"*{galaxy}*epsf*"))
    for f in wipefiles:
        os.remove(f)


def unpack_files(band_patterns, galaxy, wdir):
    missing_any = False
    for pattern in list(band_patterns.values()):
        if not [
            f
            for f in glob.glob(pattern)
            if "epsf" not in os.path.basename(f).lower()
            and "ecluster" not in os.path.basename(f).lower()
            and "best_sources_matched" not in os.path.basename(f).lower()
            and "masked_cutouts" not in os.path.basename(f).lower()
        ]:
            missing_any = True
            break

    if missing_any:
        print("Unpacking tar files from Drive...")
        tar_file = os.path.join(wdir, f"{galaxy}_2107_jwst_images.tar.gz")
        if os.path.exists(tar_file):
            subprocess.run(["tar", "-xf", tar_file], cwd=wdir)


def get_band_file(pattern):
    files = [
        f
        for f in glob.glob(pattern)
        if "epsf" not in os.path.basename(f).lower()
        and "ecluster" not in os.path.basename(f).lower()
        and "best_sources_matched" not in os.path.basename(f).lower()
        and "masked_cutouts" not in os.path.basename(f).lower()
    ]
    if files:
        return files[0]
    return


def get_configuration(band, instrumental):
    for channel, settings in instrumental.items():
        if band in settings["bands"]:
            return settings["cutout_size"], settings["pixel_scale"]
    raise ValueError(f"{band} is not listed under any [instrumental.*] table")


def process_band(
    band, pattern, galaxy, wdir, instrumental, oversampling_factor=2
):
    cutout_size, native_pixel_scale = get_configuration(band, instrumental)
    filepath = get_band_file(pattern)
    if not filepath:
        return 0

    print(f"\nProcessing {band} with point-source detection...")
    try:
        builder = CustomEPSFBuilder.from_file(
            filepath,
            cutout_size=cutout_size,
            native_pixel_scale=native_pixel_scale,
            oversampling_factor=oversampling_factor,
            band=band,
            galaxy=galaxy,
            wdir=wdir,
            keep_history=True,
        )
        if builder is None:
            return 0
        builder.build_epsf()
        builder.save_results()
        run_qa(builder, wdir)
    except Exception as e:
        print(f"Error processing {band} for {galaxy}: {e}")
        return 0
    return 1


def process_config(config):
    galaxy_list = config.get("galaxies", [])
    wdir = config.get("paths", {}).get("wdir", "data/epsf")
    drive_dir = config.get("paths", {}).get("drive_dir", wdir)
    band_pattern_ini = config.get("band_patterns", {})
    instrumental = config.get("instrumental", {})
    oversampling_factor = config.get("epsf", {}).get("oversampling_factor", 2)
    tar_filename = config.get("epsf", {}).get(
        "tar_filename", "all_epsf_files.tar.gz"
    )
    local_tar_dir = os.path.join(wdir, "content")
    os.makedirs(local_tar_dir, exist_ok=True)
    local_tar_path = os.path.join(local_tar_dir, tar_filename)

    for galaxy in galaxy_list:
        process_galaxy(
            galaxy,
            wdir,
            band_pattern_ini,
            instrumental,
            oversampling_factor=oversampling_factor,
        )

    compress_and_transfer_epsf(
        wdir,
        drive_dir,
        tar_filename,
        local_tar_path,
        save=config.get("qa", {}).get("show_plots", True),
    )


# TODO dangerous behavior: this will delete ePSF from a previous run
def process_galaxy(
    galaxy, wdir, band_pattern_ini, instrumental, oversampling_factor=2
):
    handle_previous_run(wdir, galaxy)

    print(f"\n========================================")
    print(f"Processing galaxy: {galaxy}")
    print(f"========================================\n")
    # format the band patterns with the current galaxy name
    band_patterns = {
        band: os.path.join(wdir, pattern.format(galaxy=galaxy))
        for band, pattern in band_pattern_ini.items()
    }
    # Unpack images if missing
    unpack_files(band_patterns, galaxy, wdir)

    for band, pattern in list(band_patterns.items()):
        process_band(
            band,
            pattern,
            galaxy,
            wdir,
            instrumental,
            oversampling_factor=oversampling_factor,
        )


def compress_and_transfer_epsf(
    wdir, drive_dir, tar_filename, local_tar_path, save=True
):
    oversampled_files = sorted(
        glob.glob(os.path.join(wdir, "*_epsf_*_oversampled*.fits"))
    )

    if not oversampled_files:
        print("No oversampled ePSF files found.")

    # Identify all ePSF fits files

    epsf_files = glob.glob(os.path.join(wdir, "*_epsf*.fits"))

    if not epsf_files:
        print("No *epsf*.fits files found to tar.")
    else:
        print(f"Found {len(epsf_files)} ePSF files. Creating tarball...")
        # 1. Create the tarfile in /content/
        with tarfile.open(local_tar_path, "w:gz") as tar:
            for f in epsf_files:
                tar.add(f, arcname=os.path.basename(f))
        print(f"Successfully created local tarfile: {local_tar_path}")

        # 2. Copy to the Drive destination (skipped if drive_dir is empty)
        if drive_dir:
            os.makedirs(drive_dir, exist_ok=True)
            drive_tar_path = os.path.join(drive_dir, tar_filename)

            print(f"Copying to Drive: {drive_tar_path}")
            shutil.copy2(local_tar_path, drive_tar_path)
        print("Done!")

    # Plot the oversampled ePSF models
    for epsf_file in oversampled_files:
        plot_espf_model(
            epsf_file,
            save=save,
            outdir=wdir,
            galaxy=os.path.basename(epsf_file).split("_")[0],
            band=os.path.basename(epsf_file).split("_")[2],
        )


def read_config(config_file):
    with open(config_file, "rb") as f:
        config = tomllib.load(f)

    return config


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run ePSF processing for specified galaxies and bands."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="examples/epsf/epsf.toml",
        help="Path to the configuration TOML file.",
    )

    args = parser.parse_args()
    config_file = args.config

    config = read_config(config_file)

    process_config(config)

    # plt.show()
