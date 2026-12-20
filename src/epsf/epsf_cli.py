import os
import tarfile
import shutil
import tomllib
import argparse
import glob
import subprocess

import matplotlib.pyplot as plt
from astroquery.mast import Observations

from epsf.epsf import CustomEPSFBuilder
from epsf.epsf_qa import run_qa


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
    band,
    pattern,
    galaxy,
    wdir,
    instrumental,
    qa,
    oversampling_factor=2,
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
            keep_history=qa.get("keep_history", False),
        )
        if builder is None:
            return 0
        builder.build_epsf()
        builder.save_results()
        if qa.get("make_plots", False):
            run_qa(
                builder,
                outdir=os.path.join(wdir, "qa"),
                show=qa.get("show_plots", False),
            )
    except Exception as e:
        print(f"Error processing {band} for {galaxy}: {e}")
        return 0
    return 1


def process_config(config):
    galaxy_list = config.get("galaxies", [])
    wdir = config.get("paths", {}).get("wdir", "data/epsf")
    drive_dir = config.get("paths", {}).get("drive_dir", "")
    band_pattern_ini = config.get("band_patterns", {})
    instrumental = config.get("instrumental", {})
    oversampling_factor = config.get("epsf", {}).get("oversampling_factor", 2)
    qa = config.get("qa", {})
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
            qa,
            oversampling_factor=oversampling_factor,
        )

    compress_and_transfer_epsf(wdir, drive_dir, tar_filename, local_tar_path)


# TODO dangerous behavior: this will delete ePSF from a previous run
def process_galaxy(
    galaxy, wdir, band_pattern_ini, instrumental, qa, oversampling_factor=2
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
            qa,
            oversampling_factor=oversampling_factor,
        )


def compress_and_transfer_epsf(wdir, drive_dir, tar_filename, local_tar_path):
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


def read_config(config_file):
    with open(config_file, "rb") as f:
        config = tomllib.load(f)

    return config


# NOTE This function is used for example purposes only.
# It is not part of the main ePSF pipeline.
def download_data(galaxies, bands, wdir):
    """Download PHANGS-JWST images (*_img.fits) from MAST into wdir."""
    # obs_id looks like hlsp_phangs-jwst_jwst_nircam_ic5332_f200w_v1p1
    obs = Observations.query_criteria(provenance_name="PHANGS-JWST")
    wanted = {(g.lower(), b.lower()) for g in galaxies for b in bands}
    keys = [tuple(obs_id.split("_")[4:6]) for obs_id in obs["obs_id"]]
    selected = obs[[key in wanted for key in keys]]

    missing = wanted - set(keys)
    if missing:
        print(f"Not available on MAST: {sorted(missing)}")
    if len(selected) == 0:
        return

    products = Observations.get_product_list(selected)
    # skip the huge *_tweakback.tar.gz products
    is_image = [f.endswith("_img.fits") for f in products["productFilename"]]
    products = products[is_image]
    os.makedirs(wdir, exist_ok=True)
    # check if some files already exist to avoid re-downloading
    existing_files = glob.glob(os.path.join(wdir, "*_img.fits"))
    # skip downloading for existing files
    if existing_files:
        existing_filenames = {os.path.basename(f) for f in existing_files}
        products = products[
            [f not in existing_filenames for f in products["productFilename"]]
        ]
    if len(products) == 0:
        print("All requested images already exist in the working directory.")
        return
    print(f"Downloading {len(products)} images from MAST into {wdir}...")

    Observations.download_products(products, download_dir=wdir, flat=True)


def download_data_from_drive(galaxies, bands, wdir, drive_input_dir):
    """Download PHANGS-JWST images from Google Drive into wdir."""
    os.makedirs(wdir, exist_ok=True)
    for galaxy in galaxies:
        missing = []
        for band in bands:
            # F200W -> [Ff]200[Ww], so the band matches in any letter case
            band_glob = "".join(
                f"[{c.lower()}{c.upper()}]" if c.isalpha() else c for c in band
            )
            if not get_band_file(
                os.path.join(wdir, f"*{galaxy}*{band_glob}*.fits")
            ):
                missing.append(band)
        if not missing:
            print(f"{galaxy}: all requested images are already in {wdir}")
            continue

        tar_file = os.path.join(
            drive_input_dir, f"{galaxy}_2107_jwst_images.tar.gz"
        )
        if not os.path.exists(tar_file):
            print(f"{galaxy}: missing {missing}, but {tar_file} not found")
            continue
        print(f"{galaxy}: unpacking {tar_file} (missing {missing})...")
        subprocess.run(["tar", "-xf", tar_file], cwd=wdir, check=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run ePSF processing for specified galaxies and bands."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="examples/epsf/epsf_example.toml",
        help="Path to the configuration TOML file.",
    )
    parser.add_argument(
        "--clean",
        help="remove all the files produced by the script (for example file only)",
        action="store_true",
    )

    parser.add_argument(
        "--colab",
        help="if set, the script will run in Google Colab environment",
        action="store_true",
    )
    args = parser.parse_args()

    config_file = args.config

    config = read_config(config_file)
    if config.get("example", False) and args.clean:
        print("Cleaning up files produced by the example run...")
        subprocess.run(
            ["rm", "-rf", config.get("paths", {}).get("wdir", "data/epsf")]
        )
        # remove data/ too, but only if it is empty now
        try:
            os.rmdir("data")
        except OSError:
            pass
        print("Cleanup complete.")

    if args.colab:
        # In Colab, download the data from MAST or Drive
        if config.get("paths", {}).get("drive_input_dir"):
            print("Downloading data from Google Drive...")
            download_data_from_drive(
                config.get("galaxies", []),
                config.get("band_patterns", {}).keys(),
                config.get("paths", {}).get("wdir", "data/epsf"),
                config.get("paths", {}).get("drive_input_dir"),
            )

    if (not args.clean) and (not args.colab):
        download_data(
            config.get("galaxies", []),
            config.get("band_patterns", {}).keys(),
            config.get("paths", {}).get("wdir", "data/epsf"),
        )

    if not args.clean:
        process_config(config)

    # plt.show()
