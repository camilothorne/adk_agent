#!/usr/bin/env python3
"""Apply a custom OAuth client to project-level Cloud IAP settings."""

import argparse
import getpass
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Configure a custom OAuth client for Cloud Run IAP."
    )
    parser.add_argument(
        "--project",
        help="Google Cloud project ID (defaults to gcloud's active project).",
    )
    args = parser.parse_args()

    if shutil.which("gcloud") is None:
        parser.error("gcloud was not found on PATH.")

    project = args.project or subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not project or project == "(unset)":
        parser.error("Pass --project or set an active project with gcloud config.")

    client_id = input("OAuth web client ID: ").strip()
    if not client_id:
        parser.error("OAuth client ID cannot be empty.")

    redirect_uri = (
        "https://iap.googleapis.com/v1/oauth/clientIds/"
        f"{client_id}:handleRedirect"
    )
    print("\nAdd this authorized redirect URI to your OAuth web client:")
    print(redirect_uri)
    confirmation = input("After saving that URI in Google Auth Platform, continue? [y/N] ")
    if confirmation.strip().lower() != "y":
        print("Stopped without changing the project.")
        return 0

    client_secret = getpass.getpass("OAuth client secret (input hidden): ").strip()
    if not client_secret:
        parser.error("OAuth client secret cannot be empty.")

    settings_yaml = (
        "access_settings:\n"
        "  oauth_settings:\n"
        f"    client_id: {json.dumps(client_id)}\n"
        f"    client_secret: {json.dumps(client_secret)}\n"
    )

    settings_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".yaml",
            prefix="iap-settings-",
            delete=False,
        ) as settings_file:
            settings_path = Path(settings_file.name)
            settings_file.write(settings_yaml)

        subprocess.run(
            ["gcloud", "services", "enable", "iap.googleapis.com", f"--project={project}"],
            check=True,
        )
        subprocess.run(
            ["gcloud", "iap", "settings", "set", str(settings_path), f"--project={project}"],
            check=True,
        )
    except subprocess.CalledProcessError as error:
        return error.returncode
    finally:
        if settings_path is not None:
            settings_path.unlink(missing_ok=True)

    print(
        "\nOAuth settings applied. In Cloud Run, enable IAP for the service and "
        "grant only selected users/groups the IAP-secured Web App User role."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())