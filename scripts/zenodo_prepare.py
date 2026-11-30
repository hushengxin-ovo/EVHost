#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare a Zenodo deposit for the EVHost v0.1.0 release.

This script creates a Zenodo deposition, uploads a snapshot of the v0.1.0 tag,
and applies the metadata from .zenodo.json. It deliberately STOPS before
publishing: run --publish only after reviewing the deposition URL and DOI.

Requirements:
  pip install requests
  export ZENODO_TOKEN=<your Zenodo personal access token>
    (scopes: deposit:write, deposit:actions; create at
     https://zenodo.org/account/settings/applications/tokens/new/)

Usage:
  python scripts/zenodo_prepare.py            # create + upload, do NOT publish
  python scripts/zenodo_prepare.py --publish  # publish the existing deposit
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
TAG = "v0.1.0"
ZENODO_API = "https://zenodo.org/api"
# Published release (2026-11-30): DOI 10.5281/zenodo.24676201
# If re-publishing a new version, adjust TAG and metadata accordingly.
STATE_FILE = REPO / ".zenodo_deposit.json"


def token():
    t = os.environ.get("ZENODO_TOKEN") or os.environ.get("ZENODO_API_TOKEN")
    if not t:
        sys.exit("ERROR: set ZENODO_TOKEN (Zenodo personal access token).")
    return t


def headers():
    return {"Authorization": f"Bearer {token()}"}


def make_snapshot():
    """Export the tag as a zip via git archive (tracked files only)."""
    tmp = Path(tempfile.mkdtemp(prefix="evhost_zenodo_"))
    out = tmp / f"EVHost_{TAG}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", TAG], cwd=REPO, text=True
        ).splitlines()
        for rel in files:
            data = subprocess.check_output(
                ["git", "show", f"{TAG}:{rel}"], cwd=REPO
            )
            zf.writestr(f"EVHost-{TAG}/{rel}", data)
    print(f"[snapshot] {out} ({out.stat().st_size:,} bytes, {len(files)} files)")
    return out


def metadata():
    with open(REPO / ".zenodo.json", encoding="utf-8") as f:
        meta = json.load(f)
    # prereserve DOI so it appears in the draft; registered on publish
    meta["prereserve_doi"] = True
    meta.setdefault("publication_date", "2026-11-30")
    return meta


def create_deposit():
    r = requests.post(
        f"{ZENODO_API}/deposit/depositions",
        json={"metadata": metadata()},
        headers={**headers(), "Content-Type": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def upload(dep, zip_path):
    bucket = dep["links"]["bucket"]
    with open(zip_path, "rb") as fp:
        r = requests.put(
            f"{bucket}/{zip_path.name}", data=fp, headers=headers(), timeout=300
        )
    r.raise_for_status()
    return r.json()


def publish(dep_id):
    r = requests.post(
        f"{ZENODO_API}/deposit/depositions/{dep_id}/actions/publish",
        headers=headers(),
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true", help="publish the prepared deposit")
    args = ap.parse_args()

    if args.publish:
        if not STATE_FILE.exists():
            sys.exit("No deposit state found; run without --publish first.")
        state = json.loads(STATE_FILE.read_text())
        rec = publish(state["id"])
        print("\n=== PUBLISHED ===")
        print("DOI:", rec["doi_url"])
        print("Record:", rec["links"].get("html"))
        print("\nAdd to the manuscript, then cite in the reference list.")
        return

    zip_path = make_snapshot()
    dep = create_deposit()
    uploaded = upload(dep, zip_path)
    STATE_FILE.write_text(json.dumps({
        "id": dep["id"],
        "doi": dep["metadata"].get("prereserve_doi", {}).get("doi"),
        "dashboard": dep["links"].get("html"),
        "files": [uploaded.get("filename")] if isinstance(uploaded, dict) else [],
    }, indent=2))
    print("\n=== DRAFT READY (NOT PUBLISHED) ===")
    print("Deposit ID:", dep["id"])
    print("Reserved DOI:", dep["metadata"].get("prereserve_doi", {}).get("doi"))
    print("Dashboard:", dep["links"].get("html"))
    print("State file:", STATE_FILE)
    print("\nReview the draft in the dashboard, then run:")
    print("  python scripts/zenodo_prepare.py --publish")


if __name__ == "__main__":
    main()
