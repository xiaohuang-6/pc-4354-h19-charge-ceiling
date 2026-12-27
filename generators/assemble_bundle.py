#!/usr/bin/env python3
"""Assemble certs/bundle.json from a chosen list of verified certificate files in certs/.

Computes exact SHA-256 digests, checks exact contiguous [mu_min, mu_max] tiling,
writes certs/bundle.json, and runs pure-stdlib zero-trust verify_all_h19.verify_bundle().
"""
import gzip
import hashlib
import json
import os
import sys
from fractions import Fraction

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import verify_all_h19 as va


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def assemble(spec_path, certs_dir, out_bundle_path):
    with open(spec_path) as f:
        spec = json.load(f)
    ein = spec["energy_inputs"]
    e_lo = Fraction(ein["e_lo_78"])
    e1 = Fraction(ein["e_up_1"])
    e34 = Fraction(ein["e_up_34"])
    mu_min = 8 * (e_lo - e34)
    mu_max = 8 * (e1 - e_lo)
    bundle = {
        "schema": "pc4354-h19-bundle-v1",
        "U": 8, "t": 1, "t_prime": 0, "density": "7/8",
        "energy_inputs": ein,
        "mu_window": [str(mu_min), str(mu_max)],
        "b_target": spec["b_target"],
        "families": {},
    }
    for fam, files in spec["families"].items():
        entries = []
        for fn in files:
            p = os.path.join(certs_dir, fn)
            assert os.path.exists(p), f"Missing cert file: {p}"
            digest = sha256_file(p)
            with gzip.open(p, "rt") as gf:
                c = json.load(gf)
            entries.append({
                "file": fn,
                "sha256": digest,
                "mu_interval": c["mu_interval"],
                "objective": c["objective"],
                "b_claimed": c["b_claimed"],
            })
        bundle["families"][fam] = entries
    with open(out_bundle_path, "w") as f:
        json.dump(bundle, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {out_bundle_path} ({sum(len(v) for v in bundle['families'].values())} certs). Verifying...", flush=True)
    va.verify_bundle(out_bundle_path)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python3 assemble_bundle.py <spec.json> <certs_dir> <out_bundle.json>")
        sys.exit(1)
    assemble(sys.argv[1], sys.argv[2], sys.argv[3])
