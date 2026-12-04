# -*- coding: utf-8 -*-
"""Simulated four-channel BSE input of the BSE calibration, computed from height maps.

For channel a (file {name}-{a}.npy, a = 0, 90, 180, 270) the VSA is rotated about the beam axis to the detector
azimuth phi_a = azimuth0 + a (normal-map frame: x = column, y = row down; direction of the brightest facets), and
the simulated intensity is the VSA integral of the cosine with the surface normal:
    v_a = sum over the VSA cells c of w_c u_c            (VSA-integrated direction vector of the quadrant)
    S   = n . v_a                                        (linear form: every direction inside the VSA is exposed)
With --occlusion, every emission direction of every pixel is tested for occlusion by the surface itself
(occlusion_sim.py, needs CUDA). _v_q.json records v_a and the azimuths; bse_calib/train.py reads the model azimuth
(phi_a + 180) from it.

Usage: python make_sem_simulation.py --afm-dir <height maps> --vsa <vsa.npy> --pixel-size <m> --out <folder>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import occlusion_sim  # noqa: E402
from utils import compute_normal_from_depth  # same function the training dataset uses  # noqa: E402

A = ("0", "90", "180", "270")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--afm-dir", required=True, help="height maps {name}.npy in metres")
    ap.add_argument("--vsa", required=True, help="VSA mask (.npy, emission-direction grid, 1 = reaches the detector)")
    ap.add_argument("--pixel-size", type=float, required=True, help="metres per pixel of the height maps")
    ap.add_argument("--azimuth0", type=float, default=215.72,
                    help="detector azimuth of channel 0 in degrees; channel a lies at azimuth0 + a (default 215.72, "
                         "the value in sem_recon/config vft.detector_azimuth_deg)")
    ap.add_argument("--occlusion", action="store_true",
                    help="include occlusion by the surface (per-pixel ray test, needs CUDA)")
    ap.add_argument("--samples", nargs="*", default=None,
                    help="subset of sample names (default: every .npy file in --afm-dir)")
    ap.add_argument("--out", required=True, help="output folder")
    a = ap.parse_args()

    occlusion_sim.configure(a.afm_dir, a.vsa)
    az = {l: (a.azimuth0 + int(l)) % 360.0 for l in A}
    vq = {}
    for l in A:
        U, w = occlusion_sim.quadrant_dirs(int(l), az[l])
        vq[l] = (U * w[:, None]).sum(0)
    names = a.samples or sorted(os.path.splitext(f)[0] for f in os.listdir(a.afm_dir) if f.endswith(".npy"))
    os.makedirs(a.out, exist_ok=True)

    report = []
    for n in names:
        if a.occlusion:
            for l in A:
                S, S_lin, n_occ = occlusion_sim.simulate(n, int(l), a.pixel_size, az[l])
                report.append((n, int(l), n_occ, float(np.abs(S - S_lin).max())))
                np.save(os.path.join(a.out, f"{n}-{l}.npy"), S.astype(np.float32))
        else:
            d = np.load(os.path.join(a.afm_dir, f"{n}.npy")).astype(np.float32) / a.pixel_size
            nrm = compute_normal_from_depth(torch.from_numpy(d)).numpy().astype(np.float64)
            for l in A:
                np.save(os.path.join(a.out, f"{n}-{l}.npy"), np.tensordot(vq[l], nrm, axes=(0, 0)).astype(np.float32))
    if report:
        json.dump(report, open(os.path.join(a.out, "_occlusion_report.json"), "w"))

    meta = {l: vq[l].tolist() for l in A}
    meta["_azimuth_deg"] = {l: round(az[l], 2) for l in A}
    meta["_model_detector_azimuth_deg"] = {l: round((az[l] + 180.0) % 360.0, 2) for l in A}
    meta["_note"] = (f"azimuth(channel a) = {a.azimuth0} + a; v_a = VSA-integrated direction vector; "
                     f"S = n . v_a{' with occlusion' if a.occlusion else ''}")
    json.dump(meta, open(os.path.join(a.out, "_v_q.json"), "w", encoding="utf-8"), indent=2)
    print(f"wrote {len(names)} samples x 4 channels to {a.out}"
          f"{' (with occlusion)' if a.occlusion else ''}")


if __name__ == "__main__":
    main()
