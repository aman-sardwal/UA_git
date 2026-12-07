#!/usr/bin/env python3
"""
Simple low-temperature d-wave ultrasonic attenuation in k-space.

Edit the constants below and run:

    python3 atten_lowtemp_simple.py
"""

from functools import partial
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import eigh


# ============================================================
# USER SETTINGS
# ============================================================

INPUT_FILE = "lowtemp.mat"
OUTPUT_FILE = "kspace.mat"

K_MESH_MULTIPLIER = 20

ETA = 0.00005
OMEGA = 0.0005

NORMALIZE_BY_MESH = True

# Set manually if you want, for example PROCESSES = 28
PROCESSES = 96

# Defaults used only if these are absent in the .mat file
DEFAULT_HOPPING_NEAREST = -1.0
DEFAULT_HOPPING_NEXT_NEAREST = -0.3

Nband = 1


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def scalar_from_mat(data, key, default):
    if key not in data:
        return default
    arr = np.asarray(data[key])
    return float(arr.ravel()[0])


def fermi_difference(e1, e2, temperature):
    """
    Stable low-temperature expression for f(e1) - f(e2).

    f(E,T) = 1/2 [1 - tanh(E/(2T))]
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)

    if temperature <= 0.0:
        return (e1 < 0.0).astype(np.float64) - (e2 < 0.0).astype(np.float64)

    x1 = np.clip(e1 / (2.0 * temperature), -350.0, 350.0)
    x2 = np.clip(e2 / (2.0 * temperature), -350.0, 350.0)

    return 0.5 * (np.tanh(x2) - np.tanh(x1))


def lorentzian(delta_minus_omega, eta):
    x = np.asarray(delta_minus_omega, dtype=np.float64)
    return eta / (np.pi * (x * x + eta * eta))


def build_hopping_matrix(kx, ky, hopping_nearest, hopping_next_nearest):
    return (
        2.0 * hopping_nearest * (np.cos(kx) + np.cos(ky))
        + 4.0 * hopping_next_nearest * np.cos(kx) * np.cos(ky)
    )


def bdg_ham(kx, ky, pairing_value, mu, hopping_nearest, hopping_next_nearest):
    xi_k = build_hopping_matrix(
        kx, ky, hopping_nearest, hopping_next_nearest
    ) - mu

    delta_k = 2.0 * (np.cos(kx) - np.cos(ky)) * pairing_value

    return np.array(
        [
            [xi_k, delta_k],
            [np.conjugate(delta_k), -np.conjugate(xi_k)],
        ],
        dtype=np.complex128,
    )


def dwave_usa_vertex_abs2(kx, ky, qx, qy, hopping_nearest, hopping_next_nearest):
    """
    Full d-wave USA vertex:

        Fkx  = exp[i(kx+ky)] * (1 - exp[i(qx+qy)]) - c.c.
        Fky1 = exp[i ky]    * (1 - exp[i qy])       - c.c.
        Fky2 = exp[i kx]    * (1 - exp[i qx])       - c.c.

        Fk = tprime * Fkx + t * (Fky1 + Fky2)
    """

    Fkx = (
        np.exp(1j * (kx + ky)) * (1.0 - np.exp(1j * (qx + qy)))
        - np.conjugate(
            np.exp(1j * (kx + ky)) * (1.0 - np.exp(1j * (qx + qy)))
        )
    )

    Fky1 = (
        np.exp(1j * ky) * (1.0 - np.exp(1j * qy))
        - np.conjugate(np.exp(1j * ky) * (1.0 - np.exp(1j * qy)))
    )

    Fky2 = (
        np.exp(1j * kx) * (1.0 - np.exp(1j * qx))
        - np.conjugate(np.exp(1j * kx) * (1.0 - np.exp(1j * qx)))
    )

    Fk = hopping_next_nearest * Fkx + hopping_nearest * (Fky1 + Fky2)

    return float(np.abs(Fk) ** 2)


# ============================================================
# ONE-k CONTRIBUTION
# ============================================================

def solve_usa(
    k_zipped,
    temperature,
    pairing_value,
    mu,
    hopping_nearest,
    hopping_next_nearest,
    qx,
    qy,
    eta,
    omega,
):
    kx = float(k_zipped[0])
    ky = float(k_zipped[1])

    eigenvalues, eigenvectors = eigh(
        bdg_ham(
            kx,
            ky,
            pairing_value,
            mu,
            hopping_nearest,
            hopping_next_nearest,
        )
    )

    kx_plus = kx + qx
    ky_plus = ky + qy

    eigenvalues_plus, eigenvectors_plus = eigh(
        bdg_ham(
            kx_plus,
            ky_plus,
            pairing_value,
            mu,
            hopping_nearest,
            hopping_next_nearest,
        )
    )

    u = eigenvectors[:Nband, :][0]
    v = eigenvectors[Nband:, :][0]

    uq = eigenvectors_plus[:Nband, :][0]
    vq = eigenvectors_plus[Nband:, :][0]

    coherence = np.abs(
        uq[None, :] * np.conjugate(u[:, None])
        - vq[None, :] * np.conjugate(v[:, None])
    ) ** 2

    delta_minus_omega = (
        eigenvalues[:, None] - eigenvalues_plus[None, :] - omega
    )

    kernel = lorentzian(delta_minus_omega, eta)

    fdiff = fermi_difference(
        eigenvalues[:, None],
        eigenvalues_plus[None, :],
        temperature,
    )

    vertex_abs2 = dwave_usa_vertex_abs2(
        kx,
        ky,
        qx,
        qy,
        hopping_nearest,
        hopping_next_nearest,
    )

    contribution = vertex_abs2 * np.sum(coherence * kernel * fdiff)

    return float(contribution)


# ============================================================
# MAIN SCRIPT
# ============================================================

def main():
    data = loadmat(INPUT_FILE)

    gap_list = np.asarray(data["gap"][0], dtype=np.float64)
    temperatures = np.asarray(data["temperatures"][0], dtype=np.float64)
    mu_list = np.asarray(data["chemical_potential"][0], dtype=np.float64)

    nk_sc = int(np.asarray(data["num_k_points"]).ravel()[0])
    num_x_points = int(np.asarray(data["num_x_points"]).ravel()[0])

    num_k_points = int(K_MESH_MULTIPLIER * nk_sc)

    hopping_nearest = scalar_from_mat(
        data,
        "hopping_nearest",
        DEFAULT_HOPPING_NEAREST,
    )

    hopping_next_nearest = scalar_from_mat(
        data,
        "hopping_next_nearest",
        DEFAULT_HOPPING_NEXT_NEAREST,
    )

    qx = 2.0 * np.pi / num_k_points
    qy = 2.0 * np.pi / num_k_points

    k_values = np.linspace(
        -np.pi,
        np.pi,
        num_k_points,
        endpoint=False,
        dtype=np.float64,
    )

    kx_grid, ky_grid = np.meshgrid(k_values, k_values, indexing="ij")
    zipped = np.column_stack((kx_grid.ravel(), ky_grid.ravel()))

    size_zipped = len(zipped)

    print("input file              =", INPUT_FILE)
    print("output file             =", OUTPUT_FILE)
    print("num_k_points            =", num_k_points)
    print("num_k_points^2          =", size_zipped)
    print("num_x_points            =", num_x_points)
    print("hopping_nearest         =", hopping_nearest)
    print("hopping_next_nearest    =", hopping_next_nearest)
    print("eta                     =", ETA)
    print("omega                   =", OMEGA)
    print("qx                      =", qx)
    print("qy                      =", qy)
    print("processes               =", PROCESSES)
    print("normalize_by_mesh       =", NORMALIZE_BY_MESH)
    print()

    attenuation = np.zeros(len(temperatures), dtype=np.float64)

    with Pool(processes=PROCESSES) as pool:
        for i, temp in enumerate(temperatures):
            pairing_value = float(gap_list[i])
            chemical_potential = float(mu_list[i])

            solver = partial(
                solve_usa,
                temperature=float(temp),
                pairing_value=pairing_value,
                mu=chemical_potential,
                hopping_nearest=hopping_nearest,
                hopping_next_nearest=hopping_next_nearest,
                qx=qx,
                qy=qy,
                eta=ETA,
                omega=OMEGA,
            )

            results = np.asarray(pool.map(solver, zipped), dtype=np.float64)

            total = np.sum(results, dtype=np.float64)

            if NORMALIZE_BY_MESH:
                total = total / size_zipped

            attenuation[i] = total

            print(
                f"T = {temp:.8g}  "
                f"Delta = {pairing_value:.8g}  "
                f"mu = {chemical_potential:.8g}  "
                f"attenuation = {attenuation[i]:.16e}"
            )

    savemat(
        OUTPUT_FILE,
        {
            "attenuation": attenuation,
            "gap": gap_list,
            "temperatures": temperatures,
            "chemical_potential": mu_list,
            "num_k_points": num_k_points,
            "num_x_points": num_x_points,
            "eps_imaginary": ETA,
            "omega": OMEGA,
            "qx": qx,
            "qy": qy,
            "k_mesh_multiplier": K_MESH_MULTIPLIER,
            "hopping_nearest": hopping_nearest,
            "hopping_next_nearest": hopping_next_nearest,
            "usa_vertex": "Fk=tprime*Fkx+t*(Fky1+Fky2)",
            "normalized_by_mesh": NORMALIZE_BY_MESH,
        },
    )

    print()
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
