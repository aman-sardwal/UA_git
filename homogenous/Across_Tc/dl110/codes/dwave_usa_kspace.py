import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat, loadmat
from scipy.linalg import eigh

# Load the existing homogeneous gap and chemical potential.
data = loadmat("bdg_dwave_kspace192.mat")
gap_list = data["gap"][0]
temperatures = data["temperatures"][0]
mu_list = data["chemical_potential"][0]

num_x_points = int(data["num_x_points"][0, 0])
num_k_points = int(data["num_k_points"][0, 0])

# Match the unchanged rotated real-space calculation.
N_parallel = 192
N_perp = 384

# Cartesian momentum components in original square-lattice units.
# Real-space phase increment: 2*pi/(2*N_parallel).
qx = np.pi / N_parallel
qy = np.pi / N_parallel

# Match the real-space response settings.
omega = 0.01
eps_imaginary = 0.005

# Allowed cell momenta of the rotated periodic system.
K_parallel = 2 * np.pi * np.arange(N_parallel) / N_parallel
K_perp = 2 * np.pi * np.arange(N_perp) / N_perp

KP, KT = np.meshgrid(K_parallel, K_perp, indexing="ij")

# K_parallel = kx + ky
# K_perp     = kx - ky
kx0 = 0.5 * (KP + KT)
ky0 = 0.5 * (KP - KT)


def wrap_bz(k):
    return (k + np.pi) % (2 * np.pi) - np.pi


# Two unfolded branches for the two-site rotated unit cell.
branch0 = np.column_stack((
    wrap_bz(kx0).ravel(),
    wrap_bz(ky0).ravel()
))

branch1 = np.column_stack((
    wrap_bz(kx0 + np.pi).ravel(),
    wrap_bz(ky0 + np.pi).ravel()
))

zipped = np.concatenate((branch0, branch1), axis=0)
size_zipped = len(zipped)

assert size_zipped == 2 * N_parallel * N_perp

Nband = 1
hopping_nearest = -1.0
hopping_next_nearest = -0.3
onsite_energy = 0.0


def build_hopping_matrix(kx, ky):
    hopping = (
        2 * hopping_nearest * (np.cos(kx) + np.cos(ky))
        + 4 * hopping_next_nearest * np.cos(kx) * np.cos(ky)
    )
    return hopping


def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)


def Tanh(energy, temperature):
    return np.tanh(energy / (2 * temperature))


def bdg_ham(kx, ky, pairing_values, mu):
    h_uu = build_hopping_matrix(kx, ky) - mu
    h_vv = -np.conjugate(h_uu)
    h_uv = 2 * (np.cos(kx) - np.cos(ky)) * pairing_values
    h_vu = np.conjugate(h_uv)

    return np.block([
        [h_uu, h_uv],
        [h_vu, h_vv]
    ])


def solve_usa(k_zipped, temperature, pairing_values, mu):
    kx = k_zipped[0]
    ky = k_zipped[1]

    eigenvalues, eigenvectors = eigh(
        bdg_ham(kx, ky, pairing_values, mu)
    )

    kxplus = kx + qx
    kyplus = ky + qy

    eigenvaluesplus, eigenvectorsplus = eigh(
        bdg_ham(kxplus, kyplus, pairing_values, mu)
    )

    usa = 0

    # NNN diagonal bond: corresponds to real-space Fky_2 = 0.3
    Fkx = (
        np.exp(1j * (kx + ky)) * (1 - np.exp(1j * (qx + qy)))
        - np.conj(
            np.exp(1j * (kx + ky))
            * (1 - np.exp(1j * (qx + qy)))
        )
    )

    # NN bond along the original y direction
    Fky1 = (
        np.exp(1j * ky) * (1 - np.exp(1j * qy))
        - np.conj(
            np.exp(1j * ky) * (1 - np.exp(1j * qy))
        )
    )

    # NN bond along the original x direction
    Fky2 = (
        np.exp(1j * kx) * (1 - np.exp(1j * qx))
        - np.conj(
            np.exp(1j * kx) * (1 - np.exp(1j * qx))
        )
    )

    # Include both NN and NNN amplitudes before squaring.
    Fk = Fky1 + Fky2 + 0.3 * Fkx
    for m in range(len(eigenvalues)):
        for n in range(len(eigenvaluesplus)):
            uk = eigenvectors[:Nband, m][0]
            vk = eigenvectors[Nband:, m][0]
            ukq = eigenvectorsplus[:Nband, n][0]
            vkq = eigenvectorsplus[Nband:, n][0]

            fmn1 = np.imag(
                -1 / (
                    (
                        eps_imaginary * 1j
                        + eigenvalues[m]
                        - eigenvaluesplus[n]
                        - omega
                    ) * np.pi
                )
            ) * (
                fermi_function(eigenvalues[m], temperature)
                - fermi_function(eigenvaluesplus[n], temperature)
            )

            usa += (
                Fk * np.conj(Fk)
                * np.abs(
                    ukq * np.conj(uk) - vkq * np.conj(vk)
                )**2
                * fmn1
            )

    return usa


if __name__ == "__main__":
    print("Rotated cells:", N_parallel, "x", N_perp)
    print("Total momentum states:", size_zipped)
    print("qx, qy:", qx, qy)
    print("|q|:", np.hypot(qx, qy))
    print("omega, eta:", omega, eps_imaginary)

    att = np.zeros(len(temperatures), dtype=np.complex128)

    with Pool(processes=96) as pool:
        for i, temp in enumerate(temperatures):
            pairing_values = gap_list[i]
            chemical_potential = mu_list[i]

            bdg_solver = partial(
                solve_usa,
                temperature=temp,
                pairing_values=pairing_values,
                mu=chemical_potential
            )

            results = pool.map(bdg_solver, zipped)
            att[i] = sum(results) / size_zipped

            print(
                f"T = {temp:.8f}, attenuation = {att[i]}"
            )

    savemat(
        "kspace_realspace.mat",
        {
            "attenuation": att,
            "gap": gap_list,
            "temperatures": temperatures,
            "chemical_potential": mu_list,
            # Retained input metadata; not the new response-grid size.
            "num_k_points": num_k_points,
            "num_x_points": num_x_points,
            # Actual response geometry and parameters.
            "N_parallel": N_parallel,
            "N_perp": N_perp,
            "num_momentum_states": size_zipped,
            "kx_values": zipped[:, 0],
            "ky_values": zipped[:, 1],
            "qx": qx,
            "qy": qy,
            "omega": omega,
            "eps_imaginary": eps_imaginary,
            "nn_coupling": 1,
            "nnn_coupling": 0.3,
            "momentum_grid": "unfolded_rotated_periodic_cell",
            "input_file": "bdg_dwave_kspace192.mat"
        }
    )
