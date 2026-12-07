import h5py
import numpy as np
import cupy as cp
from scipy.io import savemat, loadmat


# ============================================================
# Basic parameters
# ============================================================

tolerance = 1e-10

data = loadmat("del_nm.mat")

temperature_list = data["temperatures"][0]
gap_d_list = data["gap_d"]
mu_list = data["chemical_potential"]
U_in_list = data["U_in_list"][0]
nut_list = data["nut_list"]
ndt_list = data["ndt_list"]

print("U_in_list =", U_in_list)

num_x_points = data["num_x_points"][0, 0]
num_k_points = data["num_k_points"][0, 0]

Vimp = data["Vimp"][0, 0]

Total_Nx_points = 2 * num_x_points
Nx = Total_Nx_points

index = int((Total_Nx_points - 1) / 2)

q_wave_vector = 2 * np.pi / (num_x_points * 10)

omega_list = np.linspace(0.001, 40, 50) * 0.001

eps_imaginary1 = np.pi * np.pi / (num_x_points * num_x_points)
eps_imaginary1 = 0.0025

Num_k_indices = 20
num_partition = 1

B_list = np.linspace(0.001, 10, 16) * 0.001
B_list = [0.0]


# ============================================================
# Xi values
# ============================================================

xi_list = np.array([
    1.0,
    1.5,
    2.5,
    4.0,
    6.0,
    10.0
], dtype=float)
xi_list = np.linspace(0.0,2.5,11)

J0 = 1.0


# ============================================================
# Site list
# ============================================================

site_list = range(Nx)

# Alternative choices:
# site_list = list(range(10)) + list(range(Nx - 10, Nx))
# site_list = list(range(index - 15, index + 15))

print("site_list =", list(site_list))


# ============================================================
# Helper functions
# ============================================================

def print_gpu_memory_usage(step):
    used_memory = cp.get_default_memory_pool().used_bytes() / (1024 ** 3)
    # Uncomment for debugging:
    # print(f"{step} - GPU Memory Used: {used_memory:.4f} GB")


def fermi_distribution(energy):
    """
    Zero-temperature Fermi function.

    f(E) = theta(-E)

    This version assumes real eigenvalues.
    """
    if cp.any(cp.iscomplex(energy)):
        raise ValueError("Input contains complex numbers, which are not supported.")

    return cp.heaviside(-cp.real(energy), 1.0)


# Finite-temperature version, if needed later:
#
# def fermi_distribution(energy, kT=0.00001):
#     x = energy / kT
#     return cp.where(
#         x > 0,
#         cp.exp(-x) / (1.0 + cp.exp(-x)),
#         1.0 / (1.0 + cp.exp(x))
#     )


def build_interaction_matrices(Nx, site_list, q_wave_vector, xi, J0=1.0):
    """
    Build the xi-dependent real-space interaction matrices.

    Interaction_Matrix_1:
        odd separation |i-j|

    Interaction_Matrix_2:
        even separation |i-j|

    beta_factor:
        finite-q phase factor:
        exp[-i q (i+1)] - exp[-i q (j+1)]

    The decay is controlled by xi:

        exp[-|i-j| / xi]
    """

    Interaction_Matrix_1 = np.zeros((Nx, Nx), dtype=np.complex128)
    Interaction_Matrix_2 = np.zeros((Nx, Nx), dtype=np.complex128)
    beta_factor = np.zeros((Nx, Nx), dtype=np.complex128)

    for i in site_list:
        for j in site_list:
            d = i - j

            beta_factor[i, j] = (
                np.exp(-1j * q_wave_vector * (i + 1))
                - np.exp(-1j * q_wave_vector * (j + 1))
            )

            if d == 0:
                continue

            decay = J0 * np.exp(-abs(d) / xi)

            if abs(d) % 2 == 0:
                Interaction_Matrix_2[i, j] = -np.sign(d) * decay
            else:
                Interaction_Matrix_1[i, j] = -np.sign(d) * decay

    return Interaction_Matrix_1, Interaction_Matrix_2, beta_factor


# ============================================================
# Output array
# ============================================================
#
# Shape:
#
#   att_results_all_xi_B[xi_index, B_index, U_index, omega_index]
#
# ============================================================

att_results_all_xi_B = np.zeros(
    (
        len(xi_list),
        len(B_list),
        len(U_in_list),
        len(omega_list)
    ),
    dtype=np.complex128
)


# Will be overwritten after reading the HDF5 files.
Nk_tot_global = None


# ============================================================
# Main loop
# ============================================================

for xi_index, xi in enumerate(xi_list):

    print("\n============================================================")
    print(f"Starting xi_index = {xi_index}, xi = {xi}")
    print("============================================================")

    Interaction_Matrix_1, Interaction_Matrix_2, beta_factor = build_interaction_matrices(
        Nx=Nx,
        site_list=site_list,
        q_wave_vector=q_wave_vector,
        xi=xi,
        J0=J0
    )

    for B_in, mag_field in enumerate(B_list):

        print(f"\nB index = {B_in}, B = {mag_field}")

        result_final = []

        for k_index in range(Num_k_indices):

            print(f"  k_index = {k_index}")

            for i_part in range(num_partition):

                att_result = cp.zeros(
                    (len(U_in_list), len(omega_list)),
                    dtype=cp.complex128
                )

                for i, u_in in enumerate(U_in_list):

                    print(f"    U index = {i}, U = {u_in}")

                    file_path = (
                        f"/home/user/Downloads/aman_user/allcasese_holedoped/"
                        f"afm_imp_duff_init/gap_afm_imp/afm/eigenky/"
                        f"EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
                    )

                    with h5py.File(file_path, "r") as h5file:
                        ky_batch = h5file["k_y_batch"][:]
                        eigenvalues_list = h5file["eigenvalues_list"][:]
                        eigenvectors_list = h5file["eigenvectors_list"][:]

                        Nx_from_file = 2 * h5file.attrs["num_x_points"]
                        Nk_tot = h5file.attrs["num_k_points"]

                    Nk_tot_global = Nk_tot

                    if Nx_from_file != Nx:
                        raise ValueError(
                            f"Nx mismatch: file has Nx = {Nx_from_file}, "
                            f"but code has Nx = {Nx}"
                        )

                    Nk = len(ky_batch)

                    dimension = np.shape(eigenvectors_list)
                    Nky, sites, dim_energy = dimension

                    if Nky != Nk:
                        raise ValueError(
                            f"Nky mismatch: len(ky_batch) = {Nk}, "
                            f"but eigenvectors_list has Nky = {Nky}"
                        )

                    size = sites // 2

                    # ====================================================
                    # Form factors
                    # ====================================================

                    Fky_1 = 0.707 * cp.asarray([
                        -2 * np.cos(ky * 0.5) for ky in ky_batch
                    ], dtype=cp.complex128)

                    Fky_2 = cp.asarray([
                        -0.3 for ky in ky_batch
                    ], dtype=cp.complex128)

                    # ====================================================
                    # Move xi-dependent interaction matrices to GPU
                    # ====================================================

                    Interaction_Matrix_gpu_1 = cp.asarray(Interaction_Matrix_1)
                    Interaction_Matrix_gpu_2 = cp.asarray(Interaction_Matrix_2)
                    beta_factor_gpu = cp.asarray(beta_factor)

                    # ====================================================
                    # temp0_gpu[k, i, j]
                    # ====================================================

                    temp0_gpu_1 = cp.einsum(
                        'ij,ij,k->kij',
                        Interaction_Matrix_gpu_1,
                        beta_factor_gpu,
                        Fky_1
                    )

                    temp0_gpu_2 = cp.einsum(
                        'ij,ij,k->kij',
                        Interaction_Matrix_gpu_2,
                        beta_factor_gpu,
                        Fky_2
                    )

                    temp0_gpu = temp0_gpu_1 + temp0_gpu_2

                    del Interaction_Matrix_gpu_1
                    del Interaction_Matrix_gpu_2
                    del beta_factor_gpu
                    del Fky_1
                    del Fky_2
                    del temp0_gpu_1
                    del temp0_gpu_2

                    cp.get_default_memory_pool().free_all_blocks()

                    # ====================================================
                    # fmn1_result[omega, k, m, n]
                    # ====================================================

                    fmn1_result = cp.zeros(
                        (
                            len(omega_list),
                            Nk,
                            dim_energy,
                            dim_energy
                        ),
                        dtype=cp.complex128
                    )

                    eigenvalues_gpu = cp.asarray(eigenvalues_list)

                    eigenvalues_expanded = (
                        eigenvalues_gpu[:, :, None]
                        - eigenvalues_gpu[:, None, :]
                    )

                    fermi_m0 = fermi_distribution(
                        eigenvalues_gpu[:, :, None]
                    )

                    fermi_m1 = fermi_distribution(
                        eigenvalues_gpu[:, None, :]
                    )

                    fermi_diff = fermi_m0 - fermi_m1

                    for i_omega, omega in enumerate(omega_list):

                        omega_shifted = (
                            eps_imaginary1 * 1j
                            + eigenvalues_expanded
                            - omega
                        )

                        fmn1_result[i_omega] = -cp.imag(
                            fermi_diff / (omega_shifted * cp.pi)
                        )

                    del fermi_m0
                    del fermi_m1
                    del fermi_diff
                    del omega_shifted
                    del eigenvalues_expanded
                    del eigenvalues_gpu

                    cp.get_default_memory_pool().free_all_blocks()

                    # ====================================================
                    # u sector matrix element
                    # temp1_gpu[k, m, n]
                    # ====================================================

                    us_gpu = cp.asarray(eigenvectors_list[:, :size, :])

                    temp1_gpu = cp.einsum(
                        'kim,kjn,kij->kmn',
                        cp.conjugate(us_gpu),
                        us_gpu,
                        temp0_gpu
                    )

                    del us_gpu
                    cp.get_default_memory_pool().free_all_blocks()

                    # ====================================================
                    # v sector matrix element
                    # temp2_gpu[k, m, n]
                    # ====================================================

                    vs_gpu = cp.asarray(eigenvectors_list[:, size:, :])

                    temp2_gpu = cp.einsum(
                        'kin,kjm,kij->kmn',
                        vs_gpu,
                        cp.conjugate(vs_gpu),
                        temp0_gpu
                    )

                    del vs_gpu
                    del temp0_gpu

                    cp.get_default_memory_pool().free_all_blocks()

                    # ====================================================
                    # Final contraction
                    # ====================================================

                    fmn1_result_gpu = cp.asarray(fmn1_result)

                    a1_gpu = cp.einsum(
                        'kmn,kmn,Wkmn->W',
                        temp1_gpu,
                        cp.conjugate(temp1_gpu),
                        fmn1_result_gpu
                    )

                    print_gpu_memory_usage("After a1")

                    a2_gpu = -cp.einsum(
                        'kmn,kmn,Wkmn->W',
                        temp1_gpu,
                        cp.conjugate(temp2_gpu),
                        fmn1_result_gpu
                    )

                    print_gpu_memory_usage("After a2")

                    a3_gpu = -cp.einsum(
                        'kmn,kmn,Wkmn->W',
                        temp2_gpu,
                        cp.conjugate(temp1_gpu),
                        fmn1_result_gpu
                    )

                    print_gpu_memory_usage("After a3")

                    del temp1_gpu
                    cp.get_default_memory_pool().free_all_blocks()

                    a4_gpu = cp.einsum(
                        'kmn,kmn,Wkmn->W',
                        temp2_gpu,
                        cp.conjugate(temp2_gpu),
                        fmn1_result_gpu
                    )

                    print_gpu_memory_usage("After a4")

                    del fmn1_result_gpu
                    del fmn1_result
                    del temp2_gpu

                    cp.get_default_memory_pool().free_all_blocks()

                    att_result[i] = a1_gpu + a2_gpu + a3_gpu + a4_gpu

                    del a1_gpu
                    del a2_gpu
                    del a3_gpu
                    del a4_gpu

                    cp.get_default_memory_pool().free_all_blocks()

                result_final.append(att_result.get())

                del att_result
                cp.get_default_memory_pool().free_all_blocks()

        att_results_all_xi_B[xi_index, B_in] = np.sum(
            np.array(result_final),
            axis=0
        )

        print(
            f"Finished xi = {xi}, B = {mag_field}, "
            f"result shape = {att_results_all_xi_B[xi_index, B_in].shape}"
        )


# ============================================================
# Normalize and save
# ============================================================

if Nk_tot_global is None:
    raise RuntimeError("Nk_tot_global was never set. No HDF5 files were read.")

att_results_all_xi_B_normalized = att_results_all_xi_B / (
    Nk_tot_global * Total_Nx_points
)

savemat(
    "attenuation_vs_xi.mat",
    {
        "att_results_all_xi_B": att_results_all_xi_B_normalized,
        "omega_list": omega_list,
        "xi_list": xi_list,
        "B_list": np.asarray(B_list),
        "U_in_list": U_in_list,
        "q_wave_vector": q_wave_vector,
        "eps_imaginary1": eps_imaginary1,
        "J0": J0,
    }
)

print("\nSaved output to attenuation_vs_xi.mat")
print("att_results_all_xi_B shape =", att_results_all_xi_B_normalized.shape)
print("Indexing: att_results_all_xi_B[xi_index, B_index, U_index, omega_index]")
