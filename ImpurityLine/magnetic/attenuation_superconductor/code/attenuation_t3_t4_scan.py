import h5py
import numpy as np
import cupy as cp
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat, loadmat


t3nn_list = [-0.1]
t4nn_list = [-0.05]

tolerance = 1e-10

data = loadmat("del_nm.mat")
temperature_list = data["temperatures"][0]
gap_d_list = data["gap_d"]

mu_list = data["chemical_potential"]
U_in_list = data["U_in_list"][0]
nut_list = data["nut_list"]
ndt_list = data["ndt_list"]

print(U_in_list)

num_x_points = data["num_x_points"][0, 0]
num_k_points = data["num_k_points"][0, 0]


Total_Nx_points = 2 * num_x_points

index = int((Total_Nx_points - 1) / 2)
q_wave_vector = 2 * np.pi / (100)

omega_list = np.linspace(1,40.0,50, dtype=np.float64) * 0.001
omega_list=np.linspace(0.001,40,50)*0.001
eps_imaginary1 =np.pi*np.pi/(num_x_points*num_x_points)
eps_imaginary1=0.003#0.008




Num_k_indices=20
#Num_k_indices=2
num_partition=1 



B_list = np.linspace(0.001, 10, 16) * 0.001
B_list = [0.0]

Nx = Total_Nx_points

Interaction_Matrix_1 = np.zeros((Nx, Nx), dtype=np.complex128)
Interaction_Matrix_2 = np.zeros((Nx, Nx), dtype=np.complex128)
Interaction_Matrix_3 = np.zeros((Nx, Nx), dtype=np.complex128)
Interaction_Matrix_4 = np.zeros((Nx, Nx), dtype=np.complex128)
Interaction_Matrix_5 = np.zeros((Nx, Nx), dtype=np.complex128)
beta_factor = np.zeros((Nx, Nx), dtype=np.complex128)

site_list = range(Nx)
#site_list = list(range(10)) + list(range(-10, 0) + Nx)
#site_list = list(range(index - 15, index + 15))
print(site_list)

#for i in site_list:
#    for j in site_list:
#        beta_factor[i, j] = (
#            np.exp(-1j * q_wave_vector * (i + 1))
#            - np.exp(-1j * q_wave_vector * (j + 1))
#        )

#        if abs(i - j) == 1:
#            Interaction_Matrix_1[i, j] = -np.sign(i - j) / np.sqrt(2.0)

#        if abs(i - j) == 2:
#            Interaction_Matrix_2[i, j] = -np.sign(i - j)

#        if abs(i - j) == 3:
#            Interaction_Matrix_3[i, j] = -np.sign(i - j) / np.sqrt(2.0)

#        if abs(i - j) == 4:
#            Interaction_Matrix_4[i, j] = (
#                -(3.0 / np.sqrt(10.0)) * np.sign(i - j)
#            )
#        if abs(i - j) == 4:
#            Interaction_Matrix_5[i, j] = (
#                -(1.0 / np.sqrt(10.0)) * np.sign(i - j)
#            )
for i in site_list:
    for j in site_list:
        beta_factor[i, j] = (
            np.exp(-1j * q_wave_vector * (i + 1))
            - np.exp(-1j * q_wave_vector * (j + 1))
        )

        if abs(i - j) == 1:
            Interaction_Matrix_1[i, j] = -np.sign(i - j) / np.sqrt(2.0)

        if abs(i - j) == 2:
            Interaction_Matrix_2[i, j] = -np.sign(i - j)

        if abs(i - j) == 2:
            Interaction_Matrix_3[i, j] = -np.sign(i - j) / np.sqrt(2.0)

        if abs(i - j) == 3:
            Interaction_Matrix_4[i, j] = (
                -(3.0 / np.sqrt(10.0)) * np.sign(i - j)
            )
        if abs(i - j) == 1:
            Interaction_Matrix_5[i, j] = (
                -(1.0 / np.sqrt(10.0)) * np.sign(i - j)
            )

att_results_all_t3_t4_B = np.zeros(
    (
        len(t3nn_list),
        len(t4nn_list),
        len(B_list),
        len(U_in_list),
        len(omega_list),
    ),
    dtype=np.complex128,
)

for t3_index, t3nn in enumerate(t3nn_list):
    for t4_index, t4nn in enumerate(t4nn_list):
        print("t3nn =", t3nn, "t4nn =", t4nn)

        for B_in, mag_field in enumerate(B_list):
            print(B_in)

            result_final = []

            for k_index in range(Num_k_indices):
                for i_part in range(num_partition):

                    def fermi_distribution(energy):
                        if cp.any(cp.iscomplex(energy)):
                            raise ValueError(
                                "Input contains complex numbers, which are not supported."
                            )
                        return cp.heaviside(-cp.real(energy), 1.0)
#                    def fermi_distribution(energy):
#                         x = energy / 0.001
#                         # For large positive x: exp(x) overflows → but f ≈ 0
#                         # For large negative x: exp(-x) is large → use alternative formula
#                         return cp.where(
#                             x > 0,
#                             cp.exp(-x) / (1.0 + cp.exp(-x)),
#                             1.0 / (1.0 + cp.exp(x))
#                         )
            


                    att_result = cp.zeros(
                        (len(U_in_list), len(omega_list)),
                        dtype=cp.complex128,
                    )

                    for i, u_in in enumerate(U_in_list):
                        file_path = f"/home/user/Downloads/aman_user/allcasese_holedoped/afm_imp_duff_init/gap_afm_imp/afm/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
                        #"/home/user/Downloads/aman_user/attenuation_github_compilatin/inhomogeneous/dwave_mbs/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"

                        with h5py.File(file_path, "r") as h5file:
                            ky_batch = h5file["k_y_batch"][:]
                            eigenvalues_list = h5file["eigenvalues_list"][:]
                            eigenvectors_list = h5file["eigenvectors_list"][:]
                            Nx = 2 * h5file.attrs["num_x_points"]
                            Nk_tot = h5file.attrs["num_k_points"]

                        Nk = len(ky_batch)

                        dimension = np.shape(eigenvectors_list)
                        Nky, sites, dim_energy = dimension

                        Fky_1 = cp.array(
                            [-2 * cp.cos(ky * 0.5) for ky in ky_batch]
                        )
                        Fky_2 = cp.array([-0.3 for ky in ky_batch])
                        Fky_3 = t3nn * cp.array(
                            [2 * cp.cos(ky) for ky in ky_batch]
                        )
                        Fky_4 = t4nn * cp.array(
                            [2 * cp.cos(ky * 0.5) for ky in ky_batch]
                        )
                        Fky_5 = t4nn * cp.array(
                            [2 * cp.cos(3*ky * 0.5) for ky in ky_batch]
                        )

                        Interaction_Matrix_gpu_1 = cp.asarray(
                            Interaction_Matrix_1
                        )
                        Interaction_Matrix_gpu_2 = cp.asarray(
                            Interaction_Matrix_2
                        )
                        Interaction_Matrix_gpu_3 = cp.asarray(
                            Interaction_Matrix_3
                        )
                        Interaction_Matrix_gpu_4 = cp.asarray(
                            Interaction_Matrix_4
                        )
                        Interaction_Matrix_gpu_5 = cp.asarray(
                            Interaction_Matrix_5
                        )
                        beta_factor_gpu = cp.asarray(beta_factor)

                        temp0_gpu_1 = cp.einsum(
                            "ij,ij,k->kij",
                            Interaction_Matrix_gpu_1,
                            beta_factor_gpu,
                            Fky_1,
                        )
                        temp0_gpu_2 = cp.einsum(
                            "ij,ij,k->kij",
                            Interaction_Matrix_gpu_2,
                            beta_factor_gpu,
                            Fky_2,
                        )
                        temp0_gpu_3 = cp.einsum(
                            "ij,ij,k->kij",
                            Interaction_Matrix_gpu_3,
                            beta_factor_gpu,
                            Fky_3,
                        )
                        temp0_gpu_4 = cp.einsum(
                            "ij,ij,k->kij",
                            Interaction_Matrix_gpu_4,
                            beta_factor_gpu,
                            Fky_4,
                        )
                        temp0_gpu_5 = cp.einsum(
                            "ij,ij,k->kij",
                            Interaction_Matrix_gpu_5,
                            beta_factor_gpu,
                            Fky_5,
                        )
                        temp0_gpu = (
                            temp0_gpu_1
                            + temp0_gpu_2
                            + temp0_gpu_3
                            + temp0_gpu_4
                            + temp0_gpu_5
                        )

                        del Interaction_Matrix_gpu_1
                        del Interaction_Matrix_gpu_2
                        del Interaction_Matrix_gpu_3
                        del Interaction_Matrix_gpu_4
                        del Interaction_Matrix_gpu_5
                        del beta_factor_gpu
                        del Fky_1
                        del Fky_2
                        del temp0_gpu_2
                        del temp0_gpu_1

                        cp.get_default_memory_pool().free_all_blocks()

                        size = sites // 2

                        fmn1_result = cp.zeros(
                            (
                                len(omega_list),
                                Nk,
                                dim_energy,
                                dim_energy,
                            ),
                            dtype=cp.complex128,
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
                        del fermi_diff
                        del omega_shifted
                        del eigenvalues_expanded
                        del eigenvalues_gpu

                        cp.get_default_memory_pool().free_all_blocks()

                        us_gpu = cp.asarray(
                            eigenvectors_list[:, :size, :]
                        )

                        temp1_gpu = cp.einsum(
                            "kim,kjn,kij->kmn",
                            np.conjugate(us_gpu),
                            us_gpu,
                            temp0_gpu,
                        )

                        del us_gpu

                        cp.get_default_memory_pool().free_all_blocks()

                        vs_gpu = cp.asarray(
                            eigenvectors_list[:, size:, :]
                        )

                        temp2_gpu = cp.einsum(
                            "kin,kjm,kij->kmn",
                            vs_gpu,
                            np.conjugate(vs_gpu),
                            temp0_gpu,
                        )

                        del vs_gpu

                        cp.get_default_memory_pool().free_all_blocks()

                        fmn1_result_gpu = cp.asarray(fmn1_result)

                        a1_gpu = cp.einsum(
                            "kmn,kmn,Wkmn->W",
                            temp1_gpu,
                            cp.conjugate(temp1_gpu),
                            fmn1_result_gpu,
                        )

                        a2_gpu = -cp.einsum(
                            "kmn,kmn,Wkmn->W",
                            temp1_gpu,
                            cp.conjugate(temp2_gpu),
                            fmn1_result_gpu,
                        )

                        a3_gpu = -cp.einsum(
                            "kmn,kmn,Wkmn->W",
                            temp2_gpu,
                            cp.conjugate(temp1_gpu),
                            fmn1_result_gpu,
                        )

                        del temp1_gpu

                        cp.get_default_memory_pool().free_all_blocks()

                        a4_gpu = cp.einsum(
                            "kmn,kmn,Wkmn->W",
                            temp2_gpu,
                            cp.conjugate(temp2_gpu),
                            fmn1_result_gpu,
                        )

                        del fmn1_result_gpu
                        del temp2_gpu

                        cp.get_default_memory_pool().free_all_blocks()

                        att_result[i] = (
                            a1_gpu + a2_gpu + a3_gpu + a4_gpu
                        )

                    result_final.append(att_result.get())

            att_results_all_t3_t4_B[
                t3_index,
                t4_index,
                B_in,
            ] = np.sum(np.array(result_final), axis=0)

savemat(
    "attenuation_2.mat",
    {
        "att_results_all_B": (
            att_results_all_t3_t4_B[0][0]
            / (Nk_tot * Total_Nx_points)
        ),
        "t3nn_list": np.asarray(t3nn_list),
        "t4nn_list": np.asarray(t4nn_list),
        "B_list": np.asarray(B_list),
        "U_in_list": np.asarray(U_in_list),
        "omega_list": omega_list,
    },
)
