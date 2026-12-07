import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import loadmat
from scipy.linalg import eigh
import h5py
import cupy as cp       

# Load data
data = loadmat("bdg_Dwave_192.mat")
temperature_list = data["temperatures"][0]
gap_list_off1 = data["gap_off"]
gap_list_dia1 = data["gap_dia"]
mu_list = data["chemical_potential"][0]
gap_list_off=np.concatenate([gap_list_off1,gap_list_off1,gap_list_off1,gap_list_off1,gap_list_off1],axis=1)
gap_list_dia=np.concatenate([gap_list_dia1,gap_list_dia1,gap_list_dia1,gap_list_dia1,gap_list_dia1],axis=1)
#gap_list_off=np.concatenate([gap_list_off2,gap_list_off2],axis=1)
#gap_list_dia=np.concatenate([gap_list_dia2,gap_list_dia2],axis=1)
# Simulation parameters
num_procs = 48
Nx =  data["num_x_points"][0, 0]
Nk =  data["num_k_points"][0, 0]
batch_size = 48  # Choose a suitable batch size for `k_y_vals`

print(Nx,Nk,Nk/batch_size)
# Physical and hopping parameters
t_nearest = -1.0
t_next_nearest = -0.3
onsite_energy = 0.0
q_wave_vector = 2 * np.pi / (0.5 * Nx)
omega = 0.025
eps_imaginary = 0.0125
k_y_vals = np.linspace(-np.pi, np.pi - 2 * np.pi / Nk, Nk)
hopping_dict = {
    (0, 0): onsite_energy,
    (-1, 0): t_nearest,
    (0, -1): t_nearest,
    (1, 0): t_nearest,
    (0, 1): t_nearest,
    (-1, -1): t_next_nearest,
    (1, -1): t_next_nearest,
    (-1, 1): t_next_nearest,
    (1, 1): t_next_nearest,
}

# Pairing matrix indices
pairing_indices_off = [(i, j) for i in range(Nx) for j in range(Nx) if abs(i - j) == 1 or abs(i - j - Nx) == 1 or abs(i - j + Nx) == 1]
pairing_indices_dia = [(i, j) for i in range(Nx) for j in range(Nx) if i == j]

def construct_hopping_matrix(ky):
    hopping_matrix = np.zeros((Nx, Nx), dtype=np.complex128)
    for i in range(Nx):
        for j in range(Nx):
            for y in [-1, 0, 1]:
                if (i - (j - Nx), y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - (j - Nx), y)] * np.exp(1j * y * ky)
                elif (i - j, y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - j, y)] * np.exp(1j * y * ky)
                elif (i - (j + Nx), y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - (j + Nx), y)] * np.exp(1j * y * ky)
    return hopping_matrix

def construct_pairing_matrix(pair_values, indices):
    pairing_matrix = np.zeros((Nx, Nx), dtype=np.complex128)
    for index, (row, col) in enumerate(indices):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix

def calculate_eigen(ky, kT, pairing_values_off, pairing_values_dia, mu):
    pairing_matrix_off = construct_pairing_matrix(pairing_values_off, pairing_indices_off)
    pairing_matrix_dia = construct_pairing_matrix(pairing_values_dia, pairing_indices_dia)
    
    h_uu = construct_hopping_matrix(ky) + np.diag(-np.ones(Nx) * mu)
    h_vv = -np.conjugate(h_uu)
    h_uv = pairing_matrix_off - 2 * np.cos(ky) * pairing_matrix_dia
    h_vu = np.conjugate(h_uv.T)
    
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    return eigenvalues, eigenvectors

if __name__ == "__main__":
    with Pool(processes=num_procs) as pool:
        for k_index,ky_batch in enumerate(np.array_split(k_y_vals, Nk // batch_size)):
            eigenvalues_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Nx), dtype=np.complex128)
            eigenvectors_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Nx, 2 * Nx), dtype=np.complex128)
            
            for i, current_temp in enumerate(temperature_list):
                
                partial_eigen_calc = partial(calculate_eigen, kT=current_temp, pairing_values_off=gap_list_off[i], pairing_values_dia=gap_list_dia[i], mu=mu_list[i])
                
                # Process k_y_vals in batches
                
                results = pool.map(partial_eigen_calc, ky_batch)
                # Consolidate batch results
                eigenvalues = np.array([res[0] for res in results])
                eigenvectors = np.array([res[1] for res in results])
                eigenvalues_list[i] = eigenvalues
                eigenvectors_list[i] = eigenvectors
                print(f"Temp: {current_temp}, Eigenvalues shape: {eigenvalues.shape}, Eigenvectors shape: {eigenvectors.shape}")

    # Save the results in HDF5 format
            with h5py.File(f"/home/user/Downloads/aman_user/attenuation_latest/dwave/Eigen/EigenKy_{int(Nx):d}_{int(k_index):d}.h5", "w") as h5file:
                h5file.create_dataset("k_y_batch", data=ky_batch)
                h5file.create_dataset("eigenvalues_list", data=eigenvalues_list)
                h5file.create_dataset("eigenvectors_list", data=eigenvectors_list)
                h5file.create_dataset("temperature_list", data=temperature_list)
                h5file.attrs["Nx"] = Nx
                h5file.attrs["Nk"] = Nk

