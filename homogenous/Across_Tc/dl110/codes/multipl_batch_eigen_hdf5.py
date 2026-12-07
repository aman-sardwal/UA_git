import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import loadmat
from scipy.linalg import eigh
import h5py
import cupy as cp       

# Load data

data = loadmat("bdg_l110.mat")
temperature_list = data["temperatures"][0]
gap_list1 = data["gap"]
mu_list = data["chemical_potential"][0]



gap_list=np.concatenate([gap_list1,gap_list1,gap_list1],axis=1)

# Simulation parameters
num_procs = 48
Nx =  data["num_x_points"][0, 0]
Nk =  data["num_k_points"][0, 0]
num_x_points=Nx
batch_size = 48  # Choose a suitable batch size for `k_y_vals`

print(Nx,Nk,Nk/batch_size)
# Physical and hopping parameters


hopping_nearest = -1.0
hopping_next_nearest = -0.3
Flagx = 1  # A flag used in calculations
onsite_energy = 0.0
max_iterations = 500
chemical_potential = 0.01
target_density = 0.8
tolerance = 1e-7
interaction_strength = (0.78)


# Momentum grid for ky
ky_values = np.linspace(-2*np.pi, 2*np.pi - 4 * np.pi / Nk, Nk)
k_y_vals=ky_values

# Nearest neighbor hopping
hopping_matrix_elements = {
    # Nearest neighbor hopping terms
    (0, 0, 0, 1): hopping_nearest,
    (0, 0, 1, 0): hopping_nearest,
    (1, 0, 1, 0): hopping_nearest,
    (1, 1, 1, 0): hopping_nearest,
    (0, 1, 1, 0): hopping_nearest,
    (-1, 0, 0, 1): hopping_nearest,
    (-1, -1, 0, 1): hopping_nearest,
    (0, -1, 0, 1): hopping_nearest,

    # Next-nearest neighbor hopping terms
    (1, 0, 0, 0): hopping_next_nearest,
    (0, 1, 0, 0): hopping_next_nearest,
    (-1, 0, 0, 0): hopping_next_nearest,
    (0, -1, 0, 0): hopping_next_nearest,
    (1, 0, 1, 1): hopping_next_nearest,
    (0, 1, 1, 1): hopping_next_nearest,
    (-1, 0, 1, 1): hopping_next_nearest,
    (0, -1, 1, 1): hopping_next_nearest,
}
def build_hopping_matrix(ky):
    """Construct the hopping matrix for a given ky value."""
    hopping_matrix = np.zeros((num_x_points,2, num_x_points,2), dtype=np.complex128)
    neighbor_ys = [-1, 0, 1]

    for i in range(num_x_points):
        for m in range(2):
            for j in range(num_x_points):
                for n in range(2):
                    for y in neighbor_ys:
                        if (j - (i - num_x_points), y,m,n) in hopping_matrix_elements:
                            hopping_matrix[i,m, j,n] += hopping_matrix_elements[(j - (i - num_x_points), y,m,n)] * np.exp(1j *0.5* (n-m) * ky)* np.exp(1j * y * ky)*Flagx
                        elif (j - i, y,m,n) in hopping_matrix_elements:
                            hopping_matrix[i,m, j,n] += hopping_matrix_elements[(j - i, y,m,n)] * np.exp(1j * y * ky)* np.exp(1j *0.5* (n-m) * ky)
                        elif (j - (i + num_x_points), y,m,n) in hopping_matrix_elements:
                            hopping_matrix[i,m, j,n] += hopping_matrix_elements[(j - (i + num_x_points), y,m,n)] * np.exp(1j *0.5* (n-m) * ky)* np.exp(1j * y * ky)*Flagx

    return hopping_matrix.reshape(num_x_points*2,num_x_points*2)

Total_Nx_points=2*num_x_points
pairing_index = [[j if abs(i - j) == 1 or abs(i - j - Total_Nx_points) == 1 and Flagx !=0 or
                       abs(i - j + Total_Nx_points) == 1 and Flagx !=0 else None for j in range(Total_Nx_points)] 
                       for i in range(Total_Nx_points)]
pairing_indices = [(i, j) for i in range(Total_Nx_points) for j in pairing_index[i] if j is not None]
print(pairing_indices)


def construct_pairing_matrix(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((Total_Nx_points, Total_Nx_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix

def exppos(ky):
    diag_matrix = np.eye(Total_Nx_points, k=1) * np.exp(1j * ky / 2) + np.eye(Total_Nx_points, k=-1) * np.exp(-1j * ky / 2)
    
    # Add Flagx term for boundary conditions
    if Flagx != 0:
        diag_matrix[0, Total_Nx_points-1] = np.exp(-1j * ky / 2)
        diag_matrix[Total_Nx_points-1, 0] = np.exp(1j * ky / 2)

    return diag_matrix

# Function to create expneg (which is the conjugate of exppos)
def expneg(ky):
    return np.conjugate(exppos(ky))
# print(exppos(np   .pi/5))

def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)

# Function to generate the interaction list for neighboring sites

# Function to calculate the attenuation
def calculate_eigen(ky, temperature, pairing_values, mu):
    exp=exppos(ky)-expneg(ky)
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    pairing_matrix= construct_pairing_matrix(pairing_values)
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(ky) + np.diag(-np.ones(Total_Nx_points) * mu)
    h_vv = -np.conjugate(h_uu.T)
    h_uv = pairing_matrix*exp
    h_vu = np.conjugate(h_uv.T)
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    return eigenvalues, eigenvectors





if __name__ == "__main__":
    with Pool(processes=num_procs) as pool:
        for k_index,ky_batch in enumerate(np.array_split(k_y_vals, Nk // batch_size)):
            eigenvalues_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Total_Nx_points), dtype=np.complex128)
            eigenvectors_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Total_Nx_points, 2 * Total_Nx_points), dtype=np.complex128)
            
            for i, current_temp in enumerate(temperature_list):
                
                partial_eigen_calc = partial(calculate_eigen, temperature=current_temp, pairing_values=gap_list[i]   , mu=mu_list[i])
                
                # Process k_y_vals in batches
                
                results = pool.map(partial_eigen_calc, ky_batch)
                # Consolidate batch results
                eigenvalues = np.array([res[0] for res in results])
                eigenvectors = np.array([res[1] for res in results])
                eigenvalues_list[i] = eigenvalues
                eigenvectors_list[i] = eigenvectors
                print(f"Temp: {current_temp}, Eigenvalues shape: {eigenvalues.shape}, Eigenvectors shape: {eigenvectors.shape}")

    # Save the results in HDF5 format
            with h5py.File(f"/home/user/Downloads/aman_user/attenuation_latest/dl110/Eigenky/EigenKy_{int(Nx):d}_{int(k_index):d}.h5", "w") as h5file:
                h5file.create_dataset("k_y_batch", data=ky_batch)
                h5file.create_dataset("eigenvalues_list", data=eigenvalues_list)
                h5file.create_dataset("eigenvectors_list", data=eigenvectors_list)
                h5file.create_dataset("temperature_list", data=temperature_list)
                h5file.attrs["Nx"] = Nx
                h5file.attrs["Nk"] = Nk

