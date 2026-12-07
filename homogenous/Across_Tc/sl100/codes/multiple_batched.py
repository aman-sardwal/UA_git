import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import loadmat,savemat
from scipy.linalg import eigh
import h5py
# Load the gap, temperature, and chemical potential data from file
#Importing
data = loadmat("bdg_swave_192.mat")
#data = loadmat("bdg_swave_smallgap_192.mat")

temperature_list = data["temperatures"][0]
gap_list = data["gap"]
mu_list = data["chemical_potential"][0]

#gap_list=np.concatenate([gap_list1,gap_list1,gap_list1],axis=1)


# Parameters for the BdG simulation
num_procs=48
Nk = data["num_k_points"][0,0]  # Number of k-points
Nx = data["num_x_points"][0,0]  # Lattice size in x-direction
batch_size = 48  # Choose a suitable batch size for `k_y_vals`


print(Nx,Nk,gap_list.shape)
# Hopping parameters
t_nearest = -1.0  # Nearest-neighbor hopping
t_next_nearest = -0.3  # Next-nearest-neighbor hopping (set to 0)
onsite_energy = 0.0  # On-site energy

# Other physical constants
max_iter = 1000  # Maximum number of iterations for convergence
chemical_potential = 0.01  # Chemical potential
v_interaction = -1.68 # Superconducting pairing potential

# Attenuation parameters
q_wave_vector = 2*np.pi / (0.5*Nx)  # Momegantum transfermi_distribution for attenuation calculation
omega = 0.001  # Frequency of excitation
eps_imaginary = 0.25*4*np.pi*np.pi/(Nx*Nx)#0.0005 #keeping eps_imaginary same Small imaginary term for frequency

# Momegantum points in the y-direction (k-space)
k_y_vals = np.linspace(-np.pi, np.pi - 2*np.pi/Nk, Nk)

# Hopping matrix elements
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

# Function to construct the hopping matrix based on momegantum in the y-direction
# def construct_hopping_matrix(k_y):
#     hopping_matrix = np.zeros((Nx, Nx), dtype=np.complex128)
#     for i in range(Nx):
#         for j in range(Nx):
#             for delta_x in [-1, 0, 1]:
#                 relative_position = i - (j - Nx)
#                 if (relative_position, delta_x) in hopping_dict:
#                     hopping_matrix[i, j] += hopping_dict[(relative_position, delta_x)] * np.exp(1j * delta_x * k_y)
#     return hopping_matrix
def construct_hopping_matrix(ky):
    """Construct the hopping matrix for a given ky value."""
    hopping_matrix = np.zeros((Nx, Nx), dtype=np.complex128)
    neighbor_ys = [-1, 0, 1]

    for i in range(Nx):
        for j in range(Nx):
            for y in neighbor_ys:
                if (i - (j - Nx), y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - (j - Nx), y)] * np.exp(1j * y * ky)
                elif (i - j, y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - j, y)] * np.exp(1j * y * ky)
                elif (i - (j + Nx), y) in hopping_dict:
                    hopping_matrix[i, j] += hopping_dict[(i - (j + Nx), y)] * np.exp(1j * y * ky)

    return hopping_matrix
# Function to generate the superconducting gap matrix
def create_gap_matrix(s_list):
    gap_matrix = np.zeros((Nx, Nx), dtype=np.complex128)
    for i, (row, col) in enumerate([(i, j) for i in range(Nx) for j in range(Nx) if i == j]):
        gap_matrix[row, col] = s_list[i]
    return gap_matrix

# fermi_distributionmi distribution function
def fermi_distributionmi_distribution(energy, kT):
    return 1 / (np.exp(energy / kT) + 1)

# Function to generate the interaction list for neighboring sites
def create_interaction_list():
    interaction_list = []
    for i in range(Nx):
        for j in range(Nx):
            if abs(i - j) == 1:
                interaction_list.append([i, j, -np.sign(i - j)])
    return np.array(interaction_list)

# Initial gap values (guess)
#initial_gap = [0.5 for i in range(Nx)]

# Function to calculate the attenuation
def calculate_eigen(k_y, kT, gap_vals, chemical_pot):

    # Construct the gap matrix
    gap_matrix = create_gap_matrix(gap_vals)

    # Construct the BdG Hamiltonian components
    
    
    hopping_matrix = construct_hopping_matrix(k_y)
    H_uu = hopping_matrix + np.diag(-np.ones(Nx, dtype=np.complex128) * chemical_pot)
    H_vv = -np.conjugate(H_uu)
    H_uv = gap_matrix
    H_vu = np.conjugate(np.transpose(H_uv))

    # Full BdG Hamiltonian
    H_bdg = np.block([[H_uu, H_uv], [H_vu, H_vv]])
    
    # Eigenvalue and eigenvector calculation
    eigenvalues, eigenvectors = eigh(H_bdg)
    return eigenvalues, eigenvectors


if __name__ == "__main__":
    with Pool(processes=num_procs) as pool:
        for k_index,ky_batch in enumerate(np.array_split(k_y_vals, Nk // batch_size)):
            eigenvalues_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Nx), dtype=np.complex128)
            eigenvectors_list = np.zeros((len(temperature_list), len(ky_batch), 2 * Nx, 2 * Nx), dtype=np.complex128)
            
            for i, current_temp in enumerate(temperature_list):
                
                partial_eigen_calc = partial(calculate_eigen, kT=current_temp, gap_vals=gap_list[i], chemical_pot=mu_list[i])
                
                # Process k_y_vals in batches
                
                results = pool.map(partial_eigen_calc, ky_batch)
                # Consolidate batch results
                eigenvalues = np.array([res[0] for res in results])
                eigenvectors = np.array([res[1] for res in results])
                eigenvalues_list[i] = eigenvalues
                eigenvectors_list[i] = eigenvectors
                print(f"Temp: {current_temp}, Eigenvalues shape: {eigenvalues.shape}, Eigenvectors shape: {eigenvectors.shape}")

    # Save the results in HDF5 format
            with h5py.File(f"/home/user/Downloads/aman_user/attenuation_latest/swave/Eigen_list/EigenKy_{int(Nx):d}_{int(k_index):d}.h5", "w") as h5file:
                h5file.create_dataset("k_y_batch", data=ky_batch)
                h5file.create_dataset("eigenvalues_list", data=eigenvalues_list)
                h5file.create_dataset("eigenvectors_list", data=eigenvectors_list)
                h5file.create_dataset("temperature_list", data=temperature_list)
                h5file.attrs["Nx"] = Nx
                h5file.attrs["Nk"] = Nk



