import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
import h5py
      
# Parameters

data = loadmat("sns_bdg.mat")
#data = loadmat("bdg_swave_smallgap_192.mat")

phi_list = data["phi_list"][0]
gap_left = data["gap_left"]
gap_right = data["gap_right"]
mu_list = data["chemical_potential"][0]
#gap_list=np.concatenate([gap_list1,gap_list1,gap_list1],axis=1)

print(phi_list)
# Parameters for the BdG simulation
num_procs=24
#num_k_points = data["num_k_points"][0,0]  # Number of k-points
#num_x_points = data["num_x_points"][0,0] 
#hopping_nearest = data["hopping_nearest"][0,0] 
#hopping_next_nearest = data["hopping_next_nearest"][0,0] 
#interaction_strength = data["interaction_strength"][0,0] 

#junction_width = data["junction_width"][0,0] 
#flagx = data["flagx"][0,0] 
 # Lattice size in x-direction
batch_size = 96  # Choose a suitable batch size for `k_y_vals`

# Extract parameters
num_procs = 96
num_k_points = 5*data["num_k_points"][0,0]
num_x_points = data["num_x_points"][0,0]
hopping_nearest = data["hopping_nearest"][0,0]
hopping_next_nearest = data["hopping_next_nearest"][0,0]
interaction_strength = data["interaction_strength"][0,0]
phi_list = data["phi_list"][0]
junction_width = data["junction_width"][0,0]
flagx = data["flagx"][0,0]

# Pretty print
print("\n=== BdG Simulation Parameters ===")
print(f"{'num_procs':>25} : {num_procs}")
print(f"{'num_k_points':>25} : {num_k_points}")
print(f"{'num_x_points':>25} : {num_x_points}")
print(f"{'hopping_nearest (t)':>25} : {hopping_nearest}")
print(f"{'hopping_next_nearest (t\')':>25} : {hopping_next_nearest}")
print(f"{'interaction_strength (U)':>25} : {interaction_strength}")
print(f"{'phi_list':>25} : {phi_list}")
print(f"{'junction_width':>25} : {junction_width}")
print(f"{'flagx':>25} : {flagx}")
print("================================\n")
onsite_energy = 0.0




# Momegantum points in the y-direction (k-space)
ky_values = np.linspace(-np.pi, np.pi - 2*np.pi/num_k_points, num_k_points)

# Hopping matrix elements
# Hopping elements
hopping_matrix_elements = {
    (0, 0): onsite_energy,
    (-1, 0): hopping_nearest,
    (0, -1): hopping_nearest,
    (1, 0): hopping_nearest,
    (0, 1): hopping_nearest,
    (-1, -1): hopping_next_nearest,
    (1, -1): hopping_next_nearest,
    (-1, 1): hopping_next_nearest,
    (1, 1): hopping_next_nearest,
}

# Function to construct the hopping matrix based on momegantum in the y-direction
# def construct_hopping_matrix(k_y):
#     hopping_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
#     for i in range(num_x_points):
#         for j in range(num_x_points):
#             for delta_x in [-1, 0, 1]:
#                 relative_position = i - (j - num_x_points)
#                 if (relative_position, delta_x) in hopping_dict:
#                     hopping_matrix[i, j] += hopping_dict[(relative_position, delta_x)] * np.exp(1j * delta_x * k_y)
#     return hopping_matrix

def build_hopping_matrix(ky):
    """Construct the hopping matrix for a given ky value."""
    hopping_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    neighbor_ys = [-1, 0, 1]

    for i in range(num_x_points):
        for j in range(num_x_points):
            for y in neighbor_ys:
                if (i - (j - num_x_points), y) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - (j - num_x_points), y)] * np.exp(1j * y * ky) * flagx
                elif (i - j, y) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - j, y)] * np.exp(1j * y * ky)
                elif (i - (j + num_x_points), y) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - (j + num_x_points), y)] * np.exp(1j * y * ky)*flagx

    return hopping_matrix



pairing_index_left = [[j if i <= (num_x_points) // 2 - junction_width and j <= (num_k_points) // 2 - junction_width and i == j else None for j in range(num_x_points)] for i in range(num_x_points)]

pairing_indices_left = [(i, j) for i in range(num_x_points) for j in pairing_index_left[i] if j is not None]

pairing_index_right = [[j if i >= (num_x_points)  // 2 + junction_width and j >= (num_x_points)  // 2 + junction_width and i == j else None for j in range(num_x_points)] for i in range(num_x_points)]

pairing_indices_right = [(i, j) for i in range(num_x_points) for j in pairing_index_right[i] if j is not None]

print(pairing_indices_left)
print(pairing_indices_right)

def construct_pairing_matrix_left(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices_left):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix

def construct_pairing_matrix_right(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices_right):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix


def fermi_function(energy):
    return np.heaviside(-energy, 1)
def solve_bdg(ky,phi, pairing_values_left,pairing_values_right, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(ky) + np.diag(-np.ones(num_x_points,dtype=np.complex128) * mu)
    h_vv = -np.conjugate(h_uu)
    h_uv = np.exp(-1j * 0.5*phi) * np.abs(construct_pairing_matrix_left(pairing_values_left)) + np.exp(1j * 0.5*phi) * np.abs(construct_pairing_matrix_right(pairing_values_right))
    h_vu = np.conjugate(h_uv.T)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    
    # Solve the BdG eigenvalue problem
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    return eigenvalues, eigenvectors


pool = Pool(processes=num_procs) 

for k_index,ky_batch in enumerate(np.array_split(ky_values, num_k_points // batch_size)):
    eigenvalues_list = np.zeros((len(phi_list), len(ky_batch), 2 * num_x_points), dtype=np.complex128)
    eigenvectors_list = np.zeros((len(phi_list), len(ky_batch), 2 * num_x_points, 2 * num_x_points), dtype=np.complex128)
    evls_list=[]
    evecs_list=[]
    for i, phi_in in enumerate(phi_list):

        print(i)
        partial_eigen_calc = partial(solve_bdg, phi=phi_in, pairing_values_left=gap_left[i],pairing_values_right=gap_right[i], mu=mu_list[i])
        
        results = pool.map(partial_eigen_calc, ky_batch)
        
        eigenvalues = np.array([res[0] for res in results])
        eigenvectors = np.array([res[1] for res in results])
        eigenvalues_list[i] = eigenvalues
        eigenvectors_list[i] = eigenvectors
        print(f"strain: {i}, Eigenvalues shape: {eigenvalues.shape}, Eigenvectors shape: {eigenvectors.shape}")



        filtered_evals = []
        filtered_evecs = []
        Emin = -0.2
        Emax =  0.2
        evl=eigenvalues_list[i]
        evecs=eigenvectors_list[i,:,:,:]
        print("evecs",evecs.shape)
        for iky in range(evl.shape[0]):
            mask = (evl[iky] >= Emin) & (evl[iky] <= Emax)
            filtered_evals.append(evl[iky, mask])
            filtered_evecs.append(evecs[iky, :, mask])
            print(evl[iky, mask].shape)
        max_states = max(len(ev) for ev in filtered_evals)
        eigenvalues_padded = np.full((len(ky_batch), max_states), 10000.0)
        eigenvectors_padded = np.zeros((len(ky_batch),max_states, 2*num_x_points), dtype=np.complex128)

        for iky, ev in enumerate(filtered_evals):
            eigenvalues_padded[iky, :len(ev)] = ev
            eigenvectors_padded[iky, :len(ev)] = filtered_evecs[iky] 
        eigenvectors_padded=eigenvectors_padded.transpose(0,2,1)


        with h5py.File(f"/home/user/Downloads/aman_user/SNS_latest/14Ap2026/half_wholerange/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
    , "w") as h5file:
            h5file.create_dataset("k_y_batch", data=ky_batch)
            h5file.create_dataset("eigenvalues_list", data=np.array(eigenvalues_padded))
            h5file.create_dataset("eigenvectors_list", data=np.array(eigenvectors_padded))
            #h5file.create_dataset("temperature_list", data=temperature_list)
            h5file.attrs["num_x_points"] = num_x_points
            h5file.attrs["num_k_points"] = num_k_points
