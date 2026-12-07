import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
# Parameters
num_procs=96
num_k_points = 192 # Nk
num_x_points = 192  # Nx

hopping_nearest = -1.0
hopping_next_nearest = -0.3
onsite_energy = 0.0

max_iterations = 2000
chemical_potential = 0.01  # mu
target_density = 0.8  # nexp
tolerance = 1e-7
interaction_strength = -1.65  # v0

# Momentum grid for ky
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)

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

def build_hopping_matrix(ky):
    """Construct the hopping matrix for a given ky value."""
    hopping_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    neighbor_offsets = [-1, 0, 1]

    for i in range(num_x_points):
        for j in range(num_x_points):
            for offset in neighbor_offsets:
                if (i - (j - num_x_points), offset) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - (j - num_x_points), offset)] * np.exp(1j * offset * ky)
                elif (i - j, offset) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - j, offset)] * np.exp(1j * offset * ky)
                elif (i - (j + num_x_points), offset) in hopping_matrix_elements:
                    hopping_matrix[i, j] += hopping_matrix_elements[(i - (j + num_x_points), offset)] * np.exp(1j * offset * ky)

    return hopping_matrix

# Indices for the pairing matrix
paring_index = [[j if i == j else None for j in range(num_x_points)] for i in range(num_x_points)]

pairing_indices = [(i, j) for i in range(num_x_points) for j in paring_index[i] if j is not None]


def construct_pairing_matrix(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix

# Fermi function
def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)

# Initial guess for the pairing field
#initial_pairing = [0.5 for _ in pairing_indices]
initial_pairing = [1 for i in range(num_x_points) for j in paring_index[i] if j is not None]


def solve_bdg(ky, temperature, pairing_values, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    pairing_matrix = construct_pairing_matrix(pairing_values)

    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(ky) + np.diag(-np.ones(num_x_points) * mu)
    h_vv = -np.conjugate(h_uu)
    h_uv = pairing_matrix
    h_vu = np.conjugate(h_uv.T)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    
    # Solve the BdG eigenvalue problem
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    
    # Fermi distribution for eigenvalues
    fermi_dist = [fermi_function(ev, temperature) for ev in eigenvalues]

    # Calculate the updated pairing field
    new_pairing = []
    for i, j in pairing_indices:
        new_pairing.append(0.5 * interaction_strength * (
            np.dot(np.multiply(eigenvectors[i, :], np.conjugate(eigenvectors[j + num_x_points, :])), fermi_dist)
            - np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + num_x_points, :])), 
                     [1.0 - value for value in fermi_dist])
        ))

    # Calculate the total density
    up_density = np.dot(np.square(eigenvectors[:num_x_points, :]), fermi_dist)
    down_density = np.dot(np.square(eigenvectors[num_x_points:, :]), [1.0 - value for value in fermi_dist])
    total_density = np.sum(up_density + down_density) / num_x_points
    
    return np.array(new_pairing), total_density

# Main BdG self-consistency loop
#temperatures = [0.01, 0.02]
temperatures=np.linspace(0.01, 0.1, 20)

gap_vs_temperature = np.zeros((len(temperatures), len(initial_pairing)), dtype=np.complex128)
mus= np.zeros(len(temperatures), dtype=np.complex128)
pool = Pool(processes=num_procs) 
for i,temp in enumerate(temperatures):
    pairing_values = initial_pairing.copy()

    for iteration in range(max_iterations):
        bdg_solver = partial(solve_bdg, temperature=temp, pairing_values=pairing_values, mu=chemical_potential)
        

        results = pool.map(bdg_solver, ky_values)

        # Average over k-points
        gap_average = sum([results[i][0] for i in range(num_k_points)]) / num_k_points
        total_density_average = sum([results[i][1] for i in range(num_k_points)]) / num_k_points

        # Update chemical potential
        chemical_potential += 0.5 * (target_density - total_density_average)
        
        # Check for convergence
        max_diff = np.abs(np.array(gap_average) - np.array(pairing_values)).max()
        if max_diff < tolerance:
            print(f"Converged after {iteration} iterations at temperature {temp}.")
            # savemat(f"bdg_solution_{temp:.5f}.mat", {"pairing_values": pairing_values})
            break

        pairing_values = gap_average.copy()
        print(f"Iteration {iteration}: gap sum = {sum(pairing_values) / num_x_points}, chemical potential = {chemical_potential}, density = {total_density_average}")
    print(f"Iteration {iteration}: gap sum = {sum(pairing_values) / num_x_points}, chemical potential = {chemical_potential}, density = {total_density_average}")
    gap_vs_temperature[i]=pairing_values.copy()
    initial_pairing=pairing_values.copy()
    mus[i]=chemical_potential.copy()
# Save the final solution
savemat(f"bdg_swave_{int(num_x_points):d}.mat", {"gap": gap_vs_temperature ,"temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points })

#checking the data plots for gap vs temperature

# dat=loadmat("bdg_final_solution.mat")["gap_vs_temperature"]
# print(np.array(dat).shape)
