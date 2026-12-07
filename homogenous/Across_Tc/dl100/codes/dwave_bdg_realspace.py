import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh

# Parameters
num_procs=96
num_k_points = 192  # Number of k points
num_x_points = 192  # Number of x points
hopping_nearest = -1.0
hopping_next_nearest = -0.3
onsite_energy = 0.0
max_iterations = 2000
chemical_potential = 0.01
target_density = 0.8
tolerance = 1e-7
interaction_strength = (-0.78*2)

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
pairing_index_off = [[j if abs(i - j) == 1 or abs(i - j - num_x_points) == 1 or abs(i - j + num_x_points) == 1 else None for j in range(num_x_points)] for i in range(num_x_points)]
pairing_indices_off = [(i, j) for i in range(num_x_points) for j in pairing_index_off[i] if j is not None]

pairing_index_dia = [[j if i == j else None for j in range(num_x_points)] for i in range(num_x_points)]

pairing_indices_dia = [(i, j) for i in range(num_x_points) for j in pairing_index_dia[i] if j is not None]


def construct_pairing_matrix_off(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices_off):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix
def construct_pairing_matrix_dia(pair_values):
    """Constructs a pairing matrix from a given list of values."""
    pairing_matrix = np.zeros((num_x_points, num_x_points), dtype=np.complex128)
    for index, (row, col) in enumerate(pairing_indices_dia):
        pairing_matrix[row, col] = pair_values[index]
    return pairing_matrix
# Fermi function
def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)

# Initial guess for the pairing field
initial_pairing_off = [0.5 for i in range(num_x_points) for j in pairing_index_off[i] if j is not None]
initial_pairing_dia = [0.5 for i in range(num_x_points) for j in pairing_index_dia[i] if j is not None]
# print(construct_pairing_matrix_dia(initial_pairing_dia))
def solve_bdg(ky, temperature, pairing_values_off,pairing_values_dia, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    pairing_matrix_off = construct_pairing_matrix_off(pairing_values_off)
    pairing_matrix_dia = construct_pairing_matrix_dia(pairing_values_dia)

    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(ky) + np.diag(-np.ones(num_x_points) * mu)
    h_vv = -np.conjugate(h_uu)
    h_uv = pairing_matrix_off - 2*np.cos(ky)*pairing_matrix_dia
    h_vu = np.conjugate(h_uv.T)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    
    # Solve the BdG eigenvalue problem
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    
    # Fermi distribution for eigenvalues
    fermi_dist = [fermi_function(ev, temperature) for ev in eigenvalues]

    # Calculate the updated pairing field
    new_pairing_off = []
    for i, j in pairing_indices_off:
        new_pairing_off.append(0.5 * interaction_strength * (
            np.dot(np.multiply(eigenvectors[i, :], np.conjugate(eigenvectors[j + num_x_points, :])), fermi_dist)
            - np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + num_x_points, :])), 
                     [1.0 - value for value in fermi_dist])
        ))
    new_pairing_dia = []
    for i, j in pairing_indices_dia:
        new_pairing_dia.append(-0.25 *2* np.cos(ky)*interaction_strength * (
            np.dot(np.multiply(eigenvectors[i, :], np.conjugate(eigenvectors[j + num_x_points, :])), fermi_dist)
            - np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + num_x_points, :])), 
                     [1.0 - value for value in fermi_dist])
        ))

    # Calculate the total density
    up_density = np.dot(np.square(eigenvectors[:num_x_points, :]), fermi_dist)
    down_density = np.dot(np.square(eigenvectors[num_x_points:, :]), [1.0 - value for value in fermi_dist])
    total_density = np.sum(up_density + down_density) / num_x_points
    
    return np.array(new_pairing_off),np.array(new_pairing_dia), total_density

# Main BdG self-consistency loop
temperatures = np.linspace(0.01,0.02,11)#lowtemp
temperatures = np.linspace(0.01, 0.16, 11) 
gap_vs_temperature_off = np.zeros((len(temperatures), len(initial_pairing_off)), dtype=np.complex128)
gap_vs_temperature_dia= np.zeros((len(temperatures), len(initial_pairing_dia)), dtype=np.complex128)
mus= np.zeros(len(temperatures), dtype=np.complex128)
pool = Pool(processes=num_procs) 
pairing_values_off = initial_pairing_off.copy()
pairing_values_dia = initial_pairing_dia.copy()
for i, temp in enumerate(temperatures):

    for iteration in range(max_iterations):
        bdg_solver = partial(solve_bdg, temperature=temp, pairing_values_off=pairing_values_off, pairing_values_dia=pairing_values_dia,  mu=chemical_potential)
        results = pool.map(bdg_solver, ky_values)

        # Average over k-points
        gap_average_off = sum([results[i][0] for i in range(num_k_points)]) / num_k_points
        gap_average_dia = sum([results[i][1] for i in range(num_k_points)]) / num_k_points
        total_density_average = sum([results[i][2] for i in range(num_k_points)]) / num_k_points
        chemical_potential += 0.5 * (target_density - total_density_average)
        # Check for convergence
        max_diff1 = np.abs(np.array(gap_average_off) - np.array(pairing_values_off)).max()
        max_diff2 = np.abs(np.array(gap_average_dia) - np.array(pairing_values_dia)).max()
        density_residual = np.abs(
    total_density_average - target_density
)
        if (max_diff1 < tolerance and max_diff2 < tolerance):
            print(f"Converged after {iteration} iterations at temperature {temp}.")
            break

        pairing_values_off = gap_average_off.copy()
        pairing_values_dia = gap_average_dia.copy()
        print(f"Iteration {iteration}: gap sum = {sum(pairing_values_off) / (2*num_x_points)}, chemical potential = {chemical_potential}, density = {total_density_average}")
        print(f"Iteration {iteration}: gap sum = {sum(pairing_values_dia) / num_x_points}, chemical potential = {chemical_potential}, density = {total_density_average}")

    # print(construct_pairing_matrix(pairing_values))
    print(f"Iteration {iteration}: gap sum = {sum(pairing_values_off) / (2*num_x_points)}, chemical potential = {chemical_potential}, density = {total_density_average}")
    gap_vs_temperature_off[i] = pairing_values_off.copy()
    gap_vs_temperature_dia[i] = pairing_values_dia.copy()
    mus[i]=chemical_potential.copy()    
#savemat(f"bdg_Dwave_lowtemp_{int(num_x_points):d}.mat", {"gap_off": gap_vs_temperature_off ,"gap_dia": gap_vs_temperature_dia ,"temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points})

savemat(f"bdg_Dwave_{int(num_x_points):d}.mat", {"gap_off": gap_vs_temperature_off ,"gap_dia": gap_vs_temperature_dia ,"temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points})
