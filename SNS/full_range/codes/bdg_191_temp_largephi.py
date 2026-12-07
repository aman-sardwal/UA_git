import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
# Parameters
num_procs=96
num_k_points = 191  # Nk
num_x_points = 191  # Nx
junction_width=0.5

hopping_nearest = -1.0
hopping_next_nearest = -0.3
onsite_energy = 0.0

max_iterations = 1000
chemical_potential = 0.01  # mu
target_density = 0.8  # nexp
tolerance = 1e-5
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
flagx=0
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


#def fermi_distribution(energy):
#	x = energy / 0.001
#	# For large positive x: exp(x) overflows → but f ≈ 0
#	# For large negative x: exp(-x) is large → use alternative formula
#	return cp.where(
#	 x > 0,
#	 cp.exp(-x) / (1.0 + cp.exp(-x)),
#	 1.0 / (1.0 + cp.exp(x))
#	)
initial_left = [0.5 for i in range(num_x_points) for j in pairing_index_left[i] if j is not None]
initial_right = [0.5 for i in range(num_x_points) for j in pairing_index_right[i] if j is not None]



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
    
    # Fermi distribution for eigenvalues
    fermi_dist = [fermi_function(ev) for ev in eigenvalues]

    # Calculate the updated pairing field

    new_pairing_left = []
    for i, j in pairing_indices_left:
        new_pairing_left.append(0.5 * interaction_strength * (np.dot(np.multiply(eigenvectors[i, :], 
            np.conjugate(eigenvectors[j + num_x_points, :])),[1.0 - value for value in fermi_dist])
            - np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + num_x_points, :])), 
                  fermi_dist )
        ))
    new_pairing_right = []
    for i, j in pairing_indices_right:
        new_pairing_right.append(0.5 * interaction_strength * (np.dot(np.multiply(eigenvectors[i, :], 
            np.conjugate(eigenvectors[j + num_x_points, :])),[1.0 - value for value in fermi_dist])
            - np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + num_x_points, :])), 
                  fermi_dist )
        ))


    # Calculate the total density
    up_density = np.dot(np.square(np.abs(eigenvectors[:num_x_points, :])), fermi_dist)
    down_density = np.dot(np.square(np.abs(eigenvectors[num_x_points:, :])), [1.0 - value for value in fermi_dist])
    total_density = np.sum(up_density + down_density) / num_x_points
    return np.array(new_pairing_left ),np.array(new_pairing_right) ,total_density



temp=0.001
#phi_list=np.linspace(np.pi-np.pi/6,np.pi,50)
phi_list=np.linspace(-np.pi,np.pi,101)

gap_left = np.zeros((len(phi_list), len(initial_left)), dtype=np.complex128)
gap_right = np.zeros((len(phi_list), len(initial_right)), dtype=np.complex128)
mus= np.zeros(len(phi_list), dtype=np.complex128)
pool = Pool(processes=num_procs) 
for i,phi_in in enumerate(phi_list):
    print(phi_in)
    #pairing_left = initial_left.copy()
    #pairing_right = initial_right.copy()
    pairing_left = [np.exp(-1j * 0.5*phi_in)*0.5 for i in range(num_x_points) for j in pairing_index_left[i] if j is not None]
    pairing_right = [np.exp(1j * 0.5*phi_in)*0.5 for i in range(num_x_points) for j in pairing_index_right[i] if j is not None]

    for iteration in range(max_iterations):
        bdg_solver = partial(solve_bdg,phi=phi_in, pairing_values_left=pairing_left,pairing_values_right=pairing_right, mu=chemical_potential)
        
        results = pool.map(bdg_solver, ky_values)
        gap_average_left = sum([results[i][0] for i in range(num_k_points)]) / num_k_points
        gap_average_right = sum([results[i][1] for i in range(num_k_points)]) / num_k_points
        total_density_average = sum([results[i][2] for i in range(num_k_points)]) / num_k_points

        # Update chemical potential
        chemical_potential += 0.5 * (target_density - total_density_average)
        
        # Check for convergence
        max_diff_left = np.abs(np.array(gap_average_left) - np.array(pairing_left)).max()
        max_diff_right = np.abs(np.array(gap_average_right) - np.array(pairing_right)).max()
        if max_diff_left < tolerance and max_diff_right < tolerance:
            print(f"Converged after {iteration} iterations at temperature {temp}.")
            break
        pairing_left = 0.5* np.array(pairing_left)+0.5* np.array(gap_average_left)
        pairing_right =  0.5*np.array(pairing_right)+0.5* np.array(gap_average_right)
    print(f"Iteration {iteration}: gap sum = {pairing_left}, chemical potential = {chemical_potential}, density = {total_density_average}")
    gap_left[i]=pairing_left.copy()
    gap_right[i]=pairing_right.copy()
    mus[i]=chemical_potential.copy()
# Save the final solution
savemat(f"sns_bdg.mat", {"gap_left": gap_left,"gap_right": gap_right ,"phi_list":phi_list,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points, "hopping_nearest" :hopping_nearest , "hopping_next_nearest" : hopping_next_nearest, "interaction_strength" :interaction_strength, "phi_list" :phi_list ,"flagx" : flagx ,"junction_width" : junction_width})

