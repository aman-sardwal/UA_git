import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh

num_k_points = 384  # Number of k points
num_x_points = 192  # Number of x points
hopping_nearest = -1.0
hopping_next_nearest = -0.3
Flagx = 1  # A flag used in calculations
onsite_energy = 0.0
max_iterations = 500
chemical_potential = 0.01
target_density = 0.8 # changed from 0.8
tolerance = 1e-7
interaction_strength = (0.78)


# Momentum grid for ky
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)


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

xx=build_hopping_matrix(-3*np.pi/5)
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

initial_pairing = [0.5 for i in range(Total_Nx_points) for j in pairing_index[i] if j is not None]

print(construct_pairing_matrix(initial_pairing).shape)
def solve_bdg(ky, temperature, pairing_values, mu):
    exp=exppos(ky)-expneg(ky)
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    pairing_matrix= construct_pairing_matrix(pairing_values)
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(ky) + np.diag(-np.ones(Total_Nx_points) * mu)
    h_vv = -np.conjugate(h_uu)
    h_uv = pairing_matrix*exp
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
            exp[i,j]*np.dot(np.multiply(eigenvectors[i, :], np.conjugate(eigenvectors[j + Total_Nx_points, :])), fermi_dist)
            - exp[j,i]*np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + Total_Nx_points, :])), 
                     [1.0 - value for value in fermi_dist])
        ))
    # Calculate the total density
    up_density = np.dot(np.square(np.abs( eigenvectors[:Total_Nx_points, :])), fermi_dist)
    down_density = np.dot(np.square(np.abs( eigenvectors[Total_Nx_points:, :])), [1.0 - value for value in fermi_dist])
    total_density = np.sum(up_density + down_density) / Total_Nx_points
    
    return np.array(new_pairing), total_density



# Main BdG self-consistency loop
temperatures = np.linspace(0.01,0.16,11)
gap_vs_temperature = np.zeros((len(temperatures), len(initial_pairing)), dtype=np.complex128)
mus= np.zeros(len(temperatures), dtype=np.complex128)
pool = Pool(processes=96) 
pairing_values = initial_pairing.copy()
for i, temp in enumerate(temperatures):

    for iteration in range(max_iterations):
        bdg_solver = partial(solve_bdg, temperature=temp, pairing_values=pairing_values,  mu=chemical_potential)
        results = pool.map(bdg_solver, ky_values)

        # Average over k-points
        gap_average= sum([results[i][0] for i in range(num_k_points)]) / num_k_points
        total_density_average =sum([results[i][1] for i in range(num_k_points)]) / num_k_points
        chemical_potential += 0.5 * (target_density - total_density_average)
        # Check for convergence
        max_diff1 = np.abs(np.array(gap_average) - np.array(pairing_values)).max()
        if max_diff1 < tolerance:
            print(f"Converged after {iteration} iterations at temperature {temp}.")
            break

        pairing_values = gap_average.copy()
        #print(f"Iteration {iteration}: gap sum = {sum(pairing_values) / (2*num_x_points)}, chemical potential = {chemical_potential}, density = {total_density_average}")
    # print(construct_pairing_matrix(pairing_values))
    print(f"Iteration {iteration}: gap sum = {sum(pairing_values) / (4*num_x_points)}, chemical potential = {chemical_potential}, density = {total_density_average}")
    gap_vs_temperature[i] = pairing_values.copy()
    mus[i]=chemical_potential.copy()    
savemat(f"bdg_Dwave_{int(num_x_points):d}.mat", {"gap": gap_vs_temperature ,"temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points})
