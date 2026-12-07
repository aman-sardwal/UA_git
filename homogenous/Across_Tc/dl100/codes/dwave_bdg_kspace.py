import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
# Parameters
num_procs=96
num_k_points = 192 # Nk
num_x_points = 1  # Nx
Nband=1

print("Check")

hopping_nearest = -1.0
hopping_next_nearest =-0.3
onsite_energy = 0.0

max_iterations = 2000
chemical_potential = -1.0# mu
target_density = 0.8  # nexp
tolerance = 1e-7
interaction_strength = -2*0.78 # v0

# Momentum grid for ky
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)



def build_hopping_matrix(kx,ky):
    """Construct the hopping matrix for a given ky value."""
    hopping = 2*hopping_nearest*(np.cos(kx)+np.cos(ky)) + 4*hopping_next_nearest*np.cos(kx)*np.cos(ky)
    return hopping



# Fermi function
def fermi_function(energy, temperature):
    x = energy / temperature
    # For large positive x: exp(x) overflows → but f ≈ 0
    # For large negative x: exp(-x) is large → use alternative formula
    return np.where(
        x > 0,
        np.exp(-x) / (1.0 + np.exp(-x)),
        1.0 / (1.0 + np.exp(x))
    )
def Tanh(energy, temperature):
    #return 1.0 / (np.exp(energy / temperature) + 1.0)
    return np.tanh(energy / (2*temperature) )


def solve_bdg(k_zipped, temperature, pairing_values, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    # pairing_matrix = construct_pairing_matrix(pairing_values)
    kx=k_zipped[0]
    ky=k_zipped[1]
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(kx,ky) -  mu
    h_vv = -np.conjugate(h_uu)
    h_uv = 2*(np.cos(kx)-np.cos(ky))*pairing_values
    h_vu = np.conjugate(h_uv)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    
    # Solve the BdG eigenvalue problem
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    
    # Fermi distribution for eigenvalues
    tanh_dist = [Tanh(ev, temperature) for ev in eigenvalues]
    fermi_dist = [fermi_function(ev, temperature) for ev in eigenvalues]

    # Calculate the updated pairing field
    new_pairing=( 0.5*(np.cos(kx)-np.cos(ky))*interaction_strength * (
            np.dot(np.multiply(eigenvectors[:Nband, :], np.conjugate(eigenvectors[ Nband:, :])), fermi_dist)))

    # Calculate the total density
    up_density = np.dot(np.square(eigenvectors[:Nband, :]), fermi_dist)
    down_density = np.dot(np.square(eigenvectors[Nband:, :]), [1.0 - value for value in fermi_dist])
    total_density = np.sum(up_density + down_density) 
    
    return new_pairing,total_density
# xx=solve_bdg(ky_values[0],ky_values[0],0.01,0.5,0.01)
# print(xx[0])

# # Main BdG self-consistency loop
#temperatures = [0.01 ,0.02]

temperatures=np.linspace(0.01, 0.02, 11)#lowtemp
temperatures = np.linspace(0.01, 0.16, 11) 
initial_pairing=0.5

zipped=np.array([[x, y] for x in ky_values for y in ky_values])
size_zipped=len(zipped)
print(size_zipped)


gap_vs_temperature = np.zeros(len(temperatures), dtype=np.complex128)
mus= np.zeros(len(temperatures), dtype=np.complex128)
pool = Pool(processes=num_procs) 
for i,temp in enumerate(temperatures):
    pairing_values = initial_pairing

    for iteration in range(max_iterations):
        bdg_solver = partial(solve_bdg,  temperature=temp, pairing_values=pairing_values, mu=chemical_potential)
        results = pool.map(bdg_solver, zipped)
        gap_average = sum([results[i][0] for i in range(size_zipped)]) / size_zipped
        total_density_average =  sum([results[i][1] for i in range(size_zipped)]) / size_zipped
        
        
        # Check for convergence
        max_diff = np.abs(np.array(gap_average) - np.array(pairing_values)).max()
       # max_diff = np.abs(np.array(total_density_average) - np.array(total_density_average)).max()
        if max_diff < tolerance:
            print(f"Converged after {iteration} iterations at temperature {temp}.")
            # savemat(f"bdg_solution_{temp:.5f}.mat", {"pairing_values": pairing_values})
            break
        pairing_values=gap_average
        total_density=total_density_average
        chemical_potential += 0.5 * (target_density - total_density)


        print(f"Iteration {iteration}: gap sum = {gap_average,}, chemical potential = {chemical_potential}, density = {total_density}")
#     print(f"Iteration {iteration}: gap sum = {sum(pairing_values) / num_x_points}, chemical potential = {chemical_potential}, density = {total_density_average}")
    gap_vs_temperature[i]=pairing_values
    #initial_pairing=pairing_values.copy()
    mus[i]=chemical_potential
# # Save the final solution
savemat(f"bdg_dwave_kspace{int(num_k_points):d}.mat", {"gap": gap_vs_temperature ,"temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points })

# #checking the data plots for gap vs temperature

# # dat=loadmat("bdg_final_solution.mat")["gap_vs_temperature"]
# # print(np.array(dat).shape)
