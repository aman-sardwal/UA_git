import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh

num_procs=48
num_k_points = 192 # Number of k points
num_x_points = 141 # Number of x points
hopping_nearest = -1.0
hopping_next_nearest =-0.3

Flagx = 1 # A flag used in calculations
onsite_energy = 0.0 
max_iterations = 500
chemical_potential = 0.01
target_density =0.8

 # changed from 0.8
tolerance = 5*1e-5



# Momentum grid for ky
ky_values = np.linspace(0+ 2 * np.pi / num_k_points, 4*np.pi , num_k_points)
ky_values = np.linspace(
    0, 4*np.pi, num_k_points, endpoint=False
)
Total_Nx_points=2*num_x_points

temperatures=[0.01]
index=int((Total_Nx_points-1)/2)
print(index)


interaction_strength=0.78


U_in_list=np.linspace(2.5,7.0,5)
U_in_list=np.linspace(9.0,30.0,21)


#U_in_list=[100.0]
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


pairing_index = [[j if abs(i - j) == 1 or abs(i - j - Total_Nx_points) == 1 and Flagx !=0 or
                       abs(i - j + Total_Nx_points) == 1 and Flagx !=0 else None for j in range(Total_Nx_points)] 
                       for i in range(Total_Nx_points)]
pairing_indices = [(i, j) for i in range(Total_Nx_points) for j in pairing_index[i] if j is not None]
print(pairing_indices)



def build_hopping_matrix(ky):
    """Construct the hopping matrix for a given ky value."""
    hopping_matrix = np.zeros((num_x_points,2, num_x_points,2), dtype=np.complex128)
    neighbor_ys = [-1, 0, 1]

    for i in range(num_x_points):
        for m in range(2):
            for j in range(num_x_points):
                for n in range(2):
                    for y in neighbor_ys:
                        #sign = 1 if 2*(i+1)+m <num_x_points+1  or 2*(j+1)+n < num_x_points+1  else -1
                        if (j - i, y,m,n) in hopping_matrix_elements:
                            hopping_matrix[i,m, j,n] += (hopping_matrix_elements[(j - i, y,m,n)] ) * np.exp(1j * y * ky)* np.exp(1j *0.5* (n-m) * ky)
                        elif (j - (i - num_x_points), y,m,n) in hopping_matrix_elements:
                            #sign=1
                            hopping_matrix[i,m, j,n] += (hopping_matrix_elements[(j - (i - num_x_points), y,m,n)] ) * np.exp(1j *0.5* (n-m) * ky)* np.exp(1j * y * ky)*Flagx
                        elif (j - (i + num_x_points), y,m,n) in hopping_matrix_elements:
                            #sign=1
                            hopping_matrix[i,m, j,n] += (hopping_matrix_elements[(j - (i + num_x_points), y,m,n)]) * np.exp(1j *0.5* (n-m) * ky)* np.exp(1j * y * ky)*Flagx

    return hopping_matrix.reshape(num_x_points*2,num_x_points*2)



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

def fermi_function(energy, temperature):
    return np.heaviside(-energy, 1)


def impurity_potential(index,vimp=10):
    impurity_mat = np.zeros((Total_Nx_points , Total_Nx_points ), dtype=np.complex64)
    impurity_mat[index, index] = vimp
    impurity_mat[index+1, index+1] = vimp
    #print(imp_index)
    return impurity_mat


#def impurity_potential(vimp=10, n_imp=1):
#    impurity_mat = np.zeros((Total_Nx_points, Total_Nx_points), dtype=np.complex64)

#    spacing = Total_Nx_points // n_imp
#    
#    positions = np.arange(spacing//2, Total_Nx_points, spacing)
#    
#    for idx in positions:
#        impurity_mat[int(idx), int(idx)] = vimp
#        impurity_mat[int(idx+1),int( idx+1)] = vimp

#    return impurity_mat

initial_pairing = [1  for i in range(Total_Nx_points) for j in pairing_index[i] if j is not None]






def solve_bdg(ky,U_in, interaction_strength, temperature, pairing_values , mu, ndt, nut):
    imp_potential=impurity_potential(index,U_in)
    hatree_u_mat=0*U_in*np.full(Total_Nx_points,1)
    exp=exppos(ky)-expneg(ky)
    # expS=exppos(ky)+expneg(ky)
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    pairing_matrix= construct_pairing_matrix(pairing_values) 

    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = imp_potential+build_hopping_matrix(ky) + np.diag(-np.ones(Total_Nx_points) * mu) + np.diag(hatree_u_mat * ndt) 
    h_vv = -1*(np.conjugate(imp_potential+build_hopping_matrix(ky) + np.diag(-np.ones(Total_Nx_points) * mu)+ np.diag(hatree_u_mat * nut) ))
    h_uv = pairing_matrix*exp 
    h_vu = np.conjugate(h_uv.T)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    
    # Solve the BdG eigenvalue problem
    eigenvalues, eigenvectors = eigh(bdg_hamiltonian)
    
    # Fermi distribution for eigenvalues
    fermi_dist = [fermi_function(ev, temperature) for ev in eigenvalues]

    # Calculate the updated pairing field
    # new_pairing = []
    # for i, j in pairing_indices:
    #     new_pairing.append(0.5 * interaction_strength * (
    #         exp[i,j]*np.dot(np.multiply(eigenvectors[i, :], np.conjugate(eigenvectors[j + Total_Nx_points, :])), fermi_dist)
    #         - exp[j,i]*np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + Total_Nx_points, :])), 
    #                  [1.0 - value for value in fermi_dist])
    #     ))
    new_pairing = []
    for i, j in pairing_indices:
        new_pairing.append(0.5 * interaction_strength  *(np.conjugate(exp[i,j] )*np.dot(np.multiply(eigenvectors[i, :], 
            np.conjugate(eigenvectors[j + Total_Nx_points, :])),[1.0 - value for value in fermi_dist])
            - np.conjugate(exp[j,i] )*np.dot(np.multiply(eigenvectors[j, :], np.conjugate(eigenvectors[i + Total_Nx_points, :])), 
                  fermi_dist )
        ))
    
    up_density = np.dot(np.square(np.abs( eigenvectors[:Total_Nx_points, :])), fermi_dist)
    down_density = np.dot(np.square(np.abs( eigenvectors[Total_Nx_points:, :])), [1.0 - value for value in fermi_dist])
    return np.array(new_pairing), up_density, down_density


# mt=0.0
# nutin = np.full(Total_Nx_points, 0.5*target_density +mt)
# ndtin = np.full(Total_Nx_points, 0.5*target_density -mt)


gap_vs_temperature = np.zeros((len(U_in_list), len(temperatures), len(initial_pairing)), dtype=np.complex128)
mus= np.zeros((len(U_in_list),len(temperatures)), dtype=np.complex128)
nut_list = np.zeros((len(U_in_list),len(temperatures), (Total_Nx_points)), dtype=np.complex128)
ndt_list= np.zeros((len(U_in_list),len(temperatures),(Total_Nx_points)), dtype=np.complex128)



print(f"""
U_in_list              = {U_in_list}
num_x_points           = {num_x_points}
num_k_points           = {num_k_points}
hopping_nearest        = {hopping_nearest}
hopping_next_nearest   = {hopping_next_nearest}
interaction_strength   = {interaction_strength}
Flagx                  = {Flagx}
""")




N = Total_Nx_points
avg = 0.5 * target_density
delta = 0.05   # impurity strength


m0 = 0.1
indices = np.arange(Total_Nx_points)


# magnetization profile
m = np.where(indices < index, m0, -m0)

# spin densities
nutin = 0.5 * target_density + m
ndtin = 0.5 * target_density - m


mt=0.0
nutin = np.full(Total_Nx_points, 0.5*target_density +mt)
ndtin = np.full(Total_Nx_points, 0.5*target_density -mt)



pool = Pool(processes=num_procs) 
rat=1.0
for int_u,u_in in enumerate(U_in_list):
    chemical_potential=0.01
    pairing_values = np.array(initial_pairing.copy())

    nut1= np.array(nutin.copy())
    ndt1= np.array(ndtin.copy())
    print(int_u)
    for i, temp in enumerate(temperatures):

        for iteration in range(max_iterations):
            bdg_solver = partial(solve_bdg, U_in= u_in,interaction_strength =interaction_strength , temperature=temp, pairing_values=pairing_values,  mu=chemical_potential,nut=nut1,ndt=ndt1)
        
            results = pool.map(bdg_solver, ky_values)

            # Average over k-points
            #np.array(new_pairing),np.array(new_pairing_swave), up_density, down_density
            gap_average= sum([results[i][0] for i in range(num_k_points)]) / num_k_points
            nutcalc=np.sum(np.array([results[i][1] for i in range(num_k_points)]),axis=0) / num_k_points
            ndtcalc=np.sum(np.array([results[i][2] for i in range(num_k_points)]),axis=0) / num_k_points
            max_diff1 = np.abs(nut1 - nutcalc).max()
            max_diff2 = np.abs(ndt1 - ndtcalc).max()    
            
            total_density_down=sum(ndtcalc)/Total_Nx_points
            total_density_up=sum(nutcalc)/Total_Nx_points
            total_density_average=(total_density_down+total_density_up)
        
            max_diff3 = np.abs(np.array(gap_average) - np.array(pairing_values)).max()
            
            max_diff_den = np.abs(target_density - total_density_average).max()
            chemical_potential += 0.5* (target_density - total_density_average)
        

            if max_diff1 < tolerance and max_diff2 < tolerance and max_diff3 < tolerance  and  max_diff_den < tolerance:
                print(f"Converged after {iteration} iterations at temperature {temp}.")
                break
            nut1=rat*nutcalc+(1-rat)*nut1
            ndt1=rat*ndtcalc+(1-rat)*ndt1
            pairing_values =rat*gap_average + (1-rat)*pairing_values
            #print(f"Iteration {iteration}: gap sum = {((pairing_values[0::3])) }, max_diff1 = {max_diff1} ,max_diff2= {max_diff2},chemical potential = {chemical_potential}, density = {total_density_average}")
        
        print(f"Iteration {iteration}: max_diff1 = {max_diff1} ,max_diff2= {max_diff2},chemical potential = {chemical_potential}, density = {total_density_average}")
        # print(construct_pairing_matrix(pairing_values))
        print(f"Iteration {iteration}: gap sum = {sum(np.abs(pairing_values)) / (4*num_x_points)}, chemical potential = {chemical_potential}, density = {total_density_average}")
        gap_vs_temperature[int_u][i] = pairing_values.copy()
        nut_list[int_u][i] =nut1.copy()
        ndt_list[int_u][i] =ndt1.copy()
        mus[int_u][i]=chemical_potential.copy()    





savemat(f"del_nm.mat", {"gap_d": gap_vs_temperature  ,"nut_list":nut_list, "ndt_list":ndt_list, "temperatures":temperatures,"chemical_potential": mus,"num_k_points" : num_k_points,"num_x_points" :num_x_points,"pairing_indices" :pairing_indices,"U_in_list": U_in_list, "interaction_strength": interaction_strength, "Flagx" : Flagx, "hopping_nearest" : hopping_nearest, "hopping_next_nearest" : hopping_next_nearest})






