
import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import loadmat
from scipy.linalg import eigh
import h5py
      

# Load data

# Load the gap, temperature, and chemical potential data from file
#Importing



data = loadmat("del_nm.mat")
temperature_list = data["temperatures"][0]
gap_d_list = data["gap_d"]

mu_list = data["chemical_potential"]
U_in_list=data["U_in_list"][0]
nut_list=data["nut_list"]
ndt_list=data["ndt_list"]


num_x_points =  data["num_x_points"][0, 0]
num_k_points =10*data["num_k_points"][0, 0]

hopping_nearest=data["hopping_nearest"][0, 0]
hopping_next_nearest=data["hopping_next_nearest"][0, 0]
interaction_strength=data["interaction_strength"][0, 0]
Flagx=data["Flagx"][0, 0]


print(f"""
U_in_list              = {U_in_list}
num_x_points           = {num_x_points}
num_k_points           = {num_k_points}
hopping_nearest        = {hopping_nearest}
hopping_next_nearest   = {hopping_next_nearest}
interaction_strength   = {interaction_strength}
Flagx                  = {Flagx}
""")


batch_size = 96 # Choose a suitable batch size for `k_y_vals`
num_procs=batch_size



onsite_energy = 0.0 

#Momentum grid for ky

ky_values = np.linspace(0+ 2 * np.pi / num_k_points, 4*np.pi , num_k_points)
ky_values = np.linspace(
    0, 4*np.pi, num_k_points, endpoint=False
)
Total_Nx_points=2*num_x_points


index=int((Total_Nx_points-1)/2)
print(index)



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

pairing_index = [[j if abs(i - j) == 1 or abs(i - j - Total_Nx_points) == 1 and Flagx !=0 or
                       abs(i - j + Total_Nx_points) == 1 and Flagx !=0 else None for j in range(Total_Nx_points)] 
                       for i in range(Total_Nx_points)]
pairing_indices = [(i, j) for i in range(Total_Nx_points) for j in pairing_index[i] if j is not None]
# print(pairing_indices)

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



# def fermi_function(energy, temperature=0.01):
#     x = energy / temperature
#     # For large positive x: exp(x) overflows → but f ≈ 0
#     # For large negative x: exp(-x) is large → use alternative formula
#     return np.where(
#         x > 0,
#         np.exp(-x) / (1.0 + np.exp(-x)),
#         1.0 / (1.0 + np.exp(x))
#     )
def fermi_function(energy, temperature):
    return np.heaviside(-energy, 1)



def impurity_potential(index,vimp=10):
    impurity_mat = np.zeros((Total_Nx_points , Total_Nx_points ), dtype=np.complex64)
    impurity_mat[index, index] = vimp
    impurity_mat[index+1, index+1] = vimp
    #print(imp_index)
    return impurity_mat


def solve_eigen(ky,U_in, interaction_strength, temperature, pairing_values , mu, ndt, nut):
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

    return eigenvalues, eigenvectors





pool = Pool(processes=num_procs) 

for k_index,ky_batch in enumerate(np.array_split(ky_values, num_k_points // batch_size)):
    eigenvalues_list = np.zeros((len(U_in_list), len(ky_batch), 2 * Total_Nx_points), dtype=np.complex128)
    eigenvectors_list = np.zeros((len(U_in_list), len(ky_batch), 2 * Total_Nx_points, 2 * Total_Nx_points), dtype=np.complex128)
    evls_list=[]
    evecs_list=[]
    for int_u,u_in in enumerate(U_in_list):

        print(int_u)
        
        pairing_values=gap_d_list[int_u][0]
        chemical_potential=mu_list[int_u][0]
        nut1=nut_list[int_u][0]
        ndt1=ndt_list[int_u][0]
        temp=temperature_list[0]
        print(nut1.shape)
        eigen_solver = partial(solve_eigen,U_in= u_in, interaction_strength=interaction_strength,   temperature=temp,pairing_values=pairing_values,  mu=chemical_potential, nut=nut1,ndt=ndt1)
        

        results = pool.map(eigen_solver, ky_batch)
        
        eigenvalues = np.array([res[0] for res in results])
        eigenvectors = np.array([res[1] for res in results])
        eigenvalues_list[int_u] = eigenvalues
        eigenvectors_list[int_u] = eigenvectors
        print(f"strain: {int_u}, Eigenvalues shape: {eigenvalues.shape}, Eigenvectors shape: {eigenvectors.shape}")



        filtered_evals = []
        filtered_evecs = []
        Emin = -0.06
        Emax =  0.06
        evl=eigenvalues_list[int_u]
        evecs=eigenvectors_list[int_u,:,:,:]
        print("evecs",evecs.shape)
        for iky in range(evl.shape[0]):
            mask = (evl[iky] >= Emin) & (evl[iky] <= Emax)
            filtered_evals.append(evl[iky, mask])
            filtered_evecs.append(evecs[iky, :, mask])
            #print(evl[iky, mask].shape)
        max_states = max(len(ev) for ev in filtered_evals)
        eigenvalues_padded = np.full((len(ky_batch), max_states), 10000.0)
        eigenvectors_padded = np.zeros((len(ky_batch),max_states, 2*Total_Nx_points), dtype=np.complex128)
        tol = 1e-8

        for iky, ev in enumerate(filtered_evals):
            imag_mask = np.abs(np.imag(ev)) > tol
            if np.any(imag_mask):
                print(f"Imaginary eigenvalues at ky index {iky}:")
                print(ev[imag_mask])
        for iky, ev in enumerate(filtered_evals):
            eigenvalues_padded[iky, :len(ev)] = ev
            eigenvectors_padded[iky, :len(ev)] = filtered_evecs[iky] 
        # print(eigenvectors_padded.shape)
        eigenvectors_padded=eigenvectors_padded.transpose(0,2,1)
        # print(eigenvectors_padded.shape)
        # print(eigenvalues_padded.shape)
        # evls_list.append(eigenvalues_padded)
        # evecs_list.append(eigenvectors_padded)
        

        with h5py.File(f"/home/user/Downloads/aman_user/attenuation_github_compilatin/inhomogeneous/dwave_nmbs/normal_rela/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(int_u):d}.h5"
    , "w") as h5file:
            h5file.create_dataset("k_y_batch", data=ky_batch)
            h5file.create_dataset("eigenvalues_list", data=np.array(eigenvalues_padded))
            h5file.create_dataset("eigenvectors_list", data=np.array(eigenvectors_padded))
            #h5file.create_dataset("temperature_list", data=temperature_list)
            h5file.attrs["num_x_points"] = num_x_points
            h5file.attrs["num_k_points"] = num_k_points
