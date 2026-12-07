import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
# Parameters


data= loadmat("lowtemp.mat")
gap_list = data["gap"][0]
temperatures = data["temperatures"][0]
mu_list = data["chemical_potential"][0]
hopping_nearest=data["hopping_nearest"][0, 0]
hopping_next_nearest=data["hopping_next_nearest"][0, 0]

num_x_points = data["num_x_points"][0, 0]
num_k_points = int(10*data["num_k_points"][0, 0])
print(num_k_points)
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)


zipped=np.array([[x, y] for x in ky_values for y in ky_values])
size_zipped=len(zipped)
print(size_zipped)

wmax = 0.5
nw = 100
eta = 0.01
w_list = -wmax + 2 * wmax * (np.arange(nw+1) / nw)


print(num_k_points,num_x_points,mu_list,gap_list,temperatures)

Nband=1


onsite_energy = 0.0


# Momentum grid for ky
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)



def build_hopping_matrix(kx,ky):
    """Construct the hopping matrix for a given ky value."""
    hopping = 2*hopping_nearest*(np.cos(kx)+np.cos(ky)) + 4*hopping_next_nearest*np.cos(kx)*np.cos(ky)
    return hopping



# Fermi function
def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)
    


def bdg_ham(k_zipped, temperature,  pairing_values, mu):
    kx=k_zipped[0]
    ky=k_zipped[1]
    
    ldos_sum = np.zeros(nw+1, dtype=np.complex128)

    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    # pairing_matrix = construct_pairing_matrix(pairing_values)
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(kx,ky) -mu
    h_vv = -np.conjugate(h_uu)
    h_uv = 2*(np.cos(kx)-np.cos(ky))*pairing_values
    h_vu = np.conjugate(h_uv)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    eigenvalues=np.linalg.eigvalsh(bdg_hamiltonian)
    for idx, w in enumerate(w_list):
        ldos_sum[idx] += np.sum(-1.0 / (w - eigenvalues + 1j*eta)) / np.pi
        

    return ldos_sum


    
    
att = np.zeros((len(temperatures),nw+1), dtype=np.complex128)

pool = Pool(processes=96) 
for i,temp in enumerate(temperatures):
    pairing_values = gap_list[i]
    chemical_potential= mu_list[i]
    bdg_solver = partial(bdg_ham,  temperature=temp, pairing_values=pairing_values, mu=chemical_potential)
    results = pool.map(bdg_solver, zipped)
    att[i]=np.sum([results[k] for k in range(size_zipped)],axis=0) / size_zipped
savemat(f"dos.mat", {"attenuation" :att,"gap": gap_list ,"temperatures":temperatures,"chemical_potential": mu_list,"num_k_points" : num_k_points,"num_x_points" :num_x_points,"w_list": w_list })

