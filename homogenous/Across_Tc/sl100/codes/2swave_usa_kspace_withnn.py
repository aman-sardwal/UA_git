import numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat
from scipy.linalg import eigh
# Parameters


data= loadmat("bdg_swave_kspace192.mat")
gap_list = data["gap"][0]
temperatures = data["temperatures"][0]
mu_list = data["chemical_potential"][0]

num_x_points = data["num_x_points"][0, 0]
num_k_points = int(data["num_k_points"][0, 0])
print(num_k_points)
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)
qx,qy=2*np.pi / (0.5*num_k_points*2),0.0
eps_imaginary=0.005
omega=0.01


zipped=np.array([[x, y] for x in ky_values for y in ky_values])
size_zipped=len(zipped)
print(size_zipped)


print(num_k_points,num_x_points,mu_list,gap_list,temperatures)

Nband=1

hopping_nearest = -1.0
hopping_next_nearest = -0.3
onsite_energy = 0.0

interaction_strength = -1.65  # v0

# Momentum grid for ky
ky_values = np.linspace(-np.pi, np.pi - 2 * np.pi / num_k_points, num_k_points)



def build_hopping_matrix(kx,ky):
    """Construct the hopping matrix for a given ky value."""
    hopping = 2*hopping_nearest*(np.cos(kx)+np.cos(ky)) + 4*hopping_next_nearest*np.cos(kx)*np.cos(ky)
    return hopping



# Fermi function
def fermi_function(energy, temperature):
    return 1.0 / (np.exp(energy / temperature) + 1.0)
    
def Tanh(energy, temperature):
    #return 1.0 / (np.exp(energy / temperature) + 1.0)
    return np.tanh(energy / (2*temperature) )

def bdg_ham(kx,ky, pairing_values, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    # pairing_matrix = construct_pairing_matrix(pairing_values)
    # Build Hopping Matrix and BdG Hamiltonian
    h_uu = build_hopping_matrix(kx,ky) -mu
    h_vv = -np.conjugate(h_uu)
    h_uv = pairing_values
    h_vu = np.conjugate(h_uv)

    # Full BdG Hamiltonian
    bdg_hamiltonian = np.block([[h_uu, h_uv], [h_vu, h_vv]])
    return bdg_hamiltonian

def solve_usa(k_zipped, temperature, pairing_values, mu):
    """Solve the BdG equations for a given ky, temperature, pairing values, and chemical potential."""
    # pairing_matrix = construct_pairing_matrix(pairing_values)
    kx=k_zipped[0]
    ky=k_zipped[1]
    
    eigenvalues, eigenvectors = eigh(bdg_ham(kx,ky, pairing_values, mu))
    
    kxplus=k_zipped[0]+qx
    kyplus=k_zipped[1]+qy
    
    eigenvaluesplus, eigenvectorsplus = eigh(bdg_ham(kxplus,kyplus, pairing_values, mu))
    
    # fmn1 = np.zeros((len(eigenvalues), len(eigenvalues)), dtype=np.complex128)
    # for m in range(len(eigenvalues)):
    #     for n in range(len(eigenvalues)):
    #         fmn1[m, n] = np.imag(-1 / ((eps_imaginary * 1j + (eigenvalues[m] - eigenvalues[n]) - omega) * np.pi)) \
    #                      * (fermi_function(eigenvalues[m], temperature) - fermi_function(eigenvalues[n], temperature))
    usa=0
    # along x axis nearest neighbor
    Fkx=np.exp(1j*kx)*(1-np.exp(1j*qx))-np.conj(np.exp(1j*kx)*(1-np.exp(1j*qx)))
    # along x axis next nearest neighbor
    Fky1=np.exp(1j*(kx+ky))*(1-np.exp(1j*qx))-np.conj(np.exp(1j*(kx+ky))*(1-np.exp(1j*qx)))
    # along x axis next nearest neighbor
    Fky2=np.exp(1j*(kx-ky))*(1-np.exp(1j*qx))-np.conj(np.exp(1j*(kx-ky))*(1-np.exp(1j*qx)))

    Fk=Fkx +0.3*(Fky1 +Fky2)
#    Fkx=np.exp(1j*kx)*(1-np.exp(1j*qx))    Fky=np.exp(1j*ky)*(1-np.exp(1j*qy))    Fk=Fkx+Fky

    Fkxplus = np.exp(1j * kxplus) * (1 - np.exp(1j * qx)) - np.conj(np.exp(1j * kxplus) * (1 - np.exp(1j * qx)))
    Fkyplus1 = np.exp(1j*(kxplus+kyplus))*(1-np.exp(1j*qx))-np.conj(np.exp(1j*(kxplus+kyplus))*(1-np.exp(1j*qx)))
    Fkyplus2 = np.exp(1j*(kxplus-kyplus))*(1-np.exp(1j*qx))-np.conj(np.exp(1j*(kxplus-kyplus))*(1-np.exp(1j*qx)))
    Fkplus = Fkxplus + Fkyplus1 + Fkyplus2

    for m in range(len(eigenvalues)):
        for n in range(len(eigenvaluesplus)):
            uk=eigenvectors[:Nband, m][0]
            vk=eigenvectors[Nband:, m][0]
            ukq=eigenvectorsplus[:Nband, n][0]
            vkq=eigenvectorsplus[Nband:, n][0]
            fmn1 = np.imag(-1 / ((eps_imaginary * 1j + (eigenvalues[m] - eigenvaluesplus[n]) - omega) * np.pi)) \
                    * (fermi_function(eigenvalues[m], temperature) - fermi_function(eigenvaluesplus[n], temperature))
            #usa+=Fk*np.conj(Fk)*np.abs(ukq*np.conj(uk)-vkq*np.conj(vk))**2*fmn1
            #if m == n:
            #   usa +=  Fk * np.conj(Fk) * np.abs(ukq * np.conj(uk) -vkq  * np.conj(vk))**2 * fmn1
            #else:
            usa +=  Fk * np.conj(Fk) *np.abs(ukq * np.conj(uk) - vkq * np.conj(vk))**2 * fmn1
               
    #print(usa)  
    return usa
    
    
    
att = np.zeros(len(temperatures), dtype=np.complex128)

pool = Pool(processes=96) 
for i,temp in enumerate(temperatures):
    pairing_values = gap_list[i]
    chemical_potential= mu_list[i]
    bdg_solver = partial(solve_usa,  temperature=temp, pairing_values=pairing_values, mu=chemical_potential)
    results = pool.map(bdg_solver, zipped)
    att[i]=sum([results[k] for k in range(size_zipped)]) / size_zipped
savemat(f"kspace_for_realspace.mat", {"attenuation" :att,"gap": gap_list ,"temperatures":temperatures,"chemical_potential": mu_list,"num_k_points" : num_k_points,"num_x_points" :num_x_points })

