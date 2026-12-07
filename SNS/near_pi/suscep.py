import h5py
import numpy as np
import cupy as cp
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat

tolerance=1e-10


data = loadmat("sns_bdg.mat")
#data = loadmat("bdg_swave_smallgap_192.mat")

phi_list = data["phi_list"][0]
print(len(phi_list))
gap_left = data["gap_left"]
gap_right = data["gap_right"]
mu_list = data["chemical_potential"][0]
#gap_list=np.concatenate([gap_list1,gap_list1,gap_list1],axis=1)

print(phi_list)
# Parameters for the BdG simulation
num_procs=24
num_k_points = data["num_k_points"][0,0]  # Number of k-points
num_x_points = data["num_x_points"][0,0] 
hopping_nearest = data["hopping_nearest"][0,0] 
hopping_next_nearest = data["hopping_next_nearest"][0,0] 
interaction_strength = data["interaction_strength"][0,0] 
junction_width = data["junction_width"][0,0] 
flagx = data["flagx"][0,0] 


Total_Nx_points=num_x_points

index=int((Total_Nx_points-1)/2)
q_wave_vector = 2 * np.pi / (num_x_points*10)



omega_list=np.linspace(1,41,35)*0.001
omega_list=np.linspace(1,27,25)*0.001
eps_imaginary1 =np.pi*np.pi/(num_x_points*num_x_points)
eps_imaginary1=0.00425


Num_k_indices=29
num_partition=1 



Nx=Total_Nx_points

site_list=range(Nx)
#site_list=list(range(10)) + list(range(-10, 0)+Nx)
#site_list= list(range(index-15, index+15))
print(site_list)


# Transfer matrices to GPU


att_results=np.zeros((len(phi_list),len(omega_list)), dtype=np.complex128)

result_final=[]
for k_index  in range(Num_k_indices):
    def print_gpu_memory_usage(step):
        used_memory = cp.get_default_memory_pool().used_bytes() / (1024 ** 3)  # in GB
        #print(f"{step} - GPU Memory Used: {used_memory:.4f} GB")

    for i_part in range(num_partition): 
        # print(k_index,i_part) 
        
        def fermi_distribution(energy):
            if cp.any(cp.iscomplex(energy)):
                raise ValueError("Input contains complex numbers, which are not supported.")
            return cp.heaviside(-cp.real(energy), 1.0)


        # def fermi_distribution(energy):
        #     x = energy / 0.00001
        #     # For large positive x: exp(x) overflows → but f ≈ 0
        #     # For large negative x: exp(-x) is large → use alternative formula
        #     return cp.where(
        #         x > 0,
        #         cp.exp(-x) / (1.0 + cp.exp(-x)),
        #         1.0 / (1.0 + cp.exp(x))
        #     )
        


        
        # att_result = cp.zeros((len(phi_list),len(omega_list)), dtype=cp.complex128)
        #print(eigenvalues_list.shape)
        for i, phi_in in enumerate(phi_list):

            file_path = f"/home/user/Downloads/aman_user/SNS_latest/14Ap2026/5x/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
            with h5py.File(file_path, "r") as h5file:
                ky_batch = h5file["k_y_batch"][:]
                eigenvalues_list = h5file["eigenvalues_list"][:]
                # eigenvectors_list = h5file["eigenvectors_list"][:]
                Nx = 2*h5file.attrs["num_x_points"]
                Nk_tot = h5file.attrs["num_k_points"]
            Nk = len(ky_batch)
            dimension=np.shape(eigenvalues_list)
            #print(eigenvalues_list)
            Nky,dim_energy=dimension
            print(dimension,Nky,dim_energy,Nx)
        
            
            
            

            fmn1_result = cp.zeros((len(omega_list),Nk,dim_energy, dim_energy), dtype=cp.complex128)
            eigenvalues_gpu=cp.asarray(eigenvalues_list)
            eigenvalues_expanded = eigenvalues_gpu[:, :, None] - eigenvalues_gpu[:, None, :]
            #print(eigenvalues_expanded.shape)
            fermi_m0 = fermi_distribution(eigenvalues_gpu[ :, :, None]) 
            fermi_m1 = fermi_distribution(eigenvalues_gpu[:, None, :])
            fermi_diff = fermi_m0 -fermi_m1
            for i_omega,omega in enumerate(omega_list):
                omega_shifted = eps_imaginary1 * 1j + eigenvalues_expanded - omega
                
                # Calculate fmn1 matrix in one step with broadcasting
                fmn1_result[i_omega] = -1*cp.imag(fermi_diff / (omega_shifted * cp.pi)) 
            
            fmn1_result_gpu = cp.asarray(fmn1_result)
            

            
            att_results[i]+=(cp.sum(fmn1_result_gpu,axis=(1,2,3))).get()

            #print(a1_gpu+a2_gpu+a3_gpu+a4_gpu)
            #print("Computation of a1_gpu completed.")
#         result_final.append(att_result.get())
# att_results_all_B=np.sum(np.array(result_final),axis=0)
    #print(np.sum(np.array(result_final),axis=0).shape)
savemat("suscep.mat", {"att_results": att_results, "omega_list" : omega_list })

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
