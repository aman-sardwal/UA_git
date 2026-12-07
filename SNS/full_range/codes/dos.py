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



wmax = 0.12
nw = 100
conv = 0.001
ene_values_np = np.linspace(-wmax, wmax, nw + 1)


Num_k_indices=3*3
num_partition=1 



Nx=Total_Nx_points


site_list=range(Nx)
#site_list=list(range(10)) + list(range(-10, 0)+Nx)
#site_list= list(range(index-15, index+15))
print(site_list)


# Transfer matrices to GPU


# att_results=np.zeros((len(phi_list),len(omega_list)), dtype=np.complex128)
dos_result = np.zeros((len(phi_list),len(ene_values_np)), dtype=cp.complex128)
       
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
        

        # dos_result_up = cp.zeros((len(phi_list),Total_Nx_points,len(ene_values_np)), dtype=cp.complex128)
        # dos_result_dn = cp.zeros((len(phi_list),Total_Nx_points,len(ene_values_np)), dtype=cp.complex128)
        
        
        # att_result = cp.zeros((len(phi_list),len(omega_list)), dtype=cp.complex128)
        #print(eigenvalues_list.shape)
        for i, phi_in in enumerate(phi_list):

            file_path = f"/home/user/Downloads/aman_user/SNS_latest/14Ap2026/half_wholerange/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
            with h5py.File(file_path, "r") as h5file:
                ky_batch = h5file["k_y_batch"][:]
                eigenvalues_list = h5file["eigenvalues_list"][:]
                eigenvectors_list = h5file["eigenvectors_list"][:]
                Nx = 2*h5file.attrs["num_x_points"]
                Nk_tot = h5file.attrs["num_k_points"]
            Nk = len(ky_batch)
            dimension=np.shape(eigenvectors_list)
            Nky,sites,dim_energy=dimension
            print(dimension,Nky,dim_energy,Nx)
            size = sites // 2
            print(dimension,Nky,dim_energy,Nx)
            
            
            ene_values = cp.asarray(ene_values_np)
            #result = cp.zeros((nw + 1, 2), dtype=cp.complex128)
            
            eigenvalues_gpu=cp.asarray(eigenvalues_list)
            evls_matrix = eigenvalues_gpu[:, :, None] 
            ene_matrix = ene_values[None, None, :]  # Shape (1, 1, 76)  
            # Complex matrix calculation
            matrix0 = (ene_matrix - evls_matrix + 1j * conv) # Nky,2*Nx,Nw+1 (k,m,e)
            # matrix1=cp.imag(-1 / matrix0 / cp.pi)
            result = cp.sum(cp.imag(-1 / matrix0 / cp.pi), axis=(0, 1))
            
            # ldos1=cp.einsum('kim,kim,kme->ie', np.conjugate(us_gpu), us_gpu, matrix1)
            # print_gpu_memory_usage("After us (temp2_gpu)")
            
            dos_result[i]+= result.get()

            


savemat("dos.mat", {"dos_up_list": dos_result, "ene_values_np" : ene_values_np })
           
            
            



    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
