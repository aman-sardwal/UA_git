

import h5py
import numpy as np
import cupy as cp
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat

tolerance=1e-10  

data = loadmat("del_nm.mat")
temperature_list = data["temperatures"][0]
gap_d_list = data["gap_d"]
mu_list = data["chemical_potential"]
U_in_list=data["U_in_list"][0]
nut_list=data["nut_list"]
ndt_list=data["ndt_list"]

print(U_in_list)

num_x_points =  data["num_x_points"][0, 0]
num_k_points =  data["num_k_points"][0, 0]
#hatree_u=data["hatree_u"][0, 0]
#Vimp=data["Vimp"][0, 0]
Total_Nx_points=2*num_x_points

index=int((Total_Nx_points-1)/2)
q_wave_vector = 2 * np.pi / (num_x_points*20)



wmax = 0.02
nw = 80
conv = 0.0001
ene_values_np = np.linspace(-wmax, wmax, nw + 1)


Num_k_indices=20
num_partition=1 

result_final1=[]
result_final2=[]

B_list=[0.0]
dos_up_list=np.zeros((len(U_in_list),len(ene_values_np)), dtype=np.complex128)
dos_dn_list=np.zeros((len(U_in_list),len(ene_values_np)), dtype=np.complex128)




for k_index  in range(Num_k_indices):
    def print_gpu_memory_usage(step):
        used_memory = cp.get_default_memory_pool().used_bytes() / (1024 ** 3)  # in GB
        #print(f"{step} - GPU Memory Used: {used_memory:.4f} GB")

    for i_part in range(num_partition): 
        # print(k_index,i_part) 
        #file_path = f"/home/user/Downloads/aman_user/new_cuda-usa/hdf5files/EigenKy_{int(Nx):d}_{int(k_index):d}_part{i_part}.h5"
        
        
        
        def fermi_distribution(energy):
            if cp.any(cp.iscomplex(energy)):
                raise ValueError("Input contains complex numbers, which are not supported.")
            return cp.heaviside(-cp.real(energy), 1.0)




        att_result = cp.zeros((len(U_in_list),len(ene_values_np)), dtype=cp.complex128)
        dos_result_up = cp.zeros((len(U_in_list),Total_Nx_points,len(ene_values_np)), dtype=cp.complex128)
        dos_result_dn = cp.zeros((len(U_in_list),Total_Nx_points,len(ene_values_np)), dtype=cp.complex128)
        
        for i, u_in in enumerate(U_in_list):
#            file_path = f"/home/user/Downloads/aman_user/attenuation_github_compilatin/inhomogeneous/dwave_nmbs/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
            file_path = f"/home/user/Downloads/aman_user/allcasese_holedoped/afm_imp_duff_init/gap_afm_imp/imp/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
            with h5py.File(file_path, "r") as h5file:
                ky_batch = h5file["k_y_batch"][:]
                eigenvalues_list = h5file["eigenvalues_list"][:]
                eigenvectors_list = h5file["eigenvectors_list"][:]
                Nx = 2*h5file.attrs["num_x_points"]
                Nk_tot = h5file.attrs["num_k_points"]
            Nk = len(ky_batch)
            dimension=np.shape(eigenvectors_list)
            Nky,sites,dim_energy=dimension
#            print(dimension,Nky,dim_energy,Nx)
            size = sites // 2

            ene_values = cp.asarray(ene_values_np)
            #result = cp.zeros((nw + 1, 2), dtype=cp.complex128)
            
            eigenvalues_gpu=cp.asarray(eigenvalues_list)
            evls_matrix = eigenvalues_gpu[:, :, None] 
            ene_matrix = ene_values[None, None, :]  # Shape (1, 1, 76)  
            # Complex matrix calculation
            matrix0 = (ene_matrix - evls_matrix + 1j * conv) # Nky,2*Nx,Nw+1 (k,m,e)
            matrix1=cp.imag(-1 / matrix0 / cp.pi)
            matrix01 = (ene_matrix + evls_matrix + 1j * conv)
            matrix2=cp.imag(-1 / matrix01 / cp.pi)
            del eigenvalues_gpu,matrix0,evls_matrix,ene_matrix
            cp.get_default_memory_pool().free_all_blocks()
            us_gpu = cp.asarray(eigenvectors_list[:, :size, :]) #kim
#            print(us_gpu.shape)
            ldos1=cp.einsum('kim,kim,kme->ie', np.conjugate(us_gpu), us_gpu, matrix1)
            # print_gpu_memory_usage("After us (temp2_gpu)")
            del us_gpu
            cp.get_default_memory_pool().free_all_blocks()
            vs_gpu = cp.asarray(eigenvectors_list[:, size:, :])
#            print(vs_gpu.shape)
            ldos2=cp.einsum('kim,kim,kme->ie', np.conjugate(vs_gpu), vs_gpu, matrix2)
            # print_gpu_memory_usage("After vs (temp2_gpu)")
            del vs_gpu
            cp.get_default_memory_pool().free_all_blocks()
            
            # Imaginary part sum calculation
            #sum_values = cp.imag(-1 / matrix / cp.pi).sum(axis=(0,1))
            dos_result_up[i]= ldos1
            dos_result_dn[i]= ldos2
            # print("Computation of a1_gpu completed.")
        result_final1.append(dos_result_up.get())
        result_final2.append(dos_result_dn.get())
        
dos_up_list=np.sum(np.array(result_final1),axis=0)
dos_dn_list=np.sum(np.array(result_final2),axis=0)
    #print(np.sum(np.array(result_final),axis=0).shape)
savemat("ldos.mat", {"dos_up_list": dos_up_list,"dos_dn_list ": dos_dn_list, "ene_values_np" : ene_values_np })

     
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
