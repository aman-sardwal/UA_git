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



omega_list=np.linspace(0.001,100,100)*0.001
eps_imaginary1 =np.pi*np.pi/(num_x_points*num_x_points)
eps_imaginary1=0.00425


Num_k_indices=3*3
num_partition=1 


Nx=Total_Nx_points

Interaction_Matrix_1 = np.zeros((Nx, Nx), dtype=np.complex128)
Interaction_Matrix_2 = np.zeros((Nx, Nx), dtype=np.complex128)
beta_factor = np.zeros((Nx, Nx), dtype=np.complex128)

site_list=range(Nx)
#site_list=list(range(10)) + list(range(-10, 0)+Nx)
#site_list= list(range(index-15, index+15))
print(site_list)

xi = 1.5      # decay length
J0 = 1.0 

#for i in (site_list):
#    for j in (site_list):

#        beta_factor[i, j] = (np.exp(-1j * q_wave_vector * (i + 1)) - np.exp(-1j * q_wave_vector * (j + 1)))   
#        if abs((i - j)) % 2 == 0:
#            Interaction_Matrix_2[i, j] = -np.sign(i - j) * J0 * np.exp(-abs(i - j) / xi)#1
#            
#        if abs((i - j)) % 2 != 0:
#            Interaction_Matrix_1[i, j] = -np.sign(i - j)* J0 * np.exp(-abs(i - j) / xi)#1
#            
            
for i in site_list:
    for j in site_list:
        if abs(i - j) == 1:
            Interaction_Matrix_1[i, j] = -np.sign(i - j)#1
            beta_factor[i, j] = (np.exp(-1j * q_wave_vector * (i + 1)) - np.exp(-1j * q_wave_vector * (j + 1)))

#for i in site_list:
#    for j in site_list:
#        if abs(i - j) == 2:
#            Interaction_Matrix_2[i, j] = -np.sign(i - j)#1
#            beta_factor[i, j] = (np.exp(-1j * q_wave_vector * (i + 1)) - np.exp(-1j * q_wave_vector * (j + 1)))        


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
            print(dimension,Nky,sites,dim_energy)
        
            #Fky = cp.array([((1+2*0.3*cp.cos(ky)) / cp.sqrt(2)) for ky in ky_batch]) #(2 * 0.3 * cp.sin(ky)
#            Fky_1 = 0.707*cp.array([-2*(cp.cos(ky*0.5))  for ky in ky_batch]) #2*(cp.cos(ky)) 
            Fky_1 = cp.array([1*(1+0.3*2*cp.cos(ky)) for ky in ky_batch])
            Fky_2 = 0*cp.array([-0.1 for ky in ky_batch]) #0.3
            #Fky_2 = cp.array([((cp.cos(ky)) / cp.sqrt(2)) for ky in ky_batch])
            
            #print("size",size)
            Interaction_Matrix_gpu_1 = cp.asarray(Interaction_Matrix_1)
            Interaction_Matrix_gpu_2 = cp.asarray(Interaction_Matrix_2)
            beta_factor_gpu = cp.asarray(beta_factor)
            # Step 1: Compute the first part of the einsum and free memory
            temp0_gpu_1 = cp.einsum('ij,ij,k->kij', Interaction_Matrix_gpu_1, beta_factor_gpu,Fky_1)
            temp0_gpu_2 = cp.einsum('ij,ij,k->kij', Interaction_Matrix_gpu_2, beta_factor_gpu,Fky_2)
            temp0_gpu=temp0_gpu_1+temp0_gpu_2       
            del Interaction_Matrix_gpu_1
            del Interaction_Matrix_gpu_2
            del beta_factor_gpu
            del Fky_1
            del Fky_2
            del temp0_gpu_2
            del temp0_gpu_1
            
            cp.get_default_memory_pool().free_all_blocks()
            
            print(dimension)
            size = sites // 2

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
            
            del fermi_m0,fermi_diff,omega_shifted,eigenvalues_expanded,eigenvalues_gpu
            cp.get_default_memory_pool().free_all_blocks()

            us_gpu = cp.asarray(eigenvectors_list[:, :size, :])
            
            temp1_gpu = cp.einsum('kim,kjn,kij->kmn', np.conjugate(us_gpu), us_gpu, temp0_gpu)
            del us_gpu
            cp.get_default_memory_pool().free_all_blocks()


            vs_gpu = cp.asarray(eigenvectors_list[:, size:, :])
            temp2_gpu = cp.einsum('kin,kjm,kij->kmn', vs_gpu, np.conjugate(vs_gpu), temp0_gpu)
            
            del vs_gpu
            cp.get_default_memory_pool().free_all_blocks()

            print_gpu_memory_usage("After Step 1 (temp2_gpu)")

            fmn1_result_gpu = cp.asarray(fmn1_result)
            # Step 3: Complete the einsum by applying beta_factor and Fky
            a1_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp1_gpu),fmn1_result_gpu) 
            #a1_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp1_gpu).transpose(0, 2, 1),fmn1_result_gpu) 
            if cp.any(cp.abs(cp.imag(a1_gpu)) > tolerance):
                print("Matrix   has significant imaginary part",cp.abs(cp.imag(a1_gpu)))
            print_gpu_memory_usage("After Step 2 (temp2_gpu)")

            a2_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp2_gpu),fmn1_result_gpu)
            #a2_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp2_gpu).transpose(0, 2, 1),fmn1_result_gpu)
            print_gpu_memory_usage("After Step 3 (temp2_gpu)")
            if cp.any(cp.abs(cp.imag(a2_gpu)) > tolerance):
                print("Matrix   has significant imaginary part",cp.abs(cp.imag(a2_gpu)))
            a3_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp1_gpu),fmn1_result_gpu) 
            #a3_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp1_gpu).transpose(0, 2, 1),fmn1_result_gpu) 
            print_gpu_memory_usage("After Step 4 (temp2_gpu)")
            if cp.any(cp.abs(cp.imag(a3_gpu)) > tolerance):
                print("Matrix   has significant imaginary part",cp.abs(cp.imag(a3_gpu)))
            del temp1_gpu 
            cp.get_default_memory_pool().free_all_blocks()
            
            a4_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp2_gpu),fmn1_result_gpu) 
            #a4_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp2_gpu).transpose(0, 2, 1),fmn1_result_gpu) 
            if cp.any(cp.abs(cp.imag(a4_gpu)) > tolerance):
                print("Matrix   has significant imaginary part",cp.abs(cp.imag(a4_gpu)))
            del fmn1_result_gpu
            del temp2_gpu 
            cp.get_default_memory_pool().free_all_blocks()

            results=a1_gpu+a2_gpu+a3_gpu+a4_gpu
            
            att_results[i]+=results.get()
            #print(a1_gpu+a2_gpu+a3_gpu+a4_gpu)
            #print("Computation of a1_gpu completed.")
#         result_final.append(att_result.get())
# att_results_all_B=np.sum(np.array(result_final),axis=0)
    #print(np.sum(np.array(result_final),axis=0).shape)
savemat("attenuation_2.mat", {"att_results": att_results, "omega_list" : omega_list })

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
