import h5py
import numpy as np
import cupy as cp
from multiprocessing import Pool
from functools import partial
from scipy.io import savemat,loadmat

# Load data and initialize constants
Nx1 = 192  
q_wave_vector = 2 * np.pi / (Nx1*2)

omega_list=[ 0.02, 0.015 , 0.01, 0.005 , 0.001 , 0.0001] #*0.1
eps_imaginary_list=[0.01, 0.0075, 0.005, 0.002 , 0.0005 , 0.00005]
omega_list=[0.01 ] #*0.1
eps_imaginary_list=[ 0.005 ]

#omega_list=[ 0.025,0.015 ,0.01, 0.005]
#eps_imaginary_list=[0.01,0.0075, 0.005, 0.0025]
Num_k_indices=8
num_partition=1
result_final=[]
for k_index  in range(Num_k_indices):
    def print_gpu_memory_usage(step):
        used_memory = cp.get_default_memory_pool().used_bytes() / (1024 ** 3)  # in GB
        print(f"{step} - GPU Memory Used: {used_memory:.4f} GB")

    for i_part in range(num_partition): 
        print(i_part) 
        #file_path = f"/home/user/Downloads/aman_user/new_cuda-usa/hdf5files/EigenKy_{int(Nx):d}_{int(k_index):d}_part{i_part}.h5"
        file_path = f"/home/user/Downloads/aman_user/attenuation_latest/dl110/Eigenky/EigenKy_{int(Nx1):d}_{int(k_index):d}.h5"

        with h5py.File(file_path, "r") as h5file:
            ky_batch = h5file["k_y_batch"][:]
            eigenvalues_list = h5file["eigenvalues_list"][:]
            eigenvectors_list = h5file["eigenvectors_list"][:]
            temperature_list = h5file["temperature_list"][:]
            Nx = 2*h5file.attrs["Nx"]
            Nk_tot = h5file.attrs["Nk"]
        Nk = len(ky_batch)
        print(ky_batch)
            
        # Initialize interaction matrix and beta factor
        Interaction_Matrix_1 = np.zeros((Nx, Nx), dtype=np.complex128)
        Interaction_Matrix_2 = np.zeros((Nx, Nx), dtype=np.complex128)
        beta_factor = np.zeros((Nx, Nx), dtype=np.complex128)
        for i in range(Nx):
            for j in range(Nx):
                if abs(i - j) == 1:
                    Interaction_Matrix_1[i, j] = -np.sign(i - j)#1
                    beta_factor[i, j] = (np.exp(-1j * q_wave_vector * (i + 1)) - np.exp(-1j * q_wave_vector * (j + 1)))
        
        for i in range(Nx):
            for j in range(Nx):
                if abs(i - j) == 2:
                    Interaction_Matrix_2[i, j] = -np.sign(i - j)#1
                    beta_factor[i, j] = (np.exp(-1j * q_wave_vector * (i + 1)) - np.exp(-1j * q_wave_vector * (j + 1)))        

        def fermi_distribution(energy, kT):
            return 1 / (cp.exp(energy / kT) + 1)

        # def fmn1_ky(kyi, kti, kt):
        #     fmn1 = np.zeros((len(omega_list),2 * Nx, 2 * Nx), dtype=np.complex128)
        #     for i in range(len(omega_list)):
        #         omega=omega_list[i]
        #         eps_imaginary=eps_imaginary_list[i]
        #         for m in range(2 * Nx):
        #             for n in range(2 * Nx):
        #                 fermi_m = fermi_distribution(eigenvalues_list[kti, kyi, m], kt)
        #                 fermi_n = fermi_distribution(eigenvalues_list[kti, kyi, n], kt)
        #                 fmn1[i,m, n] = np.imag(
        #                     -1 / ((eps_imaginary * 1j + (eigenvalues_list[kti, kyi, m] - eigenvalues_list[kti, kyi, n]) - omega) * np.pi)
        #                 ) * (fermi_m - fermi_n)
        #     return fmn1



        # Transfer matrices to GPU

        Interaction_Matrix_gpu_1 = cp.asarray(Interaction_Matrix_1)
        Interaction_Matrix_gpu_2 = cp.asarray(Interaction_Matrix_2)
        beta_factor_gpu = cp.asarray(beta_factor)

        #Fky = cp.array([((1+2*0.3*cp.cos(ky)) / cp.sqrt(2)) for ky in ky_batch]) #(2 * 0.3 * cp.sin(ky)
        Fky_1 = cp.array([(2*(cp.cos(ky/2)) ) for ky in ky_batch])
        Fky_2 = cp.array([0.3 for ky in ky_batch])
        #Fky_2 = cp.array([((cp.cos(ky)) / cp.sqrt(2)) for ky in ky_batch])
        size = eigenvectors_list.shape[2] // 2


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
        att_result = cp.zeros((len(temperature_list),len(omega_list)), dtype=cp.complex128)
        print(eigenvalues_list.shape)
        for i, current_temp in enumerate(temperature_list):
            fmn1_result = cp.zeros((len(omega_list),Nk, 2 * Nx, 2 * Nx), dtype=cp.complex128)
            eigenvalues_gpu=cp.asarray(eigenvalues_list[i])
            eigenvalues_expanded = eigenvalues_gpu[:, :, None] - eigenvalues_gpu[:, None, :]
            print(eigenvalues_expanded.shape)
            fermi_m0 = fermi_distribution(eigenvalues_gpu[ :, :, None], current_temp) 
            fermi_m1 = fermi_distribution(eigenvalues_gpu[:, None, :], current_temp)
            fermi_diff = fermi_m0 -fermi_m1
            for i_omega, (omega, eps_imaginary) in enumerate(zip(omega_list, eps_imaginary_list)):
                omega_shifted = eps_imaginary * 1j + eigenvalues_expanded - omega
                
                # Calculate fmn1 matrix in one step with broadcasting
                fmn1_result[i_omega] = -1*cp.imag(fermi_diff / (omega_shifted * cp.pi)) 

            del fermi_m0,fermi_diff,omega_shifted,eigenvalues_expanded,eigenvalues_gpu
            cp.get_default_memory_pool().free_all_blocks()


            print("fmn matrix Done")
            # Transfer eigenvectors to GPU and split them
            us_gpu = cp.asarray(eigenvectors_list[i, :, :size, :])
            temp1_gpu = cp.einsum('kim,kjn,kij->kmn', np.conjugate(us_gpu), us_gpu, temp0_gpu)
            del us_gpu
            cp.get_default_memory_pool().free_all_blocks()

            print_gpu_memory_usage("After Step 3 (temp2_gpu)")

            vs_gpu = cp.asarray(eigenvectors_list[i, :, size:, :])
            temp2_gpu = cp.einsum('kim,kjn,kij->knm', vs_gpu, np.conjugate(vs_gpu), temp0_gpu)
            del vs_gpu
            cp.get_default_memory_pool().free_all_blocks()

            print_gpu_memory_usage("After Step 1 (temp2_gpu)")

            fmn1_result_gpu = cp.asarray(fmn1_result)
            # Step 3: Complete the einsum by applying beta_factor and Fky
            a1_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp1_gpu),fmn1_result_gpu) 

            print_gpu_memory_usage("After Step 2 (temp2_gpu)")

            a2_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp1_gpu,cp.conjugate(temp2_gpu),fmn1_result_gpu)
            print_gpu_memory_usage("After Step 3 (temp2_gpu)")

            a3_gpu = -cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp1_gpu),fmn1_result_gpu) 
            print_gpu_memory_usage("After Step 4 (temp2_gpu)")

            del temp1_gpu 
            cp.get_default_memory_pool().free_all_blocks()

            a4_gpu = cp.einsum('kmn,kmn,Wkmn->W', temp2_gpu,cp.conjugate(temp2_gpu),fmn1_result_gpu) 
            del fmn1_result_gpu
            del temp2_gpu 
            cp.get_default_memory_pool().free_all_blocks()

            att_result[i]=a1_gpu+a2_gpu+a3_gpu+a4_gpu
            print(a1_gpu+a2_gpu+a3_gpu+a4_gpu)
            print("Computation of a1_gpu completed.")
        result_final.append(att_result.get())
savemat("realspace.mat", {"result_final": result_final })

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
