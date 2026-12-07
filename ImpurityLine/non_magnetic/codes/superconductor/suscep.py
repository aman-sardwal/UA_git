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



omega_list = np.linspace(1,40.0,30, dtype=np.float64) * 0.001
eps_imaginary1 =np.pi*np.pi/(num_x_points*num_x_points)
eps_imaginary1=0.003



Num_k_indices=20
num_partition=1 


B_list=np.linspace(0.001,10,16)*0.001# # List of magnetic field values to iterate over
B_list=[0.0]
att_results_all_B=np.zeros((len(B_list),len(U_in_list),len(omega_list)), dtype=np.complex128)
for B_in,mag_field in enumerate(B_list):
    print(B_in)

    result_final=[]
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




            att_result = cp.zeros((len(U_in_list),len(omega_list)), dtype=cp.complex128)

            for i, u_in in enumerate(U_in_list):
#                file_path = f"/home/user/Downloads/aman_user/attenuation_github_compilatin/inhomogeneous/dwave_nmbs/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
                file_path = f"/home/user/Downloads/aman_user/allcasese_holedoped/afm_imp_duff_init/gap_afm_imp/imp/eigenky/EigenKy_{int(num_x_points):d}_{int(k_index):d}_{int(i):d}.h5"
                with h5py.File(file_path, "r") as h5file:
                    ky_batch = h5file["k_y_batch"][:]
                    eigenvalues_list = h5file["eigenvalues_list"][:]
                    #eigenvectors_list = h5file["eigenvectors_list"][:]
                    Nx = 2*h5file.attrs["num_x_points"]
                    Nk_tot = h5file.attrs["num_k_points"]
                Nk = len(ky_batch)
                dimension=np.shape(eigenvalues_list)
                #print(eigenvalues_list)
                Nky,dim_energy=dimension
                print(dimension,Nky,dim_energy,Nx)

                fmn1_result = cp.zeros((len(omega_list),Nky, dim_energy, dim_energy), dtype=cp.complex128)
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
                att_result[i]+=cp.sum(fmn1_result_gpu,axis=(1,2,3))

            result_final.append(att_result.get())
    att_results_all_B[B_in]=np.sum(np.array(result_final),axis=0)
#    print(np.sum(np.array(result_final),axis=0).shape)
savemat("lindhard_suscep.mat", {"att_results_all_B": att_results_all_B/(Total_Nx_points*Nk_tot), "omega_list" : omega_list })

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
