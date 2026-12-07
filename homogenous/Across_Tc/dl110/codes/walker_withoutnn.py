import numpy as np
from scipy.io import loadmat,savemat
import matplotlib.pyplot as plt
from multiprocessing import Pool

data = loadmat("bdg_Dwave_192.mat")
#data = loadmat("bdg_swave_smallgap_192.mat")

temperature_list = data["temperatures"][0]
gap_list1 = data["gap_dia"][:,1]
mu_list = data["chemical_potential"][0]
epsilon_range = np.arange(0.01, 6, 0.01)

print(temperature_list.shape)

def hamiltonian(kx, ky, mu, t=-1, tprime=-0.3):
    return -mu + 2 * t * (np.cos(kx) + np.cos(ky)) + 4 * tprime * (np.cos(kx) * np.cos(ky))

def gradient(kx, ky, mu, t=-1, tprime=-0.3):
    dH_dkx = -2 * t * np.sin(kx) - 4 * tprime * np.sin(kx) * np.cos(ky)
    dH_dky = -2 * t * np.sin(ky) - 4 * tprime * np.cos(kx) * np.sin(ky)
    return np.sqrt(dH_dkx**2 + dH_dky**2)

def d_fermi(epsilon, kbt):
    return -np.exp(epsilon/kbt) / (kbt * (np.exp(epsilon/kbt) + 1)**2)

def get_contour_points(mu, epsilon, resolution=300):
    x = np.linspace(-np.pi, np.pi, resolution)
    y = np.linspace(-np.pi, np.pi, resolution)
    X, Y = np.meshgrid(x, y)
    Z = hamiltonian(X, Y, mu)
    
    #plt.figure()
    contours = plt.contour(X, Y, Z, levels=[epsilon])
    plt.close()
    
    contour_points = []
    for line in contours.collections[0].get_paths():
        contour_points.append(line.vertices)
    
    return contour_points
def compute_integral(epsilon):
    results = []
    for pp in range(len(temperature_list)):
        kbt = temperature_list[pp]
        mu = mu_list[pp]
        gap11 = gap_list1[pp]
        
        
        

        contour_points = get_contour_points(mu, epsilon)
        sum_i = 0
        
        for points in contour_points:
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            gradients = np.array([gradient(kx, ky, mu) for kx, ky in points[1:]])
            norm_factor = np.sum(distances / gradients)
            
            sum_l = np.sum((distances / gradients) * d_fermi(epsilon, kbt) *
                            ((np.cos(points[:-1, 0])
                              + np.cos(points[:-1, 1])
                              + 2 * 0.3 * np.cos(points[:-1, 0] + points[:-1, 1])) ** 2) *
                            (np.lib.scimath.sqrt(epsilon**2 - (2 * (np.cos(points[:-1, 0]) - np.cos(points[:-1, 1])) *
                              gap11) ** 2).real) /
                            epsilon)
            #+ np.cos(points[:-1, 1])
            #2 * (np.cos(points[:-1, 0]) - np.cos(points[:-1, 1]))*
            sum_i += sum_l / norm_factor
        
        results.append(sum_i)

    return np.array(results)

with Pool(processes=96) as pool:
    result1= np.sum(np.array(pool.map(compute_integral, epsilon_range)),axis=0)
    print(result1)

savemat(f"walker.mat", {"result1": result1 ,"temperatures":temperature_list })

