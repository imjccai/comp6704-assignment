import numpy as np
import math
import os
from PIL import Image
import matplotlib.pyplot as plt
from skimage import io, img_as_float
from skimage.util import random_noise

img_path = "img/cameraman.png"


def compute_psnr(denoised, clean_path="img/cameraman.png") -> float:
 
    clean_img = Image.open(clean_path).convert('L')  

    assert denoised.ndim == 2
  
    clean = np.array(clean_img)
    clean = clean.astype(np.float64) / 255.0  
    # clean = np.asarray(clean_img, dtype=np.float64)
    den = denoised.astype(np.float64)

    if clean.shape != den.shape:
        raise ValueError(f"Different size: {clean.shape} vs {den.shape}")
    
    max_val_clean = clean.max()
    max_val_den = den.max()
    if max_val_clean <= 1.0 and max_val_den <= 1.0:
        data_range = 1.0
    else:
        # print(max_val_clean, max_val_den)
        raise ValueError("Images should be in the range [0, 1] for PSNR calculation.")

    mse = np.mean((clean - den) ** 2)
    if mse == 0:
        return float('inf')  

    psnr = 10 * math.log10((data_range ** 2) / mse)
    return psnr    

def draw_psnr(psnr_admm, psnr_sgd, noise_type, num_iter=100):
    assert len(psnr_admm) == num_iter
    assert len(psnr_sgd) == num_iter

    iterations = np.arange(1, num_iter + 1)

    plt.figure(figsize=(6, 4), dpi=300)  
 
    plt.plot(iterations, psnr_admm, linewidth=1.5, label='ADMM')
    plt.plot(iterations, psnr_sgd, linewidth=1.5, label='SGD')

    plt.xlabel('Iteration', fontsize=14)
    plt.ylabel('PSNR (dB)', fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    plt.legend(fontsize=12, loc='center right')

    plt.tight_layout()

    plt.savefig(f'output/{noise_type}_psnr_vs_iteration.pdf')   
  
def draw_function(func_values, output_path):
    
    iterations = np.arange(1, len(func_values)+1)

    plt.figure(figsize=(6, 4), dpi=300)  
 
    plt.plot(iterations, func_values, linewidth=1.5, label='E(x)')
    # plt.plot(iterations, psnr_sgd, linewidth=1.5, label='SGD')

    plt.xlabel('Iteration', fontsize=14)
    # plt.ylabel('PSNR (dB)', fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

    plt.legend(fontsize=12, loc='upper right')

    plt.tight_layout()

    plt.savefig(output_path)   


def grad(x):
    gx = np.roll(x, -1, axis=1) - x  
    gy = np.roll(x, -1, axis=0) - x  
    return gx, gy


def div(px, py):
    dx = px - np.roll(px, 1, axis=1)  
    dy = py - np.roll(py, 1, axis=0)  
    return dx + dy


def soft_threshold(v, alpha):
    return np.sign(v) * np.maximum(np.abs(v) - alpha, 0.0)



def admm_tv_denoise(y, lam=0.1, rho=2.0, max_iter=50):

    y = y.astype(np.float64)
    x = y.copy()
    gx, gy = grad(x)
    zx, zy = gx.copy(), gy.copy()
    ux = np.zeros_like(x)
    uy = np.zeros_like(x)
    H, W = y.shape

    fy = np.fft.fftfreq(H) * 2 * np.pi
    fx = np.fft.fftfreq(W) * 2 * np.pi
    wx, wy = np.meshgrid(fx, fy)
    Dx = np.exp(1j * wx) - 1
    Dy = np.exp(1j * wy) - 1
    denom = 1.0 + rho * (np.abs(Dx) ** 2 + np.abs(Dy) ** 2)

    psnr_admm = []
    E_values = []
    for k in range(max_iter):
        # print(x)

        if k == 0:
            print(f"original PSNR:{compute_psnr(x)}")
        rhs = y - rho * div(zx - ux, zy - uy)
        rhs_hat = np.fft.fft2(rhs)
        x = np.fft.ifft2(rhs_hat / denom).real

        gx, gy = grad(x)
        vx = gx + ux
        vy = gy + uy
        zx = soft_threshold(vx, lam / rho)
        zy = soft_threshold(vy, lam / rho)

        ux = ux + gx - zx
        uy = uy + gy - zy

        data_term = 0.5 * np.sum((y - x) ** 2)
        tv_term = lam * np.sum(np.abs(gx) + np.abs(gy))
        E = data_term + tv_term
        E_values.append(E)
        print(f"ADMM-TV iter {k+1}: E = {E:.6f}")

        psnr = compute_psnr(np.clip(x, 0.0, 1.0))
        print(f"ADMM-TV Iter {k+1}: PSNR = {psnr:.2f} dB\n")
        psnr_admm.append(psnr)
        
    draw_function(E_values, output_path=f'output/admm_tv_e_vs_iteration.pdf')
    return np.clip(x, 0.0, 1.0), psnr_admm



def sgd_smooth_denoise(y, lam=0.01, lr=0.2, max_iter=100):

    y = y.astype(np.float64)
    x = y.copy()

    psnr_sgd = []
    E_values = []
    for k in range(max_iter):
        # print(x)
        if k == 0:
            print(f"original PSNR:{compute_psnr(x)}")
        
        gx, gy = grad(x)
        lap = div(gx, gy)            # lap ≈ Δx
        gradE = (x - y) + 2 * lam * (-lap)  # ∇^T∇x = -lap

        x = x - lr * gradE
        
        gx_e, gy_e = grad(x)
        data_term = 0.5 * np.sum((x - y) ** 2)
        smooth_term = lam * np.sum(gx_e ** 2 + gy_e ** 2)
        E = data_term + smooth_term
        print(f"SGD iter {k+1}: E = {E:.6f}")
        E_values.append(E)

        psnr = compute_psnr(np.clip(x, 0.0, 1.0))   
        print(f"SGD Iter {k+1}: PSNR = {psnr:.2f} dB\n")
        psnr_sgd.append(psnr)

    draw_function(E_values, output_path=f'output/sgd_smooth_e_vs_iteration.pdf')
    return np.clip(x, 0.0, 1.0), psnr_sgd



if __name__ == "__main__":

    num_iter = 100
    noise = "gaussian"

    img = io.imread("img/cameraman.png")
    img = img_as_float(img)
    
    assert img.ndim == 2
    
    os.makedirs("output", exist_ok=True)

    np.random.seed(99)
    if noise == "salt_pepper" or noise == "s&p":
        noisy = random_noise(img, mode='s&p', amount=0.05)
    elif noise == "gaussian":
        noisy = random_noise(img, mode='gaussian', var=0.01)
    elif noise == "poisson":
        noisy = random_noise(img, mode='poisson')
    else:
        raise ValueError(f"Unsupported noise type: {noise}")
    
    denoise_admm, psnr_admm = admm_tv_denoise(noisy, lam=0.1, rho=2.0, max_iter=num_iter)

    denoise_sgd, psnr_sgd = sgd_smooth_denoise(noisy, lam=0.01, lr=0.2, max_iter=num_iter)


    plt.imsave(f"output/{noise}_noisy.png", noisy, cmap='gray')
    plt.imsave(f"output/{noise}_denoise_admm.png", denoise_admm, cmap='gray')
    plt.imsave(f"output/{noise}_denoise_sgd.png", denoise_sgd, cmap='gray')

    draw_psnr(psnr_admm, psnr_sgd, noise_type=noise, num_iter=num_iter)
