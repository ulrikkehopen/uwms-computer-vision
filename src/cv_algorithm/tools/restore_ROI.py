import numpy as np
import cv2

EPS = 1e-6
patch = 15

def compute_A(img_f,A_min=1e-3):
    """ computes A_mc using mode operation """
    A = []
    for c in range(3):
        ch = img_f[..., c].reshape(-1) #extract channel and flatten to 1D array of pixels
        k = max(1, int(0.01 * ch.size)) #compute 1% of all pixels, k is how many brightest pixels used for estimate
        top = np.partition(ch, -k)[-k:] #top k brightest pixels chosen
        hist, edges = np.histogram(top, bins=256, range=(0.0, 1.0)) #histogram to find the bins
        mode_bin = int(np.argmax(hist)) #bin with most counts will be the mode
        A_c = 0.5 * (edges[mode_bin] + edges[mode_bin + 1]) 
        A.append(max(A_c, A_min))  

        #A.append(A_c) #A_c most frequent intensity among the top 1% brightest pixels of channel c

    return np.array(A, dtype=np.float32)  # [B,G,R]


def compute_t_bl(img_f, A, ksize=patch):
    norm = img_f / (A + EPS)  # img_f: H×W×3 float in [0,1], A: [A_b, A_g, A_r]
    norm = np.clip(norm, 0.0, 1.0)

    #each pixel is scaled relative to the estimated background light
    #norm[,0] is the normalized blue channel, norm[,1] is the green
    min_c_gb = np.minimum(norm[...,0],norm[...,1])  # min over {b,g} at each pixel
    
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize)) #Define local window/patch k shape and size
    #win_min = cv2.erode(min_c_gb, k) #For each pixel, find local minimum over that window
    win_min = cv2.erode(min_c_gb, k, borderType=cv2.BORDER_REPLICATE)

    return 1 - win_min

def _guided_refine(t,guide, r=20, eps=1e-3):
    """to be implemented"""
    has_guided = hasattr(cv2, 'ximgproc') and hasattr(cv2.ximgproc, 'guidedFilter')

    if has_guided:
        #print("Guided filter available:", has_guided)

        return cv2.ximgproc.guidedFilter(guide.astype(np.float32), t.astype(np.float32), r, eps, -1)
    

    return t


def restore_ROI(bgr_roi):
    if bgr_roi.size == 0:
        return bgr_roi
    I = bgr_roi.astype(np.float32)/255.0

    A = compute_A(I)

    t_bl = compute_t_bl(I,A)
    # Derive t_g, t_r from t_b using wavelength-dependent attenuation ratios
    lam_b, lam_g, lam_r = 450.0, 550.0, 700.0
    eta = lambda lmbda, A_c: (-0.00113 * lmbda + 1.62517) * A_c
    A_b, A_g, A_r = A[0], A[1], A[2]
    eta_b, eta_g, eta_r = eta(lam_b, A_b), eta(lam_g, A_g), eta(lam_r, A_r)

    


    ratio_g_b = (eta(lam_g, A_b) + EPS) / (eta(lam_b, A_g) + EPS)
    ratio_r_b = (eta(lam_r, A_b) + EPS) / (eta(lam_b, A_r) + EPS)#corrected to avoid division by zero, and to match paper
    t_g = np.power(t_bl, ratio_g_b)
    t_r = np.power(t_bl, ratio_r_b)

    # Refine transmissions with a guided filter (or bilateral fallback)
    guide = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t_bl = _guided_refine(t_bl, guide, r=40, eps=1e-3)
    t_g = _guided_refine(t_g, guide, r=40, eps=1e-3)
    t_r = _guided_refine(t_r, guide, r=40, eps=1e-3)
    t0 = 0.1  # lower bound for transmission

    # Recover scene radiance per channel: J_c = (I_c - A_c*(1 - t_c)) / max(t_c, EPS) (Eq. 2)
    J = np.empty_like(I)
    for ci, t in zip([0, 1, 2], [t_bl, t_g, t_r]):  # B,G,R
        t_safe = np.maximum(t, t0)
        #t_safe = t
        J[..., ci] = (I[..., ci] - A[ci] * (1.0 - t_safe)) / np.maximum(t_safe, EPS)
    J = np.clip(J, 0.0, 1.0)
    return (J * 255.0).astype(np.uint8)

