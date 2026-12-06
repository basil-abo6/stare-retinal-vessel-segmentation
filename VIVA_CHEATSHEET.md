# Viva Cheat-Sheet: 10 Most Likely Instructor Questions & Answers

**Project:** Retinal Blood Vessel Segmentation on STARE (Classical Image Processing)  
**Authors:** Basil Hassan Ahmed, Hassan Hashim Bayomi, Mohamed Sharif Ahmed

---

### 1. Why did you select the Green ($G$) channel instead of $R$, $B$, $V$, or CIE $L^*$?
* **Physics:** Hemoglobin (both oxy- and deoxyhemoglobin) exhibits its strongest optical absorption in the green spectrum ($540\text{--}580$~nm), making blood vessels appear dark against a moderately reflective retinal background. Red ($R$) penetrates deeper and saturates with poor vessel contrast; Blue ($B$) suffers heavy macular pigment absorption and high camera sensor noise ($\text{SNR}_{\text{bg}}=2.18$).
* **Our Quantitative Proof (inside FOV, $n=12$):** $G$ achieved the highest Contrast-to-Noise Ratio ($\text{CNR} = 0.975 \pm 0.279$) and Fisher Discriminant Ratio ($\text{FDR} = 0.511 \pm 0.275$), compared to $L^*$ ($\text{CNR}=0.616, \text{FDR}=0.199$), $R$ ($\text{CNR}=0.260, \text{FDR}=0.043$), and $V$ ($\text{CNR}=0.261$). Although Hue ($H$) had high raw AUC ($0.803$), circular hue wraparound at red ($0^\circ/360^\circ$) causes severe instability ($\text{CNR}=0.636 \pm 0.469$).

---

### 2. Why did you generate an eroded FOV mask and compute all metrics strictly inside it?
* STARE does not supply FOV masks, and its dark outer border contains scanner noise ($6\text{--}14$ intensity, corner streaks up to $42$) plus a steep circular step edge.
* Computing Specificity or Accuracy over the $\sim 30\%$ black background artificially inflates True Negatives ($\text{TN}$) and Accuracy/Specificity.
* More importantly, spatial filters run across an unpadded FOV edge produce a bright ring artifact (naive Gaussian subtraction increased Rim Bias to $29.47$). Eroding the automated FOV mask by $r=6$~px and applying Euclidean boundary extrapolation before filtering dropped Rim Bias to $1.15$ and eliminated rim false positives.

---

### 3. Why did $3\times 3$ Median denoising + $55\times 55$ Median illumination subtraction outperform Gaussian and Bilateral filtering?
* Under mixed Gaussian ($\sigma=8$) + $0.5\%$ impulse noise, $3\times 3$ Median achieved the highest PSNR ($36.80$~dB vs.\ $36.22$~dB Gaussian and $28.03$~dB Bilateral, because Bilateral's range kernel preserves impulse spikes as edges) while maintaining higher real vessel CNR ($0.948$ vs.\ $0.904$ Gaussian).
* For background illumination $B(x,y)$, a large $55\times 55$ median filter rejects dark narrow vessels and small anomalies completely without smearing bright lesions as widely as Gaussian blur, lowering background $\sigma_{\text{bg}}$ from $24.81$ to $6.73$ and boosting raw green-channel AUC from $0.761$ to $0.947$.

---

### 4. Why did Global Histogram Equalization (GHE) fail badly while CLAHE and Histogram Matching succeeded?
* After shade correction, background pixels cluster tightly into a narrow intensity peak ($\sigma_{\text{bg}} \approx 6.7$), leaving a steep empirical CDF. Global GHE stretches that narrow background band across dozens of gray levels, inflating Immerk{\ae}r background noise $18\times$ (from $0.486$ to $8.661$), introducing quantization spikes, and collapsing MSLD Sensitivity from $0.797$ to $0.345$ (and Frangi AUC from $0.9238$ to $0.8214$).
* **CLAHE** caps local histogram bin heights via `clipLimit`, limiting noise inflation ($\hat{\sigma}_n = 1.292$ at our tuned $\text{clipLimit}=2.0$, $4\times 4$ grid) while maximizing entropy ($6.10$~bits) and final MSLD AUC ($0.9596$).
* **Histogram Matching** maps every image's FOV CDF onto a high-contrast healthy reference (`im0163`), keeping noise near baseline ($0.581$) while achieving virtually identical Dice ($0.743$ vs.\ $0.742$ for CLAHE).

---

### 5. Why do Sobel and Canny fail on retinal vessels compared to Matched, Gabor, Frangi, and MSLD filters?
* **Sobel** computes isotropic first-order gradient magnitude $\|\nabla I\|$: it peaks along *both* parallel boundaries of a vessel while staying dark along the vessel centerline (hollow double-rail artifacts), and responds indiscriminately to optic-disc borders and exudate edges ($\text{AUC}=0.7446$, $\text{Dice}=0.444$). **Canny** produces disconnected 1-px edge contours rather than filled vessel regions.
* **Matched / Gabor / Frangi / MSLD** are **directional ridge/tubular detectors** tuned to vessel cross-sectional profiles across multiple orientations ($12$ angles) and scales, yielding solid centerline peaks ($\text{AUC}=0.9269\text{--}0.9596$).

---

### 6. Explain the intuition and math difference between Chaudhuri Matched Filter, Frangi Vesselness, and Nguyen MSLD.
* **Chaudhuri Matched Filter (1989):** Convolves with 12 rotated zero-mean inverted Gaussian profiles ($K_\theta(u,v) = -\exp(-u^2/2\sigma^2)-m_\theta$) and takes $\max_\theta$. Good centerline SNR ($\text{AUC}=0.9441$), but single-scale misses either very thin capillaries or thick trunks.
* **Frangi Vesselness (1998):** Uses multi-scale $2\times 2$ Hessian eigenvalues ($|\lambda_1|\le|\lambda_2|$): tubular ridges have $|\lambda_1|\approx 0, \lambda_2 \gg 0$ (small blobness $\mathcal{R}_B = |\lambda_1|/|\lambda_2|$). Very clean background suppression ($\text{AUC}=0.9269$), but under-responds at vessel bifurcations/crossings where $|\lambda_1|$ grows.
* **Nguyen MSLD (2013):** Computes $S_l = \max_\theta L_\theta^{(l)}(I_{\text{inv}}) - N_W(I_{\text{inv}})$ across line lengths $l\in\{5,9,13,15\}$ inside window $W=15$, standardized and combined with $\tilde{I}_{\text{inv}}$. Combining multi-scale line contrast with inverted intensity suppresses central vessel reflexes and handles variable calibers best ($\text{AUC}=0.9596$, $\text{Dice}=0.742$).

---

### 7. Why did Triangle thresholding beat Otsu on MSLD and Frangi, while Otsu worked better on Gabor?
* **Otsu** minimizes intra-class variance assuming roughly balanced bimodal distributions. When vessel pixels occupy $<10\%$ of the FOV and background pixels pile up near zero (as in Frangi, where Otsu collapses to $\text{Sens}=0.224$) or form a tall narrow peak with a long right tail (as in MSLD on drusen-heavy `im0003`, where Otsu drops to $\text{Spec}=0.873$, $\text{Dice}=0.534$), Otsu misplaces the threshold.
* **Triangle thresholding** draws a chord from the histogram peak to the furthest tail and maximizes perpendicular distance, naturally adapting to unimodal skewed vesselness tails (lifting Frangi $\text{Dice}$ from $0.348\to 0.696$ and MSLD on `im0003` from $0.534\to 0.671$). Conversely, Gabor's broader background spread matches Otsu well while Triangle over-segments it ($\text{Spec}=0.680$).

---

### 8. What false positives did your morphological post-processing remove, and how did you avoid deleting thin vessels?
* Three-stage cleaning inside $M_{\text{fov}}$: (1) 8-connected small-component removal ($A < 80$~px) removes isolated sensor/grain specks; (2) unit-disk closing + small interior hole fill ($\le 15$~px) heals central-reflex splits inside vessels without merging parallel capillaries; (3) compact-blob filtering ($A < 400$~px, eccentricity $<0.80$, solidity $>0.65$) removes round exudate/drusen patches while preserving elongated vascular branches (which have high eccentricity $\ge 0.80$).
* **Result:** Average FP fell $12.9\%$ ($12,919 \to 11,248$~px/image), Precision rose ($0.676 \to 0.702$), and Dice improved ($0.733 \to 0.742$) without degrading vessel connectivity.

---

### 9. How does your pipeline compare against the second human observer (`vk`) and published classical literature?
* Against primary observer `ah`, second observer `vk` achieves $\text{Sens}=0.894$, $\text{Spec}=0.934$, $\text{Prec}=0.644$, and $\text{Dice}=0.738 \pm 0.038$ because `vk` traces more distal sub-pixel capillaries.
* Our unsupervised MSLD pipeline achieves $\text{Sens}=0.797 \pm 0.099$, $\text{Spec}=0.959 \pm 0.014$, $\text{Acc}=0.941 \pm 0.015$, $\text{Dice}=0.742 \pm 0.073$, and $\text{AUC}=0.9596 \pm 0.0189$—matching human inter-observer Dice ($0.742$ vs.\ $0.738$) and classical benchmarks (Hoover 2000, Soares 2006 $\text{AUC}\approx 0.96$, Nguyen 2013 $\text{Acc}\approx 0.932$), with slightly lower sensitivity than `vk` on faint terminal capillaries and pathological retinas ($\text{Dice}=0.689$ vs.\ $0.796$ healthy).

---

### 10. Why did your worst failure cases (`im0002`, `im0003`, `im0001`) fail, and how would you fix them classically?
* **Inter-lesion crevices (Red FPs):** Dark tissue gaps trapped between bright CNV rings (`im0002`, $\text{Dice}=0.580$), confluent drusen (`im0003`, $\text{Dice}=0.671$), and hard exudates (`im0001`, $\text{Dice}=0.682$) elevate local window mean $N_W$, making non-vessel crevices look like dark lines to MSLD. *Fix:* Detect and inpaint/mask hyper-reflective lesions in the yellow/red channels before computing $N_W$.
* **Thick arcade FNs (`im0001`):** Major vessels wider than $W=15$~px (combined with peripheral shading and central reflex) saturate $N_W$ inside the lumen. *Fix:* Extend MSLD to a larger outer window ($W=25$) or fuse MSLD with multi-scale Gabor responses.
