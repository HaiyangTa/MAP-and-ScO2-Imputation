# Conventional and Deep Learning Methods for MAP and ScO₂ Imputation

[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange)](./LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fa19121107-blue)](https://doi.org/10.3390/a19121107)

This repository provides implementations of conventional and deep learning-based methods for imputing missing data in mean arterial pressure (MAP) and regional cerebral oxygen saturation (ScO₂) recordings, sampled at 0.2 Hz (one time point every five seconds).

### Repository Structure

The repository is organized as follows:

```text
.
├── WTC/
├── ablation_study/
├── pointwise_imputation/
├── LICENSE
└── README.md
```

- **[WTC/](./WTC):** Implementations of wavelet transform coherence (WTC) reconstruction, similarity evaluation, and corresponding experimental results.
- **[ablation_study/](./ablation_study):** Ablation experiments comparing single-channel and dual-channel input configurations for MAP and ScO₂ imputation.
- **[pointwise_imputation/](./pointwise_imputation):** Implementations and performance evaluation of conventional and deep learning-based methods for pointwise MAP and ScO₂ imputation.
- **[LICENSE](./LICENSE):** Licensing information for this repository.
- **[README.md](./README.md):** Overview of the research methodology, experimental design, repository structure, and citation information.

### Introduction

Mean arterial pressure (MAP) and regional cerebral oxygen saturation (ScO₂) are important physiological signals for assessing cerebral perfusion, oxygenation, and cerebrovascular autoregulation following pediatric cardiac arrest. However, clinical recordings frequently contain missing data due to sensor disconnections, patient motion, and equipment-related interruptions, potentially compromising downstream physiological analyses. Although conventional and deep learning-based imputation methods have been widely investigated, their performance on higher-frequency physiological recordings and their impact on downstream analyses remain insufficiently explored.

This study systematically evaluates conventional and deep learning-based imputation methods for reconstructing missing MAP and ScO₂ data sampled at 0.2 Hz. Specifically, we compare their reconstruction accuracy, investigate whether they achieve stringent mean absolute error (MAE) thresholds of less than 2 mmHg for MAP and 2 percentage points for ScO₂, and assess their ability to preserve the dynamic physiological relationship between MAP and ScO₂ through wavelet transform coherence (WTC) analysis.

### Data Structure

The dataset consists of MAP and ScO₂ recordings from 64 pediatric patients who experienced cardiac arrest at Children's Medical Center Dallas between 2019 and 2024. MAP was measured using invasive arterial monitoring, while ScO₂ was recorded using near-infrared spectroscopy (NIRS). Both signals were collected concurrently at a sampling frequency of 0.2 Hz (one sample every 5 seconds).

The original dataset contains 5,794.46 hours of recordings (4,172,012 time points) stored in multiple CSV files. These recordings were divided into non-overlapping 1.5-hour segments (1,080 time points per segment), excluding incomplete segments. This process yielded **3,817 segments from 64 patients**, representing 5,725.50 hours of recordings.

The segmented dataset contains naturally occurring missing values, with missing-data proportions of **5.44% for MAP** and **19.70% for ScO₂**. Most missing-data gaps were shorter than 1 minute, accounting for 66.88% and 85.21% of the total gaps in MAP and ScO₂, respectively.

<img width="846" height="333" alt="Distribution of MAP and ScO₂ data gap lengths" src="https://github.com/user-attachments/assets/b21693db-8646-4b40-8193-f8779bc25270" />

Figure 1. The number of length-dependent (in min) data gaps of (a) ScO₂ and (b) MAP, as labeled individually by the number of missing gaps/incidents and corresponding percentage for each time length. Note that the notation of [a, b) min denotes a time interval that includes values equal to or greater than “a” min but less than “b” min.

### Problem Definition

Given a multivariate time series $`X \in \mathbb{R}^{T \times D}`$, where $`T`$ represents the number of time points and $`D`$ represents the number of channels ($`D = 2`$ for MAP and ScO₂), the objective of imputation is to reconstruct missing values using conventional or deep learning-based methods.

Let $`X`$ denote the time-series data containing missing values and $`X_{\mathrm{gt}}`$ denote the corresponding ground-truth data. The imputation function $`f(X)`$ aims to minimize the reconstruction error, expressed schematically as:

```math
\min_f \mathcal{L} = \left\|f(X) - X_{\mathrm{gt}}\right\|_1
```

where $`\|\cdot\|_1`$ represents the L1 norm (sum of absolute errors).

Since ground-truth values are unavailable for naturally occurring missing data, artificial gaps are introduced into observed portions of the recordings. Reconstruction errors are then calculated only at these artificially masked positions to evaluate imputation performance.

<img width="975" height="351" alt="Four-step imputation workflow" src="https://github.com/user-attachments/assets/aeb9067a-8580-4df6-bcf0-3d63bb70a8d5" />

Figure 2. The imputation workflow of this work includes four steps. Blue-shaded pixels with “B” in Step 2 illustrate the artificially introduced data gaps (i.e., artificially blanking observed values) in the ground-truth segment X_gt, creating the segment with artificially introduced gaps denoted as X. The corresponding pixels in Step 3 represent the imputed segments, X_imp, created by the imputation function, f(X). In Step 4, the parameters of trainable imputation models were optimized by minimizing the loss function between X_imp and X_gt via backpropagation during model training.

### Selection of Imputation Methods

Nine imputation methods were selected for evaluation, including three conventional methods and six deep learning-based methods.

The three conventional methods are linear interpolation (LI), mean carry-forward (MCF), and last observation carried forward (LOCF).

The six deep learning-based methods are:

1. **NAOMI** – Non-Autoregressive Multiresolution Sequence Imputation ([Liu et al., 2019](https://arxiv.org/abs/1901.10946)).
2. **MTSIT** – Multivariate Time Series Imputation with Transformers ([Yıldız et al., 2022](https://doi.org/10.1109/LSP.2022.3224880)).
3. **CSDI** – Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation ([Tashiro et al., 2021](https://arxiv.org/abs/2107.03502)).
4. **TransMIT** – Transformer-Based Missing Data Imputation in Time Series ([Li et al., 2026](https://doi.org/10.1109/TIE.2026.3672736)).
5. **GP-VAE** – Deep Probabilistic Time Series Imputation ([Fortuin et al., 2020](https://proceedings.mlr.press/v108/fortuin20a.html)).
6. **SAITS** – Self-Attention-based Imputation for Time Series ([Du et al., 2023](https://doi.org/10.1016/j.eswa.2023.119619)).

These methods represent different modeling approaches, including recurrent neural networks, Transformer-based architectures, diffusion models, and variational autoencoders. Their implementations were developed based on the corresponding original publications.

### Performance Evaluation and Cross-Validation

We employed **5-fold patient-level stratified cross-validation** to evaluate the performance of different imputation methods. In each fold, patients were divided into training (approximately 72%), validation (approximately 8%), and test (approximately 20%) sets. All segments belonging to the same patient were assigned to the same set to prevent data leakage. Among the 64 patients, four test folds contained 13 patients each, while the remaining fold contained 12 patients. The validation set contained approximately 5 patients per fold.

After cross-validation, predictions from all five held-out test folds were aggregated to evaluate the overall imputation performance.

Two evaluation metrics were used: **mean absolute error (MAE)** and **mean absolute percentage error (MAPE)**, defined as follows:

**Mean Absolute Error (MAE):**

```math
\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

**Mean Absolute Percentage Error (MAPE):**

```math
\mathrm{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i-\hat{y}_i}{y_i}\right|\%
```

where $`y_i`$ and $`\hat{y}_i`$ represent the ground-truth and imputed values at time point $`i`$, respectively, and $`n`$ is the total number of evaluated time points within the artificially generated gaps. The standard MAPE formula assumes nonzero ground-truth values.

MAE was calculated using the aggregated predictions from all five test folds, considering only artificially masked time points with available ground-truth values.

### WTC Reconstruction and Similarity Evaluation

In addition to pointwise imputation accuracy, we evaluated the ability of different imputation methods to preserve the dynamic coupling between MAP and ScO₂ using wavelet transform coherence (WTC).

WTC quantifies the time-frequency relationship between two non-stationary physiological signals and provides important information for cerebral autoregulation analysis.

#### WTC Experimental Configuration

WTC was calculated using the PyCWT Python library (version 0.5.0b0) with the following configurations:

| Parameter | Configuration |
|---|---|
| Sampling frequency | 0.2 Hz |
| Sampling interval | 5 seconds |
| Recording duration | 12 hours |
| Time points per segment | 8,640 |
| Mother wavelet | Complex Morlet |
| Central frequency parameter ($`\omega_0`$) | 6 |
| Number of wavelet scales | 145 |
| Wavelet scale range | 10–40,960 seconds |
| Scale resolution | 1/12 octave |
| Number of original segments | 36 |
| Number of patients | 12 |
| Number of random seeds | 100 |
| Total artificially gapped segments | 3,600 |

#### WTC Reconstruction Workflow

The WTC reconstruction procedure consists of the following steps:

1. Select 36 gap-free 12-hour MAP and ScO₂ segments from 12 pediatric patients.
2. Calculate the ground-truth WTC maps from the original recordings.
3. Introduce artificial missing-data gaps based on the empirical gap-length distributions of MAP and ScO₂.
4. Repeat the artificial gap generation procedure using 100 different random seeds, yielding 3,600 artificially gapped segments.
5. Divide each 12-hour segment into eight non-overlapping 1.5-hour segments and reconstruct the missing values using the selected imputation methods.
6. Concatenate the eight imputed segments to reconstruct the 12-hour MAP and ScO₂ recordings.
7. Calculate the reconstructed WTC maps and compare them with the corresponding ground-truth WTC maps.

#### WTC Similarity Metrics

Two complementary evaluation metrics were used to quantify the similarity between the ground-truth and reconstructed WTC maps: pixel-wise mean absolute error (MAE) and structural similarity index measure (SSIM).

**1. WTC Pixel-wise Mean Absolute Error (MAE)**

Let $`\mathrm{WTC}_{\mathrm{truth}}`$ and $`\mathrm{WTC}_{\mathrm{rec}}`$ denote the ground-truth and reconstructed WTC maps, respectively.

The pixel-wise WTC reconstruction error is defined as:

```math
\mathrm{MAE}_{\mathrm{WTC}} = \frac{ \sum_{f=1}^{F}\sum_{t=1}^{T} M(f,t) \left| \mathrm{WTC}_{\mathrm{rec}}(f,t) - \mathrm{WTC}_{\mathrm{truth}}(f,t) \right| }{ \sum_{f=1}^{F}\sum_{t=1}^{T}M(f,t) }
```

where:

- $`F`$ is the number of frequency or scale bins.
- $`T`$ is the number of time points.
- $`M(f,t)`$ is a binary mask identifying reliable time-frequency regions after excluding boundary-affected regions determined by the cone of influence (COI).

A lower $`\mathrm{MAE}_{\mathrm{WTC}}`$ indicates greater pixel-wise reconstruction accuracy.

**2. Structural Similarity Index Measure (SSIM)**

SSIM evaluates the structural similarity between two WTC maps by considering their local means, variances, and covariance.

For two corresponding local regions $`x`$ and $`y`$ in the ground-truth and reconstructed WTC maps, SSIM is defined as:

```math
\mathrm{SSIM}(x,y)= \frac{ (2\mu_x\mu_y+C_1) (2\sigma_{xy}+C_2) }{ (\mu_x^2+\mu_y^2+C_1) (\sigma_x^2+\sigma_y^2+C_2) }
```

where:

- $`\mu_x`$ and $`\mu_y`$ are the local mean values.
- $`\sigma_x^2`$ and $`\sigma_y^2`$ are the local variances.
- $`\sigma_{xy}`$ is the local covariance.
- $`C_1`$ and $`C_2`$ are constants introduced for numerical stability.

Before computing SSIM, boundary-affected regions identified by the COI are set to zero in both WTC maps.

A higher SSIM indicates better preservation of the structural characteristics of the ground-truth WTC map, with a value of 1 indicating identical maps.

The implementations and experimental results of WTC reconstruction and similarity evaluation are available in the [WTC/](./WTC) directory.

### Key Findings

- **Linear interpolation (LI)** achieved the best pointwise imputation performance for both ScO₂ and MAP, with MAE values of 1.19 percentage points and 1.34 mmHg, respectively.
- **GP-VAE** achieved the best overall WTC reconstruction performance, with a WTC MAE of 0.07 and an SSIM of 0.81.
- **MTSIT** achieved the second-highest SSIM of 0.80.
- GP-VAE, MTSIT, and SAITS achieved the lowest reported WTC MAE of 0.07.
- The ablation study demonstrated that dual-channel inputs do not necessarily improve pointwise imputation accuracy.

These findings demonstrate that superior pointwise imputation accuracy does not necessarily translate into superior reconstruction of physiological coupling. The selection of an imputation method should therefore consider the intended downstream physiological analysis.

### Citation

If you find this repository, its implementations, or the associated research useful in your work, please cite our published article:

**Paper:** Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest

**Journal:** Algorithms, 2026, 19(12), 1107.

**DOI:** [10.3390/a19121107](https://doi.org/10.3390/a19121107)

#### MDPI and ACS Style

Tang, H.; Sohrabi, S.; Yu, P.; Liu, H. Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest. *Algorithms* **2026**, *19*, 1107. https://doi.org/10.3390/a19121107

#### AMA Style

Tang H, Sohrabi S, Yu P, Liu H. Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest. *Algorithms*. 2026;19(12):1107. https://doi.org/10.3390/a19121107

#### Chicago/Turabian Style

Tang, Haiyang, Salman Sohrabi, Priscilla Yu, and Hanli Liu. 2026. "Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest." *Algorithms* 19, no. 12: 1107. https://doi.org/10.3390/a19121107

#### APA Style

Tang, H., Sohrabi, S., Yu, P., & Liu, H. (2026). Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest. *Algorithms*, *19*(12), 1107. https://doi.org/10.3390/a19121107

#### BibTeX

```bibtex
@article{tang2026imputation,
  title   = {Conventional and Deep Learning Imputation for Cerebral Autoregulation Analysis in Pediatric Cardiac Arrest},
  author  = {Tang, Haiyang and Sohrabi, Salman and Yu, Priscilla and Liu, Hanli},
  journal = {Algorithms},
  year    = {2026},
  volume  = {19},
  number  = {12},
  pages   = {1107},
  doi     = {10.3390/a19121107},
  url     = {https://doi.org/10.3390/a19121107}
}
```

### License

This repository is licensed under the PolyForm Noncommercial License 1.0.0.

The source code is available for academic research, educational, and other permitted noncommercial purposes.

Commercial use outside the scope of this license requires prior written permission from the copyright holder.

See the [LICENSE](./LICENSE) file for full license terms.
