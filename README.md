# Federated Machine Learning
## A Performance Comparison of FedAvg, FedProx, and SCAFFOLD

**Course:** CS 4953-903 / 5463-906 — High Performance Machine Learning  
**Student:** Keyur Modi (cxc331)  
**Instructor:** Dr. Sushil Prasad  
**University:** University of Texas at San Antonio (UTSA)  
**Semester:** Spring 2026  
**Local Path:** `D:\Master\HML\Federated ML Term Project`

---

## Project Overview

This project implements and benchmarks three federated learning algorithms from an HPML perspective. All three are implemented in Python with PyTorch on CUDA GPU, evaluated on CIFAR-10 with non-IID data distributions across 100 simulated clients.

A non-IID sensitivity analysis is also included — running all three algorithms at Dirichlet alpha = 0.1, 0.5, and 1.0 to understand how data heterogeneity affects algorithm selection.

| Algorithm | Paper | Year |
|-----------|-------|------|
| FedAvg | McMahan et al. | 2017 |
| FedProx | Li et al. | 2020 |
| SCAFFOLD | Karimireddy et al. | 2020 |

---

## Key Results

| Algorithm | Peak Accuracy | Final Acc Std | Comm Cost | Hardware |
|-----------|--------------|---------------|-----------|----------|
| FedAvg | 80.16% ±0.23% | ±2.05% | 8,948 MB | CPU |
| FedProx | 79.96% ±0.34% | ±0.44% | 8,948 MB | GPU |
| SCAFFOLD | 60.12% ±0.44% | ±1.61% | 17,891 MB | GPU |

**Non-IID Sensitivity (Peak Accuracy at Round 50):**

| Alpha | FedAvg | FedProx | SCAFFOLD |
|-------|--------|---------|---------|
| 0.1 (Severe) | 52.95% | 52.32% | 39.60% |
| 0.5 (Moderate) | 69.24% | 69.35% | 44.28% |
| 1.0 (Mild) | 74.17% | 64.51% | 45.20% |

**Key finding:** At alpha=1.0, FedAvg outperforms FedProx by 9.66 percentage points. The proximal constraint hurts when data is already balanced.

---

## Repository Structure

```
Federated ML Term Project/
│
├── README.md
│
├── Algo 1/                                  ← FedAvg
│   ├── Algo1_FedAvg.ipynb                   ← Main implementation notebook
│   ├── Algo1_FedAvg_Report.docx             ← Algorithm 1 report
│   ├── data/                                ← CIFAR-10 dataset
│   └── results/
│       ├── fedavg_timing_data.csv
│       ├── fedavg_speedup_data.csv
│       ├── fedavg_run1_timing_data.csv
│       ├── fedavg_run2_timing_data.csv
│       ├── fedavg_run3_timing_data.csv
│       └── fedavg_performance_plots.png
│
├── Algo 2/                                  ← FedProx
│   ├── FedProx_Implementation_Final.ipynb   ← Main implementation notebook
│   ├── Algorithm2_FedProx_Report.docx       ← Algorithm 2 report
│   ├── Combined_Implementation_Paper.docx   ← FedAvg + FedProx combined paper
│   ├── data/                                ← CIFAR-10 dataset
│   └── results/
│       ├── fedprox_timing_data.csv
│       ├── fedprox_speedup_data.csv
│       ├── fedprox_run1_timing_data.csv
│       ├── fedprox_run2_timing_data.csv
│       ├── fedprox_run3_timing_data.csv
│       └── fedprox_performance_plots.png
│
├── Algo 3/                                  ← SCAFFOLD
│   ├── SCAFFOLD_Implementation_Final.ipynb  ← Main implementation notebook
│   ├── Combined_Comparison_Plots.ipynb      ← Generates comparison plots
│   ├── data/                                ← CIFAR-10 dataset
│   ├── federated_plots/                     ← Combined comparison plots
│   │   ├── option_B_combined_plots.png
│   │   ├── fedavg_timing_data.csv
│   │   ├── fedprox_timing_data.csv
│   │   └── scaffold_timing_data.csv
│   └── results/
│       ├── scaffold_timing_data.csv
│       ├── scaffold_speedup_data.csv
│       ├── scaffold_run1_timing_data.csv
│       ├── scaffold_run2_timing_data.csv
│       ├── scaffold_run3_timing_data.csv
│       └── scaffold_performance_plots.png
│
└── NonIID/                                  ← Non-IID Sensitivity Analysis
    ├── NonIID_Sensitivity_Analysis.ipynb    ← New experiments notebook
    ├── Final_Paper_Complete.docx            ← Final revised paper
    ├── Final_Paper_Complete.pdf             ← PDF version
    ├── fedavg_timing_data.csv               ← Copied from Algo 1 results
    ├── fedprox_timing_data.csv              ← Copied from Algo 2 results
    ├── scaffold_timing_data.csv             ← Copied from Algo 3 results
    └── nonIID_results/
        ├── fedavg_alpha0p1_results.csv
        ├── fedavg_alpha1p0_results.csv
        ├── fedprox_alpha0p1_results.csv
        ├── fedprox_alpha1p0_results.csv
        ├── scaffold_alpha0p1_results.csv
        ├── scaffold_alpha1p0_results.csv
        ├── nonIID_sensitivity_plots.png
        └── peak_accuracy_vs_alpha.png
```

---

## Hardware and Software

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA GeForce GTX 1650 |
| CUDA | 12.1 |
| Python | 3.9 |
| PyTorch | 2.5.1+cu121 |
| OS | Windows 11 |
| Local Path | D:\Master\HML\Federated ML Term Project |

---

## How to Run

### Prerequisites

```bash
pip install torch torchvision numpy matplotlib pandas jupyter
```

### Step 1 — Run Algorithm 1: FedAvg

```
Open: Algo 1/Algo1_FedAvg.ipynb
Click: Cell → Run All
Output saved to: Algo 1/results/
```

### Step 2 — Run Algorithm 2: FedProx

```
Open: Algo 2/FedProx_Implementation_Final.ipynb
Click: Cell → Run All
Output saved to: Algo 2/results/
```

### Step 3 — Run Algorithm 3: SCAFFOLD

```
Open: Algo 3/SCAFFOLD_Implementation_Final.ipynb
Click: Cell → Run All
Output saved to: Algo 3/results/
```

### Step 4 — Generate Comparison Plots

```
Open: Algo 3/Combined_Comparison_Plots.ipynb

In Cell 1, set path:
os.chdir(r'D:\Master\HML\Federated ML Term Project\Algo 3\federated_plots')

Click: Cell → Run All
Saves: option_A_side_by_side_plots.png
       option_B_combined_plots.png
```

### Step 5 — Run Non-IID Sensitivity Analysis

```
Open: NonIID/NonIID_Sensitivity_Analysis.ipynb

In Cell 2, set path:
EXISTING_RESULTS_PATH = r'D:\Master\HML\Federated ML Term Project\NonIID'

In Cell 4, set CIFAR-10 data path:
r'D:\Master\HML\Federated ML Term Project\Algo 3\data'

Click: Cell → Run All
Output saved to: NonIID/nonIID_results/
```

> Run each algorithm notebook **separately and independently**.
> Do not run them in the same Jupyter session.

---

## Experimental Setup

| Parameter | Value | Source |
|-----------|-------|--------|
| Dataset | CIFAR-10 | Standard benchmark |
| Data Distribution | Non-IID Dirichlet alpha=0.5 | Hsieh et al. 2020 |
| Total Clients | 100 | McMahan et al. 2017 |
| Clients per Round | 10 (10%) | McMahan et al. 2017 |
| Local Epochs (E) | 5 | McMahan et al. 2017 |
| Learning Rate | 0.01 | Li et al. 2020 |
| FedProx mu | 0.01 | Li et al. 2020 |
| SCAFFOLD eta_g | 1.0 | Karimireddy et al. 2020 |
| Communication Rounds | 200 | This work |
| Independent Runs | 3 | This work |

---

## Model Architecture

```
Input (32×32×3)
    ↓
Conv2d → BatchNorm2d → ReLU → MaxPool2d    ← Block 1
    ↓
Conv2d → BatchNorm2d → ReLU → MaxPool2d    ← Block 2
    ↓
Conv2d → BatchNorm2d → ReLU → MaxPool2d    ← Block 3
    ↓
FC(1024→512) → Dropout(0.25) → FC(512→10)
    ↓
Output (10 classes)

Parameters: ~586,000  |  Model size: 2.24 MB
```

> **Note:** BatchNorm is removed for SCAFFOLD. Under non-IID data,
> different clients accumulate different BatchNorm running statistics.
> This conflicts with SCAFFOLD's control variate gradient corrections.
> Removing BatchNorm eliminates this conflict entirely.

---

## SCAFFOLD — Important Notes

SCAFFOLD uses SGD **without momentum**. Momentum buffers accumulate corrected gradients across steps, which can amplify or cancel the control variate corrections unpredictably. Plain SGD ensures the correction behaves exactly as specified in Karimireddy et al.

Control variates are initialized at zero and require multiple rounds to warm up. This is why SCAFFOLD's accuracy in early rounds is lower than FedAvg and FedProx. By round 200, the variates have converged and the accuracy curve is the smoothest of all three algorithms.

---

## Non-IID Sensitivity

The sensitivity analysis runs all three algorithms at three alpha levels:

- **alpha = 0.1** — severe heterogeneity, most clients hold 1-2 classes
- **alpha = 0.5** — moderate heterogeneity, main experiment setting
- **alpha = 1.0** — mild heterogeneity, relatively balanced distributions

New experiments run 50 rounds. Existing alpha=0.5 results are loaded directly from CSV — no re-running needed.

---

## References

1. McMahan et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017. https://arxiv.org/abs/1602.05629

2. Li et al. (2020). Federated Optimization in Heterogeneous Networks. MLSys 2020. https://arxiv.org/abs/1812.06127

3. Karimireddy et al. (2020). SCAFFOLD: Stochastic Controlled Averaging for Federated Learning. ICML 2020. https://arxiv.org/abs/1910.06378

4. Kairouz et al. (2021). Advances and Open Problems in Federated Learning. Foundations and Trends in ML. https://arxiv.org/abs/1912.04977

5. Li et al. (2020). On the Convergence of FedAvg on Non-IID Data. ICLR 2020. https://arxiv.org/abs/1907.02189

6. Hsieh et al. (2020). Quagmire: Non-IID Data Heterogeneity in Federated Learning. ICML 2020 Workshop. https://arxiv.org/abs/2006.06952

---

## AI Disclosure

This project used Claude (Anthropic) as a writing assistance tool for document formatting and grammar refinement. All algorithm implementations were coded and executed independently by the author on a personal GPU workstation. All experimental results, timing data, performance plots, and statistical analysis are original outputs generated and verified by the author.
