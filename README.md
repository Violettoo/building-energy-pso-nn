# Building Heating & Cooling Load Prediction (Baseline NN vs. PSO-NN)

**Course:** BERR 3143 Artificial Intelligence  
**Theme:** AI for Sustainable Development — **SDG 7 (Target 7.3: Energy Efficiency)**

## Overview
This project predicts residential building Heating Load ($Y_1$) and Cooling Load ($Y_2$) in $\text{kWh/m}^2$ using the [UCI Energy Efficiency Dataset](https://doi.org/10.24432/C51307) (768 samples, 8 architectural features, 0 missing values). It compares an out-of-the-box Multi-Layer Perceptron (**Baseline NN**) against a Particle Swarm Optimization-tuned Multi-Layer Perceptron (**PSO-NN**) on an identical 70/15/15 train/validation/test split (`SEED = 42`).

## Test Set Results
| Target | Method | RMSE ($\text{kWh/m}^2$) | MAE ($\text{kWh/m}^2$) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| Heating Load ($Y_1$) | Baseline NN | 1.8737 | 1.2706 | 0.9642 |
| Heating Load ($Y_1$) | **PSO-NN** | **0.5228** | **0.3821** | **0.9972** |
| Cooling Load ($Y_2$) | Baseline NN | 2.2817 | 1.6006 | 0.9416 |
| Cooling Load ($Y_2$) | **PSO-NN** | **0.9085** | **0.6499** | **0.9907** |

## How to Run
```bash
pip install -r requirements.txt
python building_energy_pso_nn.py
```

## Results & Plots

### 1. PSO Convergence Curve
![PSO Convergence Curve](Pso_Convergence_Curve.png)

### 2. Predicted vs. Actual Thermal Loads
| Heating Load ($Y_1$) | Cooling Load ($Y_2$) |
| :---: | :---: |
| ![Heating Load Y1](Heating_Load_Y1.png) | ![Cooling Load Y2](Cooling_Load_Y2.png) |

### 3. Test Set Error Comparison
![Test Set Error Comparison](Test_Set_Error_Comparison.png)
