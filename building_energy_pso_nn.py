import time  # Measure training and optimization runtime in seconds
import numpy as np  # Perform numerical array operations and random generation
import pandas as pd  # Load the Excel dataset and format output tables
import matplotlib.pyplot as plt  # Generate and export 300 DPI report figures
from sklearn.model_selection import train_test_split  # Split data into train, validation, and test sets
from sklearn.preprocessing import StandardScaler  # Standardize features and targets to zero mean and unit variance
from sklearn.neural_network import MLPRegressor  # Build Multi-Layer Perceptron regression models
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score  # Compute RMSE, MAE, and R2 metrics

# 1. Configuration and Data Loading
SEED = 42  # Fix random seed for reproducible splits, weight initialization, and PSO search
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"  # Official UCI dataset URL
df = pd.read_excel(DATA_URL).dropna(how="all").dropna(axis=1, how="all")  # Load Excel file and drop any empty rows or columns
feature_cols = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]  # Define the 8 architectural input feature columns
target_cols = ["Y1", "Y2"]  # Define the 2 thermal load target columns (Heating Load and Cooling Load)
X = df[feature_cols].values  # Extract input feature matrix (768 x 8)
y = df[target_cols].values  # Extract target output matrix (768 x 2)
print(f"Dataset shape: {df[feature_cols + target_cols].shape} | Missing: {int(df[feature_cols + target_cols].isnull().sum().sum())}")  # Verify dataset dimensions and missing values

# 2. Train / Validation / Test Split (70% / 15% / 15%) and Scaling
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED)  # Split 70% training and 30% temporary holdout
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)  # Split holdout equally into 15% validation and 15% test
print(f"Split sizes -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")  # Display sample counts per split
scaler_x = StandardScaler()  # Initialize input feature standardizer
X_train_s = scaler_x.fit_transform(X_train)  # Fit input scaler strictly on training data and transform X_train
X_val_s = scaler_x.transform(X_val)  # Transform validation features using training statistics to avoid leakage
X_test_s = scaler_x.transform(X_test)  # Transform test features using training statistics to avoid leakage
scaler_y = StandardScaler()  # Initialize target variable standardizer for stable gradient descent
y_train_s = scaler_y.fit_transform(y_train)  # Fit target scaler on training targets and transform y_train

def evaluate_predictions(y_true, y_pred):  # Compute RMSE, MAE, and R2 separately for Y1 and Y2
    results = {}  # Initialize dictionary to hold metrics for each target
    for idx, label in enumerate(["Heating Load (Y1)", "Cooling Load (Y2)"]):  # Loop over both thermal load outputs
        rmse = float(np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])))  # Calculate Root Mean Squared Error
        mae = float(mean_absolute_error(y_true[:, idx], y_pred[:, idx]))  # Calculate Mean Absolute Error
        r2 = float(r2_score(y_true[:, idx], y_pred[:, idx]))  # Calculate coefficient of determination (R2)
        results[label] = {"RMSE": rmse, "MAE": mae, "R2": r2}  # Store all three metrics under the target name
    return results  # Return the completed evaluation dictionary

# 3. Method 1: Baseline Neural Network (Default MLPRegressor)
t0 = time.time()  # Record start timestamp for baseline training
base_mlp = MLPRegressor(hidden_layer_sizes=(100,), max_iter=500, random_state=SEED)  # Create default single-layer MLP with ReLU and Adam
base_mlp.fit(X_train_s, y_train_s)  # Train baseline MLP on standardized training inputs and targets
base_time = time.time() - t0  # Compute total baseline training duration in seconds
base_pred = scaler_y.inverse_transform(base_mlp.predict(X_test_s))  # Predict test set and convert outputs back to kWh/m^2
base_metrics = evaluate_predictions(y_test, base_pred)  # Evaluate baseline test predictions on Y1 and Y2

# 4. Method 2: PSO-Optimized Neural Network (PSO-NN)
t0 = time.time()  # Record start timestamp for PSO hyperparameter search and final fit
n_particles, n_iters = 8, 10  # Set swarm size to 8 particles across 10 optimization iterations
w, c1, c2 = 0.7, 1.5, 1.5  # Set PSO inertia weight (w), cognitive coefficient (c1), and social coefficient (c2)
lb = np.array([16.0, 8.0, -5.0, -3.5])  # Set lower bounds for [n1, n2, log10(alpha), log10(lr)]
ub = np.array([100.0, 64.0, -1.0, -1.5])  # Set upper bounds for [n1, n2, log10(alpha), log10(lr)]
pso_rng = np.random.default_rng(SEED)  # Create isolated NumPy RNG for reproducible swarm updates
pos = pso_rng.uniform(lb, ub, size=(n_particles, 4))  # Initialize random particle positions within bounds
vel = np.zeros_like(pos)  # Initialize all particle velocities to zero

def pso_fitness(particle):  # Evaluate a candidate hyperparameter vector using validation RMSE
    n1, n2 = int(round(particle[0])), int(round(particle[1]))  # Round continuous positions to integer hidden-layer neuron counts
    alpha, lr = float(10.0 ** particle[2]), float(10.0 ** particle[3])  # Decode log10 positions into L2 regularization and learning rate
    model = MLPRegressor(hidden_layer_sizes=(n1, n2), alpha=alpha, learning_rate_init=lr, max_iter=500, random_state=SEED)  # Instantiate candidate two-layer MLP
    model.fit(X_train_s, y_train_s)  # Train candidate MLP on standardized training split
    val_pred = scaler_y.inverse_transform(model.predict(X_val_s))  # Predict validation split and inverse-scale back to kWh/m^2
    return float(np.sqrt(mean_squared_error(y_val, val_pred)))  # Return combined validation RMSE to minimize

pbest_pos = pos.copy()  # Initialize personal best positions to starting positions
pbest_val = np.array([pso_fitness(p) for p in pos])  # Evaluate initial fitness of every particle in the swarm
g_idx = int(np.argmin(pbest_val))  # Find index of the particle with lowest initial validation RMSE
gbest_pos, gbest_val = pbest_pos[g_idx].copy(), float(pbest_val[g_idx])  # Initialize global best position and fitness score
history = [gbest_val]  # Track global best validation RMSE from iteration 0 onward

for _ in range(n_iters):  # Run the PSO main optimization loop for 10 iterations
    for i in range(n_particles):  # Update velocity and position for each particle in the swarm
        r1, r2 = pso_rng.random(4), pso_rng.random(4)  # Draw uniform random vectors in [0, 1] for cognitive and social terms
        vel[i] = w * vel[i] + c1 * r1 * (pbest_pos[i] - pos[i]) + c2 * r2 * (gbest_pos - pos[i])  # Apply standard PSO velocity update equation
        pos[i] = np.clip(pos[i] + vel[i], lb, ub)  # Move particle and clamp coordinates within search bounds
        score = pso_fitness(pos[i])  # Evaluate validation RMSE at the particle's new position
        if score < pbest_val[i]:  # Check whether new position improves the particle's personal best
            pbest_val[i] = score  # Update personal best validation RMSE
            pbest_pos[i] = pos[i].copy()  # Save personal best hyperparameter vector
            if score < gbest_val:  # Check whether new personal best also beats the swarm's global best
                gbest_val = score  # Update global best validation RMSE
                gbest_pos = pos[i].copy()  # Save global best hyperparameter vector
    history.append(gbest_val)  # Record best validation RMSE after completing the current iteration

best_n1, best_n2 = int(round(gbest_pos[0])), int(round(gbest_pos[1]))  # Decode optimal neuron counts for hidden layers 1 and 2
best_alpha, best_lr = float(10.0 ** gbest_pos[2]), float(10.0 ** gbest_pos[3])  # Decode optimal L2 penalty and initial learning rate
pso_mlp = MLPRegressor(hidden_layer_sizes=(best_n1, best_n2), alpha=best_alpha, learning_rate_init=best_lr, max_iter=500, random_state=SEED)  # Build final PSO-NN model
pso_mlp.fit(X_train_s, y_train_s)  # Train final PSO-NN on the standardized training split
pso_time = time.time() - t0  # Record total PSO search plus final training runtime
pso_pred = scaler_y.inverse_transform(pso_mlp.predict(X_test_s))  # Predict unseen test set and convert back to kWh/m^2
pso_metrics = evaluate_predictions(y_test, pso_pred)  # Evaluate PSO-NN test predictions on Y1 and Y2

# 5. Print Summary Results
print(f"Baseline stopped at iter: {base_mlp.n_iter_} / {base_mlp.max_iter} | Time: {base_time:.2f}s")  # Print baseline convergence iterations and runtime
print(f"PSO-NN stopped at iter:   {pso_mlp.n_iter_} / {pso_mlp.max_iter} | Time: {pso_time:.2f}s")  # Print PSO-NN convergence iterations and runtime
print(f"Best PSO params: ({best_n1}, {best_n2}) | alpha={best_alpha:.6f} | lr={best_lr:.5f} | Val RMSE={gbest_val:.4f}")  # Print winning PSO hyperparameters
rows = []  # Initialize list to construct a formatted comparison DataFrame
for target in ["Heating Load (Y1)", "Cooling Load (Y2)"]:  # Iterate over Heating and Cooling Load targets
    for method, res in [("Baseline NN", base_metrics), ("PSO-NN", pso_metrics)]:  # Iterate over both compared methods
        rows.append({"Target": target, "Method": method, **{k: round(v, 4) for k, v in res[target].items()}})  # Append rounded metrics row
print("\n" + pd.DataFrame(rows).to_string(index=False))  # Display side-by-side test metrics table
print("\nPSO Convergence History:", [round(h, 4) for h in history])  # Print validation RMSE progression across iterations

# 6. Export Three 300 DPI Report Figures
plt.figure(figsize=(7, 4))  # Create figure canvas for PSO convergence curve
plt.plot(range(len(history)), history, marker="o", linewidth=2, color="#1f77b4")  # Plot best validation RMSE across iterations
plt.title("PSO Convergence Curve (Validation RMSE)")  # Set convergence plot title
plt.xlabel("Iteration")  # Label horizontal axis with PSO iteration index
plt.ylabel("Best Validation RMSE (kWh/m²)")  # Label vertical axis with validation error units
plt.grid(True, linestyle="--", alpha=0.5)  # Add light dashed gridlines for readability
plt.tight_layout()  # Adjust subplot margins to prevent clipped labels
plt.savefig("fig1_pso_convergence.png", dpi=300)  # Export Figure 1 at 300 DPI for the technical report
plt.show()  # Render Figure 1 inside Google Colab

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))  # Create side-by-side scatter plot canvas for Y1 and Y2
for idx, (ax, title) in enumerate(zip(axes, ["Heating Load (Y1)", "Cooling Load (Y2)"])):  # Plot each thermal load target
    ax.scatter(y_test[:, idx], base_pred[:, idx], alpha=0.6, label="Baseline NN", color="#d62728", s=28)  # Plot Baseline NN predictions in red
    ax.scatter(y_test[:, idx], pso_pred[:, idx], alpha=0.75, label="PSO-NN", color="#1f77b4", s=28)  # Plot PSO-NN predictions in blue
    lo, hi = y_test[:, idx].min(), y_test[:, idx].max()  # Find min and max actual values for the identity line
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Ideal Fit (y = x)")  # Draw y = x reference line for perfect predictions
    ax.set_title(f"{title}: Predicted vs. Actual")  # Set subplot title for the current target
    ax.set_xlabel("Actual Load (kWh/m²)")  # Label horizontal axis with actual thermal load
    ax.set_ylabel("Predicted Load (kWh/m²)")  # Label vertical axis with predicted thermal load
    ax.legend()  # Display model legend inside the subplot
    ax.grid(True, linestyle="--", alpha=0.4)  # Add subtle gridlines to aid visual comparison
plt.tight_layout()  # Prevent overlapping subplot titles and axes
plt.savefig("fig2_pred_vs_actual.png", dpi=300)  # Export Figure 2 at 300 DPI for the technical report
plt.show()  # Render Figure 2 inside Google Colab

labels = ["Heating (Y1)\nRMSE", "Heating (Y1)\nMAE", "Cooling (Y2)\nRMSE", "Cooling (Y2)\nMAE"]  # Define grouped bar chart category labels
base_vals = [base_metrics["Heating Load (Y1)"]["RMSE"], base_metrics["Heating Load (Y1)"]["MAE"], base_metrics["Cooling Load (Y2)"]["RMSE"], base_metrics["Cooling Load (Y2)"]["MAE"]]  # Collect baseline error bars
pso_vals = [pso_metrics["Heating Load (Y1)"]["RMSE"], pso_metrics["Heating Load (Y1)"]["MAE"], pso_metrics["Cooling Load (Y2)"]["RMSE"], pso_metrics["Cooling Load (Y2)"]["MAE"]]  # Collect PSO-NN error bars
x_pos, width = np.arange(len(labels)), 0.35  # Compute bar x-coordinates and bar width
fig, ax = plt.subplots(figsize=(8, 4.5))  # Create figure canvas for error comparison bar chart
b1 = ax.bar(x_pos - width / 2, base_vals, width, label="Baseline NN", color="#d62728")  # Draw Baseline NN error bars
b2 = ax.bar(x_pos + width / 2, pso_vals, width, label="PSO-NN", color="#1f77b4")  # Draw PSO-NN error bars
ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)  # Annotate exact Baseline NN values above each bar
ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)  # Annotate exact PSO-NN values above each bar
ax.set_xticks(x_pos)  # Place x-axis ticks at each metric group center
ax.set_xticklabels(labels)  # Apply metric names to x-axis tick labels
ax.set_ylabel("Error (kWh/m²)")  # Label y-axis with error units
ax.set_title("Test Set Error Comparison: Baseline NN vs. PSO-NN")  # Set bar chart title
ax.legend()  # Show legend distinguishing Baseline NN and PSO-NN
ax.grid(axis="y", linestyle="--", alpha=0.4)  # Add horizontal gridlines for easy height comparison
plt.tight_layout()  # Adjust margins around bar labels and axes
plt.savefig("fig3_metrics_comparison.png", dpi=300)  # Export Figure 3 at 300 DPI for the technical report
plt.show()  # Render Figure 3 inside Google Colab
