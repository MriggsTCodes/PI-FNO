import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import os
# Load data
csv_path = 'pinn_training_data.csv'
if not os.path.exists(csv_path):
    print(f"Error: {csv_path} not found.")
    exit(1)

df = pd.read_csv(csv_path)

# Calculate turbulent viscosity nu_t
# nu_t = C_mu * k^2 / epsilon (Standard k-epsilon model)
C_mu = 0.09
nu_laminar = 1e-5

# Prevent division by zero
epsilon_safe = np.maximum(df['epsilon'], 1e-10)
df['nu_t'] = C_mu * (df['k']**2) / epsilon_safe
df['nu_total'] = nu_laminar + df['nu_t']

# Create grid for plotting
x = df['x'].values
y = df['y'].values
nu_total = df['nu_total'].values

# Plot
plt.figure(figsize=(12, 5))
c = plt.tricontourf(x, y, nu_total, levels=50, cmap='viridis')
plt.colorbar(c, label='Total Kinematic Viscosity $\\nu_t + \\nu$ (m$^2$/s)')
plt.title('Liquid Viscosity Distribution in the Channel')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.gca().set_aspect('equal')

plt.tight_layout()
output_dir = r'D:\!BTP\PINN_CFD_RESULTS'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'viscosity_plot.png')
plt.savefig(output_path, dpi=300)
print(f'Saved viscosity plot to {output_path}')
