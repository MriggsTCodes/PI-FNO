import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import glob
import datetime

# Import the model architecture from pinn.py
from pinn import FNO2d, Hybrid_PI_FNO

def plot_results():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "dataset", "fno_dataset.pt")
    
    model_files = glob.glob(os.path.join(script_dir, "Results", "Run_*", "PI_FNO_Model*.pth"))
    if not model_files:
        print("Error: No model found in Results directory.")
        return
    model_path = max(model_files, key=os.path.getctime)
    print(f"Loading latest model: {os.path.basename(model_path)}")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model depending on which was trained last
    modes = 12
    width = 32
    
    if "_hybrid_" in os.path.basename(model_path):
        model = Hybrid_PI_FNO(modes, modes, width).to(device)
        print("Detected Hybrid PI-FNO model.")
        run_tag = "HybridFNO"
    elif "_classic_" in os.path.basename(model_path):
        model = FNO2d(modes, modes, width).to(device)
        print("Detected Classic FNO model (No boundary loss).")
        run_tag = "ClassicFNO"
    else:
        model = FNO2d(modes, modes, width).to(device)
        print("Detected Base FNO model (With boundary loss).")
        run_tag = "BaseFNO_BoundLoss"
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Extract readable timestamp from model filename to pair the images perfectly
    name_without_ext = os.path.splitext(os.path.basename(model_path))[0]
    timestamp = name_without_ext.split("_")[-1]
    
    # Get the specific run folder so we can save plots and metrics alongside the model
    run_folder = os.path.dirname(model_path)
    
    # Load dataset
    dataset = torch.load(dataset_path, weights_only=False)
    
    stats_path = os.path.join(script_dir, "dataset", "normalization_stats.pt")
    if os.path.exists(stats_path):
        stats = torch.load(stats_path, weights_only=False)
        mu = stats['mu'].cpu().numpy()
        sigma = stats['sigma'].cpu().numpy()
        mu_targets = mu[3:7]
        sigma_targets = sigma[3:7]
    else:
        mu_targets = np.zeros(4)
        sigma_targets = np.ones(4)
    
    # ---------------------------------------------------------
    # Evaluation Suite Selection
    # ---------------------------------------------------------
    # The ultimate evaluation suite for ZSSR and Parametric Interpolation
    eval_suite = []
    for s in dataset:
        # Prediction 1: 315 at dense (Pure ZSSR)
        if s['T_wall'] == 315.0 and s['mesh'] == (100, 50):
            eval_suite.append(s)
        # Prediction 2: 312 at coarse (Pure Parametric Interpolation)
        elif s['T_wall'] == 312.0 and s['mesh'] == (50, 25):
            eval_suite.append(s)
        # Prediction 3: 312 at dense (Combined ZSSR + Parametric)
        elif s['T_wall'] == 312.0 and s['mesh'] == (100, 50):
            eval_suite.append(s)
            
    if not eval_suite:
        print("Warning: No matching samples found. Evaluating all.")
        eval_suite = dataset
        
    metrics_str = f"\n{'='*110}\n"
    metrics_str += f" Full Evaluation Suite Metrics\n"
    metrics_str += f"{'='*110}\n"
    metrics_str += f"{'T_wall':<8} | {'Mesh':<8} | {'Field':<18} | {'Global Rel L2 Err':<18} | {'Global MSE':<15} | {'Boundary MAE'}\n"
    metrics_str += f"{'-'*110}\n"
    
    # Process each sample in the evaluation suite
    for sample in eval_suite:
        grid_tensor = sample['grid'].unsqueeze(0).to(device)
        T_wall = sample['T_wall']
        nx, ny = sample['mesh']
        
        print(f"\n>>> Evaluating model on Mesh: {nx}x{ny} at T_wall = {T_wall}K")
        
        inputs = grid_tensor[..., 0:3]
        targets = grid_tensor[..., 3:7] # u, v, p, T
        
        with torch.no_grad():
            preds = model(inputs)
            
        inputs_np = inputs.squeeze(0).cpu().numpy()
        targets_np = targets.squeeze(0).cpu().numpy() * sigma_targets + mu_targets
        preds_np = preds.squeeze(0).cpu().numpy() * sigma_targets + mu_targets
        
        fields = ['Velocity X (u)', 'Velocity Y (v)', 'Pressure (p)', 'Temperature (T)']
        
        for i in range(4):
            true_field = targets_np[..., i]
            pred_field = preds_np[..., i]
            
            mse = np.mean((true_field - pred_field)**2)
            
            l2_diff = np.linalg.norm(pred_field - true_field)
            l2_true = np.linalg.norm(true_field)
            rel_l2 = l2_diff / l2_true if l2_true > 1e-8 else float('inf')
            
            # Calculate Boundary MAE specifically for the top and bottom walls
            true_bound = np.concatenate([true_field[:, 0], true_field[:, -1]])
            pred_bound = np.concatenate([pred_field[:, 0], pred_field[:, -1]])
            bound_mae = np.mean(np.abs(true_bound - pred_bound))
                
            metrics_str += f"{T_wall:<8} | {f'{nx}x{ny}':<8} | {fields[i]:<18} | {rel_l2:<18.2%} | {mse:<15.4e} | {bound_mae:.4e}\n"
        metrics_str += f"{'-'*110}\n"
        
        # Plotting
        x = inputs_np[..., 0]
        y = inputs_np[..., 1]
        
        fig, axes = plt.subplots(4, 2, figsize=(12, 16))
        fig.suptitle(f"PI-FNO Prediction vs OpenFOAM Truth\nWall Temp: {T_wall}K | Mesh: {nx}x{ny}", fontsize=16)
        
        for i in range(4):
            true_f = targets_np[..., i]
            pred_f = preds_np[..., i]
            
            vmin = min(np.min(true_f), np.min(pred_f))
            vmax = max(np.max(true_f), np.max(pred_f))
            
            c1 = axes[i, 0].contourf(x, y, true_f, levels=50, cmap='viridis', vmin=vmin, vmax=vmax)
            axes[i, 0].set_title(f"True {fields[i]}")
            axes[i, 0].set_aspect('equal')
            fig.colorbar(c1, ax=axes[i, 0])
            
            c2 = axes[i, 1].contourf(x, y, pred_f, levels=50, cmap='viridis', vmin=vmin, vmax=vmax)
            axes[i, 1].set_title(f"Predicted {fields[i]}")
            axes[i, 1].set_aspect('equal')
            fig.colorbar(c2, ax=axes[i, 1])
            
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        out_img = os.path.join(run_folder, f"{run_tag}_Comparison_T{T_wall}_{nx}x{ny}_{timestamp}.png")
        plt.savefig(out_img, dpi=300)
        plt.close(fig)
        print(f"Saved contour comparison plot to {out_img}")
        
        # Boundary Failure Plot
        true_wall_u = targets_np[:, -1, 0]
        pred_wall_u = preds_np[:, -1, 0]
        wall_x_coords = x[:, -1]
        
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(wall_x_coords, true_wall_u, 'k-', linewidth=3, label='True CFD (Exact No-Slip: u=0)')
        ax2.plot(wall_x_coords, pred_wall_u, 'r--', linewidth=2, label='PI-FNO Prediction (Spectral Ringing)')
        ax2.set_title(f"FNO Boundary Condition Failure at Top Wall (y=0.2m) | Mesh: {nx}x{ny}", fontsize=14)
        ax2.set_xlabel("X coordinate (m)")
        ax2.set_ylabel("Velocity X (m/s)")
        ax2.set_ylim(-0.05, 0.05) # Force consistent Y-axis scale to expose true magnitude of ringing
        ax2.grid(True, linestyle=':', alpha=0.7)
        ax2.legend(loc='lower right')
        
        wall_mae = np.mean(np.abs(true_wall_u - pred_wall_u))
        ax2.text(0.05, 0.85, f"Wall Mean Absolute Error: {wall_mae:.4f}", transform=ax2.transAxes, 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
                 
        plt.tight_layout()
        out_boundary_img = os.path.join(run_folder, f"{run_tag}_BoundaryFailure_T{T_wall}_{nx}x{ny}_{timestamp}.png")
        plt.savefig(out_boundary_img, dpi=300)
        plt.close(fig2)
        print(f"Saved Boundary Failure showcase plot to {out_boundary_img}")
        
    # Outside loop, print and save aggregated metrics
    print(metrics_str)
    metrics_file = os.path.join(run_folder, f"Metrics_{run_tag}_{timestamp}.txt")
    with open(metrics_file, "w") as f:
        f.write(metrics_str)
    print(f"\nAll evaluations complete! Metrics saved to {metrics_file}")

if __name__ == "__main__":
    plot_results()
