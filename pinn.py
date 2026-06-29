import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import datetime
import argparse

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
torch.set_float32_matmul_precision('high')

################################################################
# 1. Spectral Convolution Layer
################################################################
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 # Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coeffcients up to factor of e
        x_ft = torch.fft.rfft2(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # Return to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

################################################################
# 2. FNO Architecture
################################################################
class FNO2d(nn.Module):
    def __init__(self, modes1, modes2, width):
        super(FNO2d, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.padding = 2 # pad the domain if non-periodic

        # Input channels: (x, y, T_wall) -> 3
        self.p = nn.Linear(3, self.width)
        
        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        
        self.mlp0 = nn.Conv2d(self.width, self.width, 1)
        self.mlp1 = nn.Conv2d(self.width, self.width, 1)
        self.mlp2 = nn.Conv2d(self.width, self.width, 1)
        self.mlp3 = nn.Conv2d(self.width, self.width, 1)

        # Output channels: (u, v, p, T) -> 4
        self.q = nn.Linear(self.width, 128)
        self.q2 = nn.Linear(128, 4)

    def forward(self, x):
        # x shape: (batch, nx, ny, 3)
        # P-Layer (Lifting)
        x = self.p(x)
        x = x.permute(0, 3, 1, 2)
        
        # Domain Padding for non-periodic boundaries
        x = F.pad(x, [0, self.padding, 0, self.padding])
        
        # FNO blocks
        x1 = self.conv0(x)
        x2 = self.mlp0(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv1(x)
        x2 = self.mlp1(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv2(x)
        x2 = self.mlp2(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv3(x)
        x2 = self.mlp3(x)
        x = F.gelu(x1 + x2)
        
        # Un-pad back to physical dimensions
        x = x[..., :-self.padding, :-self.padding]
        
        # Q-Layer (Projection)
        x = x.permute(0, 2, 3, 1)
        x = self.q(x)
        x = F.gelu(x)
        x = self.q2(x)
        
        # Output shape: (batch, nx, ny, 4)
        return x

################################################################
# 2.5 Hybrid PINN-FNO Architecture
################################################################
class PINN_MLP(nn.Module):
    def __init__(self, in_features=3, hidden_features=64, out_features=4, num_layers=4):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_features, hidden_features))
        layers.append(nn.GELU())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.GELU())
        layers.append(nn.Linear(hidden_features, out_features))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        shape = x.shape
        x_flat = x.view(-1, shape[-1])
        out_flat = self.net(x_flat)
        return out_flat.view(shape[0], shape[1], shape[2], -1)

class Hybrid_PI_FNO(nn.Module):
    def __init__(self, modes1, modes2, width):
        super().__init__()
        self.fno = FNO2d(modes1, modes2, width)
        self.pinn = PINN_MLP(in_features=3, hidden_features=64, out_features=4, num_layers=4)
        
    def forward(self, x):
        fno_pred = self.fno(x)
        pinn_pred = self.pinn(x)
        
        # Spatial Blending Mask based on y coordinate (channel 1)
        y_coord = x[..., 1:2] 
        C = 50.0 
        
        # alpha is 0 at walls (y=0 and y=0.2) and approaches 1 in the interior
        alpha = torch.tanh(C * y_coord) * torch.tanh(C * (0.2 - y_coord))
        
        # Final prediction blends FNO in the interior and PINN at the boundaries
        final_pred = alpha * fno_pred + (1.0 - alpha) * pinn_pred
        return final_pred

    def get_grid(self, shape, device):
        # Optional: Append exact normalized grid coordinates for better learning
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float).reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float).reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)

################################################################
# 3. Physics Loss (Grid Finite Differences)
################################################################
def grid_gradient(f, dx, dy):
    # f shape: (batch, nx, ny)
    # torch.gradient computes central differences in the interior and first-order at boundaries.
    grad_x, grad_y = torch.gradient(f, spacing=(dx, dy), dim=(1, 2))
    return grad_x, grad_y

def physics_loss_fno(preds, inputs, nu=2e-04, Pr=1.0, g=9.81, beta=3e-03, T_ref=300.0):
    # preds: (batch, nx, ny, 4) -> u, v, p, T
    # inputs: (batch, nx, ny, 3) -> x, y, T_wall
    
    u, v, p, T = preds[..., 0], preds[..., 1], preds[..., 2], preds[..., 3]
    x_grid, y_grid = inputs[..., 0], inputs[..., 1]
    
    # Calculate grid spacing (assuming uniform grids)
    dx = (x_grid[0, -1, 0] - x_grid[0, 0, 0]) / (x_grid.shape[1] - 1)
    dy = (y_grid[0, 0, -1] - y_grid[0, 0, 0]) / (y_grid.shape[2] - 1)
    dx = dx.item(); dy = dy.item()
    
    # First derivatives
    u_x, u_y = grid_gradient(u, dx, dy)
    v_x, v_y = grid_gradient(v, dx, dy)
    p_x, p_y = grid_gradient(p, dx, dy)
    T_x, T_y = grid_gradient(T, dx, dy)
    
    # Second derivatives
    u_xx, _ = grid_gradient(u_x, dx, dy)
    _, u_yy = grid_gradient(u_y, dx, dy)
    v_xx, _ = grid_gradient(v_x, dx, dy)
    _, v_yy = grid_gradient(v_y, dx, dy)
    T_xx, _ = grid_gradient(T_x, dx, dy)
    _, T_yy = grid_gradient(T_y, dx, dy)
    
    alpha = nu / Pr
    
    # Navier-Stokes Residuals (Note: OpenFOAM provides p_rgh which is already kinematic pressure P/rho)
    f_u = u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    f_v = u * v_x + v * v_y + p_y - nu * (v_xx + v_yy) - g * beta * (T - T_ref)
    
    # Continuity
    f_mass = u_x + v_y
    
    # Energy
    f_T = u * T_x + v * T_y - alpha * (T_xx + T_yy)
    
    # MSE of residuals
    loss_phys = torch.mean(f_u**2) + torch.mean(f_v**2) + torch.mean(f_mass**2) + torch.mean(f_T**2)
    return loss_phys

################################################################
# 4. Training Loop
################################################################
def train():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "dataset", "fno_dataset.pt")
    
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found. Run generate_data.py and extract_pinn_data.py first.")
        return
        
    print("Loading FNO Dataset...")
    dataset = torch.load(dataset_path, weights_only=False)
    
    # Strict Generalization Protocol: Isolate specific meshes for training
    train_dataset = []
    for s in dataset:
        if s['T_wall'] in [305.0, 310.0]:
            train_dataset.append(s) # Both meshes for 305 and 310
        elif s['T_wall'] == 315.0 and s['mesh'] == (50, 25):
            train_dataset.append(s) # Only coarse for 315
            
    print(f"Dataset contains {len(dataset)} total meshes.")
    print(f"Training exclusively on {len(train_dataset)} highly specific meshes to prove Generalization.")
    
    stats_path = os.path.join(script_dir, "dataset", "normalization_stats.pt")
    if os.path.exists(stats_path):
        stats = torch.load(stats_path, weights_only=False)
        mu = stats['mu'].to(device)
        sigma = stats['sigma'].to(device)
        mu_targets = mu[3:7]
        sigma_targets = sigma[3:7]
    else:
        print("Warning: Normalization stats not found. Assuming unnormalized data.")
        mu_targets = torch.zeros(4, device=device)
        sigma_targets = torch.ones(4, device=device)
    
    parser = argparse.ArgumentParser(description="Train PI-FNO Surrogate")
    parser.add_argument("--model", type=str, default="hybrid", choices=["classic", "base", "hybrid"], help="Choose architecture: classic (no bound loss), base (bound loss), hybrid (PINN bound)")
    args = parser.parse_args()
    
    # Hyperparameters
    modes = 12
    width = 32
    epochs = 10000
    learning_rate = 1e-3
    patience = 1000 # Early stopping patience
    best_loss = float('inf')
    patience_counter = 0
    
    if args.model == "hybrid":
        model = Hybrid_PI_FNO(modes, modes, width).to(device)
        print("Initialized Hybrid PINN-FNO architecture.")
    else:
        model = FNO2d(modes, modes, width).to(device)
        print(f"Initialized Base FNO architecture (Mode: {args.model}).")
        
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    # Use ReduceLROnPlateau to intelligently drop the learning rate only when learning stagnates
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=300)
    
    # We will iterate through each grid individually (batch_size=1) 
    # to naturally support arbitrary mesh sizes (resolution invariance).
    
    print("Starting PI-FNO Training...")
    for epoch in range(epochs):
        model.train()
        total_data_loss = 0.0
        total_phys_loss = 0.0
        total_bound_loss = 0.0
        
        for sample in train_dataset:
            grid_tensor = sample['grid'].unsqueeze(0).to(device) # Shape: (1, nx, ny, 7)
            
            # Input features: [x, y, T_wall]
            inputs = grid_tensor[..., 0:3]
            
            # Ground truth targets: [u, v, p, T]
            targets = grid_tensor[..., 3:7]
            
            optimizer.zero_grad()
            
            # Forward pass
            preds = model(inputs)
            
            # Data Loss (Supervised on normalized targets)
            loss_data = F.mse_loss(preds, targets)
            
            # Physics Loss (Finite differences on physical grid)
            preds_phys = preds * sigma_targets + mu_targets
            loss_phys = physics_loss_fno(preds_phys, inputs)
            
            # Explicit Boundary Loss (Forces PINN to perfectly match exact wall values)
            loss_boundary = F.mse_loss(preds[:, :, 0, :], targets[:, :, 0, :]) + \
                            F.mse_loss(preds[:, :, -1, :], targets[:, :, -1, :])
            
            # Weighted loss
            boundary_weight = 0.0 if args.model == "classic" else 10.0
            loss = loss_data + 0.1 * loss_phys + boundary_weight * loss_boundary
            
            loss.backward()
            optimizer.step()
            
            total_data_loss += loss_data.item()
            total_phys_loss += loss_phys.item()
            total_bound_loss += loss_boundary.item()
            
        # Calculate combined loss for scheduler and early stopping
        avg_data_loss = total_data_loss / len(train_dataset)
        avg_phys_loss = total_phys_loss / len(train_dataset)
        avg_bound_loss = total_bound_loss / len(train_dataset)
        
        boundary_weight = 0.0 if args.model == "classic" else 10.0
        current_combined_loss = avg_data_loss + 0.1 * avg_phys_loss + boundary_weight * avg_bound_loss
        
        scheduler.step(current_combined_loss)
        
        if current_combined_loss < best_loss - 1e-6:
            best_loss = current_combined_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\n[!] Early stopping triggered at epoch {epoch}! Model has converged.")
            break
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | Data Loss: {avg_data_loss:.4e} | Phys Loss: {avg_phys_loss:.4e} | Bound Loss: {avg_bound_loss:.4e}")

    # Save Model
    # Format: Jun-29_10-34-AM
    timestamp = datetime.datetime.now().strftime("%b-%d_%I-%M-%p")
    run_folder = os.path.join(script_dir, "Results", f"Run_{args.model}_{timestamp}")
    os.makedirs(run_folder, exist_ok=True)
    
    model_path = os.path.join(run_folder, f"PI_FNO_Model_{args.model}_{timestamp}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Training complete. Model saved to {model_path}")

if __name__ == "__main__":
    train()
