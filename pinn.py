import torch # type: ignore
import torch.nn as nn # type: ignore
import numpy as np # type: ignore
import pandas as pd # type: ignore
import argparse
import matplotlib.pyplot as plt
import os
import datetime

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

script_dir = os.path.dirname(os.path.abspath(__file__))
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(script_dir, "Results", "PINN_CFD", f"run_{timestamp}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

class PINN_2D(nn.Module):
    def __init__(self, layers):
        super(PINN_2D, self).__init__()
        
        self.activation = nn.Tanh()
        self.loss_function = nn.MSELoss(reduction='mean')
        
        # Build neural network
        self.linears = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.linears.append(nn.Linear(layers[i], layers[i+1]))
            
        # Initialize weights
        for idx in range(len(self.linears)):
            nn.init.xavier_normal_(self.linears[idx].weight)
            nn.init.zeros_(self.linears[idx].bias)

    def forward(self, x, y):
        # Input features: (x, y) coordinates
        # Output: (u, v, p, T)
        inputs = torch.cat([x, y], dim=1)
        a = inputs
        
        for i in range(len(self.linears) - 1):
            a = self.activation(self.linears[i](a))
            
        outputs = self.linears[-1](a)
        
        # u, v: velocities (m/s)
        # p: pressure (Pa)
        # T: temperature (K)
        # Apply physical scaling to NN outputs so network learns in O(1) space
        u = outputs[:, 0:1] #* 1.0 # Characteristic velocity is 1 m/s
        v = outputs[:, 1:2] #* 0.1 # V velocity is very small
        p = outputs[:, 2:3] #* 10.0 # Pressure varies up to ~4 Pa
        T = outputs[:, 3:4] #* 50.0 + 300.0 # T naturally ranges 300K to 350K
        
        return u, v, p, T

def compute_gradient(output, input_var):
    """Computes the gradient of 'output' with respect to 'input_var'."""
    grad = torch.autograd.grad(
        outputs=output,
        inputs=input_var,
        grad_outputs=torch.ones_like(output).to(device),
        create_graph=True,
        retain_graph=True
    )[0]
    return grad

def physics_loss(model, x, y, rho, mu, cp, k, scales):
    """
    Computes the physics loss using the 2D steady incompressible Navier-Stokes 
    and Energy equations.
    """
    x.requires_grad_(True)
    y.requires_grad_(True)
    
    u_norm, v_norm, p_norm, T_norm = model(x, y)
    
    # Scale variables back to physical for equations
    u = u_norm * scales['u_max']
    v = v_norm * scales['v_max']
    p = p_norm * scales['p_max']
    T = T_norm * (scales['T_max'] - scales['T_min']) + scales['T_min']
    
    # Coordinate transformation factors: d/dx_phys = d/dx_norm * dx_factor
    dx_factor = 2.0 / (scales['x_max'] - scales['x_min'])
    dy_factor = 2.0 / (scales['y_max'] - scales['y_min'])
    
    # First derivatives
    u_x = compute_gradient(u, x) * dx_factor
    u_y = compute_gradient(u, y) * dy_factor
    v_x = compute_gradient(v, x) * dx_factor
    v_y = compute_gradient(v, y) * dy_factor
    
    # We need to output these explicitly as requested by user
    p_x = compute_gradient(p, x) * dx_factor
    p_y = compute_gradient(p, y) * dy_factor
    T_x = compute_gradient(T, x) * dx_factor
    T_y = compute_gradient(T, y) * dy_factor
    
    # Second derivatives
    u_xx = compute_gradient(u_x, x) * dx_factor
    u_yy = compute_gradient(u_y, y) * dy_factor
    v_xx = compute_gradient(v_x, x) * dx_factor
    v_yy = compute_gradient(v_y, y) * dy_factor
    T_xx = compute_gradient(T_x, x) * dx_factor
    T_yy = compute_gradient(T_y, y) * dy_factor
    
    # Scaling parameters (for Navier Stokes reference values)
    L = scales['x_max'] - scales['x_min']
    U = scales['u_max']
    delta_T = scales['T_max'] - scales['T_min'] if (scales['T_max'] - scales['T_min']) > 0 else 50.0
    beta = 0.003
    T_ref = 300.0
    
    # Mass conservation (Continuity equation: du/dx + dv/dy = 0)
    e1 = (u_x + v_y) / (U / L)
    
    # x-momentum (Navier-Stokes)
    # Use buoyancy-aware scale: in buoyancy-dominated flows (Ri>>1), the buoyancy force
    # far exceeds inertial forces. Using max() prevents buoyancy from having O(100) residuals.
    buoy_force_scale = rho * 9.81 * beta * delta_T  # Characteristic buoyancy force
    mom_scale = max(rho * U**2 / L, buoy_force_scale)
    e2 = (rho * (u * u_x + v * u_y) + rho * p_x - mu * (u_xx + u_yy)) / mom_scale
    
    # y-momentum (Navier-Stokes with Boussinesq Buoyancy)
    
    # Buoyancy force acting upwards due to hot fluid: + rho * 9.81 * beta * (T - T_ref)
    # Moving it to the left side of the zero-residual equation (LHS - RHS = 0) becomes negative
    buoyancy_y = - rho * 9.81 * beta * (T - T_ref)
    
    e3 = (rho * (u * v_x + v * v_y) + rho * p_y - mu * (v_xx + v_yy) + buoyancy_y) / mom_scale
    # Energy Equation
    energy_scale = rho * cp * U * delta_T / L
    e4 = (rho * cp * (u * T_x + v * T_y) - k * (T_xx + T_yy)) / energy_scale
    
    mse = nn.MSELoss()
    zero_tensor = torch.zeros_like(e1).to(device)
    
    loss_p = mse(e1, zero_tensor) + mse(e2, zero_tensor) + \
             mse(e3, zero_tensor) + mse(e4, zero_tensor)
             
    # Return loss and gradients explicitly
    return loss_p, T_x, T_y, p_x, p_y

def load_openfoam_data(filepath='pinn_training_data.csv'):
    """
    Loads CFD data. Expected CSV format from OpenFOAM sampling:
    x, y, T, p_rgh, U_x, U_y
    """
    if not os.path.exists(filepath):
        parent_filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', filepath)
        if os.path.exists(parent_filepath):
            filepath = parent_filepath
            
    try:
        df = pd.read_csv(filepath)
        if 'Iteration' in df.columns:
            final_iter = df['Iteration'].max()
            df = df[df['Iteration'] == final_iter]
            print(f"Extracted {len(df)} points from final Iteration {final_iter}")
        else:
            print(f"Loaded {len(df)} points from {filepath}")
        
        # Extract columns matching OpenFOAM export
        x_raw = torch.tensor(df['x'].values, dtype=torch.float32).unsqueeze(1)
        y_raw = torch.tensor(df['y'].values, dtype=torch.float32).unsqueeze(1)
        u_raw = torch.tensor(df['U_x'].values, dtype=torch.float32).unsqueeze(1) # Note U_x
        v_raw = torch.tensor(df['U_y'].values, dtype=torch.float32).unsqueeze(1) # Note U_y
        p_raw = torch.tensor(df['p_rgh'].values, dtype=torch.float32).unsqueeze(1) # Note p_rgh
        T_raw = torch.tensor(df['T'].values, dtype=torch.float32).unsqueeze(1)
        
        scales = {
            'x_min': x_raw.min().item(), 'x_max': x_raw.max().item(),
            'y_min': y_raw.min().item(), 'y_max': y_raw.max().item(),
            'u_max': u_raw.abs().max().item() if u_raw.abs().max() > 0 else 1.0,
            'v_max': v_raw.abs().max().item() if v_raw.abs().max() > 0 else 1.0,
            'p_max': p_raw.abs().max().item() if p_raw.abs().max() > 0 else 1.0,
            'T_min': T_raw.min().item(), 'T_max': T_raw.max().item() if T_raw.max() > T_raw.min() else T_raw.min().item() + 1.0
        }
        
        # Min-Max mapping to [-1, 1] for spatial inputs
        x = 2.0 * (x_raw - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
        y = 2.0 * (y_raw - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
        
        # Maximum Absolute Scaling for Velocities and Pressure
        u = u_raw / scales['u_max']
        v = v_raw / scales['v_max']
        p = p_raw / scales['p_max']
        
        # Min-Max Scaling for Temperature
        T = (T_raw - scales['T_min']) / (scales['T_max'] - scales['T_min'])
        
        return x, y, u, v, p, T, scales
    except Exception as e:
        print(f"Could not load data from {filepath}. Returning None.")
        print(e)
        return None, None, None, None, None, None, None

def generate_synthetic_data(num_points=1000, length=1.0, width=0.1, u_inlet=0.5):
    """
    Generates synthetic OpenFOAM CFD data for testing the algorithm 
    if actual CFD data isn't provided.
    """
    x = torch.rand(num_points, 1) * length
    y = torch.rand(num_points, 1) * width
    
    # Synthetic parabolic profile (Poiseuille assuming fully developed)
    u = torch.as_tensor(u_inlet * (1.0 - (y / (width/2.0) - 1.0)**2), dtype=torch.float32)
    v = torch.zeros_like(x)
    p = torch.as_tensor(1000.0 - 100.0 * x, dtype=torch.float32) # Linear pressure drop
    T = torch.as_tensor(300.0 + 50.0 * x, dtype=torch.float32)   # Synthetic temperature profile
    
    scales = {
        'x_min': 0.0, 'x_max': length,
        'y_min': 0.0, 'y_max': width,
        'u_max': u.abs().max().item() if u.abs().max() > 0 else 1.0,
        'v_max': 1.0,
        'p_max': p.abs().max().item() if p.abs().max() > 0 else 1.0,
        'T_min': T.min().item(), 'T_max': T.max().item() if T.max() > T.min() else T.min().item() + 1.0
    }
    
    x = 2.0 * (x - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
    y = 2.0 * (y - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
    u = u / scales['u_max']
    p = p / scales['p_max']
    T = (T - scales['T_min']) / (scales['T_max'] - scales['T_min'])
    
    return x, y, u, v, p, T, scales

def train(args):
    # Physics parameters (Water around room temp example)
    rho = 1000.0   # kg/m^3
    # Log-parameterization: mu = exp(log_mu) guarantees positivity with smooth gradients
    # Initialize: exp(-6.9078) ≈ 0.001 Pa·s (true value is 0.01, i.e. log(0.01) = -4.605)
    log_mu = torch.nn.Parameter(torch.tensor([np.log(0.001)], dtype=torch.float32, device=device))
    cp = 4184.0    # J/(kg.K)
    k = 0.6        # W/(m.K)
    
    # Model architecture: Input (x,y) -> Hidden layers -> Output (u,v,p,T)
    layers = [2, 256, 256, 256, 256, 4]
    model = PINN_2D(layers).to(device)
    optimizer = torch.optim.Adam([
        {'params': model.parameters(), 'lr': 5e-3},
        {'params': [log_mu], 'lr': 0.04}  # Compensates for 3000-epoch warm-up decay
    ])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
    
    # Load CFD Training Data
    x_data = y_data = u_data = v_data = p_data = T_data = scales = None
    if args.data:
        x_data, y_data, u_data, v_data, p_data, T_data, scales = load_openfoam_data(args.data)
        
    if x_data is None or y_data is None or u_data is None or v_data is None or p_data is None or T_data is None:
        if args.data:
            print("Failed to load CFD data. Falling back to synthetic data points...")
        else:
            print("No CFD data provided. Generating synthetic data points...")
        x_data, y_data, u_data, v_data, p_data, T_data, scales = generate_synthetic_data(
            num_points=1000, length=args.dim_x, width=args.dim_y, u_inlet=args.u_inlet
        )
        
    assert x_data is not None and y_data is not None and u_data is not None
    assert v_data is not None and p_data is not None and T_data is not None
        
    x_data = x_data.to(device)
    y_data = y_data.to(device)
    u_data = u_data.to(device)
    v_data = v_data.to(device)
    p_data = p_data.to(device)
    T_data = T_data.to(device)

    # Setup domain collocation points for physics loss evaluating
    num_colloc = 15000
    x_colloc = (torch.rand(num_colloc, 1) * 2.0 - 1.0).to(device)
    # Uniform sampling misses the razor-thin friction boundary layers.
    # We use a fractional exponent to heavily crowd the collocation points against the walls (y=1 and y=-1).
    y_uni = torch.rand(num_colloc, 1) * 2.0 - 1.0
    y_colloc = (torch.sign(y_uni) * torch.abs(y_uni)**(1.0/3.0)).to(device)

    # Setup boundary points on the [-1, 1] domain
    num_bc = 2000
    # Inlet (x=-1)
    x_inlet = (torch.ones((num_bc, 1)) * -1.0).requires_grad_(True).to(device)
    y_inlet = (torch.rand(num_bc, 1) * 2.0 - 1.0).to(device)
    
    # Outlet (x=1)
    x_outlet = (torch.ones((num_bc, 1)) * 1.0).requires_grad_(True).to(device)
    y_outlet = (torch.rand(num_bc, 1) * 2.0 - 1.0).to(device)
    
    # Walls (y=1 and y=-1)
    x_walls_top = (torch.rand(num_bc, 1) * 2.0 - 1.0).to(device)
    y_walls_top = (torch.ones((num_bc, 1)) * 1.0).requires_grad_(True).to(device)
    x_walls_bot = (torch.rand(num_bc, 1) * 2.0 - 1.0).to(device)
    y_walls_bot = (torch.ones((num_bc, 1)) * -1.0).requires_grad_(True).to(device)

    epochs = args.epochs
    patience = args.patience
    min_delta = args.min_delta
    
    # Track losses for plotting
    history_total = []
    history_phys = []
    history_data = []

    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Warm-up: freeze log_mu for first 3000 epochs so network learns the field first.
        # Only then start discovering viscosity from the well-converged velocity field.
        warmup_epochs = 3000
        if epoch < warmup_epochs:
            log_mu.requires_grad_(False)
        elif epoch == warmup_epochs:
            log_mu.requires_grad_(True)
            print(f"\n--- Warm-up complete. Enabling viscosity discovery (current mu={torch.exp(log_mu).item():.6f}) ---\n")
        
        # 1. Physics Loss on collocation points
        # mu = exp(log_mu) ensures strictly positive viscosity with smooth gradients
        mu = torch.exp(log_mu)
        loss_physics, T_x, T_y, p_x, p_y = physics_loss(model, x_colloc, y_colloc, rho, mu, cp, k, scales)
        
        # 2. Data Loss on OpenFOAM / CFD nodes
        u_pred, v_pred, p_pred, T_pred = model(x_data, y_data)
        
        # Since u_data, p_data, T_data are already properly normalized into [0, 1] or [-1, 1],
        # we compute MSE directly.
        loss_data = nn.MSELoss()(u_pred, u_data) + \
                    nn.MSELoss()(v_pred, v_data) + \
                    nn.MSELoss()(p_pred, p_data) + \
                    nn.MSELoss()(T_pred, T_data)
                    
        # Total Loss
        # 3. Boundary Loss
        mse_bc = nn.MSELoss()
        loss_bc = 0.0
        
        # Inlet: u=1, v=0, dp/dx=0, T=300
        u_in, v_in, p_in, T_in = model(x_inlet, y_inlet)
        p_in_x = compute_gradient(p_in, x_inlet)
        # u_inlet must be correctly scaled relative to the domain's absolute maximum velocity
        u_inlet_target = args.u_inlet / scales['u_max']
        loss_bc += mse_bc(u_in, torch.ones_like(u_in) * u_inlet_target) + \
                   mse_bc(v_in, torch.zeros_like(v_in)) + \
                   mse_bc(p_in_x, torch.zeros_like(p_in_x)) + \
                   mse_bc(T_in, torch.zeros_like(T_in))
                   
        # Outlet: du/dx=0, dv/dx=0, p=0, dT/dx=0
        u_out, v_out, p_out, T_out = model(x_outlet, y_outlet)
        u_out_x = compute_gradient(u_out, x_outlet)
        v_out_x = compute_gradient(v_out, x_outlet)
        T_out_x = compute_gradient(T_out, x_outlet)
        # p_out is 0. If P_max scaled, 0/P_max is 0.
        loss_bc += mse_bc(u_out_x, torch.zeros_like(u_out_x)) + \
                   mse_bc(v_out_x, torch.zeros_like(v_out_x)) + \
                   mse_bc(p_out, torch.zeros_like(p_out)) + \
                   mse_bc(T_out_x, torch.zeros_like(T_out_x))
                   
        # Walls: u=0, v=0, dp/dy=0, T=350
        # Wait, OpenFOAM setup has top/bottom boundary conditions that might be different
        # In our earlier openfoam 0 files, T for topAndBottom was set to 600K or 350K. 
        # Using 350K as in the python script.
        # Top Wall
        u_wt, v_wt, p_wt, T_wt = model(x_walls_top, y_walls_top)
        p_wt_y = compute_gradient(p_wt, y_walls_top)
        # T = 302K based on updated CFD settings
        T_wt_target = (302.0 - scales['T_min']) / (scales['T_max'] - scales['T_min'])
        loss_bc += mse_bc(u_wt, torch.zeros_like(u_wt)) + \
                   mse_bc(v_wt, torch.zeros_like(v_wt)) + \
                   mse_bc(p_wt_y, torch.zeros_like(p_wt_y)) + \
                   mse_bc(T_wt, torch.ones_like(T_wt) * T_wt_target)
                   
        # Bottom Wall
        u_wb, v_wb, p_wb, T_wb = model(x_walls_bot, y_walls_bot)
        p_wb_y = compute_gradient(p_wb, y_walls_bot)
        T_wb_target = (302.0 - scales['T_min']) / (scales['T_max'] - scales['T_min'])
        loss_bc += mse_bc(u_wb, torch.zeros_like(u_wb)) + \
                   mse_bc(v_wb, torch.zeros_like(v_wb)) + \
                   mse_bc(p_wb_y, torch.zeros_like(p_wb_y)) + \
                   mse_bc(T_wb, torch.ones_like(T_wb) * T_wb_target)

        loss = loss_physics + args.lambda_data * loss_data + args.lambda_bc * loss_bc
        
        loss.backward()
        
        # Clip gradients to prevent massive jumps in the loss landscape
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        optimizer.step()
        scheduler.step()
        
        # Save history for plotting
        history_total.append(loss.item())
        history_phys.append(loss_physics.item())
        history_data.append(loss_data.item())
        
        if epoch % 100 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | LR: {current_lr:.2e} | Loss: {loss.item():.4e} | Discovered mu: {torch.exp(log_mu).item():.6f}")

        #Early stopping check (Relative tolerance)
        if loss.item() < best_loss * (1.0 - min_delta):
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\nConvergence reached! Early stopping triggered at epoch {epoch}.")
            print(f"Loss hasn't improved by more than {min_delta*100}% for {patience} consecutive epochs.")
            break

    print("Training finished!")
    
    # ------------------ PLOTTING RESULTS ---------------------
    print(f"Generating training loss plots in {OUTPUT_DIR}...")
    plt.figure(figsize=(10, 6))
    plt.semilogy(history_total, label='Total Loss', alpha=0.9)
    plt.semilogy(history_phys, label='Physics Loss', alpha=0.7)
    plt.semilogy(history_data, label='Data Loss', alpha=0.7)
    plt.title('PINN Training Convergence')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Log Scale)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--')
    plt.savefig(os.path.join(OUTPUT_DIR, 'loss_curve.png'), dpi=300)
    plt.close()
    
    # Evaluate over a grid to generate field plots
    print(f"Generating state field plots in {OUTPUT_DIR}...")
    nx, ny = 100, 50
    x_grid = np.linspace(0, args.dim_x, nx)
    y_grid = np.linspace(0, args.dim_y, ny)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    
    x_norm = 2.0 * (x_flat - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
    y_norm = 2.0 * (y_flat - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
    
    with torch.no_grad():
        u_pred_n, v_pred_n, p_pred_n, T_pred_n = model(x_norm, y_norm)
        
    u_phys = u_pred_n * scales['u_max']
    v_phys = v_pred_n * scales['v_max']
    p_phys = p_pred_n * scales['p_max']
    T_phys = T_pred_n * (scales['T_max'] - scales['T_min']) + scales['T_min']
        
    U_grid = u_phys.cpu().numpy().reshape(ny, nx)
    V_grid = v_phys.cpu().numpy().reshape(ny, nx)
    P_grid = p_phys.cpu().numpy().reshape(ny, nx)
    T_grid = T_phys.cpu().numpy().reshape(ny, nx)
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    
    # Velocity Magnitude plot
    U_mag = np.sqrt(U_grid**2 + V_grid**2)
    c1 = axs[0, 0].contourf(X, Y, U_mag, levels=50, cmap='jet')
    fig.colorbar(c1, ax=axs[0, 0])
    axs[0, 0].set_title('Velocity Magnitude (m/s)')
    axs[0, 0].set_aspect('equal')
    
    # Temperature plot — use fixed levels to avoid auto-scaling micro-Kelvin noise
    T_levels = np.linspace(T_grid.min() - 1.0, T_grid.max() + 1.0, 50)
    c2 = axs[0, 1].contourf(X, Y, T_grid, levels=T_levels, cmap='hot')
    fig.colorbar(c2, ax=axs[0, 1])
    axs[0, 1].set_title('Temperature (K)')
    axs[0, 1].set_aspect('equal')
    
    # Pressure plot
    c3 = axs[1, 0].contourf(X, Y, P_grid, levels=50, cmap='viridis')
    fig.colorbar(c3, ax=axs[1, 0])
    axs[1, 0].set_title('Pressure (Pa)')
    axs[1, 0].set_aspect('equal')
    
    # U velocity profile
    c4 = axs[1, 1].contourf(X, Y, U_grid, levels=50, cmap='coolwarm')
    fig.colorbar(c4, ax=axs[1, 1])
    axs[1, 1].set_title('X-Velocity (m/s)')
    axs[1, 1].set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pinn_predictions.png'), dpi=300)
    plt.close()
    
    # ------------------ 1D VELOCITY PROFILE ---------------------
    print(f"Generating 1D velocity profile plot in {OUTPUT_DIR}...")
    
    # Generate exactly 101 points from y=0 to y=0.5 at x=0.5
    y_test_1d = torch.linspace(0, args.dim_y, 101, dtype=torch.float32).unsqueeze(1).to(device)
    x_test_1d = torch.ones_like(y_test_1d) * (args.dim_x / 2.0)
    
    y_norm_1d = 2.0 * (y_test_1d - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
    x_norm_1d = 2.0 * (x_test_1d - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
    
    with torch.no_grad():
        u_pred_1d_n, _, _, _ = model(x_norm_1d, y_norm_1d)
        
    u_pred_1d_phys = u_pred_1d_n * scales['u_max']
        
    y_slice = y_test_1d.cpu().numpy().flatten()
    u_slice = u_pred_1d_phys.cpu().numpy().flatten()
    
    plt.figure(figsize=(8, 6))
    plt.plot(y_slice, u_slice, 'b-', linewidth=2, label='PINN Predicted')
    
    # Overlay OpenFOAM data
    filepath = args.data
    if not os.path.exists(filepath):
        parent_filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', filepath)
        if os.path.exists(parent_filepath):
            filepath = parent_filepath
            
    try:
        df = pd.read_csv(filepath)
        if 'Iteration' in df.columns:
            df = df[df['Iteration'] == df['Iteration'].max()]
        mid_x = args.dim_x / 2.0
        tol = 0.01
        df_mid = df[(df['x'] > mid_x - tol) & (df['x'] < mid_x + tol)].sort_values('y')
        if not df_mid.empty:
            plt.plot(df_mid['y'].values, df_mid['U_x'].values, 'ro', markersize=4, label='OpenFOAM Data')
    except Exception as e:
        pass
        
    plt.title(f'Velocity Profile (U_x) at x = {args.dim_x / 2.0:.2f}')
    plt.ylabel('Velocity U_x (m/s)')
    plt.xlabel('Y-Position (m)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, '1d_velocity_profile.png'), dpi=300)
    plt.close()
    
    print("Plots saved successfully.")

    
    # Model evaluation and computing required outputs
    print("\n--- Model Output Demonstration ---")
    x_test = torch.tensor([[args.dim_x / 2]], dtype=torch.float32).to(device)
    y_test = torch.tensor([[args.dim_y / 2]], dtype=torch.float32).to(device)
    
    x_norm = 2.0 * (x_test - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
    y_norm = 2.0 * (y_test - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
    
    x_norm.requires_grad_(True)
    y_norm.requires_grad_(True)
    
    u_out_n, v_out_n, p_out_n, T_out_n = model(x_norm, y_norm)
    
    u_out = u_out_n * scales['u_max']
    v_out = v_out_n * scales['v_max']
    p_out = p_out_n * scales['p_max']
    T_out = T_out_n * (scales['T_max'] - scales['T_min']) + scales['T_min']
    
    # Calculate requested gradients on the test point (with chain rule mapping to physical)
    dx_factor = 2.0 / (scales['x_max'] - scales['x_min'])
    dy_factor = 2.0 / (scales['y_max'] - scales['y_min'])
    
    grad_T_x = compute_gradient(T_out, x_norm) * dx_factor
    grad_T_y = compute_gradient(T_out, y_norm) * dy_factor
    grad_p_x = compute_gradient(p_out, x_norm) * dx_factor
    grad_p_y = compute_gradient(p_out, y_norm) * dy_factor
    
    print(f"Test Coordinates: x = {x_test.item():.4f}, y = {y_test.item():.4f}")
    print(f"Outputs: u = {u_out.item():.4f}, v = {v_out.item():.4f}, p = {p_out.item():.4f}, T = {T_out.item():.4f}")
    print(f"Temperature Gradients: dT/dx = {grad_T_x.item():.4e}, dT/dy = {grad_T_y.item():.4e}")
    print(f"Pressure Gradients: dp/dx = {grad_p_x.item():.4e}, dp/dy = {grad_p_y.item():.4e}")
    print(f"Final Discovered Viscosity (mu): {torch.exp(log_mu).item():.6f}")
    
    # ── Inference speed benchmark ──────────────────────────────────────
    print("\n--- Inference Speed Benchmark ---")
    import time
    model.eval()
    n_queries = 1000
    # Warm-up (ensures CUDA kernels are loaded)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_norm, y_norm)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_queries):
            _ = model(x_norm, y_norm)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    
    mean_ms = (t1 - t0) / n_queries * 1000.0
    print(f"Single-point inference: {mean_ms:.4f} ms  (mean over {n_queries} queries)")
    print(f"Throughput: {n_queries / (t1 - t0):.0f} queries/sec")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='2D Laminar Flow PINN with OpenFOAM data')
    parser.add_argument('--dim_x', type=float, default=1.0, help='Domain length in x-direction')
    parser.add_argument('--dim_y', type=float, default=0.2, help='Domain width in y-direction') # Reverted to correct 0.2 height
    parser.add_argument('--u_inlet', type=float, default=0.02, help='Inlet velocity in x-direction') # Updated to 0.02 based on 0.orig/U
    parser.add_argument('--data', type=str, default='pinn_training_data_last_iteration.csv', help='Path to OpenFOAM CSV data (x, y, u, v, p, T)') # Set default to match extraction script output
    parser.add_argument('--epochs', type=int, default=10000, help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=500, help='Number of epochs to wait for improvement before early stopping')
    parser.add_argument('--min_delta', type=float, default=0.005, help='Minimum relative change in loss to qualify as an improvement for early stopping (e.g. 0.01 for 1 percent)')
    parser.add_argument('--lambda_data', type=float, default=100.0, help='Weight for the data-driven loss')
    parser.add_argument('--lambda_bc', type=float, default=100.0, help='Weight for the boundary condition loss')
    
    args = parser.parse_args()
    
    # Execute extract_pinn_data.py first
    print("--- Running Data Extraction ---")
    import subprocess
    import sys
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    extract_script = os.path.join(script_dir, 'extract_pinn_data.py')
    
    if os.path.exists(extract_script):
        try:
            subprocess.run([sys.executable, extract_script], cwd=script_dir, check=True)
            print("Data extraction completed successfully.\n")
        except subprocess.CalledProcessError as e:
            print(f"Error during data extraction: {e}\n")
    else:
        print(f"Extraction script not found at {extract_script}\n")
        
    train(args)
