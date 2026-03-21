import sys

with open('e:/Openfoam/BTP_SIM_1/Antigravity_code/pinn.py', 'r') as f:
    code = f.read()

# 1. Update physics_loss
code = code.replace(
'''def physics_loss(model, x, y, rho, mu, cp, k):
    """
    Computes the physics loss using the 2D steady incompressible Navier-Stokes 
    and Energy equations.
    """
    x.requires_grad_(True)
    y.requires_grad_(True)
    
    u, v, p, T = model(x, y)
    
    # First derivatives
    u_x = compute_gradient(u, x)
    u_y = compute_gradient(u, y)
    v_x = compute_gradient(v, x)
    v_y = compute_gradient(v, y)
    
    # We need to output these explicitly as requested by user
    p_x = compute_gradient(p, x)
    p_y = compute_gradient(p, y)
    T_x = compute_gradient(T, x)
    T_y = compute_gradient(T, y)
    
    # Second derivatives
    u_xx = compute_gradient(u_x, x)
    u_yy = compute_gradient(u_y, y)
    v_xx = compute_gradient(v_x, x)
    v_yy = compute_gradient(v_y, y)
    T_xx = compute_gradient(T_x, x)
    T_yy = compute_gradient(T_y, y)
    
    # Scaling parameters
    L = 1.0
    U = 1.0
    delta_T = 50.0''',
'''def physics_loss(model, x, y, rho, mu, cp, k, scales):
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
    delta_T = scales['T_max'] - scales['T_min'] if (scales['T_max'] - scales['T_min']) > 0 else 50.0''')


# 2. Update load_openfoam_data
code = code.replace(
'''        # Extract columns matching OpenFOAM export
        x_raw = torch.tensor(df['x'].values, dtype=torch.float32).unsqueeze(1)
        y_raw = torch.tensor(df['y'].values, dtype=torch.float32).unsqueeze(1)
        
        # Min-Max mapping to [-1, 1] for spatial inputs
        x = 2.0 * (x_raw - x_raw.min()) / (x_raw.max() - x_raw.min()) - 1.0
        y = 2.0 * (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min()) - 1.0
        u = torch.tensor(df['U_x'].values, dtype=torch.float32).unsqueeze(1) # Note U_x
        v = torch.tensor(df['U_y'].values, dtype=torch.float32).unsqueeze(1) # Note U_y
        p = torch.tensor(df['p_rgh'].values, dtype=torch.float32).unsqueeze(1) # Note p_rgh
        T = torch.tensor(df['T'].values, dtype=torch.float32).unsqueeze(1)
        
        # Maximum Absolute Scaling for Velocities and Pressure
        if u.abs().max() > 0: u = u / u.abs().max()
        if v.abs().max() > 0: v = v / v.abs().max()
        if p.abs().max() > 0: p = p / p.abs().max()
        
        # Min-Max Scaling for Temperature
        if T.max() - T.min() > 0:
            T = (T - T.min()) / (T.max() - T.min())
        
        return x, y, u, v, p, T
    except Exception as e:
        print(f"Could not load data from {filepath}. Returning None.")
        print(e)
        return None, None, None, None, None, None''',
'''        # Extract columns matching OpenFOAM export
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
        return None, None, None, None, None, None, None''')


# 3. Update generate_synthetic_data
code = code.replace(
'''    # Synthetic parabolic profile (Poiseuille assuming fully developed)
    u = torch.as_tensor(u_inlet * (1.0 - (y / (width/2.0) - 1.0)**2), dtype=torch.float32)
    v = torch.zeros_like(x)
    p = torch.as_tensor(1000.0 - 100.0 * x, dtype=torch.float32) # Linear pressure drop
    T = torch.as_tensor(300.0 + 50.0 * x, dtype=torch.float32)   # Synthetic temperature profile
    
    return x, y, u, v, p, T''',
'''    # Synthetic parabolic profile (Poiseuille assuming fully developed)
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
    
    return x, y, u, v, p, T, scales''')

# 4. Update train assignments
code = code.replace(
'''    # Load CFD Training Data
    x_data = y_data = u_data = v_data = p_data = T_data = None
    if args.data:
        x_data, y_data, u_data, v_data, p_data, T_data = load_openfoam_data(args.data)
        
    if x_data is None or y_data is None or u_data is None or v_data is None or p_data is None or T_data is None:
        if args.data:
            print("Failed to load CFD data. Falling back to synthetic data points...")
        else:
            print("No CFD data provided. Generating synthetic data points...")
        x_data, y_data, u_data, v_data, p_data, T_data = generate_synthetic_data(
            num_points=1000, length=args.dim_x, width=args.dim_y, u_inlet=args.u_inlet
        )''',
'''    # Load CFD Training Data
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
        )''')


# 5. Fix x_colloc / boundary domains and data_loss
code = code.replace(
'''    # Setup domain collocation points for physics loss evaluating
    num_colloc = 5000
    x_colloc = (torch.rand(num_colloc, 1) * args.dim_x).to(device)
    y_colloc = (torch.rand(num_colloc, 1) * args.dim_y).to(device)

    # Setup boundary points
    num_bc = 1000
    # Inlet (x=0)
    x_inlet = torch.zeros((num_bc, 1), requires_grad=True, device=device)
    y_inlet = (torch.rand(num_bc, 1) * args.dim_y).to(device)
    
    # Outlet (x=Lx)
    x_outlet = (torch.ones((num_bc, 1)) * args.dim_x).requires_grad_(True).to(device)
    y_outlet = (torch.rand(num_bc, 1) * args.dim_y).to(device)
    
    # Walls (y=0 and y=Ly)
    x_walls_top = (torch.rand(num_bc, 1) * args.dim_x).to(device)
    y_walls_top = (torch.ones((num_bc, 1)) * args.dim_y).requires_grad_(True).to(device)
    x_walls_bot = (torch.rand(num_bc, 1) * args.dim_x).to(device)
    y_walls_bot = torch.zeros((num_bc, 1), requires_grad=True, device=device)''',
'''    # Setup domain collocation points for physics loss evaluating
    num_colloc = 5000
    x_colloc = (torch.rand(num_colloc, 1) * 2.0 - 1.0).to(device)
    y_colloc = (torch.rand(num_colloc, 1) * 2.0 - 1.0).to(device)

    # Setup boundary points on the [-1, 1] domain
    num_bc = 1000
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
    y_walls_bot = (torch.ones((num_bc, 1)) * -1.0).requires_grad_(True).to(device)''')

code = code.replace(
'''        # 1. Physics Loss on collocation points
        loss_physics, T_x, T_y, p_x, p_y = physics_loss(model, x_colloc, y_colloc, rho, mu, cp, k)
        
        # 2. Data Loss on OpenFOAM / CFD nodes
        u_pred, v_pred, p_pred, T_pred = model(x_data, y_data)
        
        loss_data = nn.MSELoss()(u_pred, u_data) + \\
                    nn.MSELoss()(v_pred, v_data) + \\
                    nn.MSELoss()(p_pred / 10.0, p_data / 10.0) + \\
                    nn.MSELoss()((T_pred - 300.0) / 50.0, (T_data - 300.0) / 50.0)''',
'''        # 1. Physics Loss on collocation points
        loss_physics, T_x, T_y, p_x, p_y = physics_loss(model, x_colloc, y_colloc, rho, mu, cp, k, scales)
        
        # 2. Data Loss on OpenFOAM / CFD nodes
        u_pred, v_pred, p_pred, T_pred = model(x_data, y_data)
        
        # Since u_data, p_data, T_data are already properly normalized into [0, 1] or [-1, 1],
        # we compute MSE directly.
        loss_data = nn.MSELoss()(u_pred, u_data) + \\
                    nn.MSELoss()(v_pred, v_data) + \\
                    nn.MSELoss()(p_pred, p_data) + \\
                    nn.MSELoss()(T_pred, T_data)''')

code = code.replace(
'''        loss_bc += mse_bc(u_in, torch.ones_like(u_in)) + \\
                   mse_bc(v_in, torch.zeros_like(v_in)) + \\
                   mse_bc(p_in_x, torch.zeros_like(p_in_x)) + \\
                   mse_bc((T_in - 300.0)/50.0, torch.zeros_like(T_in))''',
'''        loss_bc += mse_bc(u_in, torch.ones_like(u_in)) + \\
                   mse_bc(v_in, torch.zeros_like(v_in)) + \\
                   mse_bc(p_in_x, torch.zeros_like(p_in_x)) + \\
                   mse_bc(T_in, torch.zeros_like(T_in))''')

code = code.replace(
'''        loss_bc += mse_bc(u_out_x, torch.zeros_like(u_out_x)) + \\
                   mse_bc(v_out_x, torch.zeros_like(v_out_x)) + \\
                   mse_bc(p_out / 10.0, torch.zeros_like(p_out)) + \\
                   mse_bc(T_out_x, torch.zeros_like(T_out_x))''',
'''        # p_out is 0. If P_max scaled, 0/P_max is 0.
        loss_bc += mse_bc(u_out_x, torch.zeros_like(u_out_x)) + \\
                   mse_bc(v_out_x, torch.zeros_like(v_out_x)) + \\
                   mse_bc(p_out, torch.zeros_like(p_out)) + \\
                   mse_bc(T_out_x, torch.zeros_like(T_out_x))''')

code = code.replace(
'''        loss_bc += mse_bc(u_wt, torch.zeros_like(u_wt)) + \\
                   mse_bc(v_wt, torch.zeros_like(v_wt)) + \\
                   mse_bc(p_wt_y, torch.zeros_like(p_wt_y)) + \\
                   mse_bc((T_wt - 350.0)/50.0, torch.zeros_like(T_wt))''',
'''        # T = 350K. If T_max is 350 and T_min is 300, then T_norm is 1.0. 
        # If dataset varies, it's (350 - T_min) / (T_max - T_min)
        T_wt_target = (350.0 - scales['T_min']) / (scales['T_max'] - scales['T_min'])
        loss_bc += mse_bc(u_wt, torch.zeros_like(u_wt)) + \\
                   mse_bc(v_wt, torch.zeros_like(v_wt)) + \\
                   mse_bc(p_wt_y, torch.zeros_like(p_wt_y)) + \\
                   mse_bc(T_wt, torch.ones_like(T_wt) * T_wt_target)''')

code = code.replace(
'''        loss_bc += mse_bc(u_wb, torch.zeros_like(u_wb)) + \\
                   mse_bc(v_wb, torch.zeros_like(v_wb)) + \\
                   mse_bc(p_wb_y, torch.zeros_like(p_wb_y)) + \\
                   mse_bc((T_wb - 350.0)/50.0, torch.zeros_like(T_wb))''',
'''        T_wb_target = (350.0 - scales['T_min']) / (scales['T_max'] - scales['T_min'])
        loss_bc += mse_bc(u_wb, torch.zeros_like(u_wb)) + \\
                   mse_bc(v_wb, torch.zeros_like(v_wb)) + \\
                   mse_bc(p_wb_y, torch.zeros_like(p_wb_y)) + \\
                   mse_bc(T_wb, torch.ones_like(T_wb) * T_wb_target)''')

with open('e:/Openfoam/BTP_SIM_1/Antigravity_code/pinn.py', 'w') as f:
    f.write(code)
