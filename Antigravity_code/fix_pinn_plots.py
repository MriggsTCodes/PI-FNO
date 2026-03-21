import sys

with open('e:/Openfoam/BTP_SIM_1/Antigravity_code/pinn.py', 'r') as f:
    code = f.read()

# 1. Update the top contour plotting
code = code.replace(
'''    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    
    with torch.no_grad():
        u_pred, v_pred, p_pred, T_pred = model(x_flat, y_flat)
        
    U_grid = u_pred.cpu().numpy().reshape(ny, nx)
    V_grid = v_pred.cpu().numpy().reshape(ny, nx)
    P_grid = p_pred.cpu().numpy().reshape(ny, nx)
    T_grid = T_pred.cpu().numpy().reshape(ny, nx)''',
'''    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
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
    T_grid = T_phys.cpu().numpy().reshape(ny, nx)''')

# 2. Update 1D velocity profile plotting
code = code.replace(
'''    # Generate exactly 101 points from y=0 to y=0.5 at x=0.5
    y_test_1d = torch.linspace(0, args.dim_y, 101, dtype=torch.float32).unsqueeze(1).to(device)
    x_test_1d = torch.ones_like(y_test_1d) * (args.dim_x / 2.0)
    
    with torch.no_grad():
        u_pred_1d, _, _, _ = model(x_test_1d, y_test_1d)
        
    y_slice = y_test_1d.cpu().numpy().flatten()
    u_slice = u_pred_1d.cpu().numpy().flatten()''',
'''    # Generate exactly 101 points from y=0 to y=0.5 at x=0.5
    y_test_1d = torch.linspace(0, args.dim_y, 101, dtype=torch.float32).unsqueeze(1).to(device)
    x_test_1d = torch.ones_like(y_test_1d) * (args.dim_x / 2.0)
    
    y_norm_1d = 2.0 * (y_test_1d - scales['y_min']) / (scales['y_max'] - scales['y_min']) - 1.0
    x_norm_1d = 2.0 * (x_test_1d - scales['x_min']) / (scales['x_max'] - scales['x_min']) - 1.0
    
    with torch.no_grad():
        u_pred_1d_n, _, _, _ = model(x_norm_1d, y_norm_1d)
        
    u_pred_1d_phys = u_pred_1d_n * scales['u_max']
        
    y_slice = y_test_1d.cpu().numpy().flatten()
    u_slice = u_pred_1d_phys.cpu().numpy().flatten()''')

# 3. Update Model evaluation and computing required outputs
code = code.replace(
'''    # Model evaluation and computing required outputs
    print("\\n--- Model Output Demonstration ---")
    x_test = torch.tensor([[args.dim_x / 2]], dtype=torch.float32).to(device)
    y_test = torch.tensor([[args.dim_y / 2]], dtype=torch.float32).to(device)
    
    x_test.requires_grad_(True)
    y_test.requires_grad_(True)
    
    u_out, v_out, p_out, T_out = model(x_test, y_test)
    
    # Calculate requested gradients on the test point
    grad_T_x = compute_gradient(T_out, x_test)
    grad_T_y = compute_gradient(T_out, y_test)
    grad_p_x = compute_gradient(p_out, x_test)
    grad_p_y = compute_gradient(p_out, y_test)
    
    print(f"Test Coordinates: x = {x_test.item():.4f}, y = {y_test.item():.4f}")
    print(f"Outputs: u = {u_out.item():.4f}, v = {v_out.item():.4f}, p = {p_out.item():.4f}, T = {T_out.item():.4f}")
    print(f"Temperature Gradients: dT/dx = {grad_T_x.item():.4e}, dT/dy = {grad_T_y.item():.4e}")
    print(f"Pressure Gradients: dp/dx = {grad_p_x.item():.4e}, dp/dy = {grad_p_y.item():.4e}")''',
'''    # Model evaluation and computing required outputs
    print("\\n--- Model Output Demonstration ---")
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
    print(f"Pressure Gradients: dp/dx = {grad_p_x.item():.4e}, dp/dy = {grad_p_y.item():.4e}")''')


with open('e:/Openfoam/BTP_SIM_1/Antigravity_code/pinn.py', 'w') as f:
    f.write(code)
