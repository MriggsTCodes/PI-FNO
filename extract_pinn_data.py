import vtk
from vtk.util.numpy_support import vtk_to_numpy
import pandas as pd
import numpy as np
import os
import torch
from scipy.interpolate import griddata
import re

def vtp_to_grid(vtp_file, T_wall, nx, ny):
    print(f"Processing {vtp_file}...")
    
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(vtp_file)
    reader.Update()
    data = reader.GetOutput()
    
    # Extract points
    points = vtk_to_numpy(data.GetPoints().GetData())
    x_raw = points[:, 0]
    y_raw = points[:, 1]
    
    # Extract fields
    point_data = data.GetPointData()
    T_raw = vtk_to_numpy(point_data.GetArray('T'))
    p_raw = vtk_to_numpy(point_data.GetArray('p_rgh'))
    U_raw = vtk_to_numpy(point_data.GetArray('U'))
    u_raw = U_raw[:, 0]
    v_raw = U_raw[:, 1]
    
    # Create a uniform grid target
    # The domain is x in [0, 1] and y in [0, 0.2] based on blockMeshDict
    grid_x, grid_y = np.mgrid[0:1:complex(0, nx), 0:0.2:complex(0, ny)]
    
    # Interpolate scattered VTK points to the uniform grid
    # Transpose so shape is (nx, ny)
    points_2d = np.vstack((x_raw, y_raw)).T
    
    # Use linear interpolation for a smooth interior
    T_grid = griddata(points_2d, T_raw, (grid_x, grid_y), method='linear')
    p_grid = griddata(points_2d, p_raw, (grid_x, grid_y), method='linear')
    u_grid = griddata(points_2d, u_raw, (grid_x, grid_y), method='linear')
    v_grid = griddata(points_2d, v_raw, (grid_x, grid_y), method='linear')
    
    # Use nearest interpolation to extrapolate any missing boundary pixels (NaNs)
    T_grid_near = griddata(points_2d, T_raw, (grid_x, grid_y), method='nearest')
    p_grid_near = griddata(points_2d, p_raw, (grid_x, grid_y), method='nearest')
    u_grid_near = griddata(points_2d, u_raw, (grid_x, grid_y), method='nearest')
    v_grid_near = griddata(points_2d, v_raw, (grid_x, grid_y), method='nearest')
    
    T_grid = np.where(np.isnan(T_grid), T_grid_near, T_grid)
    p_grid = np.where(np.isnan(p_grid), p_grid_near, p_grid)
    u_grid = np.where(np.isnan(u_grid), u_grid_near, u_grid)
    v_grid = np.where(np.isnan(v_grid), v_grid_near, v_grid)
    
    # Mathematically enforce the exact Dirichlet boundary conditions on the walls
    # to prevent any interpolation extrapolation artifacts at the domain edges.
    T_grid[:, 0] = T_wall
    T_grid[:, -1] = T_wall
    
    u_grid[:, 0] = 0.0
    u_grid[:, -1] = 0.0
    
    v_grid[:, 0] = 0.0
    v_grid[:, -1] = 0.0
    
    # Create T_wall channel (constant everywhere)
    T_wall_grid = np.full_like(T_grid, T_wall)
    
    # Stack features: [x, y, T_wall, u, v, p, T]
    # Shape: (nx, ny, 7)
    grid_tensor = np.stack([grid_x, grid_y, T_wall_grid, u_grid, v_grid, p_grid, T_grid], axis=-1)
    
    # Replace NaNs with 0 (sometimes happens at exact boundaries during interpolation)
    grid_tensor = np.nan_to_num(grid_tensor)
    
    return torch.tensor(grid_tensor, dtype=torch.float32)

def compile_fno_dataset(raw_folder="dataset/raw_vtps", out_file="dataset/fno_dataset.pt"):
    print(f"Compiling PI-FNO dataset from {raw_folder}...")
    
    if not os.path.exists(raw_folder):
        print(f"Error: Directory '{raw_folder}' not found.")
        return
        
    dataset = []
    
    for file in os.listdir(raw_folder):
        if file.endswith(".vtp"):
            # Parse filename: e.g., T310_M50x25.vtp
            match = re.search(r'T(\d+)_M(\d+)x(\d+)', file)
            if match:
                T_wall = float(match.group(1))
                nx = int(match.group(2))
                ny = int(match.group(3))
                
                vtp_path = os.path.join(raw_folder, file)
                grid_tensor = vtp_to_grid(vtp_path, T_wall, nx, ny)
                
                # We will store them in a list of dicts. 
                # This allows different mesh sizes to coexist in the same .pt file.
                sample = {
                    'T_wall': T_wall,
                    'mesh': (nx, ny),
                    'grid': grid_tensor # Shape: (nx, ny, 7)
                }
                dataset.append(sample)
            else:
                print(f"Warning: Could not parse {file}")
                
    print("Calculating normalization statistics...")
    all_grids = []
    for sample in dataset:
        all_grids.append(sample['grid'].view(-1, 7))
    all_grids_tensor = torch.cat(all_grids, dim=0)
    
    mu = all_grids_tensor.mean(dim=0)
    sigma = all_grids_tensor.std(dim=0)
    sigma[sigma < 1e-8] = 1.0 # Prevent division by zero
    
    stats_file = os.path.join(os.path.dirname(out_file), "normalization_stats.pt")
    torch.save({'mu': mu, 'sigma': sigma}, stats_file)
    print(f"Saved normalization statistics to {stats_file}")
    
    # Apply normalization to the dataset (channels 2 to 6)
    for sample in dataset:
        grid = sample['grid']
        grid[..., 2:7] = (grid[..., 2:7] - mu[2:7]) / sigma[2:7]
        sample['grid'] = grid
                
    torch.save(dataset, out_file)
    print(f"\nDone! Successfully compiled and normalized {len(dataset)} samples into {out_file}")

if __name__ == "__main__":
    compile_fno_dataset()
