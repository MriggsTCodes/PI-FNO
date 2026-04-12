import vtk
from vtk.util.numpy_support import vtk_to_numpy
import pandas as pd
import numpy as np
import sys

import os

def vtp_to_df(vtp_file, iteration):
    print(f"Reading {vtp_file} (Iteration: {iteration})...")
    
    # Read the VTP file
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(vtp_file)
    reader.Update()
    
    data = reader.GetOutput()
    
    # Extract points (Coordinates)
    points = vtk_to_numpy(data.GetPoints().GetData())
    df = pd.DataFrame(points, columns=['x', 'y', 'z'])
    
    # We only need x and y for the 2D PINN
    df = df[['x', 'y']]
    
    # Add iteration column
    df['Iteration'] = iteration
    
    # Extract point data arrays (T, p_rgh, U, k, epsilon)
    point_data = data.GetPointData()
    num_arrays = point_data.GetNumberOfArrays()
    
    for i in range(num_arrays):
        array = point_data.GetArray(i)
        name = array.GetName()
        array_data = vtk_to_numpy(array)
        
        if array_data.ndim == 1:
            # Scalar fields (like T, p_rgh, k, epsilon)
            df[name] = array_data
        elif array_data.ndim == 2:
            # Vector fields (like U)
            if array_data.shape[1] == 3:
                df[f'{name}_x'] = array_data[:, 0]
                df[f'{name}_y'] = array_data[:, 1]
                # We can ignore U_z for the 2D PINN
            else:
                for j in range(array_data.shape[1]):
                    df[f'{name}_{j}'] = array_data[:, j]
    
    # Drop duplicates if any (due to triangulation in OpenFOAM sampling)
    df = df.drop_duplicates(subset=['x', 'y']).reset_index(drop=True)
    return df

def compile_all_iterations(base_folder, csv_file):
    print(f"Compiling dataset from {base_folder}...")
    
    if os.path.exists(csv_file):
        os.remove(csv_file)
        
    # Create or overwrite the file with header first
    header_written = False
    total_rows = 0
    
    if not os.path.exists(base_folder):
        print(f"Error: Base directory '{base_folder}' not found.")
        return
        
    # Dynamically find all iteration folders
    # Filter for valid numeric folder names, and sort them numerically
    iterations = []
    for folder in os.listdir(base_folder):
        try:
            float(folder)
            iterations.append(folder)
        except ValueError:
            pass
            
    # Sort numerically
    iterations.sort(key=float)
    
    for i_str in iterations:
        # Cast to int if it's a whole number for cleaner display/storage
        i_val = int(float(i_str)) if float(i_str).is_integer() else float(i_str)
        
        vtp_file = os.path.join(base_folder, i_str, "z_mid_plane.vtp")
        if os.path.exists(vtp_file):
            df = vtp_to_df(vtp_file, i_val)
            total_rows += len(df)
            
            # Reorder columns to have Iteration first
            cols = ['Iteration'] + [c for c in df.columns if c != 'Iteration']
            df = df[cols]
            
            # Append to CSV
            df.to_csv(csv_file, mode='a', header=not header_written, index=False)
            header_written = True
        else:
            print(f"Warning: {vtp_file} missing, skipping.")
            
    print(f"Done! Extracted a total of {total_rows} data points across {len(iterations)} iterations.")
    print(f"Dataset saved to {csv_file}")

if __name__ == "__main__":
    compile_all_iterations("postProcessing/sample1", "pinn_training_data_all_iters.csv")

