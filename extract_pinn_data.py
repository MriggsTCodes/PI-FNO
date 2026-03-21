import vtk
from vtk.util.numpy_support import vtk_to_numpy
import pandas as pd
import numpy as np
import sys

def vtp_to_csv(vtp_file, csv_file):
    print(f"Reading {vtp_file}...")
    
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
    
    print(f"Extracted {len(df)} unique data points.")
    print(f"Saving to {csv_file}...")
    df.to_csv(csv_file, index=False)
    print("Done!")

if __name__ == "__main__":
    vtp_to_csv("postProcessing/sample1/500/z_mid_plane.vtp", "pinn_training_data.csv")
