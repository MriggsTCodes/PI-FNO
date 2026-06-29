import os
import subprocess
import shutil
import re

T_walls = [305, 310, 312, 315]
meshes = [(50, 25), (100, 50)]
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset", "raw_vtps")
if os.path.exists(dataset_dir):
    shutil.rmtree(dataset_dir)
os.makedirs(dataset_dir, exist_ok=True)

blockmesh_dict_path = os.path.join(base_dir, "system", "blockMeshDict")
T_orig_path = os.path.join(base_dir, "0.orig", "T")

with open(blockmesh_dict_path, 'r') as f:
    orig_blockmesh = f.read()
    
with open(T_orig_path, 'r') as f:
    orig_T = f.read()

for T_wall in T_walls:
    for nx, ny in meshes:
        print(f"\n=======================================================")
        print(f"--- Generating Data for T_wall={T_wall}, Mesh={nx}x{ny} ---")
        print(f"=======================================================\n")
        
        # 1. Modify blockMeshDict
        new_blockmesh = re.sub(r'hex \(\d+ \d+ \d+ \d+ \d+ \d+ \d+ \d+\) \(\d+ \d+ \d+\)', 
                               f'hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1)', orig_blockmesh)
        with open(blockmesh_dict_path, 'w') as f:
            f.write(new_blockmesh)
            
        # 2. Modify 0.orig/T
        new_T = re.sub(r'topAndBottom\s*\{\s*type\s+fixedValue;\s*value\s+uniform\s+\d+;',
                       f'topAndBottom {{\n    type fixedValue;\n    value uniform {T_wall};', orig_T)
        with open(T_orig_path, 'w') as f:
            f.write(new_T)
            
        # 3. Clean and Run OpenFOAM via Allrun
        print("Cleaning previous runs...")
        subprocess.run(["bash", "Allclean"], cwd=base_dir, check=True)
        
        print(f"Running OpenFOAM Allrun for {nx}x{ny}...")
        # Since Allrun calls restore0Dir, blockMesh, setFields, and the solver:
        subprocess.run(["bash", "Allrun"], cwd=base_dir, check=True)
        
        # 4. Copy resulting vtp
        # Because we run to endTime 500, the sample is in postProcessing/sample1/500/z_mid_plane.vtp
        src_vtp = os.path.join(base_dir, "postProcessing", "sample1", "500", "z_mid_plane.vtp")
        if os.path.exists(src_vtp):
            dst_vtp = os.path.join(dataset_dir, f"T{T_wall}_M{nx}x{ny}.vtp")
            shutil.copy(src_vtp, dst_vtp)
            print(f">>> Successfully saved to {dst_vtp}")
        else:
            print(f"!!! Error: {src_vtp} not found! The solver might have failed.")

# Restore original files
with open(blockmesh_dict_path, 'w') as f:
    f.write(orig_blockmesh)
with open(T_orig_path, 'w') as f:
    f.write(orig_T)
print("\n--- All required data generation runs complete! ---")
