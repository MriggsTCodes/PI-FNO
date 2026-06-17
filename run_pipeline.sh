#!/bin/bash
cd "$(dirname "$0")" || exit 1

# Remove stale CFD data so we don't accidentally train on old parameters
if [ -f "pinn_training_data_last_iteration.csv" ]; then
    echo "Deleting stale pinn_training_data_last_iteration.csv..."
    rm pinn_training_data_last_iteration.csv
fi

echo "Starting OpenFOAM simulation..."
bash Allrun

if [ $? -eq 0 ]; then
    echo "Simulation completed successfully. Starting PINN extraction..."
    
    # Try to activate the virtual environment if it exists
    if [ -f "venv/bin/activate" ]; then
        source venv/bin/activate
    elif [ -f "venv/Scripts/activate" ]; then
        source venv/Scripts/activate
    fi

    # Extract the fresh OpenFOAM CFD data into a new csv
    python extract_pinn_data.py
    
    echo "Starting PINN training..."
    # Run the python training script
    python pinn.py
else
    echo "OpenFOAM simulation failed. Skipping PINN training."
    exit 1
fi
