#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "Starting OpenFOAM simulation..."
./Allrun

if [ $? -eq 0 ]; then
    echo "Simulation completed successfully. Starting PINN..."
    
    # Try to activate the virtual environment if it exists
    if [ -f "venv/bin/activate" ]; then
        source venv/bin/activate
    elif [ -f "venv/Scripts/activate" ]; then
        source venv/Scripts/activate
    fi

    # Run the python script
    python pinn.py
else
    echo "OpenFOAM simulation failed. Skipping PINN training."
    exit 1
fi
