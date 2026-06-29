#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "==========================================="
echo " Starting PI-FNO Automation Pipeline "
echo "==========================================="

# Get model type from script argument, default to hybrid
MODEL_TYPE=${1:-hybrid}
echo "Selected Model Architecture: $MODEL_TYPE"

# Try to activate the virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
fi

# 1. Automate OpenFOAM simulations across parameters
echo ""
echo ">>> Step 1: Generating Data via OpenFOAM parameter sweep..."
python generate_data.py

if [ $? -eq 0 ]; then
    # 2. Extract and format the data into PyTorch tensors
    echo ""
    echo ">>> Step 2: Formatting Data into PI-FNO Grids..."
    python extract_pinn_data.py
    
    if [ $? -eq 0 ]; then
        # 3. Train the FNO
        echo ""
        echo ">>> Step 3: Starting PI-FNO Training ($MODEL_TYPE model)..."
        python pinn.py --model $MODEL_TYPE
        
        if [ $? -eq 0 ]; then
            # 4. Evaluate and Plot Results
            echo ""
            echo ">>> Step 4: Evaluating Model and Plotting Results..."
            python plot_fno_results.py
        else
            echo "!!! Training failed. Skipping evaluation."
            exit 1
        fi
    else
        echo "!!! Data extraction failed. Skipping training."
        exit 1
    fi
else
    echo "!!! Data generation failed. Skipping extraction and training."
    exit 1
fi
