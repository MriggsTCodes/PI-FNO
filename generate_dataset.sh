#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "==========================================="
echo " Phase 1: Dataset Generation Pipeline"
echo "==========================================="

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
fi

echo ">>> Step 1: Generating Data via OpenFOAM parameter sweep..."
python generate_data.py

if [ $? -eq 0 ]; then
    echo ""
    echo ">>> Step 2: Formatting Data into PI-FNO Grids..."
    python extract_pinn_data.py
    
    if [ $? -eq 0 ]; then
        echo ""
        echo ">>> Dataset Generation Complete!"
        echo ">>> You can now run train_and_evaluate.sh in multiple terminals."
    else
        echo "!!! Data extraction failed."
        exit 1
    fi
else
    echo "!!! Data generation failed."
    exit 1
fi
