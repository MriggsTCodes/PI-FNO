#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "==========================================="
echo " Phase 2: PI-FNO Training & Evaluation"
echo "==========================================="

# Default to hybrid if no argument is provided
MODEL_TYPE=${1:-hybrid}
echo "Selected Model Architecture: $MODEL_TYPE"

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
fi

echo ""
echo ">>> Step 1: Starting PI-FNO Training ($MODEL_TYPE model)..."
python pinn.py --model $MODEL_TYPE

if [ $? -eq 0 ]; then
    echo ""
    echo ">>> Step 2: Evaluating Model and Plotting Results..."
    python plot_fno_results.py
else
    echo "!!! Training failed. Skipping evaluation."
    exit 1
fi
