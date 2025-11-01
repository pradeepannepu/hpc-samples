#!/bin/bash
#SBATCH --job-name=m25ai1109_05     # Job name
#SBATCH --partition=test         # Partition name can be test/small/medium/large/dgx/fat. Run sinfo command on terminal to see your partitions
#SBATCH --ntasks=1              # Run a single task
#SBATCH --cpus-per-task=1       # Number of CPU cores per task
# #SBATCH --gres=gpu:1            # Include gpu for the task (only for GPU jobs)
#SBATCH --mem=1gb               # Total memory limit 
#SBATCH --time=00:05:00         # Time limit hrs:min:sec (optional)

#####################
#  Job preparation  #
#####################

# Exit on any error
set -e

TARGET_DIR="/scratch/data/m25ai1109/run1"

# Create output directory if it doesn't exist
mkdir -p "${TARGET_DIR}"

# Print log file locations
echo "=== LOG FILE LOCATIONS ==="
echo "Output log: /scratch/data/m25ai1109/run1/transformers_${SLURM_JOB_ID}.out"
echo "Error log: /scratch/data/m25ai1109/run1/transformers_${SLURM_JOB_ID}.err"
echo "==========================="

echo "Running on host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Start time: $(date '+%Y-%m-%d %H:%M:%S %Z')"

# Set Python executable path directly
PYTHON_CMD="/scratch/apps/packages/python/3.10/bin/python3.10"

# Verify Python executable exists and is accessible
if [ ! -x "$PYTHON_CMD" ]; then
    echo "ERROR: Python executable not found or not executable at: $PYTHON_CMD"
    exit 1
fi

echo "Using Python executable: $PYTHON_CMD"
echo "Python version: $($PYTHON_CMD --version)"

# Create and activate virtual environment (only if it doesn't exist)
echo "=== Setting up virtual environment ==="
VENV_PATH="${TARGET_DIR}/venv"
if [ ! -d "${VENV_PATH}" ]; then
    echo "Creating new virtual environment..."
    if ! $PYTHON_CMD -m venv "${VENV_PATH}"; then
        echo "ERROR: Failed to create virtual environment"
        exit 1
    fi
else
    echo "Using existing virtual environment..."
fi

# Activate virtual environment
if [ -f "${VENV_PATH}/bin/activate" ]; then
    source "${VENV_PATH}/bin/activate"
    echo "Virtual environment activated"
else
    echo "ERROR: Virtual environment activation script not found"
    exit 1
fi

# Verify pip is available
if ! command -v pip &> /dev/null; then
    echo "ERROR: pip command not found in virtual environment"
    exit 1
fi

# Install required packages (check if already installed)
echo "=== Installing/Updating required packages ==="
if ! pip install --upgrade pip; then
    echo "ERROR: Failed to upgrade pip"
    exit 1
fi

if ! pip install transformers torch torchvision torchaudio --no-cache-dir; then
    echo "ERROR: Failed to install required packages"
    exit 1
fi
echo "Package installation completed"

# GPU and CUDA Testing
echo "=== GPU and CUDA Testing ==="

GPU_TEST_SCRIPT="gpu_test.py"

# Check if GPU test script exists
if [ ! -f "${GPU_TEST_SCRIPT}" ]; then
    echo "ERROR: GPU test script not found at: ${GPU_TEST_SCRIPT}"
    exit 1
fi

# Run the GPU test
echo "Running GPU and CUDA test..."
if $PYTHON_CMD "${GPU_TEST_SCRIPT}"; then
    echo "✓ GPU test passed successfully"
else
    echo "✗ GPU test failed"
    echo "WARNING: Continuing with script execution..."
fi

echo "=== Testing completed ==="
echo "End time: $(date '+%Y-%m-%d %H:%M:%S %Z')"
