"""
GPU and CUDA Test Script
Tests GPU availability and CUDA functionality for HPC environments
"""

import torch
import sys
import os

def test_gpu_cuda():
    """Test GPU and CUDA availability and functionality"""
    print("=== GPU and CUDA Test Results ===")
    print(f"PyTorch version: {torch.__version__}")
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Test basic GPU operations
        try:
            print("\n=== Testing GPU Operations ===")
            device = torch.device('cuda:0')
            
            # Create tensors on GPU
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            
            # Perform matrix multiplication
            z = torch.mm(x, y)
            
            print("✓ Matrix multiplication on GPU successful")
            print(f"✓ Result tensor shape: {z.shape}")
            print(f"✓ Result tensor device: {z.device}")
            
            # Memory usage
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**2
            memory_reserved = torch.cuda.memory_reserved(device) / 1024**2
            print(f"✓ GPU memory allocated: {memory_allocated:.1f} MB")
            print(f"✓ GPU memory reserved: {memory_reserved:.1f} MB")
            
            # Clean up GPU memory
            del x, y, z
            torch.cuda.empty_cache()
            print("✓ GPU memory cleaned up")
            
        except Exception as e:
            print(f"✗ GPU operation failed: {str(e)}")
            return False
            
    else:
        print("✗ CUDA not available - running on CPU only")
        return False
    
    print("=== GPU Test Completed Successfully ===")
    return True

def main():
    """Main function to run GPU tests"""
    print(f"Running GPU test from: {os.path.abspath(__file__)}")
    print(f"Current working directory: {os.getcwd()}")
    
    success = test_gpu_cuda()
    
    if success:
        print("\n✓ All GPU tests passed!")
        sys.exit(0)
    else:
        print("\n✗ GPU tests failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
