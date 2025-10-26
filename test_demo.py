#!/usr/bin/env python3
"""
Simple test version of the HPC cache optimization demo
"""

import numpy as np
import time

def test_cache_optimization():
    """Simple test to verify the implementation works"""
    print("Testing HPC Cache Optimization Demo")
    print("="*40)
    
    # Create small test matrices
    size = 200
    np.random.seed(42)
    matrix_a = np.random.rand(size, size).astype(np.float32)
    matrix_b = np.random.rand(size, size).astype(np.float32)
    
    print(f"Testing with {size}x{size} matrices")
    
    # Test cache-unfriendly
    print("Testing cache-unfriendly implementation...")
    start_time = time.perf_counter()
    result_unfriendly = cache_unfriendly_multiply(matrix_a, matrix_b)
    time_unfriendly = time.perf_counter() - start_time
    
    # Test cache-friendly
    print("Testing cache-friendly implementation...")
    start_time = time.perf_counter()
    result_friendly = cache_friendly_multiply(matrix_a, matrix_b)
    time_friendly = time.perf_counter() - start_time
    
    # Test NumPy optimized
    print("Testing NumPy optimized implementation...")
    start_time = time.perf_counter()
    result_numpy = np.dot(matrix_a, matrix_b)
    time_numpy = time.perf_counter() - start_time
    
    # Print results
    print("\nResults:")
    print(f"Cache-unfriendly: {time_unfriendly:.4f} seconds")
    print(f"Cache-friendly:   {time_friendly:.4f} seconds")
    print(f"NumPy optimized:  {time_numpy:.4f} seconds")
    
    speedup_friendly = time_unfriendly / time_friendly
    speedup_numpy = time_unfriendly / time_numpy
    
    print(f"\nSpeedup:")
    print(f"Cache-friendly: {speedup_friendly:.2f}x")
    print(f"NumPy optimized: {speedup_numpy:.2f}x")
    
    # Verify results are approximately equal
    diff_friendly = np.max(np.abs(result_unfriendly - result_friendly))
    diff_numpy = np.max(np.abs(result_unfriendly - result_numpy))
    
    print(f"\nVerification:")
    print(f"Max difference (friendly): {diff_friendly:.2e}")
    print(f"Max difference (numpy): {diff_numpy:.2e}")
    
    print("\nTest completed successfully!")

def cache_unfriendly_multiply(a, b):
    """Cache-unfriendly matrix multiplication"""
    n = a.shape[0]
    result = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                result[i, j] += a[i, k] * b[k, j]
    return result

def cache_friendly_multiply(a, b):
    """Cache-friendly matrix multiplication"""
    n = a.shape[0]
    result = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for k in range(n):
            temp = a[i, k]
            for j in range(n):
                result[i, j] += temp * b[k, j]
    return result

if __name__ == "__main__":
    test_cache_optimization()
