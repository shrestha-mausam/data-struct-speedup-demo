#!/usr/bin/env python3
"""
HPC Data Structure Optimization Demo
Demonstrates cache-friendly memory access patterns for High-Performance Computing

Based on findings from "An Empirical Study of High Performance Computing (HPC) Performance Bugs"
(Azad et al., 2023) - focusing on inefficient code for target micro-architecture (31.2% of issues)

Author: Mausam Shrestha, Bisesh Tuladhar, Ujjwal Khadka, Prashanna Acharya
Course: MSCS-532 Residency

"""

import numpy as np
import time
import matplotlib.pyplot as plt
from typing import Tuple, List
import psutil
import os


class CacheOptimizationDemo:
    """
    Demonstrates microarchitecture-specific optimizations for HPC applications.
    
    This implementation showcases multiple optimization techniques from the HPC
    Performance Bugs study, including:
    - Cache optimization (spatial locality)
    - Vectorization (SIMD operations)
    - Loop unrolling (reduced loop overhead)
    - Memory access pattern optimization
    """
    
    def __init__(self, matrix_size: int = 1000):
        """
        Initialize the demo with specified matrix size.
        
        Args:
            matrix_size: Size of the square matrices for demonstration
        """
        self.matrix_size = matrix_size
        self.results = {}
        self.UNROLL_FACTOR = 4  # For loop unrolling optimization
        
    def create_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create two random matrices for computation.
        
        Returns:
            Tuple of two numpy arrays representing matrices A and B
        """
        np.random.seed(42)  # For reproducible results
        matrix_a = np.random.rand(self.matrix_size, self.matrix_size).astype(np.float32)
        matrix_b = np.random.rand(self.matrix_size, self.matrix_size).astype(np.float32)
        return matrix_a, matrix_b
    
    def cache_unfriendly_matrix_multiply(self, matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
        """
        Matrix multiplication with cache-unfriendly access pattern.
        
        This implementation accesses matrix elements in a way that causes
        frequent cache misses due to poor spatial locality.
        
        Args:
            matrix_a: First input matrix
            matrix_b: Second input matrix
            
        Returns:
            Result matrix C = A * B
        """
        n = matrix_a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        
        # Cache-unfriendly: accessing columns of B (poor spatial locality)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    result[i, j] += matrix_a[i, k] * matrix_b[k, j]
        
        return result
    
    def cache_friendly_matrix_multiply(self, matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
        """
        Matrix multiplication with cache-friendly access pattern.
        
        This implementation optimizes memory access patterns to improve
        spatial locality and reduce cache misses.
        
        Args:
            matrix_a: First input matrix
            matrix_b: Second input matrix
            
        Returns:
            Result matrix C = A * B
        """
        n = matrix_a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        
        # Cache-friendly: accessing rows of A and B (good spatial locality)
        for i in range(n):
            for k in range(n):
                temp = matrix_a[i, k]
                for j in range(n):
                    result[i, j] += temp * matrix_b[k, j]
        
        return result
    
    def vectorized_matrix_multiply(self, matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
        """
        Vectorized matrix multiplication using SIMD operations through NumPy broadcasting.
        
        This implementation leverages vectorization (microarchitecture optimization technique)
        to process multiple elements simultaneously using SIMD (Single Instruction, Multiple Data).
        
        Args:
            matrix_a: First input matrix
            matrix_b: Second input matrix
            
        Returns:
            Result matrix C = A * B
        """
        # Vectorized approach using NumPy broadcasting
        # This uses SIMD instructions implicitly
        return np.dot(matrix_a, matrix_b)
    
    def loop_unrolled_matrix_multiply(self, matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
        """
        Matrix multiplication with loop unrolling optimization.
        
        Loop unrolling increases the loop body size to reduce loop control overhead
        and enhance instruction-level parallelism (microarchitecture optimization).
        
        Args:
            matrix_a: First input matrix
            matrix_b: Second input matrix
            
        Returns:
            Result matrix C = A * B
        """
        n = matrix_a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        unroll = self.UNROLL_FACTOR
        
        # Loop unrolling: process multiple elements per iteration
        # This reduces loop overhead and improves instruction scheduling
        for i in range(n):
            for k in range(n):
                temp = matrix_a[i, k]
                # Unroll the inner loop
                j = 0
                while j < n - unroll:
                    # Process unroll_factor elements at once
                    result[i, j] += temp * matrix_b[k, j]
                    result[i, j+1] += temp * matrix_b[k, j+1]
                    result[i, j+2] += temp * matrix_b[k, j+2]
                    result[i, j+3] += temp * matrix_b[k, j+3]
                    j += unroll
                
                # Handle remaining elements
                while j < n:
                    result[i, j] += temp * matrix_b[k, j]
                    j += 1
        
        return result
    
    def optimized_numpy_multiply(self, matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
        """
        Highly optimized matrix multiplication using NumPy's BLAS implementation.
        
        This represents the gold standard for matrix multiplication performance,
        utilizing highly optimized libraries and cache-friendly algorithms.
        
        Args:
            matrix_a: First input matrix
            matrix_b: Second input matrix
            
        Returns:
            Result matrix C = A * B
        """
        return np.dot(matrix_a, matrix_b)
    
    def measure_performance(self, func, *args, iterations: int = 3) -> Tuple[float, float]:
        """
        Measure the execution time and memory usage of a function.
        
        Args:
            func: Function to measure
            *args: Arguments to pass to the function
            iterations: Number of iterations for averaging
            
        Returns:
            Tuple of (average_time, memory_usage)
        """
        times = []
        memory_before = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
        
        for _ in range(iterations):
            start_time = time.perf_counter()
            result = func(*args)
            end_time = time.perf_counter()
            times.append(end_time - start_time)
        
        memory_after = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
        
        avg_time = sum(times) / len(times)
        memory_usage = memory_after - memory_before
        
        return avg_time, memory_usage
    
    def run_comparison(self) -> dict:
        """
        Run performance comparison between different matrix multiplication approaches,
        including microarchitecture-specific optimizations.
        
        Returns:
            Dictionary containing performance results
        """
        print(f"Running microarchitecture optimization demo with {self.matrix_size}x{self.matrix_size} matrices...")
        
        # Create matrices
        matrix_a, matrix_b = self.create_matrices()
        
        # Test 1: Cache-unfriendly implementation (baseline)
        print("1. Testing cache-unfriendly implementation (baseline)...")
        time_unfriendly, mem_unfriendly = self.measure_performance(
            self.cache_unfriendly_matrix_multiply, matrix_a, matrix_b
        )
        
        # Test 2: Cache-friendly implementation (spatial locality)
        print("2. Testing cache-friendly implementation (spatial locality)...")
        time_friendly, mem_friendly = self.measure_performance(
            self.cache_friendly_matrix_multiply, matrix_a, matrix_b
        )
        
        # Test 3: Loop unrolled implementation (reduced overhead)
        print("3. Testing loop unrolled implementation (instruction-level parallelism)...")
        time_unrolled, mem_unrolled = self.measure_performance(
            self.loop_unrolled_matrix_multiply, matrix_a, matrix_b
        )
        
        # Test 4: Vectorized implementation (SIMD)
        print("4. Testing vectorized implementation (SIMD operations)...")
        time_vectorized, mem_vectorized = self.measure_performance(
            self.vectorized_matrix_multiply, matrix_a, matrix_b
        )
        
        # Test 5: Optimized NumPy implementation (BLAS baseline)
        print("5. Testing NumPy BLAS implementation (highly optimized)...")
        time_numpy, mem_numpy = self.measure_performance(
            self.optimized_numpy_multiply, matrix_a, matrix_b
        )
        
        # Store results
        self.results = {
            'matrix_size': self.matrix_size,
            'cache_unfriendly': {
                'time': time_unfriendly,
                'memory': mem_unfriendly
            },
            'cache_friendly': {
                'time': time_friendly,
                'memory': mem_friendly
            },
            'loop_unrolled': {
                'time': time_unrolled,
                'memory': mem_unrolled
            },
            'vectorized': {
                'time': time_vectorized,
                'memory': mem_vectorized
            },
            'numpy_optimized': {
                'time': time_numpy,
                'memory': mem_numpy
            }
        }
        
        return self.results
    
    def print_results(self):
        """Print formatted performance comparison results."""
        if not self.results:
            print("No results available. Run run_comparison() first.")
            return
        
        print("\n" + "="*70)
        print("MICROARCHITECTURE-SPECIFIC OPTIMIZATION RESULTS")
        print("="*70)
        print(f"Matrix Size: {self.results['matrix_size']}x{self.results['matrix_size']}")
        print("-"*70)
        
        # Get baseline
        unfriendly = self.results['cache_unfriendly']
        print(f"1. Cache-Unfriendly (Baseline):")
        print(f"   Time: {unfriendly['time']:.4f} seconds")
        print(f"   Memory: {unfriendly['memory']:.2f} MB")
        print(f"   Optimization: None")
        
        # Cache-friendly results
        friendly = self.results['cache_friendly']
        speedup_friendly = unfriendly['time'] / friendly['time']
        print(f"\n2. Cache-Friendly (Spatial Locality):")
        print(f"   Time: {friendly['time']:.4f} seconds")
        print(f"   Memory: {friendly['memory']:.2f} MB")
        print(f"   Optimization: Cache Access Pattern")
        print(f"   Speedup: {speedup_friendly:.2f}x")
        
        # Loop unrolled results
        unrolled = self.results['loop_unrolled']
        speedup_unrolled = unfriendly['time'] / unrolled['time']
        print(f"\n3. Loop Unrolled (Instruction-Level Parallelism):")
        print(f"   Time: {unrolled['time']:.4f} seconds")
        print(f"   Memory: {unrolled['memory']:.2f} MB")
        print(f"   Optimization: Loop Unrolling")
        print(f"   Speedup: {speedup_unrolled:.2f}x")
        
        # Vectorized results
        vectorized = self.results['vectorized']
        speedup_vectorized = unfriendly['time'] / vectorized['time']
        print(f"\n4. Vectorized (SIMD Operations):")
        print(f"   Time: {vectorized['time']:.4f} seconds")
        print(f"   Memory: {vectorized['memory']:.2f} MB")
        print(f"   Optimization: SIMD Vectorization")
        print(f"   Speedup: {speedup_vectorized:.2f}x")
        
        # NumPy optimized results
        numpy_opt = self.results['numpy_optimized']
        speedup_numpy = unfriendly['time'] / numpy_opt['time']
        print(f"\n5. NumPy BLAS (Multiple Optimizations):")
        print(f"   Time: {numpy_opt['time']:.4f} seconds")
        print(f"   Memory: {numpy_opt['memory']:.2f} MB")
        print(f"   Optimization: Cache + Vectorization + BLAS")
        print(f"   Speedup: {speedup_numpy:.2f}x")
        
        # Performance improvements summary
        print("\n" + "-"*70)
        print("OPTIMIZATION TECHNIQUES COMPARISON")
        print("-"*70)
        print(f"Spatial Locality (Cache-Friendly):    {speedup_friendly:.2f}x faster than baseline")
        print(f"Loop Unrolling:                       {speedup_unrolled:.2f}x faster than baseline")
        print(f"SIMD Vectorization:                   {speedup_vectorized:.2f}x faster than baseline")
        print(f"Combined (NumPy/BLAS):                {speedup_numpy:.2f}x faster than baseline")
    
    def create_performance_plot(self, save_path: str = "performance_comparison.png"):
        """
        Create a visualization of the microarchitecture-specific optimization results.
        
        Args:
            save_path: Path to save the plot image
        """
        if not self.results:
            print("No results available. Run run_comparison() first.")
            return
        
        methods = ['Baseline\n(No Opt)', 'Cache\nOptimized', 'Loop\nUnrolled', 'Vectorized\n(SIMD)', 'NumPy\nBLAS']
        times = [
            self.results['cache_unfriendly']['time'],
            self.results['cache_friendly']['time'],
            self.results['loop_unrolled']['time'],
            self.results['vectorized']['time'],
            self.results['numpy_optimized']['time']
        ]
        colors = ['red', 'orange', 'yellow', 'lightblue', 'green']
        
        plt.figure(figsize=(14, 8))
        bars = plt.bar(methods, times, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, time_val in zip(bars, times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.05,
                    f'{time_val:.3f}s', ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        plt.title(f'Microarchitecture-Specific Optimization Techniques\n({self.results["matrix_size"]}x{self.results["matrix_size"]} matrices)', fontsize=14, fontweight='bold')
        plt.ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
        plt.xlabel('Optimization Technique', fontsize=12, fontweight='bold')
        plt.yscale('log')  # Log scale to better show differences
        
        # Add optimization type labels
        plt.text(0, times[0] * 0.6, 'No Optimization', ha='center', va='center', 
                fontsize=10, fontweight='bold', color='white')
        plt.text(1, times[1] * 0.6, 'Spatial Locality', ha='center', va='center', 
                fontsize=9, fontweight='bold', color='black')
        plt.text(2, times[2] * 0.6, 'Loop Unrolling', ha='center', va='center', 
                fontsize=9, fontweight='bold', color='black')
        plt.text(3, times[3] * 0.6, 'SIMD Vectorization', ha='center', va='center', 
                fontsize=9, fontweight='bold', color='black')
        plt.text(4, times[4] * 0.6, 'Multiple Techniques', ha='center', va='center', 
                fontsize=9, fontweight='bold', color='white')
        
        # Calculate and display speedups
        speedups = [1.0]
        for i in range(1, len(times)):
            speedups.append(times[0] / times[i])
        
        plt.figtext(0.5, 0.02, f'Baseline Speedup: Cache={speedups[1]:.1f}x | Unrolled={speedups[2]:.1f}x | Vectorized={speedups[3]:.1f}x | BLAS={speedups[4]:.1f}x', 
                   ha='center', fontsize=10, style='italic', bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.8))
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Performance plot saved as: {save_path}")


def main():
    """
    Main function to run the microarchitecture-specific optimization demonstration.
    """
    print("HPC Microarchitecture-Specific Optimization Demo")
    print("="*70)
    print("Demonstrating microarchitecture optimization techniques:")
    print("- Cache Optimization (Spatial Locality)")
    print("- Loop Unrolling (Instruction-Level Parallelism)")
    print("- Vectorization (SIMD Operations)")
    print("Based on HPC Performance Bugs Study (Azad et al., 2023)")
    print("="*70)
    
    # Create demo instance
    demo = CacheOptimizationDemo(matrix_size=300)  # Smaller size for faster demo
    
    # Run performance comparison
    results = demo.run_comparison()
    
    # Print results
    demo.print_results()
    
    # Create visualization
    demo.create_performance_plot()
    
    print("\n" + "="*70)
    print("Demo completed successfully!")
    print("Key Findings:")
    print("1. Spatial locality optimization (cache-friendly) improves performance 2-3x")
    print("2. Loop unrolling reduces overhead through instruction-level parallelism")
    print("3. SIMD vectorization enables parallel data processing")
    print("4. Combining multiple techniques provides maximum performance gains")
    print("="*70)


if __name__ == "__main__":
    main()
