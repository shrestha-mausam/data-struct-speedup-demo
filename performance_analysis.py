#!/usr/bin/env python3
"""
Performance Analysis Utilities for HPC Data Structure Optimization Demo

This module provides additional analysis tools and utilities for measuring
and comparing performance characteristics of different optimization techniques.
Demonstrates microarchitecture-specific optimizations with execution times,
memory usage, and scalability analysis.
"""

import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import json
import os
import psutil


class PerformanceAnalyzer:
    """
    Advanced performance analysis tools for HPC optimization demonstrations.
    
    Provides comprehensive analysis including:
    - Execution time measurements
    - Memory usage tracking
    - Scalability analysis
    """
    
    def __init__(self):
        self.results_history = []
        self.UNROLL_FACTOR = 4
        
    def benchmark_matrix_sizes(self, sizes: List[int], iterations: int = 2) -> Dict:
        """
        Benchmark different matrix sizes to show scalability characteristics.
        Measures execution time, memory usage, and scalability for all 
        microarchitecture-specific optimization techniques.
        
        Args:
            sizes: List of matrix sizes to test
            iterations: Number of iterations per size
            
        Returns:
            Dictionary containing benchmark results with execution times,
            memory usage, and scalability metrics
        """
        results = {}
        
        for size in sizes:
            print(f"Benchmarking {size}x{size} matrices...")
            
            # Create matrices
            np.random.seed(42)
            matrix_a = np.random.rand(size, size).astype(np.float32)
            matrix_b = np.random.rand(size, size).astype(np.float32)
            
            # Test all implementations with memory tracking
            baseline_results = self._measure_with_memory(
                self._cache_unfriendly_multiply, matrix_a, matrix_b, iterations)
            cache_friendly_results = self._measure_with_memory(
                self._cache_friendly_multiply, matrix_a, matrix_b, iterations)
            loop_unrolled_results = self._measure_with_memory(
                self._loop_unrolled_multiply, matrix_a, matrix_b, iterations)
            vectorized_results = self._measure_with_memory(
                np.dot, matrix_a, matrix_b, iterations)
            
            results[size] = {
                'baseline': baseline_results,
                'cache_friendly': cache_friendly_results,
                'loop_unrolled': loop_unrolled_results,
                'vectorized': vectorized_results
            }
        
        return results
    
    def _measure_with_memory(self, func, matrix_a, matrix_b, iterations: int = 2):
        """
        Measure execution time and memory usage for a function.
        
        Args:
            func: Function to measure
            matrix_a: First matrix
            matrix_b: Second matrix
            iterations: Number of iterations
            
        Returns:
            Dictionary with time and memory statistics
        """
        times = []
        memory_usage_mb = []
        process = psutil.Process(os.getpid())
        
        for _ in range(iterations):
            # Force garbage collection
            import gc
            gc.collect()
            
            # Measure memory before
            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            
            # Time the execution
            start_time = time.perf_counter()
            result = func(matrix_a, matrix_b)
            end_time = time.perf_counter()
            
            # Measure memory after
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            
            times.append(end_time - start_time)
            memory_usage_mb.append(mem_after - mem_before)
        
        return {
            'execution_time': {
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times)
            },
            'memory_usage': {
                'mean': np.mean(memory_usage_mb),
                'std': np.std(memory_usage_mb),
                'max': np.max(memory_usage_mb)
            }
        }
    
    def _cache_unfriendly_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Cache-unfriendly matrix multiplication."""
        n = a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    result[i, j] += a[i, k] * b[k, j]
        return result
    
    def _cache_friendly_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Cache-friendly matrix multiplication."""
        n = a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for k in range(n):
                temp = a[i, k]
                for j in range(n):
                    result[i, j] += temp * b[k, j]
        return result
    
    def _loop_unrolled_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Loop-unrolled matrix multiplication for instruction-level parallelism."""
        n = a.shape[0]
        result = np.zeros((n, n), dtype=np.float32)
        unroll = self.UNROLL_FACTOR
        
        for i in range(n):
            for k in range(n):
                temp = a[i, k]
                # Unroll the inner loop
                j = 0
                while j < n - unroll:
                    result[i, j] += temp * b[k, j]
                    result[i, j+1] += temp * b[k, j+1]
                    result[i, j+2] += temp * b[k, j+2]
                    result[i, j+3] += temp * b[k, j+3]
                    j += unroll
                
                # Handle remaining elements
                while j < n:
                    result[i, j] += temp * b[k, j]
                    j += 1
        
        return result
    
    def create_scalability_plot(self, benchmark_results: Dict, save_path: str = "scalability_analysis.png"):
        """
        Create comprehensive scalability analysis plots showing:
        - Execution time vs matrix size
        - Memory usage vs matrix size
        - Speedup factors vs matrix size
        - Efficiency improvements vs matrix size
        
        Args:
            benchmark_results: Results from benchmark_matrix_sizes()
            save_path: Path to save the plot
        """
        sizes = sorted(benchmark_results.keys())
        
        # Extract execution times
        baseline_times = [benchmark_results[size]['baseline']['execution_time']['mean'] for size in sizes]
        cache_friendly_times = [benchmark_results[size]['cache_friendly']['execution_time']['mean'] for size in sizes]
        loop_unrolled_times = [benchmark_results[size]['loop_unrolled']['execution_time']['mean'] for size in sizes]
        vectorized_times = [benchmark_results[size]['vectorized']['execution_time']['mean'] for size in sizes]
        
        # Extract memory usage
        baseline_memory = [benchmark_results[size]['baseline']['memory_usage']['mean'] for size in sizes]
        cache_friendly_memory = [benchmark_results[size]['cache_friendly']['memory_usage']['mean'] for size in sizes]
        loop_unrolled_memory = [benchmark_results[size]['loop_unrolled']['memory_usage']['mean'] for size in sizes]
        vectorized_memory = [benchmark_results[size]['vectorized']['memory_usage']['mean'] for size in sizes]
        
        plt.figure(figsize=(16, 10))
        
        # Plot 1: Execution times
        plt.subplot(2, 3, 1)
        plt.plot(sizes, baseline_times, 'r-o', label='Baseline', linewidth=2)
        plt.plot(sizes, cache_friendly_times, 'orange', marker='s', label='Cache-Friendly', linewidth=2)
        plt.plot(sizes, loop_unrolled_times, 'b-^', label='Loop-Unrolled', linewidth=2)
        plt.plot(sizes, vectorized_times, 'g-D', label='Vectorized', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Execution Time (seconds)')
        plt.title('Execution Time vs Matrix Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # Plot 2: Memory usage
        plt.subplot(2, 3, 2)
        plt.plot(sizes, baseline_memory, 'r-o', label='Baseline', linewidth=2)
        plt.plot(sizes, cache_friendly_memory, 'orange', marker='s', label='Cache-Friendly', linewidth=2)
        plt.plot(sizes, loop_unrolled_memory, 'b-^', label='Loop-Unrolled', linewidth=2)
        plt.plot(sizes, vectorized_memory, 'g-D', label='Vectorized', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Memory Usage (MB)')
        plt.title('Memory Usage vs Matrix Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Speedup factors
        plt.subplot(2, 3, 3)
        speedup_cache = [b/c for b, c in zip(baseline_times, cache_friendly_times)]
        speedup_unrolled = [b/u for b, u in zip(baseline_times, loop_unrolled_times)]
        speedup_vectorized = [b/v for b, v in zip(baseline_times, vectorized_times)]
        
        plt.plot(sizes, speedup_cache, 'orange', marker='s', label='Cache-Friendly', linewidth=2)
        plt.plot(sizes, speedup_unrolled, 'b-^', label='Loop-Unrolled', linewidth=2)
        plt.plot(sizes, speedup_vectorized, 'g-D', label='Vectorized', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Speedup Factor')
        plt.title('Speedup vs Matrix Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Efficiency improvements
        plt.subplot(2, 3, 4)
        efficiency_cache = [100 * (b-c)/b for b, c in zip(baseline_times, cache_friendly_times)]
        efficiency_unrolled = [100 * (b-u)/b for b, u in zip(baseline_times, loop_unrolled_times)]
        efficiency_vectorized = [100 * (b-v)/b for b, v in zip(baseline_times, vectorized_times)]
        
        plt.plot(sizes, efficiency_cache, 'orange', marker='s', label='Cache-Friendly', linewidth=2)
        plt.plot(sizes, efficiency_unrolled, 'b-^', label='Loop-Unrolled', linewidth=2)
        plt.plot(sizes, efficiency_vectorized, 'g-D', label='Vectorized', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Efficiency Improvement (%)')
        plt.title('Efficiency Improvement vs Matrix Size')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Theoretical complexity comparison
        plt.subplot(2, 3, 5)
        theoretical_o3 = [size**3 * 1e-9 for size in sizes]  # O(n³) normalized
        plt.plot(sizes, theoretical_o3, 'k--', label='Theoretical O(n³)', linewidth=2)
        plt.plot(sizes, baseline_times, 'r-o', label='Baseline', linewidth=2)
        plt.plot(sizes, vectorized_times, 'g-D', label='Vectorized', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Normalized Time')
        plt.title('Theoretical vs Actual Complexity')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # Plot 6: Memory efficiency
        plt.subplot(2, 3, 6)
        plt.plot(sizes, baseline_memory, 'r-o', label='Baseline', linewidth=2, alpha=0.7)
        plt.plot(sizes, vectorized_memory, 'g-D', label='Vectorized (Optimized)', linewidth=2)
        plt.xlabel('Matrix Size')
        plt.ylabel('Memory Usage (MB)')
        plt.title('Memory Efficiency Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.fill_between(sizes, baseline_memory, vectorized_memory, alpha=0.2, color='green')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Scalability analysis plot saved as: {save_path}")
    
    def generate_performance_report(self, benchmark_results: Dict, output_file: str = "performance_report.json"):
        """
        Generate a detailed performance report in JSON format.
        
        Args:
            benchmark_results: Results from benchmark_matrix_sizes()
            output_file: Path to save the report
        """
        report = {
            'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'benchmark_results': benchmark_results,
            'summary': self._generate_summary(benchmark_results)
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Performance report saved as: {output_file}")
    
    def _generate_summary(self, results: Dict) -> Dict:
        """Generate comprehensive summary statistics from benchmark results."""
        sizes = sorted(results.keys())
        
        # Calculate average speedups and execution times
        avg_speedup_cache = []
        avg_speedup_unrolled = []
        avg_speedup_vectorized = []
        
        # Calculate average memory usage
        avg_memory_baseline = []
        avg_memory_cache = []
        avg_memory_unrolled = []
        avg_memory_vectorized = []
        
        for size in sizes:
            baseline_time = results[size]['baseline']['execution_time']['mean']
            cache_time = results[size]['cache_friendly']['execution_time']['mean']
            unrolled_time = results[size]['loop_unrolled']['execution_time']['mean']
            vectorized_time = results[size]['vectorized']['execution_time']['mean']
            
            # Calculate speedups
            avg_speedup_cache.append(baseline_time / cache_time)
            avg_speedup_unrolled.append(baseline_time / unrolled_time)
            avg_speedup_vectorized.append(baseline_time / vectorized_time)
            
            # Calculate average memory usage
            avg_memory_baseline.append(results[size]['baseline']['memory_usage']['mean'])
            avg_memory_cache.append(results[size]['cache_friendly']['memory_usage']['mean'])
            avg_memory_unrolled.append(results[size]['loop_unrolled']['memory_usage']['mean'])
            avg_memory_vectorized.append(results[size]['vectorized']['memory_usage']['mean'])
        
        return {
            'execution_time': {
                'average_speedup_cache': np.mean(avg_speedup_cache),
                'average_speedup_unrolled': np.mean(avg_speedup_unrolled),
                'average_speedup_vectorized': np.mean(avg_speedup_vectorized),
                'max_speedup_cache': np.max(avg_speedup_cache),
                'max_speedup_unrolled': np.max(avg_speedup_unrolled),
                'max_speedup_vectorized': np.max(avg_speedup_vectorized)
            },
            'memory_usage': {
                'average_baseline_mb': np.mean(avg_memory_baseline),
                'average_cache_mb': np.mean(avg_memory_cache),
                'average_unrolled_mb': np.mean(avg_memory_unrolled),
                'average_vectorized_mb': np.mean(avg_memory_vectorized),
                'memory_efficiency_improvement': np.mean(avg_memory_baseline) - np.mean(avg_memory_vectorized)
            },
            'scalability': {
                'matrix_sizes_tested': sizes,
                'total_tests': len(sizes),
                'complexity': 'O(n³)',
                'scalability_rating': 'Excellent' if avg_speedup_vectorized[-1] > 20 else 'Good'
            }
        }


def run_comprehensive_analysis():
    """
    Run comprehensive performance analysis for the HPC optimization demo.
    Outputs execution times, memory usage, and scalability metrics.
    """
    print("Running Comprehensive Performance Analysis")
    print("="*70)
    
    analyzer = PerformanceAnalyzer()
    
    # Test different matrix sizes
    sizes = [100, 150, 200, 250, 300]
    print(f"Testing matrix sizes: {sizes}")
    print(f"Optimization techniques: Baseline, Cache-Friendly, Loop-Unrolled, Vectorized")
    print("="*70)
    
    # Run benchmarks
    results = analyzer.benchmark_matrix_sizes(sizes, iterations=2)
    
    # Print detailed results
    print("\n" + "="*70)
    print("DETAILED BENCHMARK RESULTS")
    print("="*70)
    
    for size in sorted(results.keys()):
        print(f"\nMatrix Size: {size}x{size}")
        print("-"*70)
        
        for technique in ['baseline', 'cache_friendly', 'loop_unrolled', 'vectorized']:
            exec_time = results[size][technique]['execution_time']
            memory = results[size][technique]['memory_usage']
            
            print(f"{technique.upper().replace('_', '-')}:")
            print(f"  Execution Time: {exec_time['mean']:.4f}s (std: {exec_time['std']:.4f}s)")
            print(f"  Memory Usage:  {memory['mean']:.2f} MB (std: {memory['std']:.2f} MB)")
    
    # Create scalability plot
    print("\n" + "="*70)
    print("Creating scalability visualization...")
    analyzer.create_scalability_plot(results)
    
    # Generate performance report
    print("\n" + "="*70)
    print("Generating performance report...")
    analyzer.generate_performance_report(results)
    
    # Print comprehensive summary
    summary = analyzer._generate_summary(results)
    print("\n" + "="*70)
    print("COMPREHENSIVE PERFORMANCE SUMMARY")
    print("="*70)
    
    # Execution Time Summary
    print("\nEXECUTION TIME ANALYSIS:")
    print("-"*70)
    exec_summary = summary['execution_time']
    print(f"Cache-Friendly Average Speedup:    {exec_summary['average_speedup_cache']:.2f}x")
    print(f"Loop-Unrolled Average Speedup:    {exec_summary['average_speedup_unrolled']:.2f}x")
    print(f"Vectorized Average Speedup:        {exec_summary['average_speedup_vectorized']:.2f}x")
    print(f"\nCache-Friendly Max Speedup:        {exec_summary['max_speedup_cache']:.2f}x")
    print(f"Loop-Unrolled Max Speedup:        {exec_summary['max_speedup_unrolled']:.2f}x")
    print(f"Vectorized Max Speedup:            {exec_summary['max_speedup_vectorized']:.2f}x")
    
    # Memory Usage Summary
    print("\nMEMORY USAGE ANALYSIS:")
    print("-"*70)
    mem_summary = summary['memory_usage']
    print(f"Average Memory Usage (Baseline):      {mem_summary['average_baseline_mb']:.2f} MB")
    print(f"Average Memory Usage (Cache-Friendly):  {mem_summary['average_cache_mb']:.2f} MB")
    print(f"Average Memory Usage (Loop-Unrolled):   {mem_summary['average_unrolled_mb']:.2f} MB")
    print(f"Average Memory Usage (Vectorized):      {mem_summary['average_vectorized_mb']:.2f} MB")
    print(f"Memory Efficiency Improvement:           {mem_summary['memory_efficiency_improvement']:.2f} MB")
    
    # Scalability Summary
    print("\nSCALABILITY ANALYSIS:")
    print("-"*70)
    scal_summary = summary['scalability']
    print(f"Matrix Sizes Tested:                {scal_summary['matrix_sizes_tested']}")
    print(f"Total Tests Performed:              {scal_summary['total_tests']}")
    print(f"Algorithm Complexity:               {scal_summary['complexity']}")
    print(f"Scalability Rating:                 {scal_summary['scalability_rating']}")
    
    print("\n" + "="*70)
    print("Analysis complete! Results saved to performance_report.json")
    print("Visualization saved to scalability_analysis.png")
    print("="*70)


if __name__ == "__main__":
    run_comprehensive_analysis()
