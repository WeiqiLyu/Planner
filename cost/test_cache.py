"""
Test the correctness of the caching mechanism.
Verify that the cache does not cause bugs from using stale values.
"""

import torch
import os
import sys

current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from utils.track_interpolante import CentreLine
from cost.mpcc_cost import create_mpcc_cost

def test_cost_with_cache():
    """
    Simulate a realistic usage scenario
    - Simulate multiple forward passes during optimization
    - Each forward pass uses a different xu
    """
    print("="*70)
    print("Realistic usage: multiple forward passes")
    print("="*70)

    
    weights = torch.tensor([1.0, 1.0], dtype=torch.float64)
    cost_spec = ['contouring', 'lag']
    mpcc = create_mpcc_cost('dynamic', cost_spec, weights, dt=0.1)

    centerline = CentreLine(map_name='big_track_new')
    
    costs = []
    for i in range(5):
        # Each iteration uses a different xu
        xu = torch.randn((10, 1, 11), dtype=torch.float64) * (i + 1)

        # Compute cost
        cost = mpcc(xu, keep_components=False, centerline=centerline)
        costs.append(cost.mean().item())
        
        print(f"Iteration {i+1}: cost = {costs[-1]:.6f}, "
              f"centerline called {centerline.call_count} times total")
    
    # Validation: centerline should be called once per iteration (since xu changes)
    expected_calls = 5  # One forward call per iteration
    if centerline.call_count == expected_calls:
        print(f"PASS: centerline called {expected_calls} times for {expected_calls} iterations")
    else:
        print(f"FAIL: Expected {expected_calls} calls, got {centerline.call_count}")
    
    # Validation: different xu should produce different costs
    if len(set(costs)) == len(costs):
        print("PASS: Each iteration produces different cost (no stale cache)")
    else:
        print("FAIL: Some iterations produced the same cost (stale cache bug!)")
    
    print()


if __name__ == "__main__":
    print("\n" + "CACHE CORRECTNESS TEST SUITE" + "\n")
    test_cost_with_cache()
