"""
Nonlinear system dataset generation script.
Generates a dataset containing nonlinear systems and automatically performs
Jacobian linearization.
"""

import json
import random
import numpy as np
import sys
import os

# Add parent directory to path to import util_linearization
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util_linearization import linearize_nonlinear_system
import control as ctrl


def generate_nonlinear_system_dataset(num_samples: int, scenario: str = "moderate") -> list:
    """
    Generate a nonlinear system dataset.
    
    Args:
        num_samples: Number of samples to generate.
        scenario: Scenario type ("fast", "moderate", "slow").
    
    Returns:
        A list of dictionaries containing nonlinear system information.
    """
    dataset = []
    
    for i in range(num_samples):
        # Randomly choose nonlinear system type
        system_type = random.choice(['van_der_pol', 'pendulum', 'quadratic', 'cubic', 'duffing'])
        
        if system_type == 'van_der_pol':
            # Van der Pol oscillator: dx/dt = y, dy/dt = -x + mu*(1-x^2)*y + u
            mu = round(random.uniform(0.1, 2.0), 3)
            # Choose equilibrium point (usually near the origin)
            x_eq = round(random.uniform(-0.5, 0.5), 3)
            y_eq = 0.0
            u_eq = round(x_eq, 3)  # Input at the equilibrium point
            
            nonlinear_info = {
                "type": "van_der_pol",
                "equations": {
                    "dx": "y",
                    "dy": f"-x + {mu}*(1-x**2)*y + u"
                },
                "equilibrium_point": {"x": x_eq, "y": y_eq, "u": u_eq},
                "parameters": {"mu": mu},
                "output": "x"  # Output is the first state
            }
            
        elif system_type == 'pendulum':
            # Pendulum (linearized version): dx/dt = y, dy/dt = sin(x) + u
            # Choose a working point near 0 (stable point)
            x_eq = round(random.uniform(-0.3, 0.3), 3)
            y_eq = 0.0
            u_eq = round(-np.sin(x_eq), 3)
            
            nonlinear_info = {
                "type": "pendulum",
                "equations": {
                    "dx": "y",
                    "dy": "sin(x) + u"
                },
                "equilibrium_point": {"x": x_eq, "y": y_eq, "u": u_eq},
                "parameters": {},
                "output": "x"
            }
            
        elif system_type == 'quadratic':
            # Quadratic nonlinear system: dx/dt = -x + x^2 + u, y = x
            x_eq = round(random.uniform(0.1, 1.0), 3)
            u_eq = round(x_eq - x_eq**2, 3)  # Equilibrium: u = x - x^2
            
            nonlinear_info = {
                "type": "quadratic",
                "equations": {
                    "dx": "-x + x**2 + u"
                },
                "equilibrium_point": {"x": x_eq, "u": u_eq},
                "parameters": {},
                "output": "x"
            }
            
        elif system_type == 'cubic':
            # Cubic nonlinear system: dx/dt = -x^3 + u, y = x
            x_eq = round(random.uniform(0.1, 1.0), 3)
            u_eq = round(x_eq**3, 3)  # Equilibrium: u = x^3
            
            nonlinear_info = {
                "type": "cubic",
                "equations": {
                    "dx": "-x**3 + u"
                },
                "equilibrium_point": {"x": x_eq, "u": u_eq},
                "parameters": {},
                "output": "x"
            }
            
        elif system_type == 'duffing':
            # Duffing oscillator: dx/dt = y, dy/dt = -x - x^3 - delta*y + u
            delta = round(random.uniform(0.1, 1.0), 3)
            x_eq = round(random.uniform(-0.5, 0.5), 3)
            y_eq = 0.0
            u_eq = round(x_eq + x_eq**3, 3)
            
            nonlinear_info = {
                "type": "duffing",
                "equations": {
                    "dx": "y",
                    "dy": f"-x - x**3 - {delta}*y + u"
                },
                "equilibrium_point": {"x": x_eq, "y": y_eq, "u": u_eq},
                "parameters": {"delta": delta},
                "output": "x"
            }
        
        # Linearize the system
        try:
            num, den = linearize_nonlinear_system(nonlinear_info)
            
            # Create transfer function to compute system characteristics
            G = ctrl.TransferFunction(num, den)
            
            # Compute system time constant (for setting performance metrics)
            poles = ctrl.poles(G)
            real_poles = np.real(poles)
            if len(real_poles) > 0 and np.all(real_poles < 0):
                # Stable system, use the slowest pole
                slowest_pole = np.min(np.abs(real_poles))
                time_constant = 1.0 / slowest_pole if slowest_pole > 0 else 1.0
            else:
                time_constant = 1.0
            
            # Set performance metrics based on scenario
            # Avoid unrealistically tiny rise-time specs (numerical / modeling artifacts).
            tr_floor = 1e-3
            if scenario == "fast":
                rise_time_min = round(max(tr_floor, random.uniform(0, 0.1 * time_constant)), 6)
                rise_time_max = round(max(tr_floor, random.uniform(0.3 * time_constant, 0.5 * time_constant)), 6)
            elif scenario == "slow":
                rise_time_min = round(max(tr_floor, random.uniform(5 * time_constant, 10 * time_constant)), 6)
                rise_time_max = round(max(tr_floor, random.uniform(20 * time_constant, 30 * time_constant)), 6)
            else:  # moderate
                rise_time_min = round(max(tr_floor, random.uniform(0.5 * time_constant, 2 * time_constant)), 6)
                rise_time_max = round(max(tr_floor, random.uniform(3 * time_constant, 5 * time_constant)), 6)
            if rise_time_max < rise_time_min:
                rise_time_max = rise_time_min
            
            # Set other performance metrics
            phase_margin_min = round(random.uniform(45, 90), 3)
            stability_margin_min = 0.3  # Standard robust design target
            ITAE_max = round(random.uniform(0.1, 10.0), 6)
            
            system_data = {
                "id": i,
                "is_nonlinear": True,  # Mark as nonlinear system
                "nonlinear_info": nonlinear_info,
                "num": num,  # Numerator of linearized transfer function
                "den": den,  # Denominator of linearized transfer function
                "phase_margin_min": phase_margin_min,
                "steadystate_error_max": 0.0001,
                "metadata": f"Nonlinear system ({system_type}) linearized at equilibrium point",
                "scenario": scenario,
                "stability_margin_min": stability_margin_min,
                "rise_time_min": rise_time_min,
                "rise_time_max": rise_time_max,
                "ITAE_max": ITAE_max
            }
            
            dataset.append(system_data)
            
        except Exception as e:
            print(f"Error generating system {i} (type: {system_type}): {e}")
            continue
    
    return dataset


def generate_nonlinear_dataset_all_scenarios(num_samples_per_scenario: int = 50) -> dict:
    """
    生成所有场景的非线性系统数据集
    
    参数：
        num_samples_per_scenario: 每个场景的样本数量
    
    返回：
        包含所有场景数据集的字典
    """
    datasets = {}
    
    for scenario in ["fast", "moderate", "slow"]:
        print(f"Generating {num_samples_per_scenario} nonlinear systems for scenario: {scenario}")
        dataset = generate_nonlinear_system_dataset(num_samples_per_scenario, scenario)
        datasets[scenario] = dataset
        print(f"  Generated {len(dataset)} systems")
    
    return datasets


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate nonlinear system dataset')
    parser.add_argument('--num_samples', type=int, default=50, help='Number of samples per scenario')
    parser.add_argument('--scenario', type=str, default=None, 
                       choices=['fast', 'moderate', 'slow', 'all'],
                       help='Scenario type (default: all)')
    parser.add_argument('--output_dir', type=str, default='.', 
                       help='Output directory (default: current directory)')
    
    args = parser.parse_args()
    
    if args.scenario == 'all' or args.scenario is None:
        # 生成所有场景
        datasets = generate_nonlinear_dataset_all_scenarios(args.num_samples)
        
        for scenario, dataset in datasets.items():
            output_file = os.path.join(args.output_dir, f"nonlinear_{scenario}_data.json")
            with open(output_file, 'w') as f:
                json.dump(dataset, f, indent=4)
            print(f"Saved {len(dataset)} systems to {output_file}")
    else:
        # 生成单个场景
        dataset = generate_nonlinear_system_dataset(args.num_samples, args.scenario)
        output_file = os.path.join(args.output_dir, f"nonlinear_{args.scenario}_data.json")
        with open(output_file, 'w') as f:
            json.dump(dataset, f, indent=4)
        print(f"Saved {len(dataset)} systems to {output_file}")
