"""
Convert ControlEval dataset to ControlEval_new_metrics format.

This script converts the old metrics (gain_margin, settling_time, overshoot) 
to new metrics (stability_margin, rise_time, ITAE) based on control theory principles.

Academic References:
1. Rise Time vs Settling Time: For second-order systems, the relationship depends on 
   damping ratio (ζ). For typical underdamped systems (0.5 < ζ < 0.8):
   - Rise Time ≈ Settling Time / (2.5 to 4.0)
   - This is based on standard control theory: 
     Tr ≈ 1.8/(ζ·ωn) and Ts ≈ 4/(ζ·ωn) for 2% settling
   
2. Stability Margin: The stability margin (SM) is related to gain margin (GM) and 
   phase margin (PM) through the relationship:
   - SM ≈ min(GM, PM/60) for robust stability
   - A conservative estimate: SM_min = 0.3 is reasonable for most systems
   
3. ITAE (Integral Time-weighted Absolute Error): Standard performance metric in 
   control engineering, calculated as ∫ t·|e(t)| dt where e(t) is the tracking error.

Author: Based on control theory principles
Date: 2024
"""

import json
import os
import numpy as np
import control as ctrl
from pathlib import Path

# Import utility functions from parent directory
import sys
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))
try:
    from util import compute_ITAE, clamp_rise_time_spec_pair
except ImportError:
    # Fallback: define compute_ITAE locally if import fails
    def compute_ITAE(sys, t_end=None, num_points=10000):
        """Compute ITAE locally if util import fails."""
        try:
            import numpy as np
            info = ctrl.step_info(sys)
            settling_time = info.get('SettlingTime', 5.0)
            if t_end is None:
                t_end = max(1.0, min(10.0, settling_time * 3))
            T = np.linspace(0, t_end, num_points)
            _, yout = ctrl.step_response(sys, T)
            error = 1 - yout
            integrand = T * np.abs(error)
            ITAE = np.trapz(integrand, T)
            return ITAE
        except Exception as e:
            print(f"Error computing ITAE: {e}")
            return float('inf')

    def clamp_rise_time_spec_pair(rise_time_min, rise_time_max, floor_s=None):
        """Local fallback if util import fails (keep conversion self-contained)."""
        fs = 1e-3 if floor_s is None else float(floor_s)
        if fs <= 0.0:
            return rise_time_min, rise_time_max
        mn = rise_time_min
        mx = rise_time_max
        if mn is None and mx is None:
            return mn, mx
        mn_f = float(mn) if mn is not None else None
        mx_f = float(mx) if mx is not None and mx != float("inf") else None
        if mn_f is not None and mn_f < fs:
            mn_f = fs
        if mx_f is not None and mx_f < fs:
            mx_f = fs
        if mn_f is not None and mx_f is not None and mn_f > mx_f:
            mx_f = mn_f
        mn_out = mn_f if mn is not None else mn
        if mx == float("inf"):
            return mn_out, mx
        mx_out = mx_f if mx is not None else mx
        return mn_out, mx_out


def estimate_rise_time_from_settling_time(settling_time_min, settling_time_max, 
                                         overshoot_max=None):
    """
    Estimate rise time from settling time based on control theory.
    
    Theory: For second-order underdamped systems (0.5 < ζ < 0.8):
    - Tr ≈ 1.8/(ζ·ωn) 
    - Ts ≈ 4/(ζ·ωn) for 2% settling
    - Therefore: Tr ≈ Ts × (1.8/4) ≈ Ts × 0.45
    
    For first-order systems:
    - Tr ≈ 2.2τ (where τ is time constant)
    - Ts ≈ 4τ
    - Therefore: Tr ≈ Ts × 0.55
    
    We use a conservative factor of 0.4 (between 0.45 and 0.55) to account for 
    various system types and ensure the rise time requirement is achievable.
    
    Args:
        settling_time_min: Minimum settling time
        settling_time_max: Maximum settling time
        overshoot_max: Maximum overshoot (optional, for refinement)
    
    Returns:
        tuple: (rise_time_min, rise_time_max)
    """
    # Base conversion factor based on control theory
    # For typical systems: Tr ≈ Ts × 0.4 (conservative estimate)
    conversion_factor = 0.4
    
    # Adjust based on overshoot if available
    # Higher overshoot typically means faster rise time relative to settling time
    if overshoot_max is not None and overshoot_max > 0:
        # Systems with overshoot tend to have Tr/Ts ratio around 0.3-0.35
        if overshoot_max > 10:
            conversion_factor = 0.35
        elif overshoot_max > 5:
            conversion_factor = 0.38
    
    rise_time_min = settling_time_min * conversion_factor
    rise_time_max = settling_time_max * conversion_factor
    
    return rise_time_min, rise_time_max


def compute_rise_time_from_system(num, den, tau=None):
    """
    Compute actual rise time from system transfer function.
    
    This is the most accurate method - directly computing rise time from 
    the closed-loop step response.
    
    Args:
        num: Numerator coefficients of plant transfer function
        den: Denominator coefficients of plant transfer function
        tau: Time delay (optional)
    
    Returns:
        tuple: (rise_time_min_estimate, rise_time_max_estimate) or None if computation fails
    """
    try:
        # Create plant transfer function
        G = ctrl.TransferFunction(num, den)
        
        # Add delay if present
        if tau is not None and tau > 0:
            pade_num, pade_den = ctrl.pade(tau, 5)
            delay_approx = ctrl.TransferFunction(pade_num, pade_den)
            G = G * delay_approx
        
        # Design a simple proportional controller to get closed-loop response
        # Use unity gain for initial estimate
        K = ctrl.TransferFunction([1], [1])
        L = G * K
        sys = ctrl.feedback(L, 1)
        
        # Get step response info
        info = ctrl.step_info(sys)
        rise_time = info.get('RiseTime', None)
        settling_time = info.get('SettlingTime', None)
        
        if rise_time is not None and not np.isnan(rise_time) and rise_time > 0:
            # Use actual rise time as baseline
            # Set bounds: min = 0.5×actual, max = 2.0×actual (reasonable range)
            rise_time_min = rise_time * 0.5
            rise_time_max = rise_time * 2.0
            return rise_time_min, rise_time_max
        else:
            # Fallback to settling time based estimate
            if settling_time is not None and not np.isnan(settling_time):
                return estimate_rise_time_from_settling_time(
                    settling_time * 0.5, settling_time * 2.0
                )
    except Exception as e:
        print(f"Warning: Could not compute rise time from system: {e}")
    
    return None


def compute_ITAE_from_system(num, den, tau=None):
    """
    Compute ITAE from system transfer function.
    
    ITAE = ∫ t·|e(t)| dt where e(t) = 1 - y(t) for step input.
    
    Args:
        num: Numerator coefficients
        den: Denominator coefficients
        tau: Time delay (optional)
    
    Returns:
        float: ITAE_max estimate or None
    """
    try:
        G = ctrl.TransferFunction(num, den)
        
        if tau is not None and tau > 0:
            pade_num, pade_den = ctrl.pade(tau, 5)
            delay_approx = ctrl.TransferFunction(pade_num, pade_den)
            G = G * delay_approx
        
        # Simple proportional controller
        K = ctrl.TransferFunction([1], [1])
        L = G * K
        sys = ctrl.feedback(L, 1)
        
        # Compute ITAE
        ITAE = compute_ITAE(sys)
        
        if ITAE is not None and not np.isnan(ITAE) and not np.isinf(ITAE) and ITAE > 0:
            # Set max as 2-3×actual for reasonable design space
            ITAE_max = ITAE * 2.5
            return ITAE_max
    except Exception as e:
        print(f"Warning: Could not compute ITAE from system: {e}")
    
    return None


def estimate_stability_margin_from_gain_margin(gain_margin_min):
    """
    Estimate stability margin from gain margin.
    
    Theory: Stability margin (SM) is a measure of robustness that combines
    gain margin and phase margin. A conservative relationship:
    - SM ≈ min(GM, PM/60) for robust stability
    - For systems with GM > 5, SM_min = 0.3 is a reasonable conservative value
    - For systems with GM < 5, SM_min = GM/20 provides a proportional estimate
    
    Args:
        gain_margin_min: Minimum gain margin
    
    Returns:
        float: Estimated stability_margin_min
    """
    # Conservative approach: use fixed value for robust systems
    # This is based on the observation that most well-designed systems
    # have stability margin around 0.3-0.5
    if gain_margin_min >= 5:
        return 0.3  # Standard robust design target
    else:
        # For less robust systems, scale proportionally
        return max(0.2, gain_margin_min / 20.0)


def convert_system_to_new_metrics(system_data, use_actual_computation=True):
    """
    Convert a single system from old metrics to new metrics.
    
    Args:
        system_data: Dictionary with old metrics format
        use_actual_computation: If True, compute metrics from system model;
                               If False, use estimation formulas
    
    Returns:
        dict: System data with new metrics
    """
    new_system = {
        'id': system_data.get('id'),
        'num': system_data.get('num'),
        'den': system_data.get('den'),
        'phase_margin_min': system_data.get('phase_margin_min'),
        'steadystate_error_max': system_data.get('steadystate_error_max', 0.0001),
        'metadata': system_data.get('metadata', ''),
        'scenario': system_data.get('scenario', '')
    }
    
    # Add tau if present (for systems with delay)
    if 'tau' in system_data:
        new_system['tau'] = system_data['tau']
    
    # Convert stability margin from gain margin
    gain_margin_min = system_data.get('gain_margin_min', 5.0)
    new_system['stability_margin_min'] = estimate_stability_margin_from_gain_margin(
        gain_margin_min
    )
    
    # Convert settling time to rise time
    settling_time_min = system_data.get('settling_time_min')
    settling_time_max = system_data.get('settling_time_max')
    overshoot_max = system_data.get('overshoot_max')
    
    if use_actual_computation:
        # Try to compute from actual system
        num = system_data.get('num', [1])
        den = system_data.get('den', [1, 1])
        tau = system_data.get('tau', None)
        
        rise_time_bounds = compute_rise_time_from_system(num, den, tau)
        
        if rise_time_bounds is not None:
            new_system['rise_time_min'], new_system['rise_time_max'] = rise_time_bounds
        else:
            # Fallback to estimation
            new_system['rise_time_min'], new_system['rise_time_max'] = \
                estimate_rise_time_from_settling_time(
                    settling_time_min, settling_time_max, overshoot_max
                )
    else:
        # Use estimation formula
        new_system['rise_time_min'], new_system['rise_time_max'] = \
            estimate_rise_time_from_settling_time(
                settling_time_min, settling_time_max, overshoot_max
            )

    new_system['rise_time_min'], new_system['rise_time_max'] = clamp_rise_time_spec_pair(
        new_system.get('rise_time_min'),
        new_system.get('rise_time_max'),
    )
    
    # Compute ITAE
    num = system_data.get('num', [1])
    den = system_data.get('den', [1, 1])
    tau = system_data.get('tau', None)
    
    ITAE_max = compute_ITAE_from_system(num, den, tau)
    
    if ITAE_max is not None:
        new_system['ITAE_max'] = ITAE_max
    else:
        # Fallback: estimate from rise time
        # Rough relationship: ITAE ≈ 0.5 × rise_time_max^2 for typical systems
        new_system['ITAE_max'] = 0.5 * new_system['rise_time_max'] ** 2
    
    return new_system


def convert_dataset_file(input_file, output_file, use_actual_computation=True):
    """
    Convert an entire dataset file from old to new metrics format.
    
    Args:
        input_file: Path to input JSON file (old format)
        output_file: Path to output JSON file (new format)
        use_actual_computation: Whether to compute metrics from system models
    """
    print(f"Converting {input_file} to {output_file}...")
    
    with open(input_file, 'r') as f:
        old_dataset = json.load(f)
    
    new_dataset = []
    
    for i, system in enumerate(old_dataset):
        try:
            new_system = convert_system_to_new_metrics(
                system, use_actual_computation=use_actual_computation
            )
            new_dataset.append(new_system)
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(old_dataset)} systems...")
        except Exception as e:
            print(f"  Error processing system {i}: {e}")
            continue
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Save new dataset
    with open(output_file, 'w') as f:
        json.dump(new_dataset, f, indent=4)
    
    print(f"  Successfully converted {len(new_dataset)} systems to {output_file}")


def main():
    """Main conversion function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert ControlEval dataset to ControlEval_new_metrics format'
    )
    parser.add_argument(
        '--use-computation',
        action='store_true',
        help='Use actual system computation (more accurate but slower). Default: False (use estimation)'
    )
    parser.add_argument(
        '--file',
        type=str,
        help='Convert a specific file only (optional)'
    )
    
    args = parser.parse_args()
    
    # Get paths
    base_dir = Path(__file__).parent
    input_dir = base_dir  # ControlEval directory
    output_dir = base_dir.parent / "ControlEval_new_metrics"
    
    # Ensure output directory exists
    output_dir.mkdir(exist_ok=True)
    
    # List of dataset files to convert
    dataset_files = [
        "first_order_stable_fast_data.json",
        "first_order_stable_moderate_data.json",
        "first_order_stable_slow_data.json",
        "first_order_unstable_data.json",
        "first_order_w_delay_data.json",
        "second_order_stable_fast_data.json",
        "second_order_stable_moderate_data.json",
        "second_order_stable_slow_data.json",
        "second_order_unstable_data.json",
        "higher_order_data.json"
    ]
    
    print("=" * 60)
    print("ControlEval to ControlEval_new_metrics Converter")
    print("=" * 60)
    print("\nThis converter uses control theory principles:")
    print("1. Rise Time: Computed from system step response or estimated from Settling Time")
    print("2. Stability Margin: Estimated from Gain Margin (conservative: 0.3 for GM≥5)")
    print("3. ITAE: Computed from system step response")
    print("\n" + "=" * 60 + "\n")
    
    # Use command line argument or default to estimation
    use_computation = args.use_computation
    
    if use_computation:
        print("Mode: Using actual system computation (more accurate)")
    else:
        print("Mode: Using estimation formulas (faster)")
    print()
    
    # Filter files if specific file requested
    if args.file:
        if args.file in dataset_files:
            dataset_files = [args.file]
        else:
            print(f"Warning: File '{args.file}' not in dataset list. Converting all files.")
    
    # Convert each file
    for filename in dataset_files:
        input_file = input_dir / filename
        output_file = output_dir / filename
        
        if input_file.exists():
            convert_dataset_file(input_file, output_file, use_computation)
        else:
            print(f"Warning: {input_file} not found, skipping...")
    
    print("\n" + "=" * 60)
    print("Conversion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
