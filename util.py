import os
import numpy as np
import control as ctrl
import math
import cvxpy as cp
from typing import Optional, Tuple, Union

# "lmi" = Lyapunov LMI (with pole fallback in util); "poles" = closed-loop poles only (w/o LMI ablation)
STABILITY_CHECK_MODE: str = os.environ.get("STABILITY_CHECK_MODE", "lmi")

# Benchmark-only floor for rise-time *specifications* (rise_time_min / rise_time_max in JSON).
# Tiny values (e.g. <1e-6 s) come from idealized LTI conversions / numerical artifacts and are
# not meaningful as physical timing requirements for the macroscopic plants in ControlEval.
RISE_TIME_SPEC_FLOOR_S: float = float(os.environ.get("RISE_TIME_SPEC_FLOOR_S", "1e-3"))


def clamp_rise_time_spec_pair(
    rise_time_min: Optional[Union[float, int]],
    rise_time_max: Optional[Union[float, int]],
    floor_s: Optional[float] = None,
) -> Tuple[Optional[float], Optional[Union[float, int]]]:
    """
    Clamp (rise_time_min, rise_time_max) so the lower spec is not unrealistically small.

    - If max is finite and ends up < floor, expand max to at least floor.
    - If max is inf, only min is clamped (one-sided upper-bound tasks are unchanged).
    """
    fs = RISE_TIME_SPEC_FLOOR_S if floor_s is None else float(floor_s)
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


def sanitize_new_metrics_thresholds(thresholds: dict) -> None:
    """In-place clamp of rise-time bounds inside thresholds dict used by main_langgraph / scoring."""
    rt = thresholds.get("rise_time")
    if not isinstance(rt, dict):
        return
    mn = rt.get("min", None)
    mx = rt.get("max", None)
    mn2, mx2 = clamp_rise_time_spec_pair(mn, mx)
    if mn2 is not None:
        rt["min"] = mn2
    if mx2 is not None:
        rt["max"] = mx2


def _stability_poles_only(T) -> bool:
    """Strict pole-based stability check (no LMI)."""
    poles = ctrl.poles(T)
    return bool(np.all(np.real(poles) < -0.01))


def check_stability(omega_L, beta_b, num, den):
    """
    Check stability using LMI methods (based on Lyapunov theory).
    """
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Final controller
    K = K_p * Ki 
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    T = ctrl.feedback(L, 1)

    if STABILITY_CHECK_MODE == "poles":
        return _stability_poles_only(T)

    # Convert to state-space representation
    try:
        sys_ss = ctrl.tf2ss(T)
        A_cl = np.array(sys_ss.A)
        n = A_cl.shape[0]
        
        # Define LMI optimization problem
        P = cp.Variable((n, n), symmetric=True)
        
        # Constraints:
        # 1. P > 0 (positive definite)
        # 2. A^T*P + P*A < 0 (Lyapunov inequality)
        constraints = [
            P >> 0,  # P is positive definite
            A_cl.T @ P + P @ A_cl << 0  # Lyapunov LMI
        ]
        
        # Objective: minimize the trace of P
        objective = cp.Minimize(cp.trace(P))
        problem = cp.Problem(objective, constraints)
        
        # Solve LMI feasibility problem
        problem.solve(solver=cp.SCS, verbose=False)
        
        # If the problem has a feasible solution, the system is stable
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return True
        else:
            # If LMI has no solution, fall back to pole-based check
            poles = ctrl.poles(T)
            return np.all(np.real(poles) < -0.01)
    except Exception as e:
        # If conversion or solving fails, fall back to pole-based check
        poles = ctrl.poles(T)
        return np.all(np.real(poles) < -0.01)

def check_stability_pid(omega_L, beta_b, beta_l, num, den):
    """
    Check stability of a PID controller using LMI methods.
    """
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Add a lead compensator with adjusted beta
    if beta_l != "NA":
        Kl = ctrl.TransferFunction([beta_l, omega_L], [1, beta_l * omega_L])
    else:
        Kl = 1
    # Final controller
    K = K_p * Ki * Kl
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    T = ctrl.feedback(L, 1)

    if STABILITY_CHECK_MODE == "poles":
        return _stability_poles_only(T)

    # Convert to state-space representation
    try:
        sys_ss = ctrl.tf2ss(T)
        A_cl = np.array(sys_ss.A)
        n = A_cl.shape[0]
        
        # Define LMI optimization problem
        P = cp.Variable((n, n), symmetric=True)
        
        # Constraints
        constraints = [
            P >> 0,  # P is positive definite
            A_cl.T @ P + P @ A_cl << 0  # Lyapunov LMI
        ]
        
        # Objective
        objective = cp.Minimize(cp.trace(P))
        problem = cp.Problem(objective, constraints)
        
        # Solve LMI feasibility problem
        problem.solve(solver=cp.SCS, verbose=False)
        
        # If the problem has a feasible solution, the system is stable
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return True
        else:
            # If LMI has no solution, fall back to pole-based check
            poles = ctrl.poles(T)
            return np.all(np.real(poles) < -0.01)
    except Exception as e:
        # If conversion or solving fails, fall back to pole-based check
        poles = ctrl.poles(T)
        return np.all(np.real(poles) < -0.01)

def loop_shaping(omega_L, beta_b, num, den):
    # Define the transfer function G(s)
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Final controller
    K = K_p * Ki 
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    # Get the step response of the closed-loop system T(s)
    T_out, T_time = ctrl.step_response(sys)
    T = np.linspace(0, 500, 10000)  # More time points for better resolution
    info = ctrl.step_info(sys)
    # Gain margin and phase margin
    gm, pm, wg, wp = ctrl.margin(L)
    # Steady-state error (assuming unit step input)
    ess = 1 / (1 + np.abs(ctrl.dcgain(L)))
    return gm, pm, info['RiseTime'], info['SettlingTime'], info['Overshoot'], ess



def check_stability_baseline(K_num, K_den, num, den):
    """
    Check stability of a baseline controller using LMI methods.
    """
    G = ctrl.TransferFunction(num, den)
    # Define the transfer function K(s)
    K = ctrl.TransferFunction(K_num, K_den)
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    T = ctrl.feedback(L, 1)
    
    # Convert to state-space representation
    try:
        sys_ss = ctrl.tf2ss(T)
        A_cl = np.array(sys_ss.A)
        n = A_cl.shape[0]
        
        # Define LMI optimization problem
        P = cp.Variable((n, n), symmetric=True)
        
        # Constraints
        constraints = [
            P >> 0,  # P is positive definite
            A_cl.T @ P + P @ A_cl << 0  # Lyapunov LMI
        ]
        
        # Objective
        objective = cp.Minimize(cp.trace(P))
        problem = cp.Problem(objective, constraints)
        
        # Solve LMI feasibility problem
        problem.solve(solver=cp.SCS, verbose=False)
        
        # If the problem has a feasible solution, the system is stable
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return True
        else:
            # If LMI has no solution, fall back to pole-based check
            poles = ctrl.poles(T)
            return np.all(np.real(poles) < -0.001)
    except Exception as e:
        # If conversion or solving fails, fall back to pole-based check
        poles = ctrl.poles(T)
        return np.all(np.real(poles) < -0.001)



def compute_settling_time(sys, tol=0.02):
    # Generate the step response
    T, yout = ctrl.step_response(sys,T=20)
    
    # Approximate the final value as the last value in the response
    final_value = yout[-1]
    
    # Determine the tolerance band (e.g., 2% of the final value)
    lower_bound = final_value * (1 - tol)
    upper_bound = final_value * (1 + tol)
    
    # Find the time index where the response enters the tolerance band and stays within it
    for i in range(len(yout)):
        if np.all(yout[i:] >= lower_bound) and np.all(yout[i:] <= upper_bound):
            settling_time = T[i]
            return settling_time
    
    # If the settling time is not found, return None or an indication of failure
    return None

def performance_eval(K_num, K_den, num, den):
    # Define the transfer function G(s)
    G = ctrl.TransferFunction(num, den)
    # Define the transfer function K(s)
    K = ctrl.TransferFunction(K_num, K_den)
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    # # Get the step response of the closed-loop system T(s)
    # T_out, T_time = ctrl.step_response(sys)
    # # print(T_out)
    # T = 50000

    info = ctrl.step_info(sys)
    # Gain margin and phase margin
    gm, pm, wg, wp = ctrl.margin(L)
    # Steady-state error (assuming unit step input)
    ess = 1 / (1 + np.abs(ctrl.dcgain(L)))
    # SettlingTime = compute_settling_time(sys)
    return gm, pm, info['SettlingTime']





def loop_shaping_pid(omega_L, beta_b, beta_l, num, den):
    # Define the transfer function G(s)
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Add a lead compensator with adjusted beta
    if beta_l != "NA":
        Kl = ctrl.TransferFunction([beta_l, omega_L], [1, beta_l * omega_L])
    else:
        Kl = 1
    # Final controller
    K = K_p * Ki * Kl
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    # Get the step response of the closed-loop system T(s)
    T_out, T_time = ctrl.step_response(sys)
    info = ctrl.step_info(sys, 200)
    # Gain margin and phase margin
    gm, pm, wg, wp = ctrl.margin(L)
    # Steady-state error (assuming unit step input)
    ess = 1 / (1 + np.abs(ctrl.dcgain(L)))
    return gm, pm, info['RiseTime'], info['SettlingTime'], info['Overshoot'], ess


def feedback_prompt(design_memory, thresholds):
    designs = design_memory.get_all_designs()
    prompt = "Here are the designs and their performances:\n"
    
    for i, design in enumerate(designs, 1):
        parameters = ', '.join(f"{key}={value}" for key, value in design['parameters'].items())
        performance = ', '.join(f"{key}={value}" if value != "unstable" else "unstable" for key, value in design['performance'].items())
        
        # Check against thresholds and generate feedback
        feedback = []
        if "unstable" in design['performance'].values():
            feedback.append("Your design is unstable, there are unstable poles. Please redesign!")
        else:
            for metric, specs in thresholds.items():
                value = design['performance'].get(metric)
                if value is not None:
                    if 'min' in specs and value < specs['min']:
                        feedback.append(specs['message'])
                    elif 'max' in specs and value > specs['max']:
                        feedback.append(specs['message'])

        prompt += f"### Design {i}\nParameters: {parameters}\nPerformance: {performance}\n"
        if feedback:
            prompt += "Feedback: " + " ".join(feedback) + "\n"
        prompt += "\n"
        
    prompt += "Based on the above designs, what improvements would you suggest for the next iteration?"
    return prompt


def feedback_prompt_wo_history(design_memory, thresholds):
    designs = design_memory.get_all_designs()
    prompt = "Here are the history designs and the feedbacks based on the previsous designs:\n"
    
    for i, design in enumerate(designs, 1):
        parameters = ', '.join(f"{key}={value}" for key, value in design['parameters'].items())
        performance = ', '.join(f"{key}={value}" if value != "unstable" else "unstable" for key, value in design['performance'].items())
        
        # Check against thresholds and generate feedback
        feedback = []
        if "unstable" in design['performance'].values():
            feedback.append("Your design is unstable, there are unstable poles. Please redesign!")
        else:
            for metric, specs in thresholds.items():
                value = design['performance'].get(metric)
                if value is not None:
                    if 'min' in specs and value < specs['min']:
                        feedback.append(specs['message'])
                    elif 'max' in specs and value > specs['max']:
                        feedback.append(specs['message'])

        prompt += f"### Design {i}\nParameters: {parameters}\n"
        if feedback:
            prompt += "Feedback: " + " ".join(feedback) + "\n"
        prompt += "\n"
        
    prompt += "Based on the above designs, what improvements would you suggest for the next iteration?"
    return prompt



def feedback_prompt_wo_feedback(design_memory, thresholds):
    designs = design_memory.get_all_designs()
    prompt = "Here are the history designs:\n"
    
    for i, design in enumerate(designs, 1):
        parameters = ', '.join(f"{key}={value}" for key, value in design['parameters'].items())
        performance = ', '.join(f"{key}={value}" if value != "unstable" else "unstable" for key, value in design['performance'].items())
        
        # Check against thresholds and generate feedback
        feedback = []
        if "unstable" in design['performance'].values():
            feedback.append("Your design is unstable, there are unstable poles. Please redesign!")
        else:
            for metric, specs in thresholds.items():
                value = design['performance'].get(metric)
                if value is not None:
                    if 'min' in specs and value < specs['min']:
                        feedback.append(specs['message'])
                    elif 'max' in specs and value > specs['max']:
                        feedback.append(specs['message'])

        prompt += f"### Design {i}\nParameters: {parameters}\nPerformance: {performance}\n"
        
    prompt += "Based on the above designs, what improvements would you suggest for the next iteration?"
    return prompt


def loop_shaping_w_delay(omega_L, beta_b, num, den, tau):
    # Define the transfer function G(s)
    G = ctrl.TransferFunction(num, den)
    
    # Use Pade approximation for the time delay
    pade_num, pade_den = ctrl.pade(tau, 5)  # 5th-order Pade approximation
    delay_approx = ctrl.TransferFunction(pade_num, pade_den)
    
    # Incorporate the delay into the transfer function G(s)
    G_delayed = G * delay_approx
    
    # Calculate |G(jω_L)| with the delay included
    mag_c, phase_c, _ = ctrl.frequency_response(G_delayed, omega_L)
    
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b * beta_b + 1), 0])

    # if beta_l != "NA":
    #     Kl = ctrl.TransferFunction([beta_l, omega_L], [1, beta_l * omega_L])
    # else:
    #     Kl = 1
    
    # Final controller
    K = K_p * Ki 
    
    # Performance Check
    L = G_delayed * K
    
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    

    # Step response information
    info = ctrl.step_info(sys)
    
    # Gain margin and phase margin
    gm, pm, wg, wp = ctrl.margin(L)
    
    # Steady-state error (assuming unit step input)
    ess = 1 / (1 + np.abs(ctrl.dcgain(L)))
    
    return gm, pm, info['RiseTime'], info['SettlingTime'], info['Overshoot'], ess




def performance_eval_w_delay(K_num, K_den, num, den, tau):
    # Define the transfer function G(s)
    G = ctrl.TransferFunction(num, den)

    # Use Pade approximation for the time delay
    pade_num, pade_den = ctrl.pade(tau, 5)  # 5th-order Pade approximation
    delay_approx = ctrl.TransferFunction(pade_num, pade_den)

    G = G * delay_approx
    # Define the transfer function K(s)
    K = ctrl.TransferFunction(K_num, K_den)
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    # # Get the step response of the closed-loop system T(s)
    # T_out, T_time = ctrl.step_response(sys)
    # # print(T_out)
    # T = 50000

    try:
        # Try to compute the step info
        info = ctrl.step_info(sys, 200)
        settling_time = info['SettlingTime']
    except Exception as e:
        # If an error occurs, print the error message and return None or a default value
        print(f"An error occurred while calculating step info: {e}")
        settling_time = 10e5

    # Gain margin and phase margin
    gm, pm, wg, wp = ctrl.margin(L)
    # Steady-state error (assuming unit step input)
    ess = 1 / (1 + np.abs(ctrl.dcgain(L)))
    # SettlingTime = compute_settling_time(sys)
    return gm, pm, settling_time


def compute_ITAE(sys, rise_time=None, t_end=None, num_points=10000):
    """
    Compute Integral Time Absolute Error (ITAE) for a step response.
    ITAE = ∫ t * |e(t)| dt, where e(t) is the error (1 - y(t))

    Integration horizon is determined from rise_time (10x rise_time),
    clamped to [1, 10] seconds.
    """
    try:
        # Determine integration upper bound from rise_time
        if t_end is None:
            if rise_time is not None:
                t_end = max(1.0, min(10.0, rise_time * 10))
            else:
                t_end = 10.0
        
        # Generate time vector
        T = np.linspace(0, t_end, num_points)
        
        # Generate step response
        _, yout = ctrl.step_response(sys, T)
        
        # Compute error: e(t) = 1 - y(t)
        error = 1 - yout
        
        # Compute ITAE: ∫ t * |e(t)| dt
        # Use trapezoidal integration
        integrand = T * np.abs(error)
        ITAE = np.trapz(integrand, T)
        
        return ITAE
    except Exception as e:
        print(f"Error computing ITAE: {e}")
        import traceback
        traceback.print_exc()
        return float('inf')


def loop_shaping_new_metrics(omega_L, beta_b, num, den):
    """
    Compute new metrics: stability margin, phase margin, rise time, ITAE
    """
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Final controller
    K = K_p * Ki 
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    
    # Get step response info
    info = ctrl.step_info(sys)
    rise_time = info['RiseTime']

    # Get stability margins (includes phase margin and stability margin)
    gm, pm, sm, wpc, wgc, wms = ctrl.stability_margins(L)

    # ITAE
    ITAE = compute_ITAE(sys, rise_time=rise_time)

    return sm, pm, rise_time, ITAE


def loop_shaping_pid_new_metrics(omega_L, beta_b, beta_l, num, den):
    """
    Compute new metrics for PID controller: stability margin, phase margin, rise time, ITAE
    """
    G = ctrl.TransferFunction(num, den)
    # Calculate |G(jω_c)|
    mag_c, phase_c, _ = ctrl.frequency_response(G, omega_L)
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b*beta_b + 1), 0])
    # Add a lead compensator with adjusted beta
    if beta_l != "NA":
        Kl = ctrl.TransferFunction([beta_l, omega_L], [1, beta_l * omega_L])
    else:
        Kl = 1
    # Final controller
    K = K_p * Ki * Kl
    # Performance Check
    L = G * K
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    
    # Get step response info
    info = ctrl.step_info(sys, 200)
    rise_time = info['RiseTime']

    # Get stability margins (includes phase margin and stability margin)
    gm, pm, sm, wpc, wgc, wms = ctrl.stability_margins(L)

    # ITAE
    ITAE = compute_ITAE(sys, rise_time=rise_time)

    return sm, pm, rise_time, ITAE


def loop_shaping_w_delay_new_metrics(omega_L, beta_b, num, den, tau):
    """
    Compute new metrics for system with delay: stability margin, phase margin, rise time, ITAE
    """
    G = ctrl.TransferFunction(num, den)
    
    # Use Pade approximation for the time delay
    pade_num, pade_den = ctrl.pade(tau, 5)  # 5th-order Pade approximation
    delay_approx = ctrl.TransferFunction(pade_num, pade_den)
    
    # Incorporate the delay into the transfer function G(s)
    G_delayed = G * delay_approx
    
    # Calculate |G(jω_L)| with the delay included
    mag_c, phase_c, _ = ctrl.frequency_response(G_delayed, omega_L)
    
    # Compute proportional gain controller
    K_p = 1 / np.abs(mag_c)[0]
    
    # Integral boost Ki(s)
    Ki = ctrl.TransferFunction([beta_b, omega_L], [math.sqrt(beta_b * beta_b + 1), 0])
    
    # Final controller
    K = K_p * Ki 
    
    # Performance Check
    L = G_delayed * K
    
    # Closed-loop transfer function
    sys = ctrl.feedback(L, 1)
    
    # Step response information
    info = ctrl.step_info(sys)
    rise_time = info['RiseTime']

    # Get stability margins (includes phase margin and stability margin)
    gm, pm, sm, wpc, wgc, wms = ctrl.stability_margins(L)

    # ITAE
    ITAE = compute_ITAE(sys, rise_time=rise_time)

    return sm, pm, rise_time, ITAE