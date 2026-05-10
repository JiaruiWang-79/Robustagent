"""
Main entry point for LangGraph-based control agent with dual API support.
"""

import control as ctrl
import csv
import json
import argparse
import os
import util
from langgraph_agent import LangGraphControlAgent
from instruction import central_agent_prompt, response_instruct


def _load_local_env() -> None:
    """
    Optional: load API keys from a repo-root .env file (gitignored).
    Install: pip install python-dotenv
    Do not put real keys in code; use .env locally or export env vars in the shell.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    _root = os.path.dirname(os.path.abspath(__file__))
    _p = os.path.join(_root, ".env")
    if os.path.isfile(_p):
        load_dotenv(_p, override=False)


_load_local_env()

# Default API keys — from .env (optional) and/or the environment. Never commit secrets.
# Example: export OPENAI_API_KEY="..."; or copy .env.example -> .env
DEFAULT_API_KEY1 = os.getenv("OPENAI_API_KEY", "")
DEFAULT_API_KEY2 = os.getenv("DEEPSEEK_API_KEY", os.getenv("OPENAI_API_KEY2", ""))
DEFAULT_API_KEY3 = os.getenv("GEMINI_API_KEY", "")
DEFAULT_API_KEY4 = os.getenv("ANTHROPIC_API_KEY", "")

def parse_args():
    parser = argparse.ArgumentParser(
        description='LangGraph-based Control Agent with Dual API Support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings (uses new metrics data)
  python main_langgraph.py --dataset_files first_order_stable_fast_data.json
  
  # Run with specific dataset directory
  python main_langgraph.py --dataset_dir ./ControlEval_new_metrics --dataset_files first_order_stable_fast_data.json
  
  # Run with custom iteration limit
  python main_langgraph.py --dataset_files first_order_stable_fast_data.json --max_iterations 5
        """
    )
    parser.add_argument('--engine1', type=str, default='gpt-4o-2024-08-06', help='First API engine')
    parser.add_argument('--engine2', type=str, default='gpt-4o-2024-08-06', help='Second API engine')
    parser.add_argument('--api_key1', type=str, default=None, help='First API key (default: uses built-in key)')
    parser.add_argument('--api_key2', type=str, default=None, help='Second API key (default: uses built-in key)')
    parser.add_argument('--dataset_dir', type=str, default="./ControlEval_new_metrics/", help='Dataset directory (default: ./ControlEval_new_metrics/)')
    parser.add_argument('--dataset_files', nargs='+', help='List of dataset file names', default=None)
    parser.add_argument('--max_iterations', type=int, default=10, help='Maximum iterations (default: 10)')
    parser.add_argument('--use_new_metrics', action='store_true', default=True, help='Use new metrics (stability margin, PM, rise time, ITAE)')
    parser.add_argument(
        '--stability_mode', type=str, default='lmi', choices=['lmi', 'poles'],
        help='Stability check: LMI+Lyapunov (default) or pole-based only (w/o LMI ablation)',
    )
    parser.add_argument(
        '--single_api', action='store_true', help='Use one LLM only; duplicate its design (w/o dual-LLM ablation)',
    )
    parser.add_argument(
        '--metrics_gating', type=str, default='all', choices=['all', 'pm_rise'],
        help='Requirement gating: all metrics, or only PM+rise time (w/o ITAE/SM gating ablation)',
    )
    parser.add_argument(
        '--system_limit', type=int, default=None,
        help='Process only the first N systems per dataset (default: all). Use for quick ablation dry-runs.',
    )
    parser.add_argument(
        '--results_csv', type=str, default=None,
        help='If set, append one row per system with columns: ablation, dataset, speed, system_id, is_succ, iterations',
    )
    parser.add_argument(
        '--ablation_name', type=str, default='',
        help='Label for this run (e.g. robustagent); stored in results_csv when set',
    )
    args = parser.parse_args()
    return args


def process_dataset(
    file_path, agent, use_new_metrics=True, system_limit=None, result_rows=None, ablation_name: str = "",
):
    """Process a dataset file using the LangGraph agent."""
    with open(file_path, 'r') as f:
        dataset = json.load(f)

    if system_limit is not None:
        dataset = dataset[: max(0, system_limit)]
    
    for system in dataset:
        scenario = system['scenario']
        # Provide the plant transfer function
        num = [system['num'][0]]
        den = system['den']
        try:
            tau = system['tau']
            system_w_delay = True
        except:
            system_w_delay = False
        plant = ctrl.TransferFunction(num, den)
        
        if use_new_metrics:
            # New metrics: stability margin, phase margin, rise time, ITAE
            phase_margin_min = system.get('phase_margin_min', 0)
            stability_margin_min = system.get('stability_margin_min', 0.5)  # Default minimum
            rise_time_min = system.get('rise_time_min', 0)
            rise_time_max = system.get('rise_time_max', float('inf'))
            ITAE_max = system.get('ITAE_max', float('inf'))
            
            thresholds = {
                'stability_margin': {
                    'min': stability_margin_min, 
                    'message': f'Stability margin should be at least {stability_margin_min}.'
                },
                'phase_margin': {
                    'min': phase_margin_min, 
                    'message': f'Phase margin should be at least {phase_margin_min} degrees.'
                },
                'rise_time': {
                    'min': rise_time_min,
                    'max': rise_time_max,
                    'message': f'Rise time should be between {rise_time_min} and {rise_time_max} sec.'
                },
                'ITAE': {
                    'max': ITAE_max,
                    'message': f'ITAE should be at most {ITAE_max}.'
                }
            }
            # Remove unrealistically tiny rise-time lower bounds from benchmark JSON conversions.
            util.sanitize_new_metrics_thresholds(thresholds)
            rise_time_min = thresholds["rise_time"]["min"]
            rise_time_max = thresholds["rise_time"]["max"]
            
            requirements_summary = "\nDesign the controller to meet the following specifications: \n"
            requirements_summary += f"Stability margin greater or equal {stability_margin_min}, \n"
            requirements_summary += f"Phase margin greater or equal {phase_margin_min} degrees, \n"
            requirements_summary += f"Rise time between {rise_time_min} and {rise_time_max} sec, \n"
            requirements_summary += f"ITAE less or equal to {ITAE_max}. \n"
        else:
            # Legacy metrics: phase margin, settling time, steady-state error
            phase_margin_min = system['phase_margin_min']
            settling_time_min = system['settling_time_min']
            settling_time_max = system['settling_time_max']
            steadystate_error_max = system['steadystate_error_max']
            
            thresholds = {
                'phase_margin': {'min': phase_margin_min, 'message': f'Phase margin should be at least {phase_margin_min} degrees.'},
                'settling_time_min': {'min': settling_time_min, 'message': f'Settling time should be at least {settling_time_min} sec.'},
                'settling_time_max': {'max': settling_time_max, 'message': f'Settling time should be at most {settling_time_max} sec.'},
                'steadystate_error': {'max': steadystate_error_max, 'message': f'Steady state error should be at most {steadystate_error_max}.'}
            }
            
            requirements_summary = "\nDesign the controller to meet the following specifications: \n"
            requirements_summary += f"Phase margin greater or equal {phase_margin_min} degrees, \n"
            requirements_summary += f"Settling time greater or equal {settling_time_min} sec, \n"
            requirements_summary += f"Settling time should also be less or equal to {settling_time_max} sec, \n"
            requirements_summary += f"Steady state error less or equal {steadystate_error_max}. \n"
        
        if system_w_delay:
            user_request = "\nPlease design the controller for the following system: " + str(plant) + f" with time delay {tau} sec" + requirements_summary
        else:
            user_request = "\nPlease design the controller for the following system: " + str(plant) + requirements_summary
        
        # Run the LangGraph agent
        print(f"Processing system {system['id']} (scenario: {scenario})")
        result = agent.run(system, user_request, thresholds)
        
        # Convert result to JSON-serializable format
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, (bool, int, float, str)) or obj is None:
                return obj
            else:
                return str(obj)
        
        serializable_result = make_serializable(result)
        print(f"Result for system {system['id']}:\n{json.dumps(serializable_result, indent=2)}\n")

        if result_rows is not None:
            result_rows.append({
                "ablation": ablation_name,
                "dataset": os.path.basename(file_path),
                "speed": system.get("scenario", ""),
                "system_id": system.get("id"),
                "is_succ": bool(result.get("is_succ", False)),
                "iterations": int(result.get("iterations", 0) or 0),
            })


if __name__ == "__main__":
    args = parse_args()
    util.STABILITY_CHECK_MODE = args.stability_mode
    
    # Configure API settings
    # Priority: command line > environment variable > default built-in key
    api_key1 = args.api_key1 or os.getenv('OPENAI_API_KEY') or DEFAULT_API_KEY1
    api_key2 = args.api_key2 or os.getenv('OPENAI_API_KEY2') or DEFAULT_API_KEY2
    if (not api_key2) and api_key1:
        api_key2 = api_key1
    api_key3 = os.getenv('GEMINI_API_KEY') or DEFAULT_API_KEY3  # Gemini API key
    api_key4 = os.getenv('ANTHROPIC_API_KEY') or DEFAULT_API_KEY4  # Claude API key
    
    # Detect second API: DeepSeek if api_key2 is exactly DEEPSEEK_API_KEY, or legacy 'sk-08' prefix
    _ds = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    is_deepseek = bool(api_key2) and (
        (_ds and api_key2 == _ds) or (api_key2.startswith("sk-08"))
    )
    # Gemini keys start with 'AIza'
    is_gemini = api_key3.startswith('AIza') if api_key3 else False
    # Claude keys start with 'sk-ant-'
    is_claude = api_key4.startswith('sk-ant-') if api_key4 else False
    
    api_configs = [
        {
            'name': 'api1',
            'engine': args.engine1,
            'api_key': api_key1,
            'api_provider': 'openai',  # ChatGPT/OpenAI
            'temperature': 0.0,
            'max_tokens': 1024,
            'base_url': None
        },
        {
            'name': 'api2',
            'engine': 'deepseek-chat' if is_deepseek else args.engine2,
            'api_key': api_key2,
            'api_provider': 'deepseek' if is_deepseek else 'openai',
            'temperature': 0.0,
            'max_tokens': 1024,
            'base_url': 'https://api.deepseek.com/v1' if is_deepseek else None
        }
    ]
    
    # Add Gemini as third API if key is provided
    if is_gemini:
        api_configs.append({
            'name': 'gemini',
            'engine': 'gemini-pro',  # or 'gemini-1.5-pro' for newer models
            'api_key': api_key3,
            'api_provider': 'gemini',  # Gemini
            'temperature': 0.0,
            'max_tokens': 1024,
            'base_url': None
        })
    
    # Add Claude as fourth API if key is provided
    if is_claude:
        api_configs.append({
            'name': 'claude',
            'engine': 'claude-sonnet-4-20250514',  # Updated: claude-3-5-sonnet-20241022 deprecated
            'api_key': api_key4,
            'api_provider': 'anthropic',  # Claude
            'temperature': 0.0,
            'max_tokens': 1024,
            'base_url': None
        })
    
    print(f"\nAPI Configuration:")
    print(f"  API1: {args.engine1} (ChatGPT/OpenAI, key: {'***' + api_key1[-4:] if len(api_key1) > 4 else '***'})")
    if is_deepseek:
        print(f"  API2: deepseek-chat (DeepSeek, key: {'***' + api_key2[-4:] if len(api_key2) > 4 else '***'})")
    else:
        print(f"  API2: {args.engine2} (OpenAI, key: {'***' + api_key2[-4:] if len(api_key2) > 4 else '***'})")
    if is_gemini:
        print(f"  Gemini: gemini-pro (Gemini, key: {'***' + api_key3[-4:] if len(api_key3) > 4 else '***'})")
    if is_claude:
        print(f"  Claude: claude-sonnet-4-20250514 (Claude, key: {'***' + api_key4[-4:] if len(api_key4) > 4 else '***'})")
    print(f"  Max iterations: {args.max_iterations}")
    print()
    
    # Initialize the LangGraph agent
    agent = LangGraphControlAgent(
        api_configs,
        max_iterations=args.max_iterations,
        single_api=args.single_api,
        metrics_gating=args.metrics_gating,
    )

    result_rows = [] if args.results_csv else None
    
    # If dataset files are provided, use them, otherwise process all JSON files in the dataset directory
    if args.dataset_files:
        dataset_files = [os.path.join(args.dataset_dir, file) for file in args.dataset_files]
    else:
        dataset_files = [os.path.join(args.dataset_dir, file) for file in os.listdir(args.dataset_dir) if file.endswith('.json')]
    
    # Iterate through each dataset file
    for dataset_file in dataset_files:
        print(f"Processing dataset: {dataset_file}")
        process_dataset(
            dataset_file,
            agent,
            use_new_metrics=args.use_new_metrics,
            system_limit=args.system_limit,
            result_rows=result_rows,
            ablation_name=args.ablation_name,
        )

    if args.results_csv and result_rows is not None:
        _d = os.path.dirname(args.results_csv)
        if _d:
            os.makedirs(_d, exist_ok=True)
        write_header = not os.path.isfile(args.results_csv)
        with open(args.results_csv, "a", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["ablation", "dataset", "speed", "system_id", "is_succ", "iterations"],
            )
            if write_header:
                w.writeheader()
            w.writerows(result_rows)
        print(f"Wrote {len(result_rows)} rows to {args.results_csv}")

