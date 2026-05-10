"""
LangGraph-based agent architecture for control system design.
Implements the workflow: user request -> subagent selection -> dual API parallel design -> evaluation -> iteration/selection
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
import json
import control as ctrl
from gpt4 import MultiAPIManager, GPT4
from util import (
    check_stability, check_stability_pid, 
    loop_shaping_new_metrics, loop_shaping_pid_new_metrics, loop_shaping_w_delay_new_metrics,
    feedback_prompt
)
from DesignMemory import design_memory
from scoring import score_design, compare_designs
from instruction import central_agent_prompt, response_instruct
from subagents.first_ord_stable import first_ord_stable_Design
from subagents.first_ord_unstable import first_ord_unstable_Design
from subagents.second_ord_stable import second_ord_stable_Design
from subagents.second_ord_unstable import second_ord_unstable_Design
from subagents.first_ord_w_delay import first_ord_w_delay_Design
from subagents.higher_ord import higher_ord_Design


class AgentState(TypedDict):
    """State for the LangGraph agent workflow."""
    # Input
    system: dict
    user_request: str
    thresholds: dict
    
    # Subagent selection
    selected_subagent: int
    task_requirement: str
    
    # Dual API design
    api1_design: dict  # {'parameters': {...}, 'performance': {...}}
    api2_design: dict
    
    # Evaluation
    api1_stable: bool
    api2_stable: bool
    api1_meets_requirements: bool
    api2_meets_requirements: bool
    
    # Iteration control
    iteration: int
    max_iterations: int
    
    # Memory for each API
    api1_memory: design_memory
    api2_memory: design_memory
    
    # Final result
    final_result: dict
    status: Literal["iterating", "both_meet_requirements", "one_meets_requirements", "max_iterations_reached", "error"]


class LangGraphControlAgent:
    """Control agent using LangGraph for workflow management."""
    
    def __init__(
        self,
        api_configs: list[dict],
        max_iterations: int = 10,
        single_api: bool = False,
        metrics_gating: str = "all",
    ):
        """
        Initialize the LangGraph agent.
        
        Args:
            api_configs: List of API configurations for MultiAPIManager
            max_iterations: Maximum number of design iterations
            single_api: If True, only the first API is called; result duplicated (w/o dual-LLM ablation).
            metrics_gating: "all" = SM, PM, rise time, ITAE; "pm_rise" = only PM and rise time (w/o ITAE/SM gating).
        """
        self.api_manager = MultiAPIManager(api_configs)
        self.max_iterations = max_iterations
        self.single_api = single_api
        self.metrics_gating = metrics_gating
        
        # Sub-agents mapping
        self.sub_agents = {
            1: first_ord_stable_Design(),
            2: first_ord_unstable_Design(),
            3: second_ord_stable_Design(),
            4: second_ord_unstable_Design(),
            5: first_ord_w_delay_Design(),
            6: higher_ord_Design()
        }
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("select_subagent", self._select_subagent)
        workflow.add_node("parallel_design", self._parallel_design)
        workflow.add_node("evaluate_designs", self._evaluate_designs)
        workflow.add_node("generate_feedback", self._generate_feedback)
        workflow.add_node("select_best", self._select_best)
        
        # Set entry point
        workflow.set_entry_point("select_subagent")
        
        # Add edges
        workflow.add_edge("select_subagent", "parallel_design")
        workflow.add_edge("parallel_design", "evaluate_designs")
        
        # Conditional edges from evaluate_designs
        workflow.add_conditional_edges(
            "evaluate_designs",
            self._should_continue,
            {
                "iterate": "generate_feedback",
                "both_meet": "select_best",
                "end": END
            }
        )
        
        workflow.add_edge("generate_feedback", "parallel_design")
        workflow.add_edge("select_best", END)
        
        return workflow.compile()
    
    def _select_subagent(self, state: AgentState) -> AgentState:
        """Select the appropriate subagent based on user request."""
        prompt = central_agent_prompt + state["user_request"] + response_instruct
        
        # Use first API for subagent selection
        api1 = self.api_manager.get_api(list(self.api_manager.apis.keys())[0])
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = api1.complete(prompt)
                parsed_response = json.loads(response)
                agent_number = int(parsed_response.get("Agent Number"))
                
                state["selected_subagent"] = agent_number
                state["task_requirement"] = parsed_response.get("Task Requirement", "")
                
                print(f"Selected subagent: {agent_number}")
                return state
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                if attempt < max_retries - 1:
                    print(f"Error parsing subagent selection response (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"Response: {response[:200] if response else 'Empty response'}")
                    import time
                    time.sleep(2)  # Wait before retry
                    continue
                else:
                    # Last attempt failed, use default subagent
                    print(f"Failed to parse subagent selection after {max_retries} attempts: {e}")
                    print(f"Response: {response[:200] if response else 'Empty response'}")
                    print("Using default subagent: 1 (first-order stable)")
                    state["selected_subagent"] = 1
                    state["task_requirement"] = ""
                    return state
            except Exception as e:
                # For other exceptions, also use default
                print(f"Unexpected error in subagent selection: {e}")
                print("Using default subagent: 1 (first-order stable)")
                state["selected_subagent"] = 1
                state["task_requirement"] = ""
                return state
    
    def _parallel_design(self, state: AgentState) -> AgentState:
        """Generate designs from both APIs in parallel."""
        # Get the design prompt structure
        prompt_struct = self._get_design_prompt(state)
        
        # Build separate prompts for each API
        api1_prompt = prompt_struct['base_instruction'] + prompt_struct['new_problem']
        if prompt_struct['api1_feedback']:
            api1_prompt += "\n\n" + prompt_struct['api1_feedback']
        api1_prompt += prompt_struct['response_format']
        
        api2_prompt = prompt_struct['base_instruction'] + prompt_struct['new_problem']
        if prompt_struct['api2_feedback']:
            api2_prompt += "\n\n" + prompt_struct['api2_feedback']
        api2_prompt += prompt_struct['response_format']
        
        # Get both API responses in parallel (or single-API ablation: one call, duplicate result)
        api_names = list(self.api_manager.apis.keys())[:2]  # Use first two APIs
        api1_name = api_names[0]
        api2_name = api_names[1]

        import concurrent.futures
        responses: dict = {}
        if self.single_api:
            try:
                r1 = self.api_manager.get_api(api1_name).complete(api1_prompt)
                responses[api1_name] = r1
                responses[api2_name] = r1
            except Exception as e:
                print(f"⚠️ {api1_name} API call failed: {e}")
                responses[api1_name] = None
                responses[api2_name] = None
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future1 = executor.submit(self.api_manager.get_api(api1_name).complete, api1_prompt)
                future2 = executor.submit(self.api_manager.get_api(api2_name).complete, api2_prompt)
                
                try:
                    responses[api1_name] = future1.result()
                except Exception as e:
                    print(f"⚠️ {api1_name} API call failed: {e}")
                    responses[api1_name] = None
                
                try:
                    responses[api2_name] = future2.result()
                except Exception as e:
                    print(f"⚠️ {api2_name} API call failed: {e}")
                    responses[api2_name] = None

        api1_ok = responses.get(api1_name) is not None
        api2_ok = responses.get(api2_name) is not None
        # Print simple API status without emoji indicators
        status1 = "OK" if api1_ok else "FAIL"
        status2 = "OK" if api2_ok else "FAIL"
        print(f"{api1_name}: {status1} | {api2_name}: {status2}")
        
        # Parse API1 response
        if responses.get(api1_name) is not None:
            try:
                api1_data = json.loads(responses[api1_name])
                api1_params = self._extract_parameters(api1_data, state)
                state["api1_design"] = self._compute_design_performance(api1_params, state)
            except Exception as e:
                print(f"Error processing {api1_name} design: {e}")
                import traceback
                traceback.print_exc()
                state["api1_design"] = {"parameters": {}, "performance": {"is_stable": False}}
        else:
            state["api1_design"] = {"parameters": {}, "performance": {"is_stable": False}}
        
        # Parse API2 response
        if responses.get(api2_name) is not None:
            try:
                api2_data = json.loads(responses[api2_name])
                api2_params = self._extract_parameters(api2_data, state)
                state["api2_design"] = self._compute_design_performance(api2_params, state)
            except Exception as e:
                print(f"Error processing {api2_name} design: {e}")
                import traceback
                traceback.print_exc()
                state["api2_design"] = {"parameters": {}, "performance": {"is_stable": False}}
        else:
            state["api2_design"] = {"parameters": {}, "performance": {"is_stable": False}}
        
        return state
    
    def _evaluate_designs(self, state: AgentState) -> AgentState:
        """Evaluate both designs for stability and requirements."""
        # Check stability
        state["api1_stable"] = state["api1_design"]["performance"].get("is_stable", False)
        state["api2_stable"] = state["api2_design"]["performance"].get("is_stable", False)
        
        # Check if designs meet requirements
        state["api1_meets_requirements"] = self._check_requirements(
            state["api1_design"]["performance"], state["thresholds"]
        )
        state["api2_meets_requirements"] = self._check_requirements(
            state["api2_design"]["performance"], state["thresholds"]
        )
        
        # Add to memory
        if "api1_memory" not in state or state["api1_memory"] is None:
            state["api1_memory"] = design_memory()
        if "api2_memory" not in state or state["api2_memory"] is None:
            state["api2_memory"] = design_memory()
        
        state["api1_memory"].add_design(
            state["api1_design"]["parameters"],
            state["api1_design"]["performance"]
        )
        state["api2_memory"].add_design(
            state["api2_design"]["parameters"],
            state["api2_design"]["performance"]
        )
        
        state["iteration"] = state.get("iteration", 0) + 1
        iteration = state["iteration"]
        
        api_names = list(self.api_manager.apis.keys())[:2]
        api1_name = api_names[0]
        api2_name = api_names[1]
        
        # Print iteration results
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}")
        print(f"{'='*60}")
        
        # API1 results
        params1 = state["api1_design"]["parameters"]
        perf1 = state["api1_design"]["performance"]
        print(f"\n{api1_name}:")
        print(f"  Parameters: omega_L={params1.get('omega_L', 'N/A')}, beta_b={params1.get('beta_b', 'N/A')}, beta_l={params1.get('beta_l', 'N/A')}")
        print(f"  Stability: {'Stable' if state['api1_stable'] else 'Unstable'}")
        if state["api1_stable"]:
            print(f"  Stability Margin: {perf1.get('stability_margin', 'N/A')}")
            print(f"  Phase Margin: {perf1.get('phase_margin', 'N/A')} degrees")
            print(f"  Rise Time: {perf1.get('rise_time', 'N/A')} sec")
            print(f"  ITAE: {perf1.get('ITAE', 'N/A')}")
        print(f"  Meets Requirements: {'Yes' if state['api1_meets_requirements'] else 'No'}")
        
        # API2 results
        params2 = state["api2_design"]["parameters"]
        perf2 = state["api2_design"]["performance"]
        print(f"\n{api2_name}:")
        print(f"  Parameters: omega_L={params2.get('omega_L', 'N/A')}, beta_b={params2.get('beta_b', 'N/A')}, beta_l={params2.get('beta_l', 'N/A')}")
        print(f"  Stability: {'Stable' if state['api2_stable'] else 'Unstable'}")
        if state["api2_stable"]:
            print(f"  Stability Margin: {perf2.get('stability_margin', 'N/A')}")
            print(f"  Phase Margin: {perf2.get('phase_margin', 'N/A')} degrees")
            print(f"  Rise Time: {perf2.get('rise_time', 'N/A')} sec")
            print(f"  ITAE: {perf2.get('ITAE', 'N/A')}")
        print(f"  Meets Requirements: {'Yes' if state['api2_meets_requirements'] else 'No'}")
        
        print(f"\nComparison: API1 meets req={state['api1_meets_requirements']}, API2 meets req={state['api2_meets_requirements']}")
        
        return state
    
    def _should_continue(self, state: AgentState) -> str:
        """Decide whether to continue iterating or select best design."""
        api1_meets = state["api1_meets_requirements"]
        api2_meets = state["api2_meets_requirements"]
        iteration = state["iteration"]
        max_iter = state.get("max_iterations", self.max_iterations)
        
        # New standard: stop if at least one API meets requirements
        if api1_meets or api2_meets:
            if api1_meets and api2_meets:
                print(f"Both APIs meet requirements. Selecting best design...")
            elif api1_meets:
                print(f"API1 meets requirements. Selecting best design...")
            else:
                print(f"API2 meets requirements. Selecting best design...")
            return "both_meet"
        elif iteration >= max_iter:
            print(f"Maximum iterations ({max_iter}) reached. Selecting best design...")
            return "both_meet"  # Use same path to select best
        else:
            return "iterate"
    
    def _generate_feedback(self, state: AgentState) -> AgentState:
        """Generate feedback for both APIs based on their design history."""
        # This will be used in the next iteration
        # The feedback is generated but not stored in state - it's used in prompt construction
        return state
    
    def _select_best(self, state: AgentState) -> AgentState:
        """Select the best design using scoring mechanism."""
        api1_meets = state.get("api1_meets_requirements", False)
        api2_meets = state.get("api2_meets_requirements", False)
        
        comparison = compare_designs(
            state["api1_design"],
            state["api2_design"],
            state["thresholds"]
        )
        
        # New standard: success if at least one API meets requirements
        at_least_one_met = api1_meets or api2_meets
        both_met = api1_meets and api2_meets
        
        state["final_result"] = {
            "is_succ": at_least_one_met,  # Changed: success if at least one meets
            "winner": comparison["winner"],
            "score1": comparison["score1"],
            "score2": comparison["score2"],
            "best_design": comparison["best_design"],
            "iterations": state["iteration"],
            "api1_meets_requirements": api1_meets,
            "api2_meets_requirements": api2_meets
        }
        
        if at_least_one_met:
            if both_met:
                state["status"] = "both_meet_requirements"
            else:
                state["status"] = "one_meets_requirements"
        else:
            state["status"] = "max_iterations_reached"
        
        # Print final selection results
        api_names = list(self.api_manager.apis.keys())[:2]
        api1_name = api_names[0]
        api2_name = api_names[1]
        
        print(f"\n{'='*60}")
        print(f"Final Selection")
        print(f"{'='*60}")
        print(f"Scoring: {api1_name}={comparison['score1']:.4f}, {api2_name}={comparison['score2']:.4f}")
        print(f"Winner: {comparison['winner']}")
        if at_least_one_met:
            if both_met:
                status_msg = "Success (Both APIs meet requirements)"
            elif api1_meets:
                status_msg = f"Success ({api1_name} meets requirements)"
            else:
                status_msg = f"Success ({api2_name} meets requirements)"
        else:
            status_msg = "Max Iterations Reached (No API meets requirements)"
        print(f"Status: {status_msg} (Iterations: {state['iteration']})")
        print(f"{api1_name} meets requirements: {api1_meets}, {api2_name} meets requirements: {api2_meets}")
        
        return state
    
    def _get_design_prompt(self, state: AgentState) -> str:
        """Get the design prompt based on subagent and iteration history."""
        from instruction import (
            overall_instruction_PI, overall_instruction_PID, 
            overall_instruction_with_time_delay, overall_instruction_RHP_Pole_PI,
            overall_instruction_RHP_Pole_PID, overall_instruction_RHP_Pole_higherorder_PID,
            response_format_PI, response_format_PID
        )
        
        subagent_num = state["selected_subagent"]
        
        # Select appropriate instruction based on subagent type
        if subagent_num == 1:  # First-order stable
            base_instruction = overall_instruction_PI
            response_format = response_format_PI
        elif subagent_num == 2:  # First-order unstable
            base_instruction = overall_instruction_RHP_Pole_PI
            response_format = response_format_PI
        elif subagent_num == 3:  # Second-order stable
            base_instruction = overall_instruction_PID
            response_format = response_format_PID
        elif subagent_num == 4:  # Second-order unstable
            base_instruction = overall_instruction_RHP_Pole_PID
            response_format = response_format_PID
        elif subagent_num == 5:  # First-order with delay
            base_instruction = overall_instruction_with_time_delay
            response_format = response_format_PI
        elif subagent_num == 6:  # Higher-order
            base_instruction = overall_instruction_RHP_Pole_higherorder_PID
            response_format = response_format_PID
        else:
            base_instruction = overall_instruction_PI
            response_format = response_format_PI
        
        # Build prompt for each API with their own feedback
        new_problem = "Now consider the following design task: " + state["task_requirement"]
        
        # Get feedback for each API
        api1_feedback = ""
        api2_feedback = ""
        
        if state.get("api1_memory") and len(state["api1_memory"].get_all_designs()) > 0:
            api1_feedback = feedback_prompt(state["api1_memory"], state["thresholds"])
        
        if state.get("api2_memory") and len(state["api2_memory"].get_all_designs()) > 0:
            api2_feedback = feedback_prompt(state["api2_memory"], state["thresholds"])
        
        # Create separate prompts for each API
        # Note: We'll return a combined prompt structure that can be split
        # In practice, you might want to handle this differently
        prompt = {
            'base_instruction': base_instruction,
            'new_problem': new_problem,
            'response_format': response_format,
            'api1_feedback': api1_feedback,
            'api2_feedback': api2_feedback
        }
        
        return prompt
    
    def _extract_parameters(self, data: dict, state: AgentState) -> dict:
        """Extract controller parameters from API response."""
        parameters = data.get('parameter', [])
        
        # This depends on the subagent type
        # For PI controller: [omega_L, beta_b]
        # For PID controller: [omega_L, beta_b, beta_l]
        if len(parameters) >= 2:
            return {
                'omega_L': parameters[0],
                'beta_b': parameters[1],
                'beta_l': parameters[2] if len(parameters) > 2 else None
            }
        return {}
    
    def _compute_design_performance(self, params: dict, state: AgentState) -> dict:
        """Compute performance metrics for a design."""
        system = state["system"]
        num = [system['num'][0]]
        den = system['den']
        
        # Check stability and compute metrics
        if params.get('beta_l') is not None and params['beta_l'] != "NA":
            is_stable = check_stability_pid(
                params['omega_L'], params['beta_b'], params['beta_l'], num, den
            )
            if is_stable:
                stability_margin, pm, rise_time, ITAE = loop_shaping_pid_new_metrics(
                    params['omega_L'], params['beta_b'], params['beta_l'], num, den
                )
            else:
                stability_margin, pm, rise_time, ITAE = None, None, None, None
        else:
            # Check for delay
            if 'tau' in system:
                # Handle delay case separately
                is_stable = check_stability(params['omega_L'], params['beta_b'], num, den)
                if is_stable:
                    stability_margin, pm, rise_time, ITAE = loop_shaping_w_delay_new_metrics(
                        params['omega_L'], params['beta_b'], num, den, system['tau']
                    )
                else:
                    stability_margin, pm, rise_time, ITAE = None, None, None, None
            else:
                is_stable = check_stability(params['omega_L'], params['beta_b'], num, den)
                if is_stable:
                    stability_margin, pm, rise_time, ITAE = loop_shaping_new_metrics(
                        params['omega_L'], params['beta_b'], num, den
                    )
                else:
                    stability_margin, pm, rise_time, ITAE = None, None, None, None
        
        return {
            "parameters": params,
            "performance": {
                "is_stable": is_stable,
                "stability_margin": stability_margin,
                "phase_margin": pm,
                "rise_time": rise_time,
                "ITAE": ITAE
            }
        }
    
    def _check_requirements(self, performance: dict, thresholds: dict) -> bool:
        """Check if performance meets all threshold requirements."""
        if not performance.get("is_stable", False):
            return False

        if self.metrics_gating == "pm_rise":
            # W/o ITAE and stability-margin gating: same simulation, stricter on PM + rise time only
            thresholds = {k: v for k, v in thresholds.items() if k in ("phase_margin", "rise_time")}

        for metric, specs in thresholds.items():
            value = performance.get(metric)
            if value is None:
                continue
            
            if 'min' in specs and value < specs['min']:
                return False
            if 'max' in specs and value > specs['max']:
                return False
        
        return True
    
    def run(self, system: dict, user_request: str, thresholds: dict) -> dict:
        """Run the complete workflow."""
        initial_state: AgentState = {
            "system": system,
            "user_request": user_request,
            "thresholds": thresholds,
            "selected_subagent": 0,
            "task_requirement": "",
            "api1_design": {},
            "api2_design": {},
            "api1_stable": False,
            "api2_stable": False,
            "api1_meets_requirements": False,
            "api2_meets_requirements": False,
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "api1_memory": design_memory(),
            "api2_memory": design_memory(),
            "final_result": {},
            "status": "iterating"
        }
        
        # Set recursion limit to allow more iterations (max_iterations * 3 for safety)
        config = {"recursion_limit": self.max_iterations * 3 + 10}
        final_state = self.graph.invoke(initial_state, config=config)
        return final_state["final_result"]

