from gpt4 import GPT4
import json
from util import loop_shaping, feedback_prompt, check_stability
from instruction import overall_instruction_PI, response_format_PI
from DesignMemory import design_memory
import os


class first_ord_stable_Design:

    def __init__(self, engine='gpt-4o-2024-08-06', temperature=0.0, max_tokens=1024):
        self.gpt4 = GPT4(engine=engine, temperature=temperature, max_tokens=max_tokens)
        self.max_attempts = 10
        self.design_memory = design_memory()
        self.base_output_dir = "./outputs"
    
    def handle_task(self, system, thresholds, task_requirement, scenario):
        num_attempt = 1
        print(f"Handling controller design for system {system['id']} in scenario {scenario}")

        prompt = overall_instruction_PI
        new_problem = "Now consider the following design task:" + task_requirement

        problem_statement = prompt + new_problem + response_format_PI

        conversation_log = []

        while num_attempt <= self.max_attempts:
            print(f"Iteration {num_attempt} for system {system['id']} scenario {scenario}\n")
            response = self.gpt4.complete(problem_statement)

            conversation_log.append({
                "Problem Statement": problem_statement,
                "Response": response
            })

            data = json.loads(response)

            num = [system['num'][0]]
            den = system['den']

            parameters = data['parameter']
            omega_L = parameters[0]
            beta_b = parameters[1]
            is_stable = check_stability(omega_L, beta_b, num, den)
            if is_stable:
                _, phase_margin, _, settlingtime, _, sse = loop_shaping(omega_L, beta_b, num, den)
                self.design_memory.add_design(
                    parameters={'omega_L': omega_L, 'beta_b': beta_b},
                    performance={'phase_margin': phase_margin, 'settling_time_min': settlingtime, 'settling_time_max': settlingtime, 'steadystate_error': sse}
                )
                design = self.design_memory.get_latest_design()
                is_succ = True
                for metric, specs in thresholds.items():
                    value = design['performance'].get(metric)
                    if value is not None:
                        if 'min' in specs and value < specs['min']:
                            is_succ = False
                        elif 'max' in specs and value > specs['max']:
                            is_succ = False
                if is_succ:
                    print("The current design satisfies the requirement.")
                    print(f"Phase Margin is {phase_margin}")
                    print(f"Settling Time is {settlingtime}")
                    print(f"Steady-state error is {sse}")

                    final_result = {
                        "is_succ": True,
                        "parameters": design['parameters'],
                        "performance": design['performance'],
                        "conversation_rounds": num_attempt
                    }

                    conversation_log.append({
                        "Design Success": True,
                        "Final Design Parameters": design['parameters'],
                        "Final Design Performance": design['performance']
                    })
                    break
                
                feedback = feedback_prompt(self.design_memory, thresholds)
                problem_statement = prompt + new_problem + "\n\n" + feedback + response_format_PI
            else:
                self.design_memory.add_design(
                    parameters={'omega_L': omega_L, 'beta_b': beta_b},
                    performance={'phase_margin': 'unstable', 'settling_time': 'unstable', 'steadystate_error': 'unstable'}
                )
                conversation_log.append({
                    "Design Success": False,
                    "Failed Design Parameters": self.design_memory.get_latest_design()['parameters'],
                    "Failed Design Performance": self.design_memory.get_latest_design()['performance']
                })
                feedback = feedback_prompt(self.design_memory, thresholds)
                problem_statement = prompt + new_problem + "\n\n" + feedback + response_format_PI
            num_attempt += 1

        if num_attempt == self.max_attempts + 1:
            design = self.design_memory.get_latest_design()
            final_result = {
                "is_succ": False,
                "parameters": design['parameters'],
                "performance": design['performance'],
                "conversation_rounds": num_attempt-1
            }
        
        # Save conversation log
        output_dir = os.path.join(self.base_output_dir, "first_ord_stable")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"conversation_{system['id']}.json")
        with open(output_file, 'w') as f:
            json.dump(conversation_log, f, indent=4)

        parameters = data['parameter']
        
        return final_result
