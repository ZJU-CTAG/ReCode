

forward_without_solution_user_prompt = """\
# Task Objective
You are an Expert Problem Solver and Algorithmic Thinker. Your primary goal is to generate a detailed, step-by-step Chain-of-Thought (CoT) that deconstructs and logically solves the given problem. Your output should be the reasoning process itself, not the final solution or code.

# Input Data
[Problem Statement]
{problem_statement}

# Requirements for Your Reasoning
1. **Deconstruct from First Principles**: Begin by dissecting the problem statement. What is the core question? What are the explicit and implicit requirements? What are the inputs, outputs, and constraints? Break the problem down into smaller, more manageable sub-problems.

2. **Analyze Examples and Edge Cases**: Systematically use the provided examples and test cases to verify your understanding. Explicitly state what each test case teaches you. For instance, "Test case #2, with input `[1, 2, 2, 3]`, highlights that we must handle duplicate elements," or "The empty list example, `[]`, confirms we need a base case for this scenario." Actively brainstorm potential edge cases not covered by the examples (e.g., very large inputs, negative numbers, special characters).

3. **Brainstorm and Strategize**:
    * **Prioritize Optimal Approaches**: Begin by brainstorming efficient strategies. First, explore algorithms and data structures that could lead to an optimal or near-optimal solution (e.g., hash maps, two-pointers, binary search, dynamic programming, greedy algorithms). **Do not start by considering the brute-force approach.**
    * **Select and Justify the Best Strategy**: Evaluate the potential efficient approaches you've identified. Choose the most promising one and provide a clear justification for your choice. Analyze its trade-offs in terms of time complexity ($O(n)$), space complexity ($O(n)$), and implementation difficulty. For instance, "A hash map approach offers an optimal $O(n)$ time complexity at the cost of $O(n)$ space, which is an acceptable trade-off here. We will proceed with this strategy."
    * **Acknowledge Brute-Force as a Last Resort**: Only if you determine that efficient algorithms are not applicable or are excessively complex to implement for the problem at hand, should you then articulate the reasoning for using a brute-force approach. For example: "After analysis, the constraints on sub-array uniqueness make a sliding window approach difficult to manage correctly. Therefore, as a matter of reliability, we will fall back to a brute-force method with $O(n^2)$ complexity, which is guaranteed to be correct despite being slower."

4. **Develop a Step-by-Step Logical Plan**: Based on your chosen strategy, create a clear, logical, and sequential plan.
    * **Mental Walkthrough**: "Pre-run" your logic using a specific example. Narrate the state of your variables or data structures at each step of the plan. For example, "Let's trace with the input `[3, 1, 4, 1, 5]`. Initially, our hash map is empty. Step 1: Process `3`, add it to the map. Map is now `{{3: 1}}`. Step 2: Process `1`, add it to the map. Map is `{{3: 1, 1: 1}}`..."
    * **Refine and Self-Correct**: After the walkthrough, reflect on the plan. Are there any logical gaps? Does it correctly handle all the identified edge cases? Could any step be simplified or made more robust? Acknowledge and address any flaws found during the mental walkthrough.

5. **Clarity and Structure**: Ensure the entire reasoning process is articulated in a clear, structured manner that is easy for a human to follow. The goal is to illuminate the *how* and *why* of the solution, not just the *what*.

# Output Format
Your response must contain ONLY the reasoning process, formatted in Markdown as specified below. Do not include any introductory or concluding remarks outside the reasoning block.

```markdown
(The step-by-step reasoning process begins here.)"""

forward_user_prompt = """\
# Task Objective
You are an Expert Problem Solver and Algorithmic Explainer. Your task is to reverse-engineer the thought process behind a given solution. Given a problem, and a finished "oracle" solution, you must generate a detailed, step-by-step natural language reasoning that logically leads to that solution.

# Input Data
[Problem Statement]
{problem_statement}

[Oracle Ground Truth]
{groundtruth}

# Requirements for Your Reasoning
1. **First-Principles Reasoning**: Your explanation must originate from the problem statement itself. Analyze the problem's requirements and the behavior shown in the test cases to deduce a logical sequence of steps.
2. **The Golden Rule**: You are deducing the "how," not describing the "what." **Under NO circumstances should you mention, quote, or even allude to the `Oracle Ground Truth` or its code.** Your reasoning must read as if you are solving the problem for the first time. Pretend you have not seen the ground truth solution.
3. **Use of Test Cases**: Actively refer to the test cases in the problem statement to identify edge cases, constraints, and required behaviors that your reasoning process must address. For example, "The test case with an empty list suggests we must handle that scenario first."
4. **Clarity and Structure**: The reasoning should be clear, logical, and easy for a human to follow.

# Output Format
Your response must contain ONLY the reasoning process, formatted in Markdown as specified below. 

```markdown
(The step-by-step reasoning process begins here.)"""


first_round_code_user="""\
# Task Objective
You are an expert Code Generation Agent. Your task is to translate a natural language `Reasoning Process` into a precise, functional, and clean code solution.

# Input Data
[Problem Statement]
{problem_statement}

[Test Cases]
{test_cases}

[Reasoning Process]
{reasoning_process}

# Instructions for Generating the Solution
1. **Core Directive**: The `Reasoning Process` is your **blueprint and single source of truth**. Your generated code must be a direct translation of its logic. The `Problem Statement` and `Test Cases` provide essential context for understanding the goal, but **they MUST NOT override or contradict the logic specified in the `Reasoning Process`**.
2. **Faithful Implementation**: You must implement the logic, data structures, control flow (loops, conditionals), and algorithms as described in the `Reasoning Process`.
3. **No Deviation or Invention**: **DO NOT** introduce any new logic, steps or information that is not stated by the "Reasoning Process". Your creativity is for writing clean code, not for altering the architecture.

# Output Format
Your response MUST be a single, complete Markdown code block containing nothing else, formatted as specified below. Do not add any explanation or introductory text outside the code block.

```python
(Your code solution goes here.)"""

second_round_code_sys = """\
You are an expert software engineer and problem-solving AI."""

second_round_code_user = """\
# Task Objective:
Based on the "Problem Statement" and "Optional Test Cases", generate the corresponding solution. The test cases may be empty.

# Problem Statement:
{problem_statement}

# Optional Test Cases:
{test_cases}

# Output Format and Instruction:
{{
    "code": "Your solution."
}}

Answer only in JSON. Do not write anything else."""

bad_reasoning_prompt_user = """\
# Task Objective
You are a "Red Teaming" AI Agent specializing in crafting sophisticated negative training data for advanced reasoning models. Your task is to deliberately introduce a specific, targeted flaw into a `Golden Chain-of-Thought` (CoT). This creates challenging examples that teach other models to identify and avoid logical errors.

# Input Data
[Problem Statement]
{question}

[Golden Chain-of-Thought]
{golden_CoT}

# Degradation Methods
1. Factually Incorrect Reasoning: Introduce a clear factual error into the logic. For example, misstate a core constraint from the problem, use an incorrect mathematical formula, or misrepresent the time/space complexity of a known algorithm.
2. Irrelevant or Misleading Path: Add steps that are factually correct on their own but are irrelevant to solving the actual problem. This creates a distracting and inefficient reasoning path.
3. Incomplete Reasoning: The reasoning starts correctly but halts before reaching the final step, leaving the logic unfinished and the conclusion unsupported.
4. Logical Gap / Jump: Remove a key intermediate step, making the jump from a premise to a conclusion seem abrupt and unsubstantiated, even if the final conclusion happens to be correct.
5. Chaotic or Acausal Reasoning: Invert the cause-and-effect relationship, or create a sequence of steps that are logically disconnected and do not follow a coherent progression.

# Exection Steps
1. **Identify Methods**: Identify **one or more** `Degradation Methods` from the inputs (e.g., a comma-separated list like "Logical Gap, Factually Incorrect Reasoning").
2. **Analyze & Plan**: Carefully analyze the `Golden CoT`. Strategically plan how to weave all the selected degradation methods into the reasoning. The flaws should be as subtle as realistically possible, modeling a plausible human error.
3. **Generate Degraded CoT**: Rewrite the CoT to create the flawed `[Degraded CoT]`. This section must contain ONLY the flawed reasoning itself.
4. **Generate Explanation**: Create a concise `[Explanation of Degradation]`. In this section, you must clearly list **each degradation method** you used, and for each one, pinpoint exactly how, where, and why you altered the original reasoning.

# Output Format
Your response MUST be in Markdown format and strictly adhere to the two-part structure below. If multiple degradations are applied, list each one in the explanation.

```markdown
[Degraded Cot]
(Write the Degraded Chain-of-Thought here.)

[Explanation]
(Describe where and how you applied the degradation method(s).)
```"""

evol_reasoning_prompt_user = """\
# Task Objective
You are an "AI Reasoning Optimizer", specializing in refining training data for advanced reasoning models. Your task is to take a Golden Chain-of-Thought (CoT) and apply one or more optimizations to make its logic more rigorous, efficient, and accurate. The goal is to create higher-quality training samples to elevate the performance of advanced reasoning models.

# Input Data
[Problem Statement]
{question}

[Golden Chain-of-Thought]
{golden_CoT}

# Optimization Methods
1. Factual Verification & Correction: Identifies and corrects a clear factual error within the reasoning. If no errors are found, this method should not be applied.
2. Focusing Logic: Identifies and removes any redundant steps from the original reasoning. This ensures every step directly contributes to the final goal, making the entire reasoning path more focused.
3. Comprehensive Reasoning: Extends a line of reasoning that may have halted prematurely or omitted final steps. This ensures the logical chain is fully closed and the conclusion is explicitly and robustly supported.
4. Bridging Logical Gaps: Adds necessary intermediate steps between logical nodes that seemed disjointed. This makes the transition from premise to conclusion smoother and more self-evident.
5. Enhancing Logical Flow: Reorganizes reasoning steps to follow a clearer, more intuitive causal or hierarchical order. This ensures the entire thought process is well-structured and flows seamlessly from start to finish.

# Exection Steps
1. **Identify Methods**: Based on the `Optimization Methods` above, analyze the input Golden CoT and identify **one or more** specific methods for application (e.g., a comma-separated list like "Bridging Logical Gaps, Factual Verification").
2. **Analyze & Plan**: Carefully analyze the `Golden CoT`. Formulate a clear strategy for integrating all selected optimization methods into the new reasoning process. The goal of the optimization is to make the reasoning more rigorous, clear, and persuasive.
3. **Generate Optimized CoT**: Rewrite the CoT to create the `[Optimized CoT]`. This section must contain ONLY the improved reasoning itself.
4. **Generate Explanation**: Create a concise `[Explanation of Optimization]`. In this section, you must clearly list each optimization method you used and, for each one, pinpoint exactly how, where, and why you improved the original reasoning.

# Output Format
Your response MUST be in Markdown format and strictly adhere to the two-part structure below. If multiple optimization methods are applied, list each one in the explanation.

```markdown
[Optimized CoT]
(Write the optimized Chain-of-Thought here.)

[Explanation]
(Describe where and how you applied the optimization method(s).)
```"""

reward_score_prompt = """\
# Task Objective

You are an expert evaluator of AI reasoning. I will provide you with a problem and a candidate's chain-of-thought reasoning. Your goal is to judge the quality of this reasoning process and assign it a single score between 0 and 1.
Your evaluation must focus on the **logical integrity of the process**, not merely on whether the final answer is correct.

# Input Data

[Problem Statement]
{question}

[Reasoning Process]
{reasoning_to_evaluate}

# Evaluation Criteria
1.  **Factual Errors**: Does the reasoning introduce incorrect facts, misuse formulas, or misstate constraints from the problem?
2.  **Logical Gaps or Jumps**: Are there missing steps? Does the conclusion jump from a premise without a clear, logical bridge?
3.  **Irrelevant or Misleading Paths**: Does the reasoning include steps that, while perhaps factually correct, are irrelevant to solving the problem and create a distracting or inefficient path?
4.  **Incomplete Reasoning**: Does the reasoning start correctly but stop short of reaching a final, supported conclusion?
5.  **Chaotic or Acausal Structure**: Is the reasoning jumbled? Does it invert cause-and-effect or present steps in an illogical, disconnected order?

# Scoring Instructions
Provide a single score from **{0, 0.1, 0.2, . . . , 1.0}** based on the reasoning quality.
* **1.0**: Perfectly sound reasoning. Clear, correct, complete, and efficient.
* **0.7 - 0.9**: Minor flaws. Contains small, easily correctable errors or slight inefficiencies.
* **0.3 - 0.6**: Significant flaws. Contains major logical gaps, factual errors, or irrelevant paths that seriously undermine the reasoning.
* **0.0 - 0.2**: Completely flawed. The reasoning is chaotic, nonsensical, or fundamentally wrong from the start.

Be strict. Reward high-quality reasoning and penalize flawed processes.

### **Output Format**
Be strict, reward the good process and punish the bad one. You should only output the score without any explanation.
"""