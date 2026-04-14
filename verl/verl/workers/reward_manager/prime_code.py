# Copyright 2024 PRIME team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Callable, Optional

import psutil
import torch
from transformers import PreTrainedTokenizer

from verl import DataProto
from verl.utils.reward_score import default_compute_score
import numpy as np
import re

async def single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=300.0):
    loop = asyncio.get_running_loop()
    try:
        # Ensure process_completion is called properly
        future = loop.run_in_executor(
            executor,
            partial(evaluation_func, task, completion, reference, task_extra_info)
        )
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        print(f"[Timeout] Task timeout: {completion}")
        return None  # Default value for timed-out rows
    except Exception as e:
        print(f"[Error] Task failed: {e}, completion: {completion[:80]}")
        return None  # Default value for failed rows


async def parallel_compute_score_async(evaluation_func, completions, references, tasks, extra_info=None, num_processes=64):
    if extra_info is None:
        extra_info = [None] * len(tasks)
    scores = []
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        # to prevent very occasional starvation caused by some anomalous programs ( like infinite loop ), the exceptions in async programs will instantly halt the evaluation, and all summoned processes will be killed.
        try:
            # Create tasks for all rows
            tasks_async = [
                single_compute_score(evaluation_func, c, r, t, ei, executor, timeout=300.0)
                for c, r, t, ei in zip(completions, references, tasks, extra_info)
            ]
            results = await asyncio.gather(*tasks_async, return_exceptions=False)
        except Exception as e:
            print(f"[Exception] async gather failed: {e}")
            raise
        finally:
            terminated_count = 0
            for pid, proc in executor._processes.items():
                try:
                    p = psutil.Process(pid)
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        p.kill()
                    terminated_count += 1
                except Exception:
                    pass
            print(f"[Shutdown] {terminated_count} subprocess(es) terminated.")

    # Process results
    for result, completion, reference, task in zip(results, completions, references, tasks):
        if isinstance(result, Exception) or result is None:
            # Handle failed or timed-out tasks
            scores.append(0.0)
        elif isinstance(result, (int, float, bool)):
            scores.append(float(result))
        else:
            scores.append(float(result[0]))
    return scores

def run_reward_scoring(evaluation_func, completions, references, tasks, extra_info=None, num_processes=64):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(parallel_compute_score_async(
            evaluation_func, completions, references, tasks, extra_info, num_processes
        ))
    finally:
        loop.close()

def format_reward(predict_str: str) -> float:
    pattern = re.compile(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", re.DOTALL)
    match_result = re.fullmatch(pattern, predict_str)

    # Returns 0.0 if the basic structure is not matched
    if not match_result:
        return 0.0

    # Extracts the content from the 'think' and 'answer' tags
    thinking_content = match_result.group(1).strip()
    answer_content = match_result.group(2).strip()

    # Checks if both the thinking and answer contents are non-empty
    if thinking_content and answer_content:
        return 1.0
    else:
        return 0.0


class PrimeCodeRewardManager:
    """
    The Reward Manager used in https://github.com/PRIME-RL/PRIME
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        num_examine: int,
        compute_score: Optional[Callable] = None,
        reward_fn_key: str = "data_source",
        overlong_buffer_cfg=None, 
        max_resp_len=None,
        reward_components: str = "rm,code,format",
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.code_weight = 1
        self.rm_weight = 1

        self.reward_components = reward_components
        print(f"[PrimeCodeRewardManager] Enabled reward components: {self.reward_components}")

        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len
        print(f"[PrimeCodeRewardManager] Enabled overlong buffer: {self.overlong_buffer_cfg}, max_resp_len: {self.max_resp_len}")
        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"

    def verify(self, data):
        """
        verify the batch and save as ``acc`` tensor
        """
        # batched scoring
        prompt_ids = data.batch["prompts"]

        response_ids = data.batch["responses"]
        sequences_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        ground_truth = [data_item.non_tensor_batch["reward_model"]["ground_truth"] for data_item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        extra_info = data.non_tensor_batch.get("extra_info", None)

        assert len(sequences_str) == len(ground_truth) == len(data_sources)
        try:
            scores = run_reward_scoring(
                self.compute_score,
                completions=sequences_str,
                references=ground_truth,
                tasks=data_sources,
                extra_info=extra_info,
                num_processes=64,
            )
        except asyncio.TimeoutError:
            print("[Timeout] Global reward scoring timed out. Setting all as 0.")
            scores = [0.0 for _ in range(len(sequences_str))]
        except Exception as e:
            print(f"[Error] Unexpected error during scoring. Setting all as 0. {e}")
            scores = [0.0 for _ in range(len(sequences_str))]
        data.batch["acc"] = torch.tensor(scores, dtype=torch.float32, device=prompt_ids.device)
        return scores

    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""
        ###################
        #
        ###########
        rm_scores_numpy = None
        if "rm" in self.reward_components and "rm_scores" in data.batch.keys():
            rm_scores_tensor = data.batch["rm_scores"]
            rm_scores_numpy = rm_scores_tensor.sum(-1).cpu().float().numpy()

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        already_print_data_sources = {}

        # batched scoring
        prompt_ids = data.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]

        batch_size = len(data.batch["responses"])
        response_ids = data.batch["responses"]
        valid_response_length = data.batch["attention_mask"][:, prompt_length:].sum(dim=-1)

        sequences_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        data_sources = data.non_tensor_batch["data_source"]

        code_scores = None
        if "code" in self.reward_components:
            code_scores = self.verify(data)

        format_scores = [format_reward(s) for s in sequences_str]

        final_scores = np.zeros(batch_size, dtype=np.float32)
        

        code_scores_np = None
        code_pass_binary = None
        if "code" in self.reward_components and code_scores is not None:
            code_scores_np = np.array(code_scores)
            code_pass_binary = (code_scores_np == 1).astype(float)   
            final_scores += self.code_weight * code_pass_binary     
        
        conditional_rm_scores = None    
        if "rm" in self.reward_components and rm_scores_numpy is not None:
            if "code" in self.reward_components and code_scores_np is not None:
                conditional_rm_scores = rm_scores_numpy * code_pass_binary   
                final_scores += self.rm_weight * conditional_rm_scores
            else:
                final_scores += self.rm_weight * rm_scores_numpy
            
        final_scores += np.array(format_scores)
            

        overlong_reward_log = None 
        if self.overlong_buffer_cfg.enable:
            overlong_buffer_len = self.overlong_buffer_cfg.len 
            expected_len = self.max_resp_len - overlong_buffer_len 
            exceed_len = valid_response_length.float() - expected_len 
            overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
            penalty = -exceed_len / overlong_buffer_len * overlong_penalty_factor
            overlong_reward = torch.min(penalty, torch.zeros_like(penalty))
            final_scores += overlong_reward.cpu().numpy()
            
            if self.overlong_buffer_cfg.log:
                overlong_reward_log = overlong_reward.cpu().numpy()
        

        for i in range(len(data)):
            data_source = data_sources[i]
            reward_tensor[i, valid_response_length[i].item() - 1] = float(final_scores[i])

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1


        if return_dict:
            reward_extra_info = {
                "reward/final_scores": final_scores.tolist(),
            }
            if "rm" in self.reward_components and conditional_rm_scores is not None:
                reward_extra_info["reward/reward_model_scores"] = conditional_rm_scores.tolist()
            if "code" in self.reward_components and code_pass_binary is not None:
                reward_extra_info["reward/code_verifier_scores"] = code_pass_binary
                if code_scores_np is not None:
                    reward_extra_info["reward/code_soft_passrate_scores"] = code_scores_np
            reward_extra_info["reward/format_scores"] = format_scores
            
            if overlong_reward_log is not None:
                reward_extra_info["reward/overlong_reward"] = overlong_reward_log.tolist()
                reward_extra_info["reward/overlong"] = (overlong_reward_log < 0).tolist()

            return {
                "reward_tensor": reward_tensor, 
                "reward_extra_info": reward_extra_info
            }
        else:
            return reward_tensor
