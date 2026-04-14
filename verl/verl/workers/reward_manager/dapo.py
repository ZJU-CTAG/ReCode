# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from collections import defaultdict

import numpy as np
import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score


class DAPORewardManager:
    """The reward manager."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None, 
        reward_components="rm,math",
        math_weight=1.0,
        rm_weight=1.0
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.max_resp_len = max_resp_len
        self.reward_components = reward_components
        self.math_weight = math_weight
        self.rm_weight = rm_weight
        
        print(f"{self.reward_components=}")

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"

    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        batch_size = len(data.batch["responses"])

        prompt_ids = data.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]

        response_ids = data.batch["responses"]
        sequences_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        
        valid_response_length = data.batch["attention_mask"][:, prompt_length:].sum(dim=-1)

        final_scores = np.zeros(batch_size, dtype=np.float32)

        accuracy_scores = []
        compute_score_results = [] 
        for i in range(batch_size):
            data_item = data[i]
            response_str = sequences_str[i]
            
            eos_token = self.tokenizer.eos_token
            if response_str.endswith(eos_token):
                response_str = response_str[: -len(eos_token)]

            ground_truth = data_item.non_tensor_batch.get("reward_model", {}).get("ground_truth")
            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            result = self.compute_score(
                data_source=data_sources[i],
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            compute_score_results.append(result)
            score = result["score"] if isinstance(result, dict) else result
            accuracy_scores.append(score)
        
        accuracy_scores_np = np.array(accuracy_scores, dtype=np.float32)
        
        if "math" in self.reward_components:
            final_scores += self.math_weight * accuracy_scores_np

        rm_scores_np = None
        conditional_rm_scores = None
        if "rm" in self.reward_components and "rm_scores" in data.batch:
            rm_scores_tensor = data.batch["rm_scores"]
            rm_scores_np = rm_scores_tensor.sum(-1).cpu().float().numpy()

            rm_gate_mask = (accuracy_scores_np == 1.0).astype(np.float32)
            conditional_rm_scores = rm_scores_np * rm_gate_mask
            final_scores += self.rm_weight * conditional_rm_scores
        
        overlong_reward_log = None
        if self.overlong_buffer_cfg and self.overlong_buffer_cfg.get("enable", False):
            overlong_buffer_len = self.overlong_buffer_cfg["len"]
            expected_len = self.max_resp_len - overlong_buffer_len
            exceed_len = valid_response_length.float() - expected_len
            overlong_penalty_factor = self.overlong_buffer_cfg["penalty_factor"]
            penalty = -exceed_len / overlong_buffer_len * overlong_penalty_factor
            overlong_reward = torch.min(penalty, torch.zeros_like(penalty))
            final_scores += overlong_reward.cpu().numpy()
            if self.overlong_buffer_cfg.get("log", False):
                overlong_reward_log = overlong_reward.cpu().numpy()

        for i in range(batch_size):
            response_len = valid_response_length[i].item()
            if response_len > 0:
                reward_tensor[i, response_len - 1] = float(final_scores[i])

        if return_dict:
            reward_extra_info = defaultdict(list)

            for res in compute_score_results:
                if isinstance(res, dict):
                    for key, value in res.items():
                        reward_extra_info[key].append(value)
            
            reward_extra_info["reward/final_scores"] = final_scores.tolist()
            
            accuracy_scores_by_source = defaultdict(list)

            for i in range(batch_size):
                accuracy_scores_by_source[data_sources[i]].append(accuracy_scores_np[i])

            reward_extra_info["accuracy/all"] = accuracy_scores if accuracy_scores else [0.0]

            if "math" in self.reward_components:
                reward_extra_info["reward/math_scores"] = accuracy_scores_np.tolist()
            if "rm" in self.reward_components and conditional_rm_scores is not None:
                reward_extra_info["reward/original_rm_scores"] = rm_scores_np.tolist()
                reward_extra_info["reward/conditional_rm_scores"] = conditional_rm_scores.tolist()
            if overlong_reward_log is not None:
                reward_extra_info["reward/overlong_penalty"] = overlong_reward_log.tolist()
                reward_extra_info["reward/is_overlong"] = (overlong_reward_log < 0).tolist()

            return {
                "reward_tensor": reward_tensor, 
                "reward_extra_info": dict(reward_extra_info) 
            }
        else:
            return reward_tensor