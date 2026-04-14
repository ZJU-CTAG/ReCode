# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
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

"""
Full training:
python examples/scripts/reward_modeling.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --output_dir Qwen2-0.5B-Reward \
    --per_device_train_batch_size 8 \
    --num_train_epochs 1 \
    --gradient_checkpointing True \
    --learning_rate 1.0e-5 \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --max_length 2048 \
    --report_to swanlab

LoRA:
python examples/scripts/reward_modeling.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --output_dir Qwen2-0.5B-Reward-LoRA \
    --per_device_train_batch_size 8 \
    --num_train_epochs 1 \
    --gradient_checkpointing True \
    --learning_rate 1.0e-4 \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --max_length 2048 \
    --use_peft \
    --lora_r 32 \
    --lora_alpha 16
"""

import warnings
from dataclasses import dataclass, field
from typing import Optional

import json
import torch
from datasets import load_dataset,concatenate_datasets
from transformers import AutoModelForSequenceClassification, AutoTokenizer, HfArgumentParser
from transformers import EarlyStoppingCallback

from trl import (
    ModelConfig,
    RewardConfig,
    RewardTrainer,
    ScriptArguments,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    setup_chat_format,
)

@dataclass
class CustomScriptArguments(ScriptArguments):
    """
    Adds custom arguments for dataset expansion.
    """
    dataset_expansion_strategy: Optional[str] = field(
        default="two_pairs",
        metadata={
            "help": "Strategy to expand the dataset into preference pairs.",
            # "choices": ["two_pairs", "three_pairs", 'original'],
        },
    ),
    early_stopping_patience_for_callback: Optional[int] = field(
        default=None,
        metadata={"help": "Enable early stopping via callback with a given patience. Use for older transformers versions."},
    ),
    validation_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to the validation dataset. If not specified, the validation dataset will be the same as the training dataset.",
        },
    )

def compute_metrics(eval_pred):
    print(f"{eval_pred.predictions.shape=}")
    chosen_rewards = eval_pred.predictions[:, 0]
    rejected_rewards = eval_pred.predictions[:, 1]
    acc = (chosen_rewards > rejected_rewards).mean()
    return {"accuracy": acc}


def expand_dataset(dataset, strategy: str):
    """
    Expands the dataset by creating multiple preference pairs from a single row
    using the .map() method with batching.
    """
    def format_chat(prompt, response):
        # 辅助函数，用于格式化聊天记录
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]

    def expansion_mapper_batch(batch):
        """
        Processes a batch of examples to generate multiple preference pairs.
        """
        new_chosen = []
        new_rejected = []

        # 遍历批次中的每一个样本
        for i in range(len(batch["problem"])):
            prompt = batch["problem"][i]
            reasoning = batch["reasoning"][i]
            degraded = batch["degraded_cot_str"][i]
            optimized = batch["optimized_cot_str"][i]
            
            # --- 请求策略 ---
            # Pair 1: reasoning > degraded
            if strategy in ["two_pairs", "three_pairs", 'original']:
                new_chosen.append(format_chat(prompt, reasoning))
                new_rejected.append(format_chat(prompt, degraded))

            # Pair 2: optimized > degraded 
            if strategy in ["two_pairs", "three_pairs"]:
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, degraded))
            
            if strategy == "ori-deg-evol-ori":
                new_chosen.append(format_chat(prompt, reasoning))
                new_rejected.append(format_chat(prompt, degraded))
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, reasoning))
            
            if strategy == "evol-ori-evol-deg":
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, reasoning))
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, degraded))
                
            if strategy == 'evol-ori':
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, reasoning))
            if strategy == 'evol-deg':
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, degraded))

            # Pair 3: optimized > reasoning 
            if strategy == "three_pairs":
                new_chosen.append(format_chat(prompt, optimized))
                new_rejected.append(format_chat(prompt, reasoning))

                
        # 返回一个包含新生成的扁平化列表的字典
        return {"chosen": new_chosen, "rejected": new_rejected}

    # 获取原始数据集的列名，以便在转换后移除它们
    original_columns = dataset.column_names
    
    # 使用 .map(batched=True) 来实现 "flat_map" 的功能
    # 这会移除旧列，只留下新的 'chosen' 和 'rejected' 列
    expanded_dataset = dataset.map(
        expansion_mapper_batch,
        batched=True,
        num_proc=32,
        remove_columns=original_columns,
    )
    return expanded_dataset

def expand_val_dataset(dataset):
    def format_chat(prompt, response):
        # 辅助函数，用于格式化聊天记录
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    def expansion_mapper(item):
        prompt = item["prompt"]
        degraded = item["rejected"][0]
        optimized = item["chosen"][0]
        
        return {"chosen": format_chat(prompt, optimized), "rejected": format_chat(prompt, degraded)}
    original_columns = dataset.column_names

    val_dataset = dataset.map(expansion_mapper, num_proc=32, remove_columns=original_columns)
    return val_dataset

if __name__ == "__main__":
    parser = HfArgumentParser((CustomScriptArguments, RewardConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()
    training_args.gradient_checkpointing_kwargs = dict(use_reentrant=False)

    print(f"INFO: Using dataset expansion strategy: '{script_args.dataset_expansion_strategy}'")
    ################
    # Model & Tokenizer
    ################
    torch_dtype = (
        model_args.torch_dtype if model_args.torch_dtype in ["auto", None] else getattr(torch, model_args.torch_dtype)
    )
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
        use_cache=False if training_args.gradient_checkpointing else True,
        torch_dtype=torch_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, use_fast=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path, num_labels=1, trust_remote_code=model_args.trust_remote_code, **model_kwargs
    )
    # Align padding tokens between tokenizer and model
    model.config.pad_token_id = tokenizer.pad_token_id

    # If post-training a base model, use ChatML as the default template
    if tokenizer.chat_template is None:
        model, tokenizer = setup_chat_format(model, tokenizer)

    if model_args.use_peft and model_args.lora_task_type != "SEQ_CLS":
        warnings.warn(
            "You are using a `task_type` that is different than `SEQ_CLS` for PEFT. This will lead to silent bugs"
            " Make sure to pass --lora_task_type SEQ_CLS when using this script with PEFT.",
            UserWarning,
        )

    ##############
    # Load & Preprocess dataset
    #############
    # dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    dataset_names = script_args.dataset_name.split(',')
    
    script_args.dataset_name = dataset_names[0]
    
    if 'json' in script_args.dataset_name:
        dataset = load_dataset("json", data_files=script_args.dataset_name,split="train")
    else:
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    
    # dataset = dataset.select(range(20000))
    print(f"INFO: Dataset with {len(dataset)} samples.")
    
    dataset = expand_dataset(dataset, strategy=script_args.dataset_expansion_strategy)

    print(f"INFO: Dataset expanded to {len(dataset)} preference pairs.")
    # print(json.dumps(dataset[0], indent=4))

    # if 'json' in script_args.validation_file:
    #     val_dataset = load_dataset("json", data_files=script_args.validation_file,split="train")
    # else:
    #     val_dataset = load_dataset(script_args.validation_file, name=script_args.dataset_config)
    
    # eval_dataset = expand_val_dataset(val_dataset)
    # print(f"INFO: Validation dataset with {len(val_dataset)} samples.")
    # print(json.dumps(eval_dataset[0], indent=4))

    if len(dataset_names) == 2:
        skydataset = load_dataset(dataset_names[1])
        skydataset = skydataset.remove_columns(['source'])
        
        dataset = concatenate_datasets([dataset, skydataset])
        
        print(f"INFO: Dataset expanded to {len(dataset)} preference pairs.")
    
    train_dataset = dataset
    eval_dataset = None
    # We trigger the split only if evaluation is enabled
    if training_args.do_eval and training_args.eval_strategy != "no":
        print("INFO: Splitting dataset into 90% train and 10% validation for early stopping.")
        split_dataset = dataset.train_test_split(test_size=0.1, shuffle=True, seed=training_args.seed)
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]
        print(f"INFO: Train samples: {len(train_dataset)}, Validation samples: {len(eval_dataset)}")
    else:
        print("INFO: Using the entire dataset for training without evaluation.")

    
    training_args.ddp_timeout = 180000000
    training_args.dataset_num_proc = 32

    callbacks = []
    if script_args.early_stopping_patience_for_callback is not None:
        print(f"INFO: Using EarlyStoppingCallback with patience={script_args.early_stopping_patience_for_callback}")
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=script_args.early_stopping_patience_for_callback))

    ##########
    # Training
    ##########
    trainer = RewardTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        # train_dataset=dataset[script_args.dataset_train_split],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        callbacks=callbacks,
        # compute_metrics=compute_metrics,
    )
    trainer.train()

    ############################
    # Save model and push to Hub
    ############################
    trainer.save_model(training_args.output_dir)

    if training_args.eval_strategy != "no":
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Save and push to hub
    # trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)