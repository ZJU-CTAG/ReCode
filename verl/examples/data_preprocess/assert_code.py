
import json
import re
import argparse
from datasets import load_dataset
import os
def unquote(s: str) -> str:
    """
    如果字符串两边有单引号或双引号，则移除它们。
    例如：'"hello"' -> 'hello'
    """
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1]
    return s

def convert_with_regex(assertions: list[str], entry_point: str) -> str:
    """
    使用正则表达式将assert语句列表转换为指定的JSON格式。

    Args:
        assertions: 一个字符串列表，每个字符串是一个assert测试用例。
        entry_point: 测试用例中调用的函数名 (例如 "is_palindrome")。

    Returns:
        一个包含"inputs"和"outputs"键的JSON格式字符串。
    """
    inputs = []
    outputs = []

    # 构建正则表达式模式
    # - {re.escape(entry_point)}: 确保函数名中的特殊字符被正确处理
    # - \((.*)\): 捕获括号内的所有内容（捕获组1，作为输入）
    # - \s*==\s*: 匹配 "==" 以及其两边的任意空格
    # - (.*): 捕获行尾的所有内容（捕获组2，作为输出）
    pattern = re.compile(rf'\s*assert\s*{re.escape(entry_point)}\s*\((.*?)\)\s*==\s*(.+)')

    for line in assertions:
        line = line.strip()
        match = pattern.match(line)
        if match:
            # 提取捕获组
            # .group(1) 是括号里的输入参数
            # .group(2) 是 == 后面的预期输出
            input_str = match.group(1).strip()
            output_str = match.group(2).strip()
            
            # 移除输入参数两边的引号
            input_value = unquote(input_str)
            output_str = unquote(output_str)
            
            inputs.append(input_value)
            outputs.append(output_str)
        else:
            print(f"Skipping line that does not match pattern: '{line}'")
    if len(inputs) == 0:
        return "", ""
    # 构建最终的字典并转换为JSON字符串
    result_dict = {
        "inputs": inputs,
        "outputs": outputs
    }
    instruction_dict = {
        "input": inputs[0],
        "output": outputs[0]
    }

    return json.dumps(result_dict), instruction_dict

# 多种方式，先选择最basic的
instruction_following = "As an AI Assistant, your task is to solve a user's question. First thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>."
# 这个应该分开，加一个system就行。
qwen_inscturction_following = "<|im_start|>system\nYou are a helpful assistant. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>.  Now the user asks you to solve a logical reasoning problem. After thinking, when you finally reach a conclusion, clearly state the identity of each character within <answer> </answer> tags. i.e., <answer> (1) Zoey is a knight\n(2) ... </answer>.\n<|im_end|>\n<|im_start|>user\n{quiz}\n<|im_end|>\n<|im_start|>assistant\n<think>"


instruction_test = """
Example
Input
{inp}
Output
{outp}
"""

instruction_suffix = "Write Python code to solve the problem. Present the code in \n```python\nYour code\n```\n within <answer> </answer> tags."

def convert_dataset(dataset):
    def filter_item(item):
        test_case = item['testcase']
        entry_point = item['entry_point']
        processed_test_cases, _ = convert_with_regex(test_case, entry_point)
        return processed_test_cases
    def format_item(item):
        instruction = item['instruction']

        test_cases = item['testcase']
        entroy_point = item['entry_point']
        processed_test_cases, instruction_dict = convert_with_regex(test_cases, entroy_point)
        
        instruction_test_case = instruction_test.format(inp=instruction_dict['input'], outp=instruction_dict['output'])
        item['reward_model'] = {
            "ground_truth": processed_test_cases,
            "style": "rule"
        }
        item['extra_info'] = {
            "index":0,
            "split":"dummy"
        }
        item['ability'] = 'code'
        item['data_source'] = 'opc'

        item['prompt'] = [
            {
                "role": "user",
                "content": instruction_following + " " + instruction + instruction_test_case + instruction_suffix
            }
        ]
        return item
    dataset = dataset.filter(lambda example: filter_item(example)!= "", num_proc=32)
    print(dataset[0])
    dataset = dataset.map(format_item, num_proc=32)
    return dataset

    
    

# --- 主程序：如何使用 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None)
    parser.add_argument("--hdfs_dir", default=None)

    args = parser.parse_args()

    data_path = "//data/oss_bucket_0/lishuifan/Data/Dataset/OpenCoder-LLM/opc-sft-stage2"
    dataset = load_dataset(data_path, "educational_instruct", split="train")
    # dataset = dataset.load_dataset('json', data_files=data_path,split='train')
    dataset = convert_dataset(dataset)
    print(dataset)

    print(dataset[0])
    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    dataset = dataset.select(range(20000))

    dataset = dataset.train_test_split(test_size=0.05, shuffle=False)
    
    
    dataset['train'].to_parquet(os.path.join(local_dir, "train.parquet"))
    dataset['test'].to_parquet(os.path.join(local_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
