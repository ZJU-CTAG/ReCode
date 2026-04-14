import datasets
import json



def read_dataset(data_id):
    if data_id.endswith('.jsonl'):
        dataset_dict = datasets.load_dataset('json', data_files=data_id,split='train')
        return dataset_dict
    else:
        dataset_dict = datasets.load_dataset(data_id,split='train')
    return dataset_dict

def write_to_file(data:list,file_path:str):
    with open(file_path,'w') as f:
        for item in data:
            f.write(item)
            f.write('\n')


def get_column_name(dataset):
    column_names = dataset.column_names

    if "instruction" in column_names:
        instruction = "instruction"
    
    if "response" in column_names:
        response = "response"
    elif 'output' in column_names:
        response = 'output'
    elif "code" in column_names:
        response = "code"
    
    if "testcase" in column_names:
        test_case = "testcase"
    else:
        test_case = ""

    return instruction, response,test_case