from datasets import load_dataset

val_dataset = load_dataset("//data/oss_bucket_0/lishuifan/Data/Dataset/livecodebench/code_generation_lite", split="test", version_tag="release_v5", trust_remote_code=True)
print(val_dataset)