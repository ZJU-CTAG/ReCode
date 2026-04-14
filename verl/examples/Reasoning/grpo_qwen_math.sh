set -x

project_name=Qwen_grpo

DataDir=DataDir
ActorModelPath=Qwen/Qwen2.5-Math-7B


RewardModelPath=RewardModelPath


train_batch_size=32
ppo_mini_batch_size=32
ppo_micro_batch_size_per_gpu=16
log_prob_micro_batch_size_per_gpu=64
roll_n=8
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 4))
overlong_penalty_factor=1.0
max_num_gen_batches=10
gen_prompt_bsz=$((train_batch_size * 3))
total_epochs=20

experiment_name=grpo_code_rm_math
reward_components=\'code,rm\' # code,rm \\
# train_prompt_bsz=512

python3 -m verl.trainer.main_ppo \
    reward_model.enable=True \
    reward_model.reward_manager=prime_code \
    reward_model.model.path=$RewardModelPath \
    reward_model.strategy=fsdp \
    reward_model.micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    +reward_model.reward_kwargs.reward_components=$reward_components\
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files=$DataDir/train.parquet \
    data.val_files=$DataDir/test.parquet \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=${max_prompt_length}  \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=True \
    data.truncation='left' \
    data.gen_batch_size=$gen_prompt_bsz \
    actor_rollout_ref.model.path=$ActorModelPath \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.do_sample=True\
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.n=$roll_n \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','swanlab'] \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.default_local_dir=checkpoints/${project_name}/${experiment_name}\
    trainer.resume_mode=auto \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=100 \
    trainer.total_epochs=$total_epochs $@

