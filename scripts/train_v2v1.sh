#!/bin/sh
env="v2v"
# map="3s5z"
algo="hatrpo"
exp="v2v_hatrpo_test"

echo "env is ${env}, algo is ${algo}, exp is ${exp}"
CUDA_VISIBLE_DEVICES=1 python ./scripts/train/train_v2v.py --env_name ${env} \
--algorithm_name ${algo} \
--experiment_name ${exp} \
--seed 42 \
--n_rollout_threads 10 \
--num_env_steps 10000000 \
--ppo_epoch 10 \
--num_mini_batch 1 \
--episode_length 200

