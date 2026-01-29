mkdir -p logs/olmo/group_9/7B-4000-DCLM-1-4000x1-cos-seed42/step928646-unsharded
mkdir hf_models
hf download allenai/OLMo-2-1124-7B --revision stage1-step928646-tokens3896B --local-dir hf_models
python notebooks/convert.py


export load_path=logs/olmo/group_9/7B-4000-DCLM-1-4000x1-cos-seed42/step928646-unsharded
export group_id=group_124
export proc_per_node=8
export base_name=DM-20-7B-4000-DCLM-1-4000x1-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/7B/instruct.yaml \
load_path=${load_path} \
run_name=${base_name}-INST \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/7B/instruct_10B_DM_10B.yaml \
load_path=${load_path} \
run_name=${base_name}-INST_10B_DM_10B \
wandb.project=${group_id}

