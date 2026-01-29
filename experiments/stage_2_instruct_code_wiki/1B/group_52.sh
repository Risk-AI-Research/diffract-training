mkdir -p logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded

wget -O logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/model.pt \
https://olmo-checkpoints.org/ai2-llm/peteish1/step1907359-unsharded/model.pt

export load_path=logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded
export group_id=group_52
export proc_per_node=2
export base_name=DM-20-1B-4000-DCLM-1-4000x1-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/1B/instruct.yaml \
load_path=${load_path} \
run_name=${base_name}-INST \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/1B/instruct_10B_DM_10B.yaml \
load_path=${load_path} \
run_name=${base_name}-INST_10B_DM_10B \
wandb.project=${group_id}