export load_path=logs/olmo/group_9/1B-100-DCLM-1-100x1-cos-seed42/step47685-unsharded/
export group_id=group_65
export proc_per_node=2
export base_name=DM-20-1B-100-DCLM-1-100x1-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/1B/instruct_10B_DM_10B.yaml \
load_path=${load_path} \
run_name=${base_name}-INST \
wandb.project=${group_id}


export load_path=logs/olmo/group_9/1B-400-DCLM-1-100x4-cos-seed42/step190734-unsharded/
export group_id=group_65
export proc_per_node=2
export base_name=DM-20-1B-400-DCLM-1-100x4-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/mixes/1B/instruct_10B_DM_10B.yaml \
load_path=${load_path} \
run_name=${base_name}-INST_10B_DM_10B \
wandb.project=${group_id}