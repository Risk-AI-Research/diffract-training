# 50B stage 2
export load_path=logs/olmo/group_9/1B-400-DCLM-1-100x4-cos-seed42/step190734-unsharded/
export group_id=group_26
export proc_per_node=2
export base_name=DM-50-1B-400-DCLM-1-100x4-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/DM-replay-50-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-TEXT.yaml \
load_path=${load_path} \
run_name=${base_name}-TEXT \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/DM-replay-50-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-40BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-40BDM \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/DM-replay-50-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-20BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-20BDM \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/DM-MIXES/DM-replay-50-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-50BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-50BDM \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/DM-MIXES/DM-replay-50-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s17-50BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-50BDM \
wandb.project=${group_id}