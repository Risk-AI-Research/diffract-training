# 20B stage 2
export load_path=logs/olmo/group_9/1B-400-DCLM-1-100x4-cos-seed42/step190734-unsharded/
export group_id=group_26
export proc_per_node=2
export base_name=DM-20-1B-400-DCLM-1-100x4-cos-s42
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/20B-mixes/DM-replay-20-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-DCLM2.yaml \
load_path=${load_path} \
run_name=${base_name}-TEXT \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/20B-mixes/DM-replay-20-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-8BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-8BDM \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/20B-mixes/DM-replay-20-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-16BDM.yaml \
load_path=${load_path} \
run_name=${base_name}-16BDM \
wandb.project=${group_id}

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage2/20B-mixes/DM-replay-20-1B-4000-olmo-stage-1-stage-1-4000x1-cos-s42-DM.yaml \
load_path=${load_path} \
run_name=${base_name}-20BDM \
wandb.project=${group_id}