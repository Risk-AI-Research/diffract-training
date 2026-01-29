export proc_per_node=2
export OMP_NUM_THREADS=8

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage1/1B-20-DCLM-1-20x1-cos.yaml

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage1/1B-100-DCLM-1-100x1-cos.yaml

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage1/1B-200-DCLM-1-100x2-cos.yaml

torchrun --nproc-per-node ${proc_per_node} scripts/train.py \
configs/experiments/stage1/1B-400-DCLM-1-100x4-cos.yaml