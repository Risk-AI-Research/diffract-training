<div align="center">
  <h1>Diffract: Spectral View of LLM Domain Adaptation</h1>
</div>

Repository to reproduce training models.

## Installation

First, install [PyTorch](https://pytorch.org) following the instructions specific to your operating system.

For training and fine-tuning, we recommend installing from source:

```bash
conda create --name olmo python=3.12 -y
conda activate olmo

pip install -e .[all]
pip install flash-attn --no-build-isolation
```

### Steps to reproduce

To reproduce any of the training processes of stage 1 pre-train:

```bash
bash experiments/stage1/stage1.sh
```

To reproduce any of the training processes of CPT:
```bash
# 4T
bash experiments/stage2/4T/10B/stage2.sh
bash experiments/stage2/4T/20B/stage2.sh
bash experiments/stage2/4T/50B/stage2.sh

# 400B
bash experiments/stage2/400B/10B/stage2.sh
bash experiments/stage2/400B/20B/stage2.sh
bash experiments/stage2/400B/50B/stage2.sh

# 200B
bash experiments/stage2/200B/10B/stage2.sh
bash experiments/stage2/200B/20B/stage2.sh
bash experiments/stage2/200B/50B/stage2.sh

# 100B
bash experiments/stage2/100B/10B/stage2.sh
bash experiments/stage2/100B/20B/stage2.sh
bash experiments/stage2/100B/50B/stage2.sh

# 20B
bash experiments/stage2/20B/10B/stage2.sh
bash experiments/stage2/20B/20B/stage2.sh
bash experiments/stage2/20B/50B/stage2.sh

# instruct code wiki
bash experiments/stage_2_instruct_code_wiki/1B/group_52.sh
bash experiments/stage_2_instruct_code_wiki/1B/group_53.sh
bash experiments/stage_2_instruct_code_wiki/1B/group_57.sh
bash experiments/stage_2_instruct_code_wiki/1B/group_61.sh
bash experiments/stage_2_instruct_code_wiki/1B/group_65.sh

# 7B
bash experiments/stage_2_instruct_code_wiki/7B/group_113.sh
bash experiments/stage_2_instruct_code_wiki/7B/group_124.sh
bash experiments/stage_2_instruct_code_wiki/7B/group_136.sh

```

Example for converting model to hf:
```bash
mkdir -p logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/
wget -O logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/model.pt https://olmo-checkpoints.org/ai2-llm/peteish1/step1907359-unsharded/model.pt
wget -O logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/config.yaml https://olmo-checkpoints.org/ai2-llm/peteish1/step1907359-unsharded/config.yaml

python scripts/convert_olmo2_to_hf.py \
--input_dir logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded \
--output_dir logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded-hf/ \
--tokenizer_json_path olmo_data/tokenizers/allenai_dolma2.json
```

For eval we use [OLMES](https://github.com/allenai/olmes): 
```bash
git clone https://github.com/allenai/olmes.git
cd olmes

conda create -n olmes python=3.10
conda activate olmes
pip install "transformers<4.54.0"
pip install -e .[gpu]

# run eval 
olmes --batch-size 8 --save-raw-requests true --num-workers 1 \
--task "arc_easy:rc::olmes" \
--model-args '{"max_length" : 4096, "model_type" : "vllm"}' \
--model logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded-hf/ \
--output-dir results/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/

olmes --batch-size 8 --save-raw-requests true --num-workers 1 \
--task "winogrande:rc::olmes" \
--model-args '{"max_length" : 4096, "model_type" : "vllm"}' \
--model logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded-hf/ \
--output-dir results/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/

olmes --batch-size 8 --save-raw-requests true --num-workers 1 \
--task "hellaswag:rc::olmes" \
--model-args '{"max_length" : 4096, "model_type" : "vllm"}' \
--model logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded-hf/ \
--output-dir results/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/

olmes --batch-size 8 --save-raw-requests true --num-workers 1 \
--task "gsm8k::olmes" \
--model-args '{"max_length" : 4096, "model_type" : "vllm"}' \
--model logs/olmo/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded-hf/ \
--output-dir results/group_9/1B-4000-DCLM-1-4000x1-cos-seed42/step1907359-unsharded/
```




To improve speed of training you can manually download files from training config and change paths to local.

## Repository based on [OLMo repository](https://github.com/allenai/OLMo)