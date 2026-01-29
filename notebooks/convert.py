import os
import safetensors
import torch
base_path = 'hf_models/' # pass to folder with model 7B model
import json

with open(os.path.join('hf_models', 'config.json'), 'r') as f:
    cfg = json.load(f)
    
from glob import glob
all_keys = {}
for path in glob(os.path.join(base_path,'*.safetensors')):
    with safetensors.safe_open(path, 'pt') as f:
        all_keys.update({
            k: f.get_tensor(k) for k in f.keys()
        })
        
n_layers = cfg['num_hidden_layers']

new_dict = {
    'transformer.wte.weight': all_keys['model.embed_tokens.weight'],
    'transformer.ln_f.weight': all_keys['model.norm.weight'],
}
new_dict['transformer.ff_out.weight'] = all_keys['lm_head.weight']

for layer_i in range(n_layers):
    prefix = f'model.layers.{layer_i}.'
    block_prefix = f'transformer.blocks.{layer_i}.'

    q_proj = all_keys[prefix + 'self_attn.q_proj.weight']
    k_proj = all_keys[prefix + 'self_attn.k_proj.weight']
    v_proj = all_keys[prefix + 'self_attn.v_proj.weight']
    new_dict[block_prefix + 'att_proj.weight'] = torch.cat([q_proj, k_proj, v_proj])

    new_dict[block_prefix + 'attn_out.weight'] = all_keys[prefix + 'self_attn.o_proj.weight']

    new_dict[block_prefix + 'q_norm.weight'] = all_keys[prefix + 'self_attn.q_norm.weight']
    new_dict[block_prefix + 'k_norm.weight'] = all_keys[prefix + 'self_attn.k_norm.weight']

    gate_proj = all_keys[prefix + 'mlp.gate_proj.weight']
    up_proj = all_keys[prefix + 'mlp.up_proj.weight']
    new_dict[block_prefix + 'ff_proj.weight'] = torch.cat([up_proj, gate_proj])

    # FFN 
    new_dict[block_prefix + 'ff_out.weight'] = all_keys[prefix + 'mlp.down_proj.weight']

    # layer norms
    new_dict[block_prefix + 'attn_norm.weight'] = all_keys[prefix + 'post_attention_layernorm.weight']
    new_dict[block_prefix + 'ff_norm.weight'] = all_keys[prefix + 'post_feedforward_layernorm.weight']

unsharded_path = 'logs/olmo/group_9/7B-4000-DCLM-1-4000x1-cos-seed42/step928646-unsharded'
os.makedirs(unsharded_path, exist_ok=True)

torch.save(
    new_dict,
    os.path.join(unsharded_path, 'model.pt')
)