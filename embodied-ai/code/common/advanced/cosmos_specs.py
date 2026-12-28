"""Record the shape-related arguments, not model weights, from pinned public checkpoints."""
from pathlib import Path
from upstream import fetch,CACHE,LOCK
import json,hashlib
models={'policy':('Cosmos3-Nano-Policy-DROID','c119c87dc4cca33ddb6b904db93c1348d51db31f'),
        'video':('Cosmos3-Super-Image2Video','aff3063f6864d1f426aa8b650d2448d1c2e2cf54')}
keys={'transformer':'hidden_size num_hidden_layers action_gen action_dim latent_patch_size latent_channel patch_latent_dim num_attention_heads num_key_value_heads head_dim',
      'vae':'scale_factor_spatial scale_factor_temporal'}
out={}
for k,(name,rev) in models.items():
    out[k]={}
    for f,params in keys.items():
        url=f'https://huggingface.co/nvidia/{name}/resolve/{rev}/{f}/config.json'
        b=fetch(url,CACHE/f'{name}-{f}.json')
        d=json.loads(b)
        out[k][f]=dict(url=url,digest=hashlib.sha256(b).hexdigest(),fields={p:d[p] for p in params.split()})
target=LOCK/'cosmos-specs.json'
if target.is_file():assert out==json.loads(target.read_text())
else:target.write_text(json.dumps(out,indent=2)+'\n')
print('Verified both VAE and transformer configurations for each checkpoint.')
