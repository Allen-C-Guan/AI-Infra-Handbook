"""Expose only the inference modules of the upstream Prismatic package."""
from pathlib import Path
import os,sys,yaml
root=Path.cwd()
config=Path(os.environ["LIBERO_CONFIG_PATH"])
pkg=Path(sys.prefix)/f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/libero/libero"
assert pkg.is_dir() and root in pkg.parents
config.mkdir(exist_ok=True,parents=True)
data=dict(benchmark_root=str(pkg),bddl_files=str(pkg/'bddl_files'),init_states=str(pkg/'init_files'),
          datasets=str(root/'data/rlinf'),assets=os.environ["LIBERO_ASSET_PATH"])
(config/'config.yaml').write_text(yaml.safe_dump(data))
for file in ['extern/hf/modeling_prismatic.py','extern/hf/configuration_prismatic.py','extern/hf/processing_prismatic.py','training/train_utils.py','vla/constants.py']:
    p=root/'.cache/series/oft-modules/prismatic'/file
    src=Path(os.environ['OFT_SRC'])/'prismatic'/file
    p.parent.mkdir(exist_ok=True,parents=True)
    assert src.is_file()
    if not p.exists():p.symlink_to(src)

# The official data_utils re-exports this enum, alongside its TF data pipeline.
# Expose only that identical object in the inference-only overlay.
real=Path(os.environ['OFT_SRC'])/'prismatic/vla/datasets/rlds/utils/data_utils.py'
reexport='from prismatic.vla.constants import NormalizationType'
assert reexport in real.read_text().splitlines()
alias=root/'.cache/series/oft-modules/prismatic/vla/datasets/rlds/utils/data_utils.py'
alias.parent.mkdir(exist_ok=True,parents=True)
alias.write_text(reexport+'\n')
# TableArena reads a package-relative XML before consulting LIBERO_CONFIG_PATH.
assert (Path(data["assets"])/'scenes/libero_tabletop_base_style.xml').is_file()
if not (pkg/'assets').exists():
    (pkg/'assets').symlink_to(data["assets"],target_is_directory=True)
