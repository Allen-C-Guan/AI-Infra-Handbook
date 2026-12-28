#!/bin/bash
# Run after building the in-tree shared PETSc with this MPI installation.
set -euo pipefail
arch="${PETSC_DIR:?}/${PETSC_ARCH:?}"
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
mpicc -Wall -I"$arch/include" -I"$PETSC_DIR/include" "$src/faces.c" -L"$arch/lib" -Wl,-rpath,"$arch/lib" -lpetsc -o "$1/faces"
mpiexec -n 4 "$1/faces" > "$1/events.txt"
python - "$1" "$src/faces.c" <<'PY'
from pathlib import Path
import json,sys,hashlib
out=Path(sys.argv[1])
data=[json.loads(line) for line in (out/'events.txt').read_text().splitlines()]
assert len(data)==8
for k,used,point in [('STAR',32,3),('BOX',36,4)]:
    selected=[v for v in data if v['type']==k]
    assert [v['rank']for v in selected]==list(range(4))
    for v in selected:
        assert v['written']==used and v['unchanged']==36-used and v['widths']==[6,6]
        assert v['sum']==4*used and v['point44']==(point if v['xy']==[4,4]else -1)
result=dict(events=data,c_source=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest())
(out/'petsc.json').write_text(json.dumps(result,indent=1))
PY
