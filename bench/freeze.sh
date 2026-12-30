#!/bin/bash
# usage: bench/freeze.sh <tree> <name>    Copies the binaries of a tree to wt/bin-<name>, so that runs are not disturbed by a rebuild.
cd "$(dirname "$0")/.." || exit 1
D=wt/bin-$2/build/bin; rm -rf "wt/bin-$2"; mkdir -p "$D" && cp -a "$1"/build/bin/*.so* "$1"/build/bin/llama-server "$D/" && git -C "$1" rev-parse --short=9 HEAD > "wt/bin-$2/COMMIT"
mv "$D/llama-server" "$D/llama-server.bin"
printf '#!/bin/bash\nd=$(dirname "$(readlink -f "$0")")\nexport LD_LIBRARY_PATH=$d\nexec -a llama-server "$d/llama-server.bin" "$@"\n' > "$D/llama-server"; chmod +x "$D/llama-server"; echo "$D"
