#!/bin/sh
# Downloads MNIST into data/. Hashes are pinned, so a corrupt or altered mirror is rejected.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
cd data

fetch() {
    [ -f "$1" ] && return
    curl -fsSL -o "$1.gz.part" "https://ossci-datasets.s3.amazonaws.com/mnist/$1.gz"
    echo "$2  $1.gz.part" | sha256sum -c - || { rm -f "$1.gz.part"; exit 1; }
    gunzip -c "$1.gz.part" > "$1.part"
    mv "$1.part" "$1"
    rm "$1.gz.part"
}

fetch train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
fetch train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
fetch t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
fetch t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
