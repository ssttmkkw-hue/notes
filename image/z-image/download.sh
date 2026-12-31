#!/bin/bash
# 从 Docker Hub 取 Z-Image-Turbo（约 20 GB，不用装 Docker）。用法：bash download.sh 目标文件夹
set -e; mkdir -p "$1"; cd "$1"; R=ai/z-image-turbo
tok(){ curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$R:pull" | python3 -c "import sys,json;print(json.load(sys.stdin)['token'])"; }
for t in safetensors bf16; do curl -s -H "Authorization: Bearer $(tok)" -H "Accept: application/vnd.oci.image.manifest.v1+json" "https://registry-1.docker.io/v2/$R/manifests/$t" > "man-$t.json"; done
python3 - > list.txt <<'P'
import json
# 画图部分取 bf16 的单个 GGUF 文件，读文字和还原的部分取 safetensors 版
for t,keep in (('safetensors',lambda p:not(p.startswith('transformer/') and p.endswith('.safetensors'))),('bf16',lambda p:p.startswith('z-image'))):
    for l in json.load(open(f'man-{t}.json'))['layers']:
        p=(l.get('annotations') or {}).get('org.cncf.model.filepath')
        if p and keep(p): print(l['digest'],p,l['size'])
P
while read -r d p z; do
  mkdir -p "$(dirname "$p")"; [ -f "$p" ] && [ "$(stat -c %s "$p")" = "$z" ] && continue
  curl -sL --retry 5 -H "Authorization: Bearer $(tok)" -o "$p" "https://registry-1.docker.io/v2/$R/blobs/$d"
  echo "${d#sha256:}  $p" | sha256sum -c
done < list.txt
