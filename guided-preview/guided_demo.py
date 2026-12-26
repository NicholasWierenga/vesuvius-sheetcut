"""Generate the local PHerc. 139 demonstration from nine public AWS objects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from numcodecs import Blosc
import numpy as np
import requests

import guided
from sheetcut.__main__ import save,digest

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/"
PATHS = {
    "ct": BASE+"volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/",
    "m7": BASE+"representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"
}
ORIGIN = [2176,3072,3456]
PITCH = [9.362]*3


def get(name, sha, existing):
    kind, key = name.split(".")
    if existing:
        path = next((p for s in ("data","halo","") if (p:=existing/s/name).is_file()),None)
        if path is None:
            raise FileNotFoundError(name)
        contents = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                with requests.get(PATHS[kind]+key.replace("_","/"),timeout=45,stream=True) as response:
                    response.raise_for_status()
                    contents = response.raw.read(3_000_001)
                break
            except requests.RequestException:
                if attempt==2:
                    raise
                time.sleep(2**attempt)
    if sha256(contents).hexdigest()!=sha:
        raise ValueError(f"Unexpected object bytes for {name}")
    return contents


def demo(out,existing=None):
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path(__file__).with_name("demo_inputs.json").read_text())
    context=np.zeros((192,)*3,np.uint8)
    corner=np.asarray(ORIGIN)-32
    for name, sha in manifest.items():
        b=get(name,sha,existing)
        if name.startswith("ct"):
            ct=np.frombuffer(b,"u1").reshape((128,)*3)
            continue
        blob=np.frombuffer(Blosc().decode(b),"u1").reshape((192,)*3)
        if not ((blob==255)|(blob==0)).all():
            raise ValueError("Expected 0/255")
        diff=192*np.array(list(map(int,name.split(".")[1].split("_"))))-corner
        dst=tuple(slice(max(i,0),min(192+i,192)) for i in diff)
        src=tuple(slice(max(-i,0),min(192-i,192)) for i in diff)
        context[dst]=blob[src]==255
    lab=context[32:160,32:160,32:160].copy()
    for key,array in (("ct",ct),("labels",lab),("context",context)):
        save(out/f"{key}.tif",array)
    frame=dict(schema=1,origin_zyx=ORIGIN,voxel_um_zyx=PITCH,offset_um_zyx=[0.,0.,0.],
               volume="PHerc0139/20250728140407",ct=digest(ct),normalized=digest(lab),shape=list(ct.shape))
    cfg=out/"frame.json"
    cfg.write_text(json.dumps(frame,indent=2))
    path=out/"proposal"
    subprocess.run([sys.executable,"-B","-m","sheetcut","propose",str(out/"ct.tif"),
                    str(out/"labels.tif"),str(path)],check=True)
    return guided.build(out/"ct.tif",out/"labels.tif",path,out/"review",
                        [72,77,75],[82,14,81],[90,79,84],ORIGIN,PITCH,
                        out/"context.tif",[32]*3,cfg)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--cache",type=Path,help="Existing public raw chunks. Disable network reads.")
    args=p.parse_args()
    demo(args.out,args.cache)
