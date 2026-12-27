"""Check downloaded, unscaled PNG triptychs against independent preflight masks."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

base, plans = map(Path, sys.argv[1:3])
reports = {r["case"]:r for r in map(json.loads, (base/"metrics.txt").read_text().splitlines())}
for case in ("desk","style","sky"):
    a,b,c = np.split(np.asarray(Image.open(base/(case+".png")).convert("RGB")),3,axis=1)
    def read(name):
        return np.asarray(Image.open(plans/case/(name+".png")))
    np.testing.assert_array_equal(a,read("original"))
    np.testing.assert_array_equal(b,read("preview"))
    delta = np.any(a != c, axis=-1)
    outside = int((delta & (read("alpha")==0)).sum())
    transition = int((delta & (read("mask")==0)).sum())
    report = reports[case]
    if not delta.any() or outside or report["changed"] != delta.sum() or report["outside"] != outside:
        raise ValueError(case+" failed pixel check")
    print(case,"changed",delta.sum(),"outside initial",transition,"outside alpha",outside,
          "first changed row",np.where(delta)[0].min(),"seconds",report["seconds"])
