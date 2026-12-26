#!/usr/bin/env python3
"""Depth-derived sky mask aux sidecar (sub1 sky recipe, 2026-12-26).
Sky = aux depth invalid 0 (CARLA far plane). Not semantic GT.
Usage: make_sky_aux_match5.py manifest1.lst [manifest2.lst ...]
Writes <seq>.aux.semantic_segmentation.zarr beside each ncore json."""
import io, os, sys
import numpy as np
import zarr, zarr.storage
from PIL import Image
from ncore.impl.data.stores import consolidate_compressed_metadata

paths = []
for lst in sys.argv[1:]:
    paths += [l.strip() for l in open(lst) if l.strip()]
print("sequences", len(paths), flush=True)
tot_sky = tot = 0
made = skipped = 0
for jp in paths:
    seq = os.path.basename(jp)[:-5]
    dpath = os.path.join(os.path.dirname(jp), seq + ".aux.depth.zarr")
    spath = os.path.join(os.path.dirname(jp), seq + ".aux.semantic_segmentation.zarr")
    if os.path.exists(spath):
        skipped += 1
        continue
    dr = zarr.open_group(dpath, mode="r")
    dg = dr["annotations/depth"]
    sr = zarr.open_group(spath, mode="w")
    sr.attrs.update(sequence_id=seq, shard_id=0, shard_count=1,
                    aux_root_group_name="annotations")
    sg = sr.require_group("annotations").require_group("semantic_segmentation")
    for cam in dg.group_keys():
        cg = sg.require_group(cam)
        cg.attrs.update(stuff_classes=["foreground", "sky"],
                        source="depth far-plane derived sky mask (not semantic GT)")
        for ts in dg[cam].array_keys():
            depth = np.asarray(dg[cam][ts])
            sky = (depth == 0.0).astype(np.uint8)
            tot_sky += int(sky.sum()); tot += sky.size
            buf = io.BytesIO(); Image.fromarray(sky).save(buf, format="PNG")
            data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
            ds = cg.create_dataset(ts, data=data, chunks=data.shape)
            ds.attrs.update(format="png")
    consolidate_compressed_metadata(zarr.storage.DirectoryStore(spath))
    made += 1
    if made % 20 == 0:
        print("made", made, flush=True)
print("SKY_AUX_OK made", made, "skipped", skipped,
      "sky_frac_new", round(tot_sky / max(tot, 1), 4), flush=True)
