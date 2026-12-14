"""Render the same 1024×768 DUVF and 384×288 label/depth pass used for the tours."""
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from d2r.proxy.duvf import BUILDING_STRUCTURE, PROP, VOID, duv_frames, front_faces, is_architectural


def init_worker(library, meta, destination):
    global cast, scene, rows, classes, output
    cast = ctypes.CDLL(str(library)).cast
    cast.argtypes = [ctypes.c_int]*2+[ctypes.c_void_p]*2+[ctypes.c_int]+[ctypes.c_void_p]*4
    cast.restype = None
    scene = meta
    output = destination
    objects = [o for o in meta['objects'] if not o.get('deleted')]
    rows = np.array([[*o['center'],*o['size'],*np.ravel(o['R']),o['label']] for o in objects], np.float64)
    classes = np.full(max(o['label'] for o in objects)+1, VOID, np.int64)
    for obj in objects:
        classes[obj['label']] = BUILDING_STRUCTURE if obj['structural'] or is_architectural(obj['category']) else PROP


def render_frame(index):
    c = np.ascontiguousarray(scene['c2w'][index], np.float64)
    for w,h in ((384,288),(1024,768)):
        k = np.asarray(scene['K_target'][index],np.float64).copy()
        k[:2] *= w/1024
        depth, label, normal = np.empty((h,w),np.float32), np.empty((h,w),np.uint16),np.empty((h,w),np.int8)
        cast(w,h,c.ctypes.data,k.ctypes.data,len(rows),rows.ctypes.data,depth.ctypes.data,label.ctypes.data,normal.ctypes.data)
        if w == 384:
            Image.fromarray(label).save(output/'owner'/f'{index:04d}.png')
            np.save(output/'depth'/f'{index:04d}.npy',depth.astype(np.float16))
        else:
            meta = dict(objects=scene['objects'],c2w=[c],K_target=[k])
            flags = front_faces(depth[None],label[None],meta)
            rgb = duv_frames(depth[None],label[None],classes,flags)[0]
            Image.fromarray(rgb).save(output/'duvf'/f'{index:04d}.png',compress_level=2)
    return index


def validate_geometry(meta):
    """Check the native raycaster's fixed-width rows before passing raw pointers."""
    def check(value, shape, name):
        a = np.asarray(value, dtype=np.float64)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return a

    count = len(meta["c2w"])
    check(meta["c2w"], (count, 4, 4), "c2w")
    k = check(meta["K_target"], (count, 3, 3), "K_target")
    if (k[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Focal lengths must be positive")
    labels = set()
    for obj in meta["objects"]:
        if obj.get("deleted"):
            continue
        label = obj["label"]
        if type(label) is not int or not 0 < label < 65536 or label in labels:
            raise ValueError("Use unique nonzero uint16 labels")
        labels.add(label)
        check(obj["center"], (3,), "center")
        check(obj["R"], (3, 3), "R")
        if (check(obj["size"], (3,), "size") <= 0).any():
            raise ValueError("Box sizes must be positive")
    if not labels:
        raise ValueError("At least one active object is required")


def render(source, destination, frames, workers):
    meta = json.loads(source.read_text())
    if frames < 56 or frames > len(meta['c2w']) or len(meta['K_target']) != len(meta['c2w']):
        raise ValueError('Supply 56 or more complete camera positions and matching intrinsics')
    validate_geometry(meta)
    if os.path.lexists(destination):
        raise FileExistsError(f'Use a fresh scene directory: {destination}')
    if meta.get('target_wh',[1024,768]) != [1024,768] or meta.get('fps_source',24) != 24:
        raise ValueError('Camera intrinsics must describe 1024x768 at 24 fps')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.d2r-render-') as tmp:
        work = Path(tmp)
        out = work/'scene'
        for name in ('owner','depth','duvf'):
            (out/name).mkdir(parents=True,exist_ok=True)
        lib = work/'cast.so'
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_name('scene_ray.cpp')),'-o',str(lib)],check=True)
        meta.update(c2w=meta['c2w'][:frames],K_target=meta['K_target'][:frames],frames=frames)
        if "timestamps_ns" in meta:
            meta["timestamps_ns"] = meta["timestamps_ns"][:frames]
        with ProcessPoolExecutor(workers,initializer=init_worker,initargs=(lib,meta,out)) as pool:
            for _ in pool.map(render_frame,range(frames),chunksize=2): pass
        labels=np.stack([np.asarray(Image.open(out/'owner'/f'{i:04d}.png')).astype(np.uint16) for i in range(frames)])
        depths=np.stack([np.load(out/'depth'/f'{i:04d}.npy') for i in range(frames)])
        np.savez_compressed(out/'proxy-geometry.npz',label=labels,depth=depths)
        # Expose one geometry archive. Per-frame scratch stays in the temporary directory.
        (out/'depth').rename(work/'depth-scratch')
        (out/'owner').rename(work/'owner-scratch')
        for name in ('scene.json','floorplan.json','label-registry.json'):
            original=source.parent/name
            if original.exists():
                (out/name).write_bytes(original.read_bytes())
        (out/'meta.json').write_text(json.dumps(meta,ensure_ascii=False)+'\n')
        os.rename(out,destination)
