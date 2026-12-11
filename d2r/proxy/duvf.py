"""CWM-style DUV proxy video for CA-1M clips: log depth plus coarse semantic chroma.

Channel 0 is fixed-log depth (0.3-256 m, near is bright, no hit is 0); channels
1-2 place one of Code World Model's 12 semantic IDs on its 4x3 chroma grid.
Architectural boxes are building_structure, every other box is prop and
uncovered pixels are void. With front=True the +x face of a FRONTAL object's
box (CA-1M's box frame puts the object front on +x; is_frontal) is coded as its own ID, so
orientation is visible in every frame. The proxy carries no object colour, edge
or texture: geometry comes from depth, identity and appearance from the bound text.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

TARGET_WH = (1024, 768)
STRUCTURAL = {'wall', 'floor', 'ceiling', 'door_frame', 'door frame', 'baseboard'}

DEPTH_NEAR, DEPTH_FAR, DEPTH_VALID = .3, 256., 1e-3
SEMANTIC_U, SEMANTIC_V = (32, 96, 160, 224), (43, 128, 213)
VOID, BUILDING_STRUCTURE, FRONT, PROP = 0, 6, 8, 11
ARCHITECTURE = STRUCTURAL | {'door', 'window', 'doorframe', 'staircase', 'stairs'}
ARCHITECTURE_WORDS = re.compile(
    r'\b(wall|floor|ceiling|baseboard|skirting|doors?|doorframe|windows?|stairs?|staircase|stair step|beam|'
    r'column|pillar)\b')


def is_architectural(category):
    return category in ARCHITECTURE or bool(ARCHITECTURE_WORDS.search(category))
# Free-form CA-1M categories whose front is meaningful (it follows the +x convention), by keyword.
FRONTAL_WORDS = re.compile(
    r'\b(sofa|couch|armchair|chair|bed|cabinets?|cupboard|shelf|bookshelf|bookcase|wardrobe|dresser|drawers?|'
    r'nightstand|desk|television|tv|monitor|oven|stove|microwave|refrigerator|fridge|dishwasher|washing machine|'
    r'printer|speaker|piano|sink|washbasin|basin|toilet|bathtub|radiator|painting|artwork|picture|photo|poster|'
    r'mirror|clock|whiteboard|frame)\b')
NOT_FRONTAL_WORDS = re.compile(
    r'\b(magnet|remote|sheet|bedsheet|cover|cushion|pillow|roll|paper|tube|lamp|brush|pet)\b')


def is_frontal(category):
    return (not is_architectural(category) and bool(FRONTAL_WORDS.search(category))
            and not NOT_FRONTAL_WORDS.search(category))


# Frontal categories that stand or hang against a wall: a +x pointing into the nearest wall is an annotation
# flip (about 3-5% of them). Chairs and desks may legitimately face a wall and keep +x.
WALL_BACKED_WORDS = re.compile(
    r'\b(sofa|couch|bed|cabinets?|cupboard|shelf|bookshelf|bookcase|wardrobe|dresser|drawers?|nightstand|'
    r'television|tv|monitor|oven|stove|microwave|refrigerator|fridge|dishwasher|washing machine|piano|sink|'
    r'washbasin|basin|toilet|bathtub|radiator|painting|artwork|picture|photo|poster|mirror|clock|whiteboard|'
    r'frame)\b')


def front_vector(obj, walls):
    """World unit front of a frontal object: +x of its CA-1M box, flipped for a wall-backed object whose +x
    points into the nearest wall it stands against."""
    center, R, size = (np.asarray(obj[k], np.float64) for k in ('center', 'R', 'size'))
    front = R[:, 0]
    if not WALL_BACKED_WORDS.search(obj['category']):
        return front
    nearest = None
    for wall in walls:
        w_center, w_R, w_size = (np.asarray(wall[k], np.float64) for k in ('center', 'R', 'size'))
        thin = int(w_size.argmin())
        offset = center - w_center
        distance = offset @ w_R[:, thin]
        within = all(abs(offset @ w_R[:, a]) <= w_size[a] / 2 + .3 for a in range(3) if a != thin)
        if within and abs(distance) < size.max() / 2 + .6 and (nearest is None or abs(distance) < nearest[0]):
            nearest = (abs(distance), w_R[:, thin] * np.sign(distance))
    horizontal = np.array([front[0], front[1], 0.])
    if nearest is not None and horizontal @ nearest[1] < -.7 * np.linalg.norm(horizontal):
        return -front
    return front


def front_faces(depth, label, meta):
    """[F,H,W] bool: pixels whose nearest hit is the +x (front) face of a FRONTAL object's box."""
    frames, height, width = depth.shape
    scale = width / TARGET_WH[0]
    ys, xs = np.mgrid[0:height, 0:width]
    boxes = {o['label']: o for o in meta['objects'] if is_frontal(o['category']) and not o.get('deleted')}
    walls = [o for o in meta['objects'] if o['category'] == 'wall']
    sign = {value: 1. if front_vector(o, walls) @ np.asarray(o['R'])[:, 0] > 0 else -1. for value, o in boxes.items()}
    front = np.zeros(depth.shape, bool)
    for f in range(frames):
        K = np.asarray(meta['K_target'][f], np.float64).copy()
        K[:2] *= scale
        c2w = np.asarray(meta['c2w'][f], np.float64)
        for value in set(np.unique(label[f]).tolist()) & boxes.keys():
            hit = label[f] == value
            rays = np.stack([(xs[hit] + .5 - K[0, 2]) / K[0, 0], (ys[hit] + .5 - K[1, 2]) / K[1, 1],
                             np.ones(int(hit.sum()))], -1)
            points = c2w[:3, 3] + depth[f][hit][:, None] * (rays @ c2w[:3, :3].T)
            box = boxes[value]
            local = (points - np.asarray(box['center'])) @ np.asarray(box['R']) / (np.asarray(box['size']) / 2)
            front[f][hit] = (np.abs(local).argmax(-1) == 0) & (sign[value] * local[:, 0] > 0)
    return front


def duv_frames(depth, label, classes, front=None):
    """depth [F,H,W] metres, label [F,H,W] object labels, classes: label -> semantic ID,
    front: optional [F,H,W] bool mask of front-face pixels."""
    valid = depth > DEPTH_VALID
    clipped = np.clip(depth, DEPTH_NEAR, DEPTH_FAR)
    normalized = (np.log(DEPTH_FAR) - np.log(clipped)) / (np.log(DEPTH_FAR) - np.log(DEPTH_NEAR))
    d = np.where(valid, np.floor(np.clip(normalized, 0., 1.) * 255. + .5), 0).astype(np.uint8)
    semantic = np.where(valid, classes[label], VOID)
    if front is not None:
        semantic = np.where(valid & front, FRONT, semantic)
    u = np.asarray(SEMANTIC_U, np.uint8)[semantic % 4]
    v = np.asarray(SEMANTIC_V, np.uint8)[semantic // 4]
    return np.stack((d, u, v), axis=-1)


def clip_duv(folder, out_name='duv', size=None, front=False):
    meta = json.loads((folder / 'meta.json').read_text())
    geometry = np.load(folder / 'proxy-geometry.npz')
    label = geometry['label'].astype(np.int64)
    classes = np.full(max(int(label.max()), max(o['label'] for o in meta['objects'])) + 1, VOID, np.int64)
    for obj in meta['objects']:
        architectural = obj['structural'] or is_architectural(obj['category'])
        classes[obj['label']] = BUILDING_STRUCTURE if architectural else PROP
    depth = geometry['depth'].astype(np.float32)
    frames = duv_frames(depth, label, classes, front_faces(depth, label, meta) if front else None)
    out = folder / out_name
    out.mkdir(exist_ok=True)
    for index, frame in enumerate(frames):
        image = Image.fromarray(frame)
        if size is not None:
            image = image.resize(size, Image.NEAREST)
        image.save(out / f'{index:04d}.png')
    return str(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, nargs='+', required=True)
    parser.add_argument('--out-name', default='duv')
    parser.add_argument('--size', type=int, nargs=2, metavar=('W', 'H'), help='nearest resize (default: 384x288)')
    parser.add_argument('--clips', nargs='*', help='only these clip folder names')
    parser.add_argument('--front', action='store_true', help='code the front (+x) face of FRONTAL objects')
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    folders = [p for root in args.processed for p in sorted(root.glob('*/*'))
               if (p / 'proxy-geometry.npz').exists() and (not args.clips or p.name in args.clips)]
    work = partial(clip_duv, out_name=args.out_name, size=tuple(args.size) if args.size else None,
                   front=args.front)
    with ProcessPoolExecutor(args.workers) as pool:
        for done in pool.map(work, folders):
            print('DUV', done, flush=True)


if __name__ == '__main__':
    main()
