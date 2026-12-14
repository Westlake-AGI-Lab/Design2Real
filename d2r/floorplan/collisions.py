"""Clearance along a camera path and intersections of upright plan boxes."""
from itertools import combinations
import warnings

import numpy as np

EPS = 1e-8
TOLERANCE = 0.05  # metres of overlap allowed between coarse furniture proxies


def _interval(a, b, low, high):
    """Parameter interval of a closed line segment inside an axis-aligned box."""
    enter, leave = 0., 1.
    for x, delta, lo, hi in zip(a, b - a, low, high):
        if abs(delta) < EPS:
            if x < lo - EPS or x > hi + EPS:
                return None
        else:
            first, last = sorted(((lo - x) / delta, (hi - x) / delta))
            enter, leave = max(enter, first), min(leave, last)
            if enter > leave + EPS:
                return None
    return enter, leave


def _inside_floor(a, b, floors):
    intervals = [_interval(a[:2], b[:2], f[:2], f[2:]) for f in floors]
    end = 0.
    for lo, hi in sorted(span for span in intervals if span is not None):
        if lo > end + EPS:
            return False
        end = max(end, hi)
    return end >= 1. - EPS


def _overlap(a, b):
    """Signed penetration on the separating axes of two yaw-rotated boxes."""
    ca, ha, ra = a
    cb, hb, rb = b
    axes = np.column_stack((ra, rb[:, :2]))
    return ha @ abs(ra.T @ axes) + hb @ abs(rb.T @ axes) - abs((cb - ca) @ axes)


def _footprint_inside(box, floors):
    center, half, rotation = box
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half[:2]
    corners = corners @ rotation[:2, :2].T + center[:2]
    # Floor edges partition the bounding rectangle into fully covered or empty cells.
    cuts = []
    for i in (0, 1):
        lo, hi = min(corners[:, i]), max(corners[:, i])
        cuts.append(sorted({lo, hi} | {v for f in floors for v in f[i::2] if lo < v < hi}))
    xs, ys = cuts
    for x, u in zip(xs, xs[1:]):
        for y, v in zip(ys, ys[1:]):
            if any(l <= x and u <= r and bottom <= y and v <= top for l, bottom, r, top in floors):
                continue
            gap = (np.array([(x+u)/2, (y+v)/2, center[2]]),
                   np.array([(u-x)/2, (v-y)/2, half[2]]), np.eye(3))
            if np.min(_overlap(box, gap)) > EPS:
                return False
    return True


def check_layout(plan, objects, poses, knots):
    clearance = plan['camera'].get('clearance_m', .12)
    if not isinstance(clearance, (int, float)) or not 0 <= clearance <= .5:
        raise ValueError("camera.clearance_m must be between 0 and 0.5 metres")
    ceiling = np.inf if plan.get('open_sky') else plan['height']
    if any(not clearance < k['position'][2] < ceiling - clearance for k in knots):
        raise ValueError("Camera height violates floor or ceiling clearance")
    boxes = {o['object_id']: (np.asarray(o['center']), np.asarray(o['size']) / 2, np.asarray(o['R']))
             for o in objects}
    # Check the authored path and the segments joining exported frames at turns.
    for path in (np.asarray(poses)[:, :3, 3], np.array([k['position'] for k in knots])):
        for i, (a, b) in enumerate(zip(path, path[1:])):
            if not _inside_floor(a, b, plan['floors']):
                raise ValueError(f'Camera segment {i} leaves the floor plan')
            for name, (center, half, rotation) in boxes.items():
                extent = half + clearance
                if _interval((a-center) @ rotation, (b-center) @ rotation, -extent, extent):
                    raise ValueError(f'Camera segment {i} violates clearance at {name}')

    walls = {o['object_id'] for o in objects if o['category'] in ('wall', 'window', 'parapet')}
    furniture = {o['id']: o['category'].lower() for o in plan['objects']
                 if o['id'] in boxes and o['id'] not in walls}
    for name in furniture:
        box = boxes[name]
        if not _footprint_inside(box, plan['floors']):
            raise ValueError(f'{name} extends outside the floor plan')
        for wall in sorted(walls):
            penetration = np.min(_overlap(box, boxes[wall]))
            if penetration <= EPS:
                continue
            center, half, rotation = boxes[wall]
            if np.all(abs((box[0]-center) @ rotation) <= half + EPS):
                raise ValueError(f'{name} is centered inside {wall}')
            if penetration > TOLERANCE + EPS:
                warnings.warn(f'{name} overlaps {wall}. Check the wall placement.', stacklevel=2)

    for a, b in combinations(furniture, 2):
        penetration = np.min(_overlap(boxes[a], boxes[b]))
        if penetration <= EPS:
            continue
        if np.linalg.norm(boxes[a][0] - boxes[b][0]) < EPS:
            raise ValueError(f'{a} and {b} occupy the same position')
        if penetration <= TOLERANCE + EPS:
            continue
        # A seat may tuck under a tabletop while its center stays outside the top.
        seat, table = (a, b) if furniture[a] in {'chair', 'stool'} else (b, a)
        if furniture[seat] in {'chair', 'stool'} and furniture[table] in {'desk', 'table', 'dining table'}:
            center, half, rotation = boxes[table]
            local = (boxes[seat][0] - center) @ rotation
            if np.any(abs(local[:2]) > half[:2]):
                continue
        raise ValueError(f'Furniture collision between {a} and {b}')
