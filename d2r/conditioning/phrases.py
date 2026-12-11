def select_visible_phrases(phrases, label_maps, bound_labels=(), *, limit=63):
    """Keep positive-pixel proxy objects, preserving tiny bound references.

    ``regional_phrases(min_fraction=0)`` returns all scene objects, including
    objects with zero visibility throughout this clip. Filter those before
    applying the phrase budget; the input order already ranks visible area.
    Only geometric label maps are read, never GT appearance pixels.
    """
    import numpy as np

    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError('The visible object phrase budget must be positive')
    bound = set(bound_labels)
    visible_labels = set(np.unique(label_maps).tolist())
    invisible_bound = bound - visible_labels
    if invisible_bound:
        raise ValueError('Reference object labels have no visible proxy pixels in the whole clip: '
                         + ', '.join(map(str, sorted(invisible_bound))))
    visible = [item for item in phrases if item[0] in visible_labels]
    missing_bound = bound - {item[0] for item in visible}
    if missing_bound:
        raise ValueError('Visible reference object labels have no object phrase: '
                         + ', '.join(map(str, sorted(missing_bound))))
    if len(bound) > limit:
        raise ValueError('Reference objects exceed the visible object phrase budget')
    visible.sort(key=lambda item: item[0] not in bound)
    return visible[:limit]
