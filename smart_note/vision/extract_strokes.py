"""Trace every skeleton edge once. Graph segments are not known pen strokes."""
import numpy as np


def trace_strokes(skeleton):
    pixels = {(int(x), int(y)) for y, x in np.argwhere(skeleton)}
    graph = {}
    for x, y in pixels:
        neighbors = []
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
            q = (x + dx, y + dy)
            if q not in pixels:
                continue
            # Do not add diagonal shortcuts across an existing right-angle path.
            if dx and dy and ((x + dx, y) in pixels or (x, y + dy) in pixels):
                continue
            neighbors.append(q)
        graph[(x, y)] = sorted(neighbors, key=lambda q: (q[1], q[0]))
    visited = set()
    paths = []

    def walk(start, neighbor):
        points = [start, neighbor]
        visited.add(frozenset((start, neighbor)))
        previous, current = start, neighbor
        while len(graph[current]) == 2 and current != start:
            following = next(q for q in graph[current] if q != previous)
            edge = frozenset((current, following))
            if edge in visited:
                break
            visited.add(edge)
            points.append(following)
            previous, current = current, following
        return points

    ordered = sorted(pixels, key=lambda q: (q[1], q[0]))
    for point in ordered:
        if not graph[point]:
            paths.append([point])
        elif len(graph[point]) != 2:
            for neighbor in graph[point]:
                if frozenset((point, neighbor)) not in visited:
                    paths.append(walk(point, neighbor))
    # Remaining edges belong to closed loops.
    for point in ordered:
        for neighbor in graph[point]:
            if frozenset((point, neighbor)) not in visited:
                paths.append(walk(point, neighbor))
    return [{'id': i, 'points': [list(p) for p in path]} for i, path in enumerate(paths)]


def reorder(strokes, order=None, reverse=()):
    by_id = {s['id']: s for s in strokes}
    order = list(by_id) if order is None else list(order)
    if len(order) != len(by_id) or set(order) != set(by_id) or not set(reverse) <= set(by_id):
        raise ValueError('Order must contain every stroke ID exactly once; reverse IDs must exist')
    return [dict(by_id[i], points=list(reversed(by_id[i]['points'])) if i in reverse
                 else list(by_id[i]['points'])) for i in order]
