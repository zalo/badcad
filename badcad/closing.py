"""
Where a fillet gets crowded, as round a sharp corner or between two features,
its strips and the ball in the corner run into each other. This mends such a
place, with no need to know what is there.

The centre of the ball cannot come nearer to the part than r, so it stays out
of the part with a layer of r all round it. Wherever the ball touches the part
in two places at once, its centre is on a crease of that grown part. So the
creases are the path of the ball, and a fillet fills all that is between the
part and the ball on its way.
"""
import itertools
import numpy as np
from manifold3d import Manifold, Mesh64, OpType

SEGMENTS = 32               # of the ball that the part grows by. This only finds the way, and the contacts are exact
LEAST = np.radians(8)       # what two faces that turn less than this leave open cannot be seen
DEEP = 3                    # how far behind the ball there can be something to fill, in units of r
MOST = 1000                 # triangles of the part in one place. With more of them it takes too long
OVER = 1e-4                 # how far pieces go into each other, so that they leave no slits


def _unit(v):
    return v / np.linalg.norm(v)

def _slerp(a, b, k):
    """k+1 directions from a to b"""
    w, t = np.arccos(np.clip(a @ b, -1, 1)), np.linspace(0, 1, k+1)[:, None]
    return a + (b-a)*t if w < 1e-6 else (np.sin((1-t)*w)*a + np.sin(t*w)*b) / np.sin(w)

def _union(pieces):
    return Manifold.batch_boolean(pieces, OpType.Add)

def _box(lo, hi):
    return Manifold.cube(tuple(hi - lo)).translate(tuple(lo))

def _mesh(manifold):
    """Corners, triangles, and the normal of the flat facet that each triangle is in"""
    mesh = manifold.to_mesh64()
    V, T = np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts).astype(np.int64)
    if len(mesh.merge_from_vert):
        to = np.arange(len(V))
        to[np.array(mesh.merge_from_vert).astype(int)] = np.array(mesh.merge_to_vert).astype(int)
        T = to[T]
    run = np.repeat(np.arange(len(mesh.run_original_id)), np.diff(np.array(mesh.run_index).astype(int))//3)
    _, facet = np.unique(np.c_[run, np.array(mesh.face_id).astype(np.int64)], axis=0, return_inverse=True)
    a, b, c = V[T].transpose(1, 0, 2)
    total = np.zeros((facet.max(initial=0) + 1, 3))
    np.add.at(total, facet.ravel(), np.cross(b-a, c-a))
    n = total / np.maximum(np.linalg.norm(total, axis=1), 1e-300)[:, None]
    return V, T, n[facet.ravel()], np.array(mesh.run_original_id)[run]

def nearest(tris, x):
    """The nearest point of each triangle, for one x or for one each"""
    x = np.broadcast_to(x, (len(tris), 3))
    a, d = tris, np.roll(tris, -1, axis=1) - tris
    u = np.clip(((x[:, None]-a)*d).sum(2)/np.maximum((d*d).sum(2), 1e-300), 0, 1)
    rim = a + u[..., None]*d
    i = np.arange(len(tris)), ((rim - x[:, None])**2).sum(2).argmin(1)
    n = np.cross(d[:, 0], d[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    q = x - ((x - a[:, 0])*n).sum(1)[:, None]*n
    inside = ((np.cross(d, q[:, None] - a)*n[:, None]).sum(2) >= 0).all(1)
    return np.where(inside[:, None], q, rim[i])

def _away(tris, X, most):
    """How far each point is from the nearest triangle, if that is less than `most`"""
    low, high, out = tris.min(1) - most, tris.max(1) + most, np.full(len(X), most)
    _, cell = np.unique(np.floor(X/(2*most)), axis=0, return_inverse=True)    # together with others that are near
    order = np.argsort(cell.ravel(), kind='stable')
    for i in range(0, len(X), 128):
        here = order[i:i+128]
        x = X[here]
        near = np.flatnonzero(((low < x.max(0)) & (high > x.min(0))).all(1))
        which, t = np.nonzero(((low[near] < x[:, None]) & (high[near] > x[:, None])).all(2))
        np.minimum.at(out, here[which], np.linalg.norm(nearest(tris[near[t]], x[which]) - x[which], axis=1))
    return out

def _meets(lo, hi, a, b, h):
    """Which of the boxes from lo to hi come near one from a to b, told by cells of size h"""
    start = a.min(0) - h
    size = np.ceil((b.max(0) - start)/h).astype(int) + 2
    cell = lambda x: np.clip(np.floor((x - start)/h).astype(int), 0, size-1)
    corners = list(itertools.product((0, 1), repeat=3))
    def sums(x): return x.cumsum(0).cumsum(1).cumsum(2)
    count = np.zeros(size + 1)
    for c in corners: np.add.at(count, tuple(np.where(c, cell(b)+1, cell(a)).T), (-1)**sum(c))
    full = np.zeros(size + 1)
    full[1:, 1:, 1:] = sums(sums(count)[:-1, :-1, :-1] > .5)
    return sum((-1)**(3-sum(c))*full[tuple(np.where(c, cell(hi)+1, cell(lo)).T)] for c in corners) > .5


def areas(tris):
    return np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)/2

def misfits(part, new, id, r, planes, limit):
    """
    The triangles of a fillet on which no ball fits that only just touches the part, and how much of its surface they
    are. `id` is the original that they are from, if it is known, and those in one of the planes are where its end was cut
    """
    V, T, _, _ = _mesh(part)
    old = V[T]
    V, T, n, ids = _mesh(new)
    tris, middle = V[T], V[T].mean(1)
    look = areas(tris) > 5e-5*r*r
    look &= _away(old, middle, r) > 1e-3*r if id is None else ids == id
    for normal, offset in planes:
        look &= (abs(middle @ normal - offset) > .01*r) | (abs(n @ normal) < 1 - 1e-4)
    tris, middle, n = tris[look], middle[look], n[look]
    bad = np.flatnonzero(abs(_away(old, middle + r*n, 1.1*r) - r) > limit*r)
    bad = tris[bad[_away(old, middle[bad], r) > 1e-3*r]]
    return bad, areas(bad).sum()/max(areas(tris).sum(), 1e-300)

def places(tris, r):
    """Boxes round these triangles, one for all that are close together. Leaves out specks that nobody can see"""
    boxes = [(t.min(0) - r, t.max(0) + r, a) for t, a in zip(tris, areas(tris))]
    while True:
        out = []
        for lo, hi, area in boxes:
            for i, (a, b, c) in enumerate(out):
                if (lo < b).all() and (hi > a).all():
                    out[i] = np.minimum(a, lo), np.maximum(b, hi), area + c
                    break
            else: out.append((lo, hi, area))
        if len(out) == len(boxes): return [(lo, hi) for lo, hi, area in out if area > .05*r*r]
        boxes = out


def fill(part, lo, hi, r, k, turn):
    """What a fillet adds to the part within a box. It also goes on into the part"""
    part = part ^ _box(lo - 3.2*r, hi + 3.2*r)
    if part.num_tri() > MOST: return None
    grown = part.minkowski_sum(Manifold.sphere(r, SEGMENTS)) ^ _box(lo - 2*r, hi + 2*r)
    V, T, n, _ = _mesh(grown)
    x, y, _, _ = _mesh(part)
    balls, block = _way(V, T, n, x[y], part, r, k, turn)
    if not block: return None
    # In a narrow place the block comes out on the other side, or a ball from elsewhere goes through it. So take away
    # all that any ball can reach: a prism goes from each facet of the grown part to the part itself
    block, balls = _union(block) ^ grown ^ _box(lo, hi), _union(balls)
    a, b, _, _ = _mesh(Manifold.batch_boolean([block, part, balls], OpType.Subtract))
    if not len(b): return None
    tris = V[T]
    far = tris - r*n[:, None]
    near = _meets(np.minimum(tris, far).min(1), np.maximum(tris, far).max(1), a[b].min(1), a[b].max(1), r/3)
    prisms = [_prism(t + .01*r*m, t - r*(1 + 1e-6)*m) for t, m in zip(_wider(tris[near], n[near], OVER*r), n[near])]
    return Manifold.batch_boolean([block, balls, *prisms], OpType.Subtract)

def _wider(tris, n, by):
    """Moves the sides of triangles out, by about as much, so that there is no film between neighbors"""
    side = np.roll(tris, -1, axis=1) - tris
    out = np.cross(side, n[:, None])
    out /= np.maximum(np.linalg.norm(out, axis=2), 1e-300)[..., None]
    before = np.roll(out, 1, axis=1)
    return tris + by*(out + before)/np.maximum(1 + (out*before).sum(2), .1)[..., None]

def _prism(top, bottom):
    tris = [[0, 1, 2], [5, 4, 3]] + [t for i, j in ((0, 1), (1, 2), (2, 0)) for t in ([i, i+3, j+3], [i, j+3, j])]
    return Manifold(Mesh64(np.vstack((top, bottom)), np.array(tris, np.uint64)))

def _settle(tris, c, ways, r):
    """The ball that touches the part in about these directions, and those directions"""
    start = c, ways
    tris = tris[((tris.min(1) < c + 1.2*r) & (tris.max(1) > c - 1.2*r)).all(1)]
    for _ in range(12):
        q = nearest(tris, c) - c
        far = np.linalg.norm(q, axis=1)
        level = q @ ways.T/far[:, None]
        found = [np.where((level.argmax(1) == i) & (level[:, i] > .9), far, np.inf).argmin() for i in range(len(ways))]
        q, far = q[found], far[found]
        ways = q/far[:, None]
        if abs(far - r).max() < 1e-7*r: break
        c = c + np.linalg.lstsq(-ways, r - far, rcond=.1)[0]
    return (c, ways) if abs(far - r).max() < 1e-3*r and np.linalg.norm(c - start[0]) < .1*r else start

def _way(V, T, n, tris, part, r, k, turn):
    """
    Pieces of all that the ball reaches as it goes along the creases, and of all behind it, seen from its centre. Moves
    the corners of the creases to where the ball is exactly
    """
    start, end = T.ravel(), np.roll(T, -1, axis=1).ravel()
    there, back = start*len(V) + end, end*len(V) + start
    order = np.argsort(there)
    twin = order[np.searchsorted(there, back, sorter=order)]
    left, right = n[np.arange(len(start))//3], n[twin//3]
    crease = (np.cross(left, right)*(V[end] - V[start])).sum(1) < 0
    crease &= ((left*right).sum(1) < np.cos(LEAST)) & (start < end)
    edges, at = [], {}    # (from, to), and the directions to the contacts at either end
    for h in np.flatnonzero(crease):
        for v in (int(start[h]), int(end[h])): at.setdefault(v, []).append((len(edges), int(v == end[h])))
        edges.append(((int(start[h]), int(end[h])), [(-left[h], -right[h])]*2))
    balls, block, deep = [], [], {}
    for v, here in at.items():
        ways = []
        for i, e in here:
            a, b = edges[i][1][e]
            ways.append((a, b) if e else (b, a))    # as if all came to this corner
        if len(here) == 2:
            (a, b), (c, d) = ways
            V[v], (a, b) = _settle(tris, V[v], np.array([_unit(a+d), _unit(b+c)]), r)
            ways = [(a, b), (b, a)]
            for (i, e), (a, b) in zip(here, ways): edges[i][1][e] = (a, b) if e else (b, a)
        elif len(here) > 2:    # the ball touches three faces, or more
            points = _unit(sum(a+b for a, b in ways))
            rays = np.array([w for pair in ways for w in pair])
            fan = np.vstack([_slerp(a, points, k)[i:i+1] for a in rays for i in range(k+1)] + [_slerp(a, b, k) for a in rays for b in rays])
            balls.append(Manifold.hull_points(np.vstack((V[v] - .01*r*points, V[v] + r*fan))))
            block.append(Manifold.hull_points(np.vstack((V[v], V[v] + DEEP*r*fan))))
        deep[v] = max(_behind(part, V[v], _slerp(a, b, k)[::2], r) for a, b in ways)
    for (v, w), ends in edges:
        d, on, rows = max(deep[v], deep[w]), OVER*r*_unit(V[w] - V[v]), [(V[v], ends[0])]
        turns = np.arccos(np.clip([p @ q for p, q in zip(*ends)], -1, 1)).max()
        steps = int(np.ceil(turns/turn - .01))
        for t in np.arange(1, steps)/steps:    # the way was found with a coarse ball
            rows.append(_settle(tris, V[v]*(1-t) + V[w]*t, np.array([_unit(p*(1-t) + q*t) for p, q in zip(*ends)]), r))
        rows = [(c, _slerp(*pair, k)) for c, pair in [*rows, (V[w], ends[1])]]
        for two in zip(rows, rows[1:]):
            # The balls go on for longer, and a little past both contacts, or a film would be left there
            block.append(Manifold.hull_points(np.vstack([(c + e, *(c + e + d*arc)) for (c, arc), e in zip(two, (-on, on))])))
            balls.append(Manifold.hull_points(np.vstack([(c + 2*e - .01*r*(arc[0] + arc[-1]), *(c + 2*e + r*arc), *(c + 2*e + r*_past(arc)))
                for (c, arc), e in zip(two, (-on, on))])))
    return balls, block

def _past(arc):
    """The directions a little before the first one and after the last one"""
    a, b = arc[0], arc[-1]
    return np.array([_unit(a - .1*_unit(b - a)), _unit(b - .1*_unit(a - b))])

def _behind(part, c, ways, r):
    """How far from the centre of the ball the part begins, in the one of these directions where that is furthest"""
    hits = [part.ray_cast(tuple(c), tuple(c + DEEP*r*w)) for w in ways]
    return .1*r + max(np.linalg.norm(np.array(h[0].position) - c) if h else DEEP*r for h in hits)
