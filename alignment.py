"""Continuous right-of-way optimisation with reversible local edits."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from backbone import pair_weights


def flow(points, edges, count):
    """Derivative of detour with respect to each link's length, for fixed routes."""
    a, b = edges.T
    lengths = np.linalg.norm(points[a]-points[b], axis=1)
    graph = csr_matrix((lengths, (a, b)), shape=(len(points), len(points)))
    d, prev = dijkstra(graph, directed=False, indices=np.arange(count), return_predecessors=True)
    weights, dist = pair_weights(points[:count])
    weights = (.6 * weights + .4 * (2 / (count * (count - 1)))) / dist
    weights = np.tril(weights, -1)
    value = (d[:, :count] * weights).sum()
    loads = np.zeros((len(points), len(points)))
    for i in range(count):
        ticket = np.zeros(len(points))
        ticket[:count] = weights[i]
        for v in np.argsort(-d[i]):
            if ticket[v] > 0 and v != i:
                u = prev[i, v]
                loads[u, v] += ticket[v]
                ticket[u] += ticket[v]
    return value, (loads[a, b] + loads[b, a])


def grid(people):
    x, y = np.floor(people[:, :2].T + 32).astype(np.int64)
    key = 64 * x + y
    order = np.argsort(key, kind="stable")
    offsets = np.searchsorted(key[order], np.arange(64*64+1))
    return people[order], offsets


@njit
def cover(x, y, xx, yy, length, people, offsets, counts, sign):
    """Count the nearest member of the scorer's evenly sampled chord, not a tube."""
    xl = int(min(x, xx) + 31)
    xh = int(max(x, xx) + 33)
    yl = int(min(y, yy) + 31)
    yh = int(max(y, yy) + 33)
    steps = max(1, int(length / .05))
    dx, dy = (xx - x) / steps, (yy - y) / steps
    scale = 1. / max(1e-18, dx*dx + dy*dy)
    benefit = 0.
    for col in range(xl, xh+1):
        for i in range(offsets[64*col + yl], offsets[64*col + yh+1]):
            a, b = people[i, 0] - x, people[i, 1] - y
            k = min(steps, max(0., np.rint((a*dx + b*dy) * scale)))
            if (a-k*dx)**2 + (b-k*dy)**2 < .99999999:
                counts[i] += sign
                if counts[i] == (sign+1)//2:
                    benefit += people[i, 2]
    return benefit * sign


@njit
def fermat(points, a, b, c):
    """Geometric median of the three ends of a Y junction."""
    x, y = (points[a] + points[b] + points[c]) / 3.
    for _ in range(12):
        sx = sy = sw = 0.
        for z in (a, b, c):
            w = 1. / max(1e-8, np.hypot(x-points[z, 0], y-points[z, 1]))
            sx += points[z, 0]*w
            sy += points[z, 1]*w
            sw += w
        x, y = sx/sw, sy/sw
    return x, y


@njit
def link(adj, degree, weights, a, b, w):
    adj[a, degree[a]] = b
    adj[b, degree[b]] = a
    degree[a] += 1
    degree[b] += 1
    weights[a, b] = weights[b, a] = w


@njit
def unlink(adj, degree, a, b):
    for i in range(degree[a]):
        if adj[a, i] == b:
            degree[a] -= 1
            adj[a, i] = adj[a, degree[a]]
            return


@njit
def shift(points, adj, degree, a, scale):
    x, y = points[a]
    u = adj[a, 0]
    mode = np.random.random()
    if mode < .20 and degree[a] <= 3:
        if degree[a] == 1:
            xx, yy = points[u]
        elif degree[a] == 2:
            v = adj[a, 1]
            xx, yy = (points[u]+points[v])/2.
        else:
            xx, yy = fermat(points, u, adj[a, 1], adj[a, 2])
        t = np.random.random()
        return x + t*(xx-x), y + t*(yy-y)
    size = 2. ** np.random.uniform(-8., 1.2) * scale
    return x + np.random.normal()*size, y + np.random.normal()*size


@njit
def closest(points, n, adj, degree, x, y):
    a = b = -1
    bx = by = 0.
    best = 1e9
    for u in range(n):
        for j in range(degree[u]):
            v = adj[u, j]
            if u >= v:
                continue
            xx, yy = points[u]
            dx, dy = points[v, 0] - xx, points[v, 1] - yy
            t = min(1., max(0., ((x-xx)*dx + (y-yy)*dy)/max(1e-12, dx*dx+dy*dy)))
            xx += t*dx
            yy += t*dy
            d = (x-xx)**2 + (y-yy)**2
            if d < best:
                a, b, bx, by, best = u, v, xx, yy, d
    return a, b, bx, by, np.sqrt(best)


@njit
def extract(points, n, adj, degree):
    edges = np.empty((degree[:n].sum() // 2, 2), np.int64)
    m = 0
    for i in range(n):
        for j in range(degree[i]):
            if adj[i, j] > i:
                edges[m, 0], edges[m, 1] = i, adj[i, j]
                m += 1
    return points[:n].copy(), edges


@njit
def tune(p, e, charges, count, people, offsets, priority, target, price,
         temp, end_temp, steps, seed):
    np.random.seed(seed)
    capacity = 1200
    points = np.empty((capacity, 2))
    n = len(p)
    points[:n] = p
    adj = np.empty((capacity, 32), np.int64)
    degree = np.zeros(capacity, np.int64)
    weights = np.zeros((capacity, capacity))
    counts = np.zeros(len(people), np.int64)
    covered, length = 0., 0.
    for i in range(len(e)):
        a, b = e[i]
        link(adj, degree, weights, a, b, 1. + charges[i])
        x, y = points[a]
        xx, yy = points[b]
        d = np.hypot(xx-x, yy-y)
        length += d
        covered += cover(x, y, xx, yy, d, people, offsets, counts, 1)
    moves = np.empty((68, 2), np.int64)
    costs = np.empty(68)
    for step in range(steps):
        temperature = temp * ((end_temp/temp)**(step / steps))
        a = np.random.randint(n)
        b = adj[a, np.random.randint(degree[a])]
        kind = np.random.random()
        delete = -1
        created = 0
        drop = 0
        total = 0
        if kind < .50:
            if n == count:
                continue
            a = np.random.randint(count, n)
            x, y = shift(points, adj, degree, a, min(1., .2+20*temperature))
            if max(abs(x), abs(y)) > 30.:
                continue
            points[n, 0], points[n, 1] = x, y
            drop = degree[a]
            total = 2*drop
            for i in range(drop):
                b = adj[a, i]
                moves[i, 0], moves[i, 1] = a, b
                moves[i+drop, 0], moves[i+drop, 1] = n, b
                costs[i+drop] = weights[a, b]
            delete, created = a, 1
        elif kind < .67:
            if n == count:
                continue
            a = np.random.randint(count, n)
            if degree[a] > 2:
                continue
            b = adj[a, 0]
            moves[0, 0], moves[0, 1] = a, b
            drop = total = 1
            if degree[a] == 2:
                c = adj[a, 1]
                if c in adj[b, :degree[b]]:
                    continue
                moves[1, 0], moves[1, 1] = a, c
                moves[2, 0], moves[2, 1] = b, c
                costs[2] = .5*(weights[a, b]+weights[a, c])
                drop, total = 2, 3
            delete = a
        elif n >= capacity - 3:
            continue
        elif kind < .81:
            x, y = points[a]
            dx, dy = points[b, 0]-x, points[b, 1]-y
            t = np.random.uniform(.06, .94)
            z = np.random.normal() * 2.**np.random.uniform(-5., .1) / max(.01, np.hypot(dx, dy))
            points[n, 0] = x + t*dx - z*dy
            points[n, 1] = y + t*dy + z*dx
            moves[0, 0], moves[0, 1] = a, b
            moves[1, 0], moves[1, 1] = a, n
            moves[2, 0], moves[2, 1] = n, b
            costs[1] = costs[2] = weights[a, b]
            drop, total, created = 1, 3, 1
        elif kind < .93:
            if degree[a] >= 30:
                continue
            t = np.random.random() * (2*np.pi)
            d = 2.**np.random.uniform(-3., 2.)
            points[n, 0], points[n, 1] = points[a, 0] + d*np.cos(t), points[a, 1] + d*np.sin(t)
            moves[0, 0], moves[0, 1] = a, n
            costs[0] = 1.
            total, created = 1, 1
        elif kind < .96:
            # A nearby unserved cell can be reached by a minimal perpendicular spur.
            j = priority[np.random.randint(len(priority))]
            if counts[j]:
                continue
            x, y = people[j, :2]
            a, b, xx, yy, d = closest(points, n, adj, degree, x, y)
            if d <= .99999 or d > 6.:
                continue
            points[n] = xx, yy
            points[n+1, 0], points[n+1, 1] = x + .99999*(xx-x)/d, y + .99999*(yy-y)/d
            if np.hypot(xx-points[b, 0], yy-points[b, 1]) < 1e-5:
                a, b = b, a
            if np.hypot(xx-points[a, 0], yy-points[a, 1]) < 1e-5:
                if degree[a] >= 30:
                    continue
                points[n] = points[n+1]
                moves[0, 0], moves[0, 1] = a, n
                costs[0] = 1.
                total, created = 1, 1
            else:
                moves[0, 0], moves[0, 1] = a, b
                moves[1, 0], moves[1, 1] = a, n
                moves[2, 0], moves[2, 1] = n, b
                moves[3, 0], moves[3, 1] = n, n+1
                costs[1] = costs[2] = weights[a, b]
                costs[3] = 1.
                drop, total, created = 1, 4, 2
        else:
            if degree[a] != 1 or a < count:
                continue
            c = np.random.randint(n)
            if c == a or c == b or degree[c] >= 30:
                continue
            moves[0, 0], moves[0, 1] = a, b
            moves[1, 0], moves[1, 1] = a, c
            costs[1] = 1.
            drop, total = 1, 2
        if created and max(abs(points[n, 0]), abs(points[n, 1])) > 30.:
            continue
        dl = dc = dh = 0.
        valid = True
        for i in range(total):
            u, v = moves[i]
            x, y = points[u]
            xx, yy = points[v]
            d = np.hypot(xx-x, yy-y)
            sign = -1 if i < drop else 1
            if i < drop:
                costs[i] = weights[u, v]
            elif d < 1.e-5:
                valid = False
            dl += sign * d
            dc += sign * d * costs[i]
            dh += cover(x, y, xx, yy, d, people, offsets, counts, sign)
        delta_nodes = created - int(delete >= 0)
        benefit = .45*dh + 1.3*(min(0., covered + dh - target) - min(0., covered - target))
        energy = dc + (temperature*1.2 + .0005)*delta_nodes - price*benefit
        if not valid or energy > -temperature*np.log(np.random.random() + 1.e-15):
            for i in range(total-1, -1, -1):
                u, v = moves[i]
                x, y = points[u]
                xx, yy = points[v]
                d = np.hypot(xx-x, yy-y)
                cover(x, y, xx, yy, d, people, offsets, counts, 1 if i < drop else -1)
            continue
        for i in range(drop):
            u, v = moves[i]
            unlink(adj, degree, u, v)
            unlink(adj, degree, v, u)
        for i in range(drop, total):
            u, v = moves[i]
            link(adj, degree, weights, u, v, costs[i])
        n += created
        if delete >= 0:
            n -= 1
            if delete != n:
                points[delete] = points[n]
                degree[delete] = degree[n]
                for i in range(degree[n]):
                    u = adj[n, i]
                    adj[delete, i] = u
                    weights[delete, u] = weights[u, delete] = weights[u, n]
                    for j in range(degree[u]):
                        if adj[u, j] == n:
                            adj[u, j] = delete
            degree[n] = 0
        length += dl
        covered += dh
    pts, edges = extract(points, n, adj, degree)
    return pts, edges, length, covered


def align(points, edges, people, count, target, marginal, aim, restart=0):
    people, offsets = grid(people)
    priority = np.argsort(-people[:, 2])
    priority = priority[:np.searchsorted(np.cumsum(people[priority, 2]), min(.98, target+.14))+1]
    regrow = restart >= 3
    price = (.125 if regrow else .17 if restart else .25) / marginal
    best = None
    for i in range(18 if restart else 24):
        detour, load = flow(points, edges, count)
        if regrow:
            cost = load * np.clip(170 + (detour-aim)*12000, 20, 1500)
            t, decay = .055 * .785**i, .785
        else:
            cost = load * np.clip(340 + (detour-aim)*14000, 30, 1500)
            t, decay = (.039 * .73**i if restart else .15 * .82**i), .82
        points, edges, length, served = tune(
            points, edges, cost, count, people, offsets, priority, target,
            price, t, t*decay, 105000, 121+i+1000*restart)
        price *= np.exp(np.clip((target - served)*(11 if regrow else 12), -.35, .21 if regrow else .28))
        if served >= target - .0001:
            if best is None or length < best[0]:
                best = length, points, edges
    if best is not None:
        _, points, edges = best
    return points, edges
