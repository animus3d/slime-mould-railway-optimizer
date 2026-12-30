"""Search over sparse interchanges between the peaks with a bridge budget."""

import numpy as np
from numba import njit
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist


@njit
def bridge_length(neighbours, degree, state, dist):
    """A nonrecursive low-link pass: find bridges and disconnected proposals."""
    n = len(degree)
    entered, low, parent, stack = state
    entered[:] = -1
    stack[:] = 0
    entered[0] = low[0] = 0
    tick = 1
    u = 0
    bridges = 0.
    while True:
        if stack[u] == degree[u]:
            if u == 0:
                return bridges if tick == n else 1e6
            v = parent[u]
            if low[u] > entered[v]:
                bridges += dist[u, v]
            low[v] = min(low[v], low[u])
            u = v
            continue
        v = neighbours[u, stack[u]]
        stack[u] += 1
        if entered[v] < 0:
            parent[v] = u
            entered[v] = low[v] = tick
            tick += 1
            u = v
        elif u == 0 or v != parent[u]:
            low[u] = min(low[u], entered[v])


@njit(fastmath=True)
def detour_cost(edges, m, dist, travel, scale):
    travel[:] = 1e4
    n = len(dist)
    for i in range(m):
        u, v = edges[i]
        travel[u, v] = travel[v, u] = dist[u, v]
    for k in range(n):
        for i in range(n):
            a = travel[i, k]
            if a >= 1e4 or i == k:
                continue
            for j in range(n):
                travel[i, j] = min(travel[i, j], a + travel[k, j])
    detour = 0.
    for i in range(n):
        for j in range(i):
            detour += travel[i, j] * scale[i, j]
    return detour


@njit
def change(edges, index, adj, degree, u, v, m, sign):
    if sign == 1:
        edges[m, 0], edges[m, 1] = u, v
        index[u, v] = index[v, u] = m
        adj[u, degree[u]] = v
        adj[v, degree[v]] = u
    else:
        i = index[u, v]
        a, b = edges[m - 1]
        edges[i, 0], edges[i, 1] = a, b
        index[a, b] = index[b, a] = i
        index[u, v] = index[v, u] = -1
        for j in range(degree[u]):
            if adj[u, j] == v:
                adj[u, j] = adj[u, degree[u]-1]
                break
        for j in range(degree[v]):
            if adj[v, j] == u:
                adj[v, j] = adj[v, degree[v]-1]
                break
    degree[u] += sign
    degree[v] += sign


@njit
def toggle(edges, index, adj, degree, m, u, v, sign, counts, hits, offsets, reward, dist):
    change(edges, index, adj, degree, u, v, m, sign)
    h = min(u, v) * len(dist) + max(u, v)
    delta = dist[u, v]
    for i in range(offsets[h], offsets[h+1]):
        j = hits[i]
        counts[j] += sign
        if counts[j] == (1 + sign) // 2:
            delta -= reward[j]
    return sign * delta


@njit
def grow(initial, dist, nearest, scale, hits, offsets, reward, aim, budget, seed, steps):
    np.random.seed(seed)
    n = len(dist)
    state = np.empty((4, n), np.int64)
    travel = np.empty_like(dist)
    edges = np.empty((n*n, 2), np.int64)
    adj = np.empty((n, n), np.int64)
    index = np.full((n, n), -1, np.int64)
    degree = np.zeros(n, np.int64)
    counts = np.zeros(len(reward), np.int64)
    base = 0.
    length = 0.
    m = 0
    for u, v in initial:
        base += toggle(edges, index, adj, degree, m, u, v, 1, counts, hits, offsets, reward, dist)
        length += dist[u, v]
        m += 1
    best = edges[:m].copy()
    best_cost = 1e10
    cost = 1e10
    moves = np.empty((6, 2), np.int64)
    for step in range(steps):
        a, b = edges[np.random.randint(m)]
        if np.random.random() < .5:
            a, b = b, a
        moves[0, 0], moves[0, 1] = a, b
        drop = 1
        total = 1
        k = np.random.randint(min(9, n-1))
        c = nearest[b, k]
        mode = np.random.random()
        if mode < .14:
            if degree[a] < 2 or degree[b] < 2:
                continue
        elif mode < .26:
            drop = 0
            moves[0, 0], moves[0, 1] = b, c
        elif mode < .50:
            if degree[b] < 2:
                continue
            moves[1, 0], moves[1, 1] = a, c
            total = 2
        elif mode < .76:
            d = adj[c, np.random.randint(degree[c])]
            if d == b or c == a or d == a:
                continue
            moves[1, 0], moves[1, 1] = c, d
            moves[2, 0], moves[2, 1] = b, c
            moves[3, 0], moves[3, 1] = a, d
            drop, total = 2, 4
        elif mode < .86:
            moves[1, 0], moves[1, 1] = b, c
            moves[2, 0], moves[2, 1] = a, c
            total = 3
        else:
            d = adj[b, np.random.randint(degree[b])]
            if d == a:
                continue
            moves[1, 0], moves[1, 1] = b, d
            moves[2, 0], moves[2, 1] = a, d
            drop, total = 2, 3
            if degree[b] < 3 or np.random.random() < .5:
                e = adj[c, np.random.randint(degree[c])]
                if e == b or (c == a and e == d) or (c == d and e == a):
                    continue
                moves[2, 0], moves[2, 1] = c, e
                moves[3, 0], moves[3, 1] = a, d
                moves[4, 0], moves[4, 1] = b, c
                moves[5, 0], moves[5, 1] = b, e
                drop, total = 3, 6
        valid = True
        for i in range(drop, total):
            u, v = moves[i]
            if u == v or index[u, v] >= 0:
                valid = False
        if not valid:
            continue
        delta = 0.
        dl = 0.
        for i in range(total):
            u, v = moves[i]
            sign = -1 if i < drop else 1
            delta += toggle(edges, index, adj, degree, m, u, v, sign, counts, hits, offsets, reward, dist)
            dl += sign * dist[u, v]
            m += sign
        bridges = bridge_length(adj, degree, state, dist)
        if bridges < 1e5 and bridges < budget * (length + dl) + 4.:
            detour = detour_cost(edges, m, dist, travel, scale)
            new_cost = (base + delta + 18 * detour + 800 * max(0., detour - aim)
                        + 3.0 * max(0., bridges - budget * (length + dl)))
            temperature = 2.0 * (.018 ** (step / steps))
            if new_cost - cost < -temperature * np.log(np.random.random() + 1.e-15):
                base += delta
                length += dl
                cost = new_cost
                if cost < best_cost and bridges <= budget * length:
                    best_cost = cost
                    best = edges[:m].copy()
                continue
        for i in range(total-1, -1, -1):
            u, v = moves[i]
            sign = 1 if i < drop else -1
            toggle(edges, index, adj, degree, m, u, v, sign, counts, hits, offsets, reward, dist)
            m += sign
    return best_cost, best


def pair_weights(peaks):
    # Rank and centrality are weak rather than absolute evidence of a real station.
    dist = cdist(peaks, peaks)
    r = np.linalg.norm(peaks, axis=1)
    w = np.exp(-.035 * r - .009 * np.arange(len(r)))
    weights = np.outer(w, w)
    np.fill_diagonal(weights, 0)
    weights *= 2 / weights.sum()
    np.fill_diagonal(dist, 1.)
    return weights, dist


def backbone(peaks, people, reward, aim, budget):
    n = len(peaks)
    weights, dist = pair_weights(peaks)
    scale = (.6 * weights + .4 * (2 / (n * (n-1)))) / dist
    nearest = np.argsort(dist + 1.e6 * np.eye(n), axis=1)
    # Starting from a triangulation also admits every hull edge.
    tri = Delaunay(peaks).simplices
    initial = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    hits = []
    offsets = [0]
    for i, p in enumerate(peaks):
        for j, q in enumerate(peaks):
            if i < j:
                v = q - p
                x = people[:, :2] - p
                t = np.clip((x[:, 0]*v[0] + x[:, 1]*v[1]) / (v @ v), 0, 1)
                d2 = (x[:, 0] - t*v[0])**2 + (x[:, 1] - t*v[1])**2
                hits.extend(np.flatnonzero(d2 < 1.))
            offsets.append(len(hits))
    data = np.array(hits, dtype=np.int64), np.array(offsets), reward
    candidates = [grow(initial, dist, nearest, scale, *data, aim, budget, s, 175000)
                  for s in (99, 792, 3001, 451, 116, 2903, 4791, 1002)]
    return [e for _, e in sorted(candidates, key=lambda x: x[0])[:3]]
