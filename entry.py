"""Railway designer. Run: python entry.py city.json network.json"""

import json
import os
import sys
from itertools import combinations

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from alignment import align, fermat
from backbone import backbone, pair_weights


def policy(people, peaks):
    """Infer safety margins from the scale, concentration and asymmetry of demand."""
    pop = people[:, 2]
    size = pop.sum()/1.e6
    weights = pop / pop.sum()
    centre = np.linalg.norm(np.average(people[:, :2], axis=0, weights=weights))
    core = weights[np.linalg.norm(people[:, :2], axis=1) < 10].sum()
    peak_pop = pop[cKDTree(people[:, :2]).query(peaks)[1]]
    plateau = np.median(peak_pop)/pop.max()
    metropolitan = np.clip((size - 2.8)/7.5, 0, 1)
    target = np.clip(.594 + .225*metropolitan + .38*(core-.30)
                     - .021*max(0., centre-3.8), .54, .818)
    budget = np.clip(.267 - .041*max(0., size-2.8) - .161*plateau
                     - .08*max(0., plateau-.5), 0., .225)
    budget = max(budget, np.clip(.018*(centre-5.), 0., .16))
    aim = 1.364 + .45*budget
    return target, aim, budget


def metrics(points, edges, count, scale):
    a, b = edges.T
    lengths = np.linalg.norm(points[a]-points[b], axis=1)
    graph = csr_matrix((lengths, (a, b)), shape=(len(points), len(points)))
    d = dijkstra(graph, directed=False, indices=np.arange(count))[:, :count]
    detour = (d*scale).sum()
    # Prune the uncounted spur forest before measuring bridge exposure.
    g = nx.Graph()
    g.add_edges_from(edges)
    leaves = [i for i in g if i >= count and g.degree(i) < 2]
    while leaves:
        u = leaves.pop()
        for v in g[u]:
            if v >= count and g.degree(v) == 2:
                leaves.append(v)
        g.remove_node(u)
    vulnerable = sum(np.linalg.norm(points[a]-points[b]) for a, b in nx.bridges(g))
    return lengths.sum(), detour, vulnerable


def junctions(points, edges, aim, budget, scale):
    """Replace competing pairs of radii with a shared Steiner stem."""
    count = len(points)
    for _ in range(18):
        length, detour, vulnerable = metrics(points, edges, count, scale)
        best = .02
        choice = None
        for u in range(count):
            incident = np.flatnonzero((edges == u).any(axis=1))
            if len(incident) < 2 or (len(incident) == 2 and vulnerable >= budget*length):
                continue
            for i, j in combinations(incident, 2):
                a = edges[i].sum()-u
                b = edges[j].sum()-u
                center = np.array(fermat(points, a, b, u))
                if np.min(np.linalg.norm(points[[a,b,u]]-center, axis=1)) < .005:
                    continue
                savings = (np.linalg.norm(points[[a,b]]-points[u], axis=1).sum()
                           - np.linalg.norm(points[[a,b,u]]-center, axis=1).sum())
                if savings < best:
                    continue
                v = len(points)
                new_points = np.vstack((points, center))
                new_edges = np.vstack((edges, [u, v]))
                new_edges[i], new_edges[j] = [a, v], [b, v]
                ln, dt, cut = metrics(new_points, new_edges, count, scale)
                if cut > budget*ln:
                    continue
                improvement = length-ln - 40*(dt-detour) - 600*max(0., dt-max(aim, detour))
                if improvement > best:
                    best = improvement
                    choice = new_points, new_edges
        if choice is None:
            break
        points, edges = choice
    return points, edges


def coverage(points, edges, people):
    samples = []
    for a, b in edges:
        length = np.linalg.norm(points[a] - points[b])
        t = np.linspace(0, 1, max(2, int(length/.05)+1))
        samples.append(points[a] + t[:, None]*(points[b]-points[a]))
    distances = cKDTree(np.vstack(samples)).query(people[:, :2])[0]
    return people[distances <= 1., 2].sum()


def design(city):
    people = np.array(city["people"], dtype=float)
    peaks = np.array(city["peaks"], dtype=float)
    target, aim, budget = policy(people, peaks)
    count = len(peaks)
    people[:, 2] /= people[:, 2].sum()
    ordered = np.sort(people[:, 2])[::-1]
    marginal = ordered[np.searchsorted(np.cumsum(ordered), target)]
    reward = np.minimum(.17, .082*people[:, 2]/marginal)
    w, dist = pair_weights(peaks)
    scale = np.tril((.6*w + .8/(count*(count-1)))/dist, -1)
    best = np.inf
    for edges in backbone(peaks, people, reward, aim-.024, budget):
        pts, links = junctions(peaks, edges, aim-.016, budget+.002, scale)
        pts, links = align(pts, links, people, count, target, marginal, aim)
        length, detour, cut = metrics(pts, links, count, scale)
        served = coverage(pts, links, people)
        quality = (length + 900*max(0., detour-aim)
                   + 3*max(0., cut - budget*length) + 5000*max(0.,target-served))
        if quality < best:
            best = quality
            answer = {"nodes": pts.tolist(), "links": links.tolist(), "peaks": list(range(count))}
    return answer


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        city = json.load(f)
    network = design(city)
    with open(sys.argv[2], "w") as f:
        json.dump(network, f)
