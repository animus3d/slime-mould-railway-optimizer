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
    compact = np.clip((4.5-size)/1.5, 0., 1.)
    target = np.clip(.582 + .225*metropolitan + .38*(core-.30)
                     - .021*max(0., centre-3.8)
                     - .4*max(0., .59-core)*compact, .54, .818)
    budget = np.clip(.34 - .055*max(0., size-3.) - .17*plateau
                     - .20*max(0., plateau-.5), 0., .305)
    budget = max(budget, np.clip(.018*(centre-5.), 0., .16))
    aim = 1.366 + .48*budget
    return target, aim, budget


def core_graph(points, edges, count):
    """Strip the access branches that do not connect any pair of peaks."""
    g = nx.Graph()
    g.add_nodes_from(range(len(points)))
    g.add_edges_from(edges)
    leaves = [i for i in g if i >= count and g.degree(i) < 2]
    while leaves:
        u = leaves.pop()
        for v in g[u]:
            if v >= count and g.degree(v) == 2:
                leaves.append(v)
        g.remove_node(u)
    return g


def metrics(points, edges, count, scale):
    a, b = edges.T
    lengths = np.linalg.norm(points[a]-points[b], axis=1)
    graph = csr_matrix((lengths, (a, b)), shape=(len(points), len(points)))
    d = dijkstra(graph, directed=False, indices=np.arange(count))[:, :count]
    detour = (d*scale).sum()
    g = core_graph(points, edges, count)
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


def prune(points, edges, people, count, target, aim, budget, scale, marginal):
    """Spend residual stretch and bridge slack to delete expensive cycle arcs."""
    for _ in range(3):
        g = nx.Graph()
        g.add_edges_from(edges)
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        value = 0.
        winner = None
        for i, (u, v) in enumerate(edges):
            if tuple(sorted((u, v))) in bridges:
                continue
            saving = np.linalg.norm(points[u]-points[v])
            if saving < value:
                continue
            test = np.delete(edges, i, axis=0)
            length, detour, cut = metrics(points, test, count, scale)
            if detour > aim or cut > budget*length:
                continue
            loss = max(0., target-coverage(points, test, people))
            benefit = saving - .23*loss/marginal
            if benefit > value:
                winner, value = test, benefit
        if winner is None:
            break
        edges = winner
    return edges


def design(city):
    people = np.array(city["people"], dtype=float)
    peaks = np.array(city["peaks"], dtype=float)
    target, aim, budget = policy(people, peaks)
    count = len(peaks)
    people[:, 2] /= people[:, 2].sum()
    ordered = np.sort(people[:, 2])[::-1]
    marginal = ordered[np.searchsorted(np.cumsum(ordered), target)]
    reward = np.minimum(.19, .08*people[:, 2]/marginal)
    w, dist = pair_weights(peaks)
    scale = np.tril((.6*w + .8/(count*(count-1)))/dist, -1)
    def evaluate(pts, links):
        length, detour, cut = metrics(pts, links, count, scale)
        served = coverage(pts, links, people)
        return (length + 900*max(0., detour-aim)
                + 3*max(0., cut - budget*length) + 5000*max(0., target-served))

    candidates = []
    for edges in backbone(peaks, people, reward, aim-.020, budget):
        pts, links = junctions(peaks, edges, aim-.016, budget+.002, scale)
        pts, links = align(pts, links, people, count, target, marginal, aim)
        candidates.append((evaluate(pts, links), pts, links))
    for i, (_, pts, links) in enumerate(sorted(candidates, key=lambda x: x[0])[:2]):
        links = prune(pts, links, people, count, target, aim, budget, scale, marginal)
        pts, links = align(pts, links, people, count, target, marginal, aim, restart=i+1)
        candidates.append((evaluate(pts, links), pts, links))
    _, pts, links = min(candidates, key=lambda x: x[0])
    if budget > .1 and metrics(pts, links, count, scale)[1] < aim - .02:
        # A second search spends extra slack on routes through dense neighbourhoods.
        reward = np.minimum(.28, .16*people[:, 2]/marginal)
        for edges in backbone(peaks, people, reward, aim+.024, budget*1.09):
            pts, links = junctions(peaks, edges, aim-.016, budget*1.09+.002, scale)
            pts, links = align(pts, links, people, count, target, marginal, aim)
            candidates.append((evaluate(pts, links), pts, links))
    for restart in range(3, 7):
        _, pts, links = min(candidates, key=lambda x: x[0])
        g = core_graph(pts, links, count)
        index = {u: i for i, u in enumerate(g)}
        pts = pts[list(g)]
        links = np.array([(index[u], index[v]) for u, v in g.edges])
        pts, links = align(pts, links, people, count, target, marginal, aim, restart)
        candidates.append((evaluate(pts, links), pts, links))
    _, pts, links = min(candidates, key=lambda x: x[0])
    return {"nodes": pts.tolist(), "links": links.tolist(), "peaks": list(range(count))}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        city = json.load(f)
    network = design(city)
    with open(sys.argv[2], "w") as f:
        json.dump(network, f)
