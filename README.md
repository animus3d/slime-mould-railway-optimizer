# Junction garden

Run `python entry.py city.json network.json` with Python 3.12, NumPy 2.2.6,
SciPy 1.15.3, NetworkX 3.4.2 and Numba 0.61.2. For a practice run, point the
[official kit](https://github.com/LordSecretive/beat-the-slime-mould) at this
checkout with `python score.py --run /path/to/entry.py`.

The search starts at all the population peaks. Batches of eight fixed-seed annealing runs
thin and rewire a triangulation, tracking pairwise network stretch, bridge
kilometres and the population served by each change. The most promising layouts
get shared Y junctions. A second annealer moves the junctions, bends track and
grows or prunes short branches. It incrementally counts coverage at the same
sample spacing as the scorer. Recomputed shortest-path loads discourage bending
routes that are key to many trips. Finally, large neighbourhood moves strip and
regrow the terminal-free access branches around the best connected core.

Since the real railway and the set of counted peaks are unknown, the program
estimates targets from population size, concentration, asymmetry and the
relative prominence of outlying peaks. A rail-rich city with modest or
off-centre population can exceed these estimates.
