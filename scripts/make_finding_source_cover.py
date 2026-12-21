"""Tutorials-card cover for the "Finding the Source" course (1280x800, the gallery's light style).

Real output of the book's solver: the plume of one release (blue), the eight sensors, and the
posterior of the release point given their noisy readings (orange), marginalised over the emission
rate. The posterior is stretched along the wind, which is the difficulty the course is about.

Usage: python scripts/make_finding_source_cover.py <path/to/source-term-pinn-demo> [output.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "public/tutorials/finding-the-source/cover.png"
sys.path.insert(0, str(REPO))
from stpinn.config import PhysicsConfig, PriorBox, SensorConfig  # noqa: E402
from stpinn.solver import SteadyADSolver  # noqa: E402

phys, sensors, prior = PhysicsConfig(), SensorConfig().as_array(), PriorBox()
solver = SteadyADSolver(phys)
truth = (0.42, 0.43, 1.25)   # the release of the course's first chapter

field = np.asarray(solver.solve_source(*truth))
clean = np.ravel(solver.sample(field[None], sensors))
sigma = 0.05 * clean.max()
data = clean + sigma * np.random.default_rng(3).standard_normal(8)

# Posterior on a grid: unit responses at every position, then a sum over the emission rate.
xs, ys = np.linspace(*prior.x0, 61), np.linspace(*prior.y0, 41)
params = np.array([(x, y, 1.0) for y in ys for x in xs])
unit = np.concatenate([np.asarray(solver.sample(solver.solve_many(params[i:i + 256]), sensors))
                       for i in range(0, len(params), 256)])
rates = np.linspace(*prior.q, 151)
phi = 0.5 * ((data - rates[:, None, None] * unit) ** 2).sum(-1) / sigma**2
post = np.exp(phi.min() - phi).sum(0).reshape(len(ys), len(xs))
mass = np.sort(post.ravel())[::-1]
level = {p: mass[np.searchsorted(np.cumsum(mass) / mass.sum(), p)] for p in (0.5, 0.95)}

BG, INK, BLUE, ORANGE = "#fbfbf8", "#1d2530", "#2a78d6", "#ee6a33"
fig = plt.figure(figsize=(8, 5), dpi=160, facecolor=BG)
ax = fig.add_axes([0.045, 0.05, 0.91, 0.728]); ax.axis("off")
ax.set_xlim(0, phys.Lx); ax.set_ylim(0, phys.Ly); ax.set_aspect("equal")
grid = field.reshape(phys.ny, phys.nx) if field.shape != (phys.nx, phys.ny) else field.T
cmap = LinearSegmentedColormap.from_list("plume", [BG, "#dbe8f8", "#9cc3ee", BLUE])
ax.imshow(np.sqrt(np.clip(grid, 0, 6)), origin="lower", extent=(0, phys.Lx, 0, phys.Ly), cmap=cmap,
          interpolation="bicubic", zorder=0)
ax.contourf(xs, ys, post, levels=[level[0.95], level[0.5], post.max()],
            colors=[to_rgba(ORANGE, 0.45), to_rgba(ORANGE, 0.9)], zorder=2)
ax.scatter(*truth[:2], marker="*", s=330, color=INK, edgecolor="white", linewidth=1.2, zorder=4)
ax.scatter(*sensors.T, s=60 + 260 * np.clip(data, 0, None) / data.max(), color=INK, edgecolor="white", linewidth=1.6, zorder=3)
fig.text(0.045, 0.95, "Finding the Source", color=INK, fontsize=26, weight="bold", va="top")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=BG)
print(OUT, "| posterior peak at", xs[post.argmax() % len(xs)].round(3), ys[post.argmax() // len(xs)].round(3), "| field", field.shape)
