"""
Intelligent Maze Solver & Pathfinding Visualizer
Uninformed Search (BFS, DFS) vs. Informed Search (A* with Manhattan Heuristic)

Thebes Academy | Computer Science Dept - Level Four
Artificial Intelligence Lab (2026-2027)
Student: Adham Yasser Basyouni
"""

from collections import deque
import heapq
import time
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Type aliases for clarity
Coord = Tuple[int, int]
Grid = np.ndarray  # 0 = Free cell, 1 = Wall / Obstacle

# Movement directions: Up, Down, Left, Right (4-connected grid)
DIRECTIONS: List[Coord] = [(-1, 0), (1, 0), (0, -1), (0, 1)]


# ==============================================================================
# 1. MAZE GENERATION & UTILITIES
# ==============================================================================

def get_neighbors(grid: Grid, node: Coord) -> List[Coord]:
    """Return valid, walkable 4-directional neighbor coordinates for a cell."""
    rows, cols = grid.shape
    r, c = node
    neighbors: List[Coord] = []
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
            neighbors.append((nr, nc))
    return neighbors


def is_solvable(grid: Grid, start: Coord, goal: Coord) -> bool:
    """Quickly verify whether a valid path exists between start and goal using BFS."""
    if grid[start] == 1 or grid[goal] == 1:
        return False
    queue: deque[Coord] = deque([start])
    visited: Set[Coord] = {start}
    while queue:
        curr = queue.popleft()
        if curr == goal:
            return True
        for nxt in get_neighbors(grid, curr):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def generate_solvable_maze(
    size: int,
    obstacle_density: float,
    seed: Optional[int] = None,
) -> Grid:
    """
    Generate a random (size x size) grid maze guaranteed to be solvable
    from Start (0, 0) to Goal (size - 1, size - 1).
    """
    rng = np.random.default_rng(seed)
    start: Coord = (0, 0)
    goal: Coord = (size - 1, size - 1)

    # Try random sampling first to preserve natural obstacle distributions
    max_attempts = 150
    for _ in range(max_attempts):
        grid = (rng.random((size, size)) < obstacle_density).astype(int)
        grid[start] = 0
        grid[goal] = 0
        if is_solvable(grid, start, goal):
            return grid

    # Fallback: generate random grid and carve a randomized monotonic path from start to goal
    grid = (rng.random((size, size)) < obstacle_density).astype(int)
    r, c = start
    grid[r, c] = 0
    while (r, c) != goal:
        moves = []
        if r < size - 1:
            moves.append((r + 1, c))
        if c < size - 1:
            moves.append((r, c + 1))
        r, c = moves[int(rng.integers(0, len(moves)))]
        grid[r, c] = 0

    return grid


def reconstruct_path(
    parent: Dict[Coord, Optional[Coord]],
    start: Coord,
    goal: Coord,
) -> List[Coord]:
    """Reconstruct the path from start to goal using the parent pointer map."""
    if goal not in parent and goal != start:
        return []
    path: List[Coord] = []
    curr: Optional[Coord] = goal
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = parent.get(curr)
    path.reverse()
    return path if path and path[0] == start else []


# ==============================================================================
# 2. PATHFINDING ALGORITHMS (IMPLEMENTED FROM SCRATCH)
# ==============================================================================

def bfs_search(grid: Grid, start: Coord, goal: Coord) -> Dict[str, object]:
    """
    Breadth-First Search (BFS) - Uninformed Search.

    - Strategy: Explores the state space level-by-level (wavefront expansion)
      using a First-In-First-Out (FIFO) queue.
    - Completeness: Yes (finite grid).
    - Optimality: Yes, guaranteed to find the shortest path in unweighted grids
      because every step has uniform cost = 1.
    """
    t0 = time.perf_counter()

    queue: deque[Coord] = deque([start])
    visited: Set[Coord] = {start}
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    explored_order: List[Coord] = []

    found = False
    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current == goal:
            found = True
            break

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path = reconstruct_path(parent, start, goal) if found else []

    return {
        "algorithm": "BFS",
        "found": found,
        "path": path,
        "explored": explored_order,
        "nodes_explored": len(explored_order),
        "path_length": max(0, len(path) - 1) if found else 0,
        "time_ms": elapsed_ms,
    }


def dfs_search(grid: Grid, start: Coord, goal: Coord) -> Dict[str, object]:
    """
    Depth-First Search (DFS) - Uninformed Search.

    - Strategy: Explores as deep as possible along each branch before
      backtracking, using a Last-In-First-Out (LIFO) stack.
    - Completeness: Yes on finite grids when tracking visited states.
    - Optimality: No, DFS returns the first valid path encountered along
      its deep traversal, which is often significantly longer than optimal.
    """
    t0 = time.perf_counter()

    # Stack stores tuples of (current_node, parent_node)
    stack: List[Tuple[Coord, Optional[Coord]]] = [(start, None)]
    visited: Set[Coord] = set()
    parent: Dict[Coord, Optional[Coord]] = {}
    explored_order: List[Coord] = []

    found = False
    while stack:
        current, prev = stack.pop()

        if current in visited:
            continue

        visited.add(current)
        parent[current] = prev
        explored_order.append(current)

        if current == goal:
            found = True
            break

        # Reverse neighbor order so natural directions (Up, Down, Left, Right)
        # are popped in a consistent deterministic sequence.
        for neighbor in reversed(get_neighbors(grid, current)):
            if neighbor not in visited:
                stack.append((neighbor, current))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path = reconstruct_path(parent, start, goal) if found else []

    return {
        "algorithm": "DFS",
        "found": found,
        "path": path,
        "explored": explored_order,
        "nodes_explored": len(explored_order),
        "path_length": max(0, len(path) - 1) if found else 0,
        "time_ms": elapsed_ms,
    }


def manhattan_distance(a: Coord, b: Coord) -> int:
    """
    Admissible & Consistent Heuristic h(n) for 4-directional grid movement:
    h(n) = |x_n - x_goal| + |y_n - y_goal|.
    Never overestimates the true remaining distance when diagonal moves are disallowed.
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_search(grid: Grid, start: Coord, goal: Coord) -> Dict[str, object]:
    """
    A* Search - Informed (Heuristic) Search.

    - Evaluation Function: f(n) = g(n) + h(n)
      * g(n): Exact path cost from start to node n.
      * h(n): Manhattan distance estimate from node n to goal.
    - Strategy: Uses a min-heap priority queue ordered by lowest f(n),
      with a tie-breaker preferring smaller h(n) (closer to goal) and
      insertion counter for stability.
    - Completeness & Optimality: Yes, because Manhattan distance is both
      admissible and consistent on a 4-connected unweighted grid.
    """
    t0 = time.perf_counter()

    counter = 0
    h_start = manhattan_distance(start, goal)
    # Heap items: (f_score, h_score, insertion_order, node)
    open_heap: List[Tuple[int, int, int, Coord]] = [(h_start, h_start, counter, start)]

    g_score: Dict[Coord, int] = {start: 0}
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    closed_set: Set[Coord] = set()
    explored_order: List[Coord] = []

    found = False
    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        closed_set.add(current)
        explored_order.append(current)

        if current == goal:
            found = True
            break

        current_g = g_score[current]
        for neighbor in get_neighbors(grid, current):
            if neighbor in closed_set:
                continue

            tentative_g = current_g + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                parent[neighbor] = current
                h = manhattan_distance(neighbor, goal)
                f = tentative_g + h
                counter += 1
                heapq.heappush(open_heap, (f, h, counter, neighbor))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path = reconstruct_path(parent, start, goal) if found else []

    return {
        "algorithm": "A*",
        "found": found,
        "path": path,
        "explored": explored_order,
        "nodes_explored": len(explored_order),
        "path_length": max(0, len(path) - 1) if found else 0,
        "time_ms": elapsed_ms,
    }


ALGORITHMS = {
    "BFS": bfs_search,
    "DFS": dfs_search,
    "A*": astar_search,
}


# ==============================================================================
# 3. VISUALIZATION HELPERS
# ==============================================================================

# Warm print palette (encoded as integer indices 0..5)
CELL_COLORS = {
    0: "#F4E9D8",  # Open floor
    1: "#2A211C",  # Blocked cell
    2: "#C9B8A0",  # Visited during search
    3: "#C45C26",  # Recovered route
    4: "#1F4E79",  # Origin A
    5: "#7A1F2B",  # Target B
}
ALGO_INK = {"BFS": "#1F4E79", "DFS": "#6B4F2A", "A*": "#C45C26"}

THEME_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,560;9..144,700&family=Source+Sans+3:wght@400;600;700&display=swap");

html, body, [data-testid="stAppViewContainer"] {
    background: #1c1814;
    color: #efe6d8;
    font-family: "Source Sans 3", "Segoe UI", sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { visibility: hidden; }
.stAppDeployButton { display: none; }
[data-testid="stSidebar"] { display: none; }
[data-testid="stHeaderActionElements"] { display: none; }
div[data-testid="stIFrame"] { height: 0 !important; width: 0 !important; position: absolute; overflow: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }

.lab-overflow {
    position: fixed; top: 10px; right: 12px; z-index: 2147483000;
    font-family: "Source Sans 3", "Segoe UI", sans-serif;
}
.lab-overflow-btn {
    width: 44px; height: 44px; border-radius: 12px;
    background: #2a211c; color: #efe6d8; border: 1px solid #5c4638;
    display: grid; place-items: center; cursor: pointer; padding: 0;
}
.lab-overflow-btn:hover { background: #3a2b22; }
.lab-overflow-btn:focus-visible { outline: 2px solid #e0b089; outline-offset: 2px; }
.lab-overflow-btn[aria-expanded="true"] { background: #3a2b22; border-color: #c45c26; }
.lab-overflow-btn .dots { display: flex; flex-direction: column; gap: 3px; }
.lab-overflow-btn .dots span {
    width: 4px; height: 4px; border-radius: 50%; background: #efe6d8; display: block;
}
.lab-overflow-menu {
    position: absolute; top: calc(100% + 8px); right: 0;
    min-width: 240px; background: #2a211c; color: #efe6d8;
    border: 1px solid #5c4638; border-radius: 12px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.35); padding: 6px; display: none;
}
.lab-overflow-menu.open { display: block; }
.lab-overflow-menu button {
    width: 100%; text-align: left; background: transparent; color: #efe6d8;
    border: 0; border-radius: 8px; padding: 10px 12px; cursor: pointer;
    font: 600 0.92rem/1.35 "Source Sans 3", "Segoe UI", sans-serif;
}
.lab-overflow-menu button:hover, .lab-overflow-menu button:focus-visible {
    background: #3a2b22; outline: none;
}
.lab-overflow-menu button:disabled { opacity: 0.65; cursor: wait; }
.lab-overflow-status {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0);
}
.lab-overflow-toast {
    position: fixed; bottom: 18px; right: 14px; z-index: 2147483001;
    background: #2a211c; color: #efe6d8; border: 1px solid #c45c26;
    border-radius: 10px; padding: 10px 14px; font-size: 0.9rem;
    display: none; max-width: min(280px, calc(100vw - 28px));
}
.lab-overflow-toast.show { display: block; }

h1, h2, h3, .lab-serif {
    font-family: Fraunces, Georgia, serif !important;
    letter-spacing: -0.02em;
}

.lab-banner {
    background: linear-gradient(135deg, #2a211c 0%, #3a2b22 55%, #4a3124 100%);
    border: 1px solid #5c4638;
    border-radius: 18px;
    padding: 1.35rem 1.5rem 1.2rem;
    margin-bottom: 1.1rem;
}
.lab-kicker {
    color: #e0b089;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    margin: 0 0 0.35rem;
}
.lab-banner h1 {
    color: #f7efe4 !important;
    font-size: 2rem;
    margin: 0 0 0.35rem !important;
}
.lab-banner p { color: #d8cbb8; margin: 0; font-size: 0.98rem; }

.lab-panel {
    background: #efe6d8;
    color: #2a211c;
    border-radius: 16px;
    padding: 0.95rem 1rem 0.7rem;
    border: 1px solid #d7c6b0;
    margin-bottom: 0.85rem;
}
.lab-panel h3 {
    color: #2a211c !important;
    font-size: 1.02rem;
    margin: 0 0 0.35rem !important;
}
.lab-muted { color: #6d5c4d; font-size: 0.86rem; margin: 0 0 0.6rem; }

.chip-row { display: flex; flex-wrap: wrap; gap: 0.45rem 0.85rem; }
.chip {
    display: inline-flex; align-items: center; gap: 0.45rem;
    background: #f7efe4; border: 1px solid #d7c6b0; border-radius: 999px;
    padding: 0.28rem 0.7rem; font-size: 0.82rem; color: #2a211c;
}
.swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }

.score-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem; margin: 0.4rem 0 0.9rem;
}
.score {
    background: #f7efe4; border: 1px solid #d7c6b0; border-radius: 14px;
    padding: 0.85rem 0.9rem;
}
.score .k { color: #6d5c4d; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; }
.score .v { font-family: Fraunces, Georgia, serif; font-size: 1.55rem; color: #2a211c; line-height: 1.2; }
.score .h { color: #6d5c4d; font-size: 0.8rem; margin-top: 0.15rem; }

.note {
    background: #2a211c; border-left: 4px solid #c45c26; border-radius: 0 12px 12px 0;
    padding: 0.9rem 1rem; color: #efe6d8; margin: 0.5rem 0 0.2rem;
}
.note strong { color: #e0b089; }
.note p { margin: 0 0 0.45rem; }
.note p:last-child { margin: 0; }

.footer-note { color: #b7a894; font-size: 0.82rem; text-align: center; margin-top: 1.4rem; }

div[data-testid="stSlider"] label, div[data-testid="stRadio"] label,
div[data-testid="stSelectbox"] label, .stButton button {
    font-family: "Source Sans 3", "Segoe UI", sans-serif;
}
.stButton button {
    background: #c45c26; color: #fff; border: 0; border-radius: 10px; font-weight: 700;
}
.stButton button:hover { background: #a94b1d; color: #fff; border: 0; }

@media (max-width: 720px) {
    .score-grid { grid-template-columns: 1fr; }
    .lab-banner h1 { font-size: 1.45rem; }
}
</style>
"""


def render_maze_figure(
    grid: Grid,
    start: Coord,
    goal: Coord,
    result: Optional[Dict[str, object]] = None,
    figsize: Tuple[float, float] = (5.4, 5.4),
) -> plt.Figure:
    """Draw the arena on warm paper with optional search overlay."""
    rows, cols = grid.shape
    canvas = np.zeros((rows, cols), dtype=int)
    canvas[grid == 1] = 1

    if result is not None:
        for r, c in result["explored"]:  # type: ignore[index]
            if canvas[r, c] == 0:
                canvas[r, c] = 2
        for r, c in result["path"]:  # type: ignore[index]
            canvas[r, c] = 3

    canvas[start] = 4
    canvas[goal] = 5

    cmap = mcolors.ListedColormap([CELL_COLORS[i] for i in range(6)])
    norm = mcolors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], ncolors=6)

    fig, ax = plt.subplots(figsize=figsize, dpi=128)
    fig.patch.set_facecolor("#EFE6D8")
    ax.set_facecolor("#EFE6D8")
    ax.imshow(canvas, cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#D7C6B0", linestyle="-", linewidth=0.45)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_color("#C9B8A0")

    font_size = max(7, min(13, int(170 / max(rows, cols))))
    ax.text(start[1], start[0], "A", ha="center", va="center", color="white",
            fontweight="bold", fontsize=font_size)
    ax.text(goal[1], goal[0], "B", ha="center", va="center", color="white",
            fontweight="bold", fontsize=font_size)

    fig.tight_layout()
    return fig


def render_legend() -> None:
    items = [
        ("Origin A", CELL_COLORS[4]),
        ("Target B", CELL_COLORS[5]),
        ("Blocked", CELL_COLORS[1]),
        ("Visited", CELL_COLORS[2]),
        ("Route", CELL_COLORS[3]),
        ("Open cell", CELL_COLORS[0]),
    ]
    chips = "".join(
        f'<span class="chip"><span class="swatch" style="background:{color};'
        f'{"border:1px solid #a8947c;" if color == CELL_COLORS[0] else ""}"></span>{label}</span>'
        for label, color in items
    )
    st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)


def render_score_cards(res: Dict[str, object]) -> None:
    st.markdown(
        f"""
        <div class="score-grid" role="group" aria-label="Search measurements">
          <div class="score"><div class="k">Clock time</div>
            <div class="v">{float(res["time_ms"]):.3f} ms</div>
            <div class="h">Search only, no drawing</div></div>
          <div class="score"><div class="k">Cells opened</div>
            <div class="v">{int(res["nodes_explored"])}</div>
            <div class="h">Frontier expansions</div></div>
          <div class="score"><div class="k">Route length</div>
            <div class="v">{int(res["path_length"])} steps</div>
            <div class="h">{"Reached B" if res["found"] else "No route"}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison_charts(df: pd.DataFrame) -> plt.Figure:
    """Horizontal bars: one metric per row, methods stacked for easy scanning."""
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 6.6), dpi=128)
    fig.patch.set_facecolor("#EFE6D8")
    metrics = [
        ("ms", "Clock time (ms)"),
        ("cells", "Cells opened"),
        ("steps", "Route length (steps)"),
    ]
    names = df["Method"].tolist()
    colors = [ALGO_INK[name] for name in names]

    for ax, (col_name, title) in zip(axes, metrics):
        values = df[col_name].tolist()
        ax.set_facecolor("#EFE6D8")
        bars = ax.barh(names, values, color=colors, height=0.55, edgecolor="#2A211C", linewidth=0.4)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#2A211C", pad=8)
        ax.grid(axis="x", linestyle=":", color="#C9B8A0")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#C9B8A0")
        ax.spines["bottom"].set_color("#C9B8A0")
        ax.tick_params(colors="#2A211C")
        max_val = max(values) if values else 1
        ax.set_xlim(0, max_val * 1.18 if max_val > 0 else 1)
        for bar, val in zip(bars, values):
            label = f"{val:.3f}" if isinstance(val, float) else str(val)
            ax.text(
                bar.get_width() + max_val * 0.02,
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                fontsize=9,
                color="#2A211C",
                fontweight="bold",
            )

    fig.tight_layout(h_pad=1.1)
    return fig


ALGO_BLURBS = {
    "BFS": (
        "Breadth-first search walks the grid in rings of equal distance. "
        "On a unit-cost map that first route to B is always a shortest route, "
        "but many cells far from B still get opened."
    ),
    "DFS": (
        "Depth-first search dives down one corridor and only backtracks at a dead end. "
        "It will reach B on a finite map with a visited set, yet the route is often a long detour."
    ),
    "A*": (
        "A* ranks cells by f(n) = g(n) + h(n). g is the steps already taken; "
        "h is Manhattan distance to B. Because h never overestimates on a 4-way grid, "
        "the first finished route is still shortest, with fewer cells opened than BFS."
    ),
}


OVERFLOW_BOOTSTRAP = """
<script>
(function () {
  const doc = window.parent.document;
  const existingMenu = doc.getElementById("lab-overflow");
  if (existingMenu && !doc.getElementById("lab-overflow-toast")) existingMenu.remove();
  if (doc.getElementById("lab-overflow")) return;

  const wrap = doc.createElement("div");
  wrap.id = "lab-overflow";
  wrap.className = "lab-overflow";
  wrap.setAttribute("data-html2canvas-ignore", "true");
  wrap.innerHTML = `
    <button type="button" class="lab-overflow-btn" id="lab-overflow-btn"
            aria-label="Page menu" aria-haspopup="menu" aria-expanded="false"
            aria-controls="lab-overflow-menu">
      <span class="dots" aria-hidden="true"><span></span><span></span><span></span></span>
    </button>
    <div class="lab-overflow-menu" id="lab-overflow-menu" role="menu" hidden>
      <button type="button" role="menuitem" id="lab-shot-btn">Save full-page screenshot</button>
    </div>
    <div class="lab-overflow-status" id="lab-overflow-status" role="status" aria-live="polite"></div>
    <div class="lab-overflow-toast" id="lab-overflow-toast" data-html2canvas-ignore="true"></div>
  `;
  doc.body.prepend(wrap);

  const btn = doc.getElementById("lab-overflow-btn");
  const menu = doc.getElementById("lab-overflow-menu");
  const shotBtn = doc.getElementById("lab-shot-btn");
  const status = doc.getElementById("lab-overflow-status");
  const toast = doc.getElementById("lab-overflow-toast");
  let toastTimer = null;

  function showToast(message) {
    toast.textContent = message;
    toast.classList.add("show");
    if (toastTimer) window.parent.clearTimeout(toastTimer);
    toastTimer = window.parent.setTimeout(function () {
      toast.classList.remove("show");
    }, 3200);
  }

  function setOpen(open) {
    menu.classList.toggle("open", open);
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) shotBtn.focus();
  }

  btn.addEventListener("click", function (event) {
    event.stopPropagation();
    setOpen(menu.hidden);
  });

  doc.addEventListener("click", function (event) {
    if (!wrap.contains(event.target)) setOpen(false);
  });

  doc.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !menu.hidden) {
      setOpen(false);
      btn.focus();
    }
  });

  function loadHtml2Canvas() {
    const win = window.parent;
    if (win.html2canvas) return Promise.resolve(win.html2canvas);
    return new Promise(function (resolve, reject) {
      const existing = doc.querySelector("script[data-lab-h2c]");
      if (existing) {
        existing.addEventListener("load", function () { resolve(win.html2canvas); });
        existing.addEventListener("error", function () { reject(new Error("load")); });
        return;
      }
      const script = doc.createElement("script");
      script.setAttribute("data-lab-h2c", "1");
      script.src = "https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js";
      script.onload = function () { resolve(win.html2canvas); };
      script.onerror = function () {
        script.remove();
        const fallback = doc.createElement("script");
        fallback.setAttribute("data-lab-h2c", "1");
        fallback.src = "https://unpkg.com/html2canvas@1.4.1/dist/html2canvas.min.js";
        fallback.onload = function () { resolve(win.html2canvas); };
        fallback.onerror = function () { reject(new Error("load")); };
        doc.head.appendChild(fallback);
      };
      doc.head.appendChild(script);
    });
  }

  function hideChrome() {
    const nodes = doc.querySelectorAll(
      "#lab-overflow, [data-testid='stDecoration'], [data-testid='stToolbar'], [data-testid='stStatusWidget'], [data-testid='stElementToolbar'], .stAppDeployButton"
    );
    const restored = [];
    nodes.forEach(function (node) {
      restored.push([node, node.style.visibility]);
      node.style.visibility = "hidden";
    });
    return function () {
      restored.forEach(function (pair) { pair[0].style.visibility = pair[1]; });
    };
  }

  shotBtn.addEventListener("click", async function () {
    const restore = hideChrome();
    shotBtn.disabled = true;
    shotBtn.textContent = "Capturing page…";
    status.textContent = "Capturing the full page.";
    setOpen(false);
    try {
      const html2canvas = await loadHtml2Canvas();
      const app = doc.querySelector(".stApp") || doc.body;
      const canvas = await html2canvas(app, {
        backgroundColor: "#1c1814",
        scale: Math.min(2, winDevicePixelRatio()),
        useCORS: true,
        allowTaint: true,
        logging: false,
        windowWidth: Math.max(app.scrollWidth, app.clientWidth),
        windowHeight: Math.max(app.scrollHeight, app.clientHeight),
        width: Math.max(app.scrollWidth, app.clientWidth),
        height: Math.max(app.scrollHeight, app.clientHeight),
        scrollX: 0,
        scrollY: 0,
      });
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
      const link = doc.createElement("a");
      link.download = "grid-search-lab-" + stamp + ".png";
      link.href = canvas.toDataURL("image/png");
      doc.body.appendChild(link);
      link.click();
      link.remove();
      status.textContent = "Screenshot saved.";
      shotBtn.textContent = "Screenshot saved";
      showToast("Screenshot saved to Downloads.");
    } catch (err) {
      status.textContent = "Could not capture the page. Check your connection and try again.";
      shotBtn.textContent = "Capture failed — try again";
      showToast("Could not capture the page. Try again.");
    } finally {
      restore();
      shotBtn.disabled = false;
      window.parent.setTimeout(function () {
        if (shotBtn.textContent !== "Save full-page screenshot") {
          shotBtn.textContent = "Save full-page screenshot";
        }
      }, 2200);
    }
  });

  function winDevicePixelRatio() {
    return window.parent.devicePixelRatio || 1;
  }
})();
</script>
"""


def inject_page_menu() -> None:
    """Mount a top-right overflow menu that can save a full-page screenshot."""
    components.html(OVERFLOW_BOOTSTRAP, height=0, width=0)


# ==============================================================================
# 4. STREAMLIT USER INTERFACE
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title="Grid Search Laboratory — Adham Yasser Basyouni",
        page_icon="⬛",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    inject_page_menu()

    st.markdown(
        """
        <div class="lab-banner">
          <p class="lab-kicker">Thebes Academy · AI Lab · Level Four</p>
          <h1>Grid Search Laboratory</h1>
          <p>Blind search (BFS, DFS) against informed search (A* with Manhattan distance) on one shared arena.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Arena controls")
    st.caption(
        "Origin A sits at the top-left cell. Target B sits at the bottom-right. "
        "A new map is always checked so a walkable route exists."
    )

    c1, c2, c3 = st.columns([1.15, 1.15, 0.7])
    with c1:
        grid_size = st.slider("Map size (N × N)", 10, 30, 18, 1)
    with c2:
        obstacle_density = st.slider("Blocked-cell ratio", 0.10, 0.45, 0.26, 0.02)
    with c3:
        st.write("")
        st.write("")
        generate_clicked = st.button("New arena", width="stretch")

    st.caption(f"A = (0, 0) · B = ({grid_size - 1}, {grid_size - 1})")

    config_key = (grid_size, round(obstacle_density, 2))
    if "lab_view" not in st.session_state:
        st.session_state["lab_view"] = "Arena"

    if (
        "maze" not in st.session_state
        or st.session_state.get("config_key") != config_key
        or generate_clicked
    ):
        st.session_state["maze"] = generate_solvable_maze(grid_size, obstacle_density)
        st.session_state["config_key"] = config_key
        st.session_state["lab_view"] = "Arena"

    views = ["Arena", "BFS", "DFS", "A*", "Bench"]
    view = st.segmented_control("Lab view", views, key="lab_view") or "Arena"

    grid: Grid = st.session_state["maze"]
    start: Coord = (0, 0)
    goal: Coord = (grid_size - 1, grid_size - 1)

    render_legend()

    if view == "Arena":
        st.markdown("#### Bare map")
        st.caption("No search overlay. Pick BFS, DFS, or A* to paint visited cells, or open Bench to run all three on this map.")
        fig = render_maze_figure(grid, start, goal, result=None, figsize=(6.4, 6.4))
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elif view in ALGORITHMS:
        res = ALGORITHMS[view](grid, start, goal)
        map_col, copy_col = st.columns([1.15, 0.95], gap="large")
        with map_col:
            st.markdown(f"#### {view} on the current arena")
            fig = render_maze_figure(grid, start, goal, result=res, figsize=(6.0, 6.0))
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with copy_col:
            render_score_cards(res)
            if not res["found"]:
                st.error("This run did not reach B. Build a new arena and try again.")
            st.markdown(
                f'<div class="note"><p><strong>{view}</strong></p><p>{ALGO_BLURBS[view]}</p></div>',
                unsafe_allow_html=True,
            )
            with st.expander("How this method is stored"):
                if view == "BFS":
                    st.write("Frontier: FIFO queue (`deque`). Completeness: yes. Shortest route: yes on unit cost.")
                elif view == "DFS":
                    st.write("Frontier: LIFO stack (`list`). Completeness: yes with a visited set. Shortest route: no.")
                else:
                    st.write("Frontier: min-heap (`heapq`) on f, then h. Completeness: yes. Shortest route: yes with admissible h.")

    else:
        results = [ALGORITHMS[name](grid, start, goal) for name in ["BFS", "DFS", "A*"]]
        st.markdown("#### Same arena, three traces")
        vis_cols = st.columns(3)
        for col, res in zip(vis_cols, results):
            with col:
                st.markdown(
                    f"**{res['algorithm']}**  \n"
                    f"{int(res['nodes_explored'])} cells · {int(res['path_length'])} steps · {float(res['time_ms']):.2f} ms"
                )
                fig = render_maze_figure(grid, start, goal, result=res, figsize=(4.4, 4.4))
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        table_rows = [
            {
                "Method": res["algorithm"],
                "Kind": "Informed" if res["algorithm"] == "A*" else "Blind",
                "ms": round(float(res["time_ms"]), 4),
                "cells": int(res["nodes_explored"]),
                "steps": int(res["path_length"]),
                "Shortest?": "Yes" if res["algorithm"] in ("BFS", "A*") else "Not guaranteed",
            }
            for res in results
        ]
        df = pd.DataFrame(table_rows)
        st.markdown("#### Numbers on this map")
        st.dataframe(
            df.rename(columns={"ms": "Clock (ms)", "cells": "Cells opened", "steps": "Route steps"}),
            width="stretch",
            hide_index=True,
        )

        chart_fig = render_comparison_charts(df)
        st.pyplot(chart_fig, width="stretch")
        plt.close(chart_fig)

        bfs_nodes = int(results[0]["nodes_explored"])
        dfs_nodes = int(results[1]["nodes_explored"])
        astar_nodes = int(results[2]["nodes_explored"])
        bfs_len = int(results[0]["path_length"])
        dfs_len = int(results[1]["path_length"])
        astar_len = int(results[2]["path_length"])
        reduction_vs_bfs = ((bfs_nodes - astar_nodes) / bfs_nodes * 100) if bfs_nodes else 0.0

        st.markdown(
            f"""
            <div class="note">
              <p><strong>Reading this bench</strong></p>
              <p>BFS and A* both closed a route of <strong>{astar_len} steps</strong>.
              BFS opened <strong>{bfs_nodes}</strong> cells; A* opened <strong>{astar_nodes}</strong>
              ({reduction_vs_bfs:.1f}% fewer) by ranking cells with
              h(n) = |Δrow| + |Δcol|.</p>
              <p>DFS opened <strong>{dfs_nodes}</strong> cells and returned
              <strong>{dfs_len} steps</strong>. That first finished walk is not a shortest walk.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<p class="footer-note">Adham Yasser Basyouni · Computer Science · 2026–2027</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
