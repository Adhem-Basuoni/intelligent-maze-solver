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

# Color palette (encoded as integer indices 0..5)
COLOR_MAP_CODES = {
    0: "#F8FAFC",  # Free cell (Light Slate / White)
    1: "#1E293B",  # Wall / Obstacle (Dark Navy Slate)
    2: "#93C5FD",  # Explored / Visited node (Sky Blue)
    3: "#FBBF24",  # Final Shortest Path (Amber Gold)
    4: "#10B981",  # Start node (Emerald Green)
    5: "#EF4444",  # Goal node (Crimson Red)
}


def render_maze_figure(
    grid: Grid,
    start: Coord,
    goal: Coord,
    result: Optional[Dict[str, object]] = None,
    title: str = "Maze Grid",
    figsize: Tuple[float, float] = (5.5, 5.5),
) -> plt.Figure:
    """Create a color-coded Matplotlib visualization of the maze and search result."""
    rows, cols = grid.shape
    canvas = np.zeros((rows, cols), dtype=int)

    # 1. Walls
    canvas[grid == 1] = 1

    if result is not None:
        # 2. Explored / Visited nodes
        for r, c in result["explored"]:  # type: ignore[index]
            if canvas[r, c] == 0:
                canvas[r, c] = 2

        # 3. Final Path
        for r, c in result["path"]:  # type: ignore[index]
            canvas[r, c] = 3

    # 4. Start & Goal (always rendered on top)
    canvas[start] = 4
    canvas[goal] = 5

    cmap = mcolors.ListedColormap([COLOR_MAP_CODES[i] for i in range(6)])
    norm = mcolors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], ncolors=6)

    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    ax.imshow(canvas, cmap=cmap, norm=norm, interpolation="nearest")

    # Crisp cell gridlines
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#CBD5E1", linestyle="-", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    # Annotate Start 'S' and Goal 'G'
    font_size = max(7, min(14, int(180 / max(rows, cols))))
    ax.text(
        start[1], start[0], "S",
        ha="center", va="center", color="white",
        fontweight="bold", fontsize=font_size,
    )
    ax.text(
        goal[1], goal[0], "G",
        ha="center", va="center", color="white",
        fontweight="bold", fontsize=font_size,
    )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0F172A")
    fig.tight_layout()
    return fig


def render_legend() -> None:
    """Display a clean horizontal color legend above/below maze plots."""
    legend_items = [
        ("Start (S)", COLOR_MAP_CODES[4]),
        ("Goal (G)", COLOR_MAP_CODES[5]),
        ("Wall", COLOR_MAP_CODES[1]),
        ("Explored / Visited", COLOR_MAP_CODES[2]),
        ("Final Path", COLOR_MAP_CODES[3]),
        ("Unvisited Free", COLOR_MAP_CODES[0]),
    ]
    cols = st.columns(len(legend_items))
    for col, (label, hex_color) in zip(cols, legend_items):
        border = "1px solid #94A3B8" if hex_color == COLOR_MAP_CODES[0] else "none"
        col.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:8px;font-size:0.85rem;padding:4px 0;">
                <span style="width:16px;height:16px;border-radius:4px;background:{hex_color};
                             border:{border};display:inline-block;flex-shrink:0;"></span>
                <span><strong>{label}</strong></span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_comparison_charts(df: pd.DataFrame) -> plt.Figure:
    """Plot three side-by-side bar charts comparing Execution Time, Nodes Explored, and Path Length."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=130)
    palette = ["#3B82F6", "#8B5CF6", "#10B981"]  # BFS, DFS, A*

    metrics = [
        ("Execution Time (ms)", "Execution Time (ms)"),
        ("Total Nodes Explored", "Total Nodes Explored"),
        ("Final Path Length (Steps)", "Final Path Length (Steps)"),
    ]

    algos = df["Algorithm"].tolist()
    for ax, (col_name, title) in zip(axes, metrics):
        values = df[col_name].tolist()
        bars = ax.bar(algos, values, color=palette[: len(algos)], width=0.55, edgecolor="#1E293B", linewidth=0.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Value labels above bars
        max_val = max(values) if values else 1
        ax.set_ylim(0, max_val * 1.22 if max_val > 0 else 1)
        for bar, val in zip(bars, values):
            fmt_val = f"{val:.3f}" if isinstance(val, float) else f"{val}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max_val * 0.03 if max_val > 0 else 0.05),
                fmt_val,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

    fig.tight_layout()
    return fig


# ==============================================================================
# 4. STREAMLIT USER INTERFACE
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title="Intelligent Maze Solver & Pathfinding Visualizer",
        page_icon="🧭",
        layout="wide",
    )

    st.title("🧭 Intelligent Maze Solver & Pathfinding Visualizer")
    st.caption(
        "Uninformed Search (**BFS**, **DFS**) vs. Informed Search (**A\\*** with Manhattan Distance Heuristic) "
        "| Thebes Academy — Artificial Intelligence Lab"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Maze Configuration")
        grid_size = st.slider(
            "Grid Size (N × N)",
            min_value=10,
            max_value=30,
            value=20,
            step=1,
            help="Controls both the width and height of the square maze.",
        )
        obstacle_density = st.slider(
            "Obstacle Density",
            min_value=0.10,
            max_value=0.45,
            value=0.28,
            step=0.02,
            help="Approximate fraction of cells occupied by walls.",
        )

        generate_clicked = st.button("🎲 Generate New Solvable Maze", use_container_width=True)

        st.divider()
        st.header("🔍 Search Controls")
        selected_algo = st.selectbox(
            "Select Single Algorithm",
            options=["BFS", "DFS", "A*"],
            index=2,
        )

        col_btn1, col_btn2 = st.columns(2)
        run_single = col_btn1.button("▶ Run Selected", use_container_width=True)
        compare_all = col_btn2.button("⚖️ Compare All", type="primary", use_container_width=True)

        st.divider()
        st.markdown(
            "**Start:** `(0, 0)` (Top-Left)  \n"
            f"**Goal:** `({grid_size - 1}, {grid_size - 1})` (Bottom-Right)"
        )

    # Initialize or regenerate maze in session state
    config_key = (grid_size, round(obstacle_density, 2))
    if (
        "maze" not in st.session_state
        or st.session_state.get("config_key") != config_key
        or generate_clicked
    ):
        st.session_state["maze"] = generate_solvable_maze(grid_size, obstacle_density)
        st.session_state["config_key"] = config_key
        st.session_state["mode"] = "compare"  # Default view after generating new maze
        st.session_state["results"] = None

    if run_single:
        st.session_state["mode"] = "single"
        st.session_state["active_algo"] = selected_algo
        st.session_state["results"] = None

    if compare_all:
        st.session_state["mode"] = "compare"
        st.session_state["results"] = None

    grid: Grid = st.session_state["maze"]
    start: Coord = (0, 0)
    goal: Coord = (grid_size - 1, grid_size - 1)
    mode = st.session_state.get("mode", "compare")

    render_legend()
    st.divider()

    if mode == "single":
        algo_name = st.session_state.get("active_algo", selected_algo)
        res = ALGORITHMS[algo_name](grid, start, goal)

        col_left, col_right = st.columns([1.25, 1])
        with col_left:
            fig = render_maze_figure(
                grid,
                start,
                goal,
                result=res,
                title=f"{algo_name} — Explored: {res['nodes_explored']} | Path: {res['path_length']} steps",
                figsize=(6.2, 6.2),
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_right:
            st.subheader(f"📊 {algo_name} Performance Metrics")
            m1, m2, m3 = st.columns(3)
            m1.metric("Execution Time", f"{res['time_ms']:.3f} ms")
            m2.metric("Nodes Explored", f"{res['nodes_explored']}")
            m3.metric("Path Length", f"{res['path_length']} steps")

            st.info(
                f"**Algorithm Summary ({algo_name}):**\n\n"
                + (
                    "**Breadth-First Search (BFS)** expands nodes uniformly in concentric waves "
                    "using a FIFO queue. It guarantees the shortest path on unweighted grids, "
                    "but explores many irrelevant cells away from the goal."
                    if algo_name == "BFS"
                    else "**Depth-First Search (DFS)** commits deeply down a single corridor using "
                    "a LIFO stack before backtracking. It is memory-light on trees, but does not "
                    "guarantee the shortest path."
                    if algo_name == "DFS"
                    else "**A* Search** combines exact path cost `g(n)` with the admissible Manhattan "
                    "heuristic `h(n) = |Δx| + |Δy|` to prioritize promising cells toward the goal, "
                    "guaranteeing the shortest path while expanding far fewer nodes."
                )
            )
            st.caption("Tip: Click **⚖️ Compare All** in the sidebar to benchmark BFS, DFS, and A* side by side on this exact maze.")

    else:
        # Compare All Algorithms on the EXACT same maze
        results = [ALGORITHMS[name](grid, start, goal) for name in ["BFS", "DFS", "A*"]]

        st.subheader("🗺️ Side-by-Side Maze Search Visualization")
        vis_cols = st.columns(3)
        for col, res in zip(vis_cols, results):
            with col:
                title = (
                    f"{res['algorithm']}\n"
                    f"Explored: {res['nodes_explored']} | Path: {res['path_length']} steps | {res['time_ms']:.2f} ms"
                )
                fig = render_maze_figure(grid, start, goal, result=res, title=title, figsize=(5.0, 5.0))
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.divider()
        st.subheader("📈 Quantitative Comparison & Benchmark Charts")

        table_rows = [
            {
                "Algorithm": res["algorithm"],
                "Search Type": "Informed (Heuristic)" if res["algorithm"] == "A*" else "Uninformed (Blind)",
                "Execution Time (ms)": round(float(res["time_ms"]), 4),
                "Total Nodes Explored": int(res["nodes_explored"]),
                "Final Path Length (Steps)": int(res["path_length"]),
                "Optimal Path?": "Yes" if res["algorithm"] in ("BFS", "A*") else "No (Usually Longer)",
            }
            for res in results
        ]
        df = pd.DataFrame(table_rows)

        st.dataframe(df, use_container_width=True, hide_index=True)

        chart_fig = render_comparison_charts(df)
        st.pyplot(chart_fig, use_container_width=True)
        plt.close(chart_fig)

        # Concise on-screen explanation of why A* outperforms BFS and DFS
        bfs_nodes = results[0]["nodes_explored"]
        dfs_nodes = results[1]["nodes_explored"]
        astar_nodes = results[2]["nodes_explored"]
        bfs_len = results[0]["path_length"]
        dfs_len = results[1]["path_length"]
        astar_len = results[2]["path_length"]

        reduction_vs_bfs = ((bfs_nodes - astar_nodes) / bfs_nodes * 100) if bfs_nodes else 0.0

        st.success(
            f"### 💡 Why A* is More Efficient Than BFS and DFS\n"
            f"- **Guided Exploration vs. Blind Flooding (A\\* vs. BFS):** Both BFS and A\\* found the "
            f"exact optimal path length (**{astar_len} steps**), but BFS expanded **{bfs_nodes}** nodes "
            f"by searching blindly in all directions. Using the Manhattan heuristic $h(n) = |x_n - x_g| + |y_n - y_g|$, "
            f"A\\* steered directly toward the goal and expanded only **{astar_nodes}** nodes "
            f"(**{reduction_vs_bfs:.1f}% fewer nodes** than BFS on this maze).\n"
            f"- **Guaranteed Optimality vs. Arbitrary Paths (A\\* vs. DFS):** DFS expanded **{dfs_nodes}** nodes "
            f"and produced a path of **{dfs_len} steps**. Because DFS dives blindly down corridors without considering "
            f"distance or cost, it frequently takes long detours, whereas A\\*'s evaluation function "
            f"$f(n) = g(n) + h(n)$ with an admissible heuristic mathematically guarantees the shortest path."
        )


if __name__ == "__main__":
    main()
