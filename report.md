<div align="center">

# Thebes Academy
### Computer Science Department — Level Four
**Course:** Artificial Intelligence Lab (2026–2027)  
**Student:** Adham Yasser Basyouni  

---

# Intelligent Maze Solver & Pathfinding Visualizer
### *A Comparative Study of Uninformed Search (BFS, DFS) vs. Informed Search (A\*)*

</div>

---

## 1. Introduction

Pathfinding and state-space search form the foundation of classical Artificial Intelligence, underpinning robotics navigation, autonomous vehicles, network routing, and video game AI. Given an environment modeled as a discrete grid containing obstacles, an intelligent agent must discover a valid sequence of actions leading from a designated **Start** state to a **Goal** state.

Search algorithms are broadly categorized into two paradigms:
1. **Uninformed (Blind) Search:** Algorithms such as **Breadth-First Search (BFS)** and **Depth-First Search (DFS)** operate strictly with the problem definition and have no domain-specific knowledge estimating how close a state is to the goal.
2. **Informed (Heuristic) Search:** Algorithms such as **A\* Search** leverage a heuristic function $h(n)$ to estimate the remaining cost to the goal, intelligently prioritizing states that appear most promising.

This project implements BFS, DFS, and A\* from scratch in Python and provides an interactive **Streamlit** visualization platform to empirically evaluate their exploration behavior, execution time, node expansion count, and path optimality on identical randomly generated solvable mazes.

---

## 2. Problem Formulation

Following the standard Russell & Norvig agent framework, the 2D grid maze pathfinding task is formally defined as a single-state, deterministic, fully observable search problem:

* **State Space ($S$):** All walkable (non-obstacle) grid coordinates $(r, c)$ such that $0 \le r < N$, $0 \le c < N$, and $\text{grid}[r][c] = 0$, where $N \in [10, 30]$ is the grid dimension.
* **Initial State ($s_0$):** The top-left corner cell $(0, 0)$.
* **Actions ($A(s)$):** At any cell $(r, c)$, the agent may take up to four cardinal actions:
  $$\text{Actions} = \{\text{Up } (-1, 0),\ \text{Down } (+1, 0),\ \text{Left } (0, -1),\ \text{Right } (0, +1)\}$$
  An action is legal if and only if the resulting coordinate lies within grid bounds and is not a wall ($\text{grid}[r'][c'] = 0$).
* **Transition Model ($\text{Result}(s, a)$):** Deterministic mapping $(r, c) + (\Delta r, \Delta c) \rightarrow (r + \Delta r, c + \Delta c)$.
* **Goal Test:** $\text{IsGoal}(s) \iff s = (N - 1, N - 1)$ (bottom-right corner cell).
* **Path Cost ($c(s, a, s')$):** Uniform step cost of $1$ per valid move. Therefore, the total cost of a solution path of $k$ transitions is $k$.

---

## 3. Algorithms Explained

### 3.1 Breadth-First Search (BFS)
BFS is an uninformed search strategy that expands the shallowest unexpanded node first using a **First-In, First-Out (FIFO) queue**.
* **Mechanism:** Starting from $s_0$, BFS explores all neighbors at depth $d$ before moving to any node at depth $d + 1$, creating a uniform circular/diamond wavefront across free cells.
* **Properties:** BFS is **complete** on finite grids and **optimal** when all step costs are identical ($1$ per step), guaranteeing the shortest path. However, it explores blindly in all directions—even directly away from the goal.

### 3.2 Depth-First Search (DFS)
DFS is an uninformed search strategy that always expands the deepest unexpanded node first using a **Last-In, First-Out (LIFO) stack**.
* **Mechanism:** DFS follows a single corridor as far as possible until it reaches the goal or hits a dead end, at which point it backtracks to the nearest unexplored branch. A `visited` set prevents infinite loops in cyclic grids.
* **Properties:** DFS is **complete** on finite state spaces with cycle checking, but **not optimal**. Because it commits to the first viable path it encounters, it frequently produces meandering, suboptimal routes.

### 3.3 A\* Search & Manhattan Distance Heuristic
A\* is the flagship informed best-first search algorithm. It ranks candidate nodes in a **min-heap priority queue** according to the evaluation function:
$$f(n) = g(n) + h(n)$$
where:
* $g(n)$ is the exact known cost from the start state $s_0$ to node $n$.
* $h(n)$ is the **Manhattan Distance heuristic**, defined on a 4-connected grid as:
  $$h(n) = |r_n - r_{\text{goal}}| + |c_n - c_{\text{goal}}|$$

**Admissibility & Consistency:** Because diagonal movement is prohibited and each step changes either the row or column index by at most $1$ at a cost of $1$, the true shortest path cost $h^*(n)$ can never be less than $|r_n - r_{\text{goal}}| + |c_n - c_{\text{goal}}|$. Thus:
$$0 \le h(n) \le h^*(n) \quad \text{(Admissible)}$$
$$h(n) \le c(n, a, n') + h(n') \quad \text{(Consistent)}$$
Consequently, A\* is both **complete** and **provably optimal**, while focusing search effort directly toward the goal.

---

## 4. Complexity Analysis (Time & Space)

Let $b$ be the branching factor (at most $4$ on a 4-connected grid), $d$ be the depth of the optimal solution, $m$ be the maximum path length in the state space, and $|V| \le N^2$ be the total number of walkable cells.

| Algorithm | Strategy / Data Structure | Time Complexity | Space Complexity | Complete? | Optimal? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BFS** | FIFO Queue (`deque`) | $O(b^d)$ / $O(V + E)$ | $O(b^d)$ / $O(V)$ | Yes | Yes (unit cost) |
| **DFS** | LIFO Stack (`list`) | $O(b^m)$ / $O(V + E)$ | $O(b \cdot m)$ / $O(V)$ | Yes (with `visited`) | No |
| **A\*** | Priority Queue (`heapq`) | $O(b^d)$ worst case; $O(E \log V)$ on grids | $O(b^d)$ / $O(V)$ | Yes | Yes (admissible $h$) |

*Note:* Although A\* shares the same asymptotic worst-case bound as BFS when obstacles create pathological mazes, in practice an informative heuristic reduces the *effective branching factor* $b^* \ll b$, shrinking the number of expanded nodes dramatically.

---

## 5. Experimental Results & Evaluation

### 5.1 Experimental Setup
All three algorithms were run on the **same** randomly generated solvable maze for each configuration, using `generate_solvable_maze` in `app.py` with a fixed NumPy seed so the tables below can be reproduced. Start is always `(0, 0)` and the goal is always `(N - 1, N - 1)`.

Each run records three metrics returned by the search functions:
1. **Execution Time (ms):** Wall-clock duration of the search only, measured with `time.perf_counter()`. The value below is the **median of 7 timed runs** after one warm-up call, so import and plotting time are excluded.
2. **Total Nodes Explored:** Number of cells popped from the frontier and expanded.
3. **Final Path Length (Steps):** Number of edges in the solution (`len(path) - 1`).

| Configuration | Seed | Walls placed |
| :--- | :---: | :---: |
| $10 \times 10$, 20% density | 7 | 20 / 100 |
| $20 \times 20$, 28% density | 42 | 111 / 400 |
| $30 \times 30$, 30% density | 99 | 292 / 900 |

The Streamlit dashboard (`python -m streamlit run app.py`) draws the same comparison live: explored cells in blue, the solution in amber, start in green, and the goal in red, plus a metrics table and three bar charts.

### 5.2 Measured Results

**$10 \times 10$ grid, 20% obstacle density (seed 7)**

| Algorithm | Execution Time (ms) | Nodes Explored | Path Length (Steps) | Optimal? |
| :--- | :---: | :---: | :---: | :---: |
| **BFS** | 0.121 | 80 | 18 | Yes |
| **DFS** | 0.121 | 73 | 36 | No |
| **A\*** | 0.087 | 36 | 18 | Yes |

**$20 \times 20$ grid, 28% obstacle density (seed 42)**

| Algorithm | Execution Time (ms) | Nodes Explored | Path Length (Steps) | Optimal? |
| :--- | :---: | :---: | :---: | :---: |
| **BFS** | 0.429 | 279 | 38 | Yes |
| **DFS** | 0.373 | 209 | 116 | No |
| **A\*** | 0.276 | 100 | 38 | Yes |

**$30 \times 30$ grid, 30% obstacle density (seed 99)**

| Algorithm | Execution Time (ms) | Nodes Explored | Path Length (Steps) | Optimal? |
| :--- | :---: | :---: | :---: | :---: |
| **BFS** | 0.926 | 513 | 60 | Yes |
| **DFS** | 1.009 | 504 | 178 | No |
| **A\*** | 0.464 | 147 | 60 | Yes |

### 5.3 Analysis of Observations
1. **BFS vs. A\* (search efficiency):** On every maze, BFS and A\* returned the **same** path length (18, 38, and 60 steps). A\* expanded far fewer cells: **55% fewer** than BFS on the $10 \times 10$ maze (36 vs. 80), **64% fewer** on the $20 \times 20$ maze (100 vs. 279), and **71% fewer** on the $30 \times 30$ maze (147 vs. 513). The gap grows with the grid because the Manhattan heuristic keeps the frontier pointed at the goal instead of flooding every free cell at the current depth.
2. **DFS vs. A\* (solution quality):** DFS reached the goal, but the paths were about **twice** as long on the small maze (36 vs. 18) and about **three times** as long on the larger mazes (116 vs. 38, and 178 vs. 60). It also expanded almost as many nodes as BFS on the $30 \times 30$ maze (504 vs. 513) without producing a shortest path.
3. **Runtime vs. scale:** On the $10 \times 10$ maze the three times are close (about 0.09–0.12 ms), because the state space is tiny and heap overhead is visible. On the $30 \times 30$ maze A\* is about **twice as fast** as BFS (0.464 ms vs. 0.926 ms) and faster than DFS, matching the drop in expanded nodes.

---

## 6. Conclusion

This project successfully designed, implemented, and benchmarked three core AI search algorithms—**BFS**, **DFS**, and **A\***—from scratch in Python within an interactive Streamlit web application. The experimental findings confirm theoretical expectations:

* **DFS** is unsuitable when shortest paths are required due to its lack of optimality guarantees.
* **BFS** reliably discovers optimal paths in unweighted environments, but suffers from high exploration overhead as state spaces grow.
* **A\* with the Manhattan distance heuristic** achieves the ideal balance: it preserves **mathematical optimality** like BFS while drastically pruning unnecessary state expansions, making it the superior choice for goal-directed pathfinding.

On the largest measured maze ($30 \times 30$, seed 99), A\* matched BFS at 60 steps while expanding 147 nodes instead of 513 and finishing in 0.464 ms instead of 0.926 ms. DFS needed 178 steps.

---

## 7. Implementation Notes

The application is a single Python file, `app.py`, with four parts:

1. **Maze generation.** Cells are sampled as walls with the chosen density. Start and goal are forced open. If random sampling fails to connect them within 150 attempts, a randomized right/down corridor is carved so the maze stays solvable.
2. **Search.** BFS uses `collections.deque`, DFS uses a Python list as a stack with a visited set, and A\* uses `heapq` ordered by $f(n)$, then $h(n)$, then an insertion counter.
3. **Drawing.** Matplotlib paints walls, explored cells, the path, start, and goal.
4. **Interface.** Streamlit controls grid size ($10$–$30$) and obstacle density ($0.10$–$0.45$), then either runs one algorithm or compares all three on the current maze.

Dependencies are listed in `requirements.txt`: Streamlit, NumPy, pandas, and Matplotlib.

---

### References
1. Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
2. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100–107.
