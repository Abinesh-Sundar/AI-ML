# Lesson 2 - Informed Search: A* path finding in a maze (0 = free, 1 = wall)
import heapq


def heuristic(a, b):
    # Euclidean distance to the goal
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def astar(maze, start, end):
    rows, cols = len(maze), len(maze[0])
    open_list = [(heuristic(start, end), 0, start)]   # (f, g, position)
    parent = {start: None}
    g_cost = {start: 0}
    closed = set()

    while open_list:
        f, g, current = heapq.heappop(open_list)       # node with lowest f
        if current in closed:
            continue
        closed.add(current)

        if current == end:                             # goal found -> build path
            path = []
            while current is not None:
                path.append(current)
                current = parent[current]
            return path[::-1]

        # 8 neighbours (including diagonals), each step costs 1
        for dr, dc in [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = current[0] + dr, current[1] + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or maze[nr][nc] == 1:
                continue
            child = (nr, nc)
            new_g = g + 1
            if child not in g_cost or new_g < g_cost[child]:
                g_cost[child] = new_g
                parent[child] = current
                heapq.heappush(open_list, (new_g + heuristic(child, end), new_g, child))
    return None


maze = [[0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]

start, end = (0, 0), (7, 6)
path = astar(maze, start, end)
print("Path:", path)
print("Steps:", len(path) - 1)

# show the path on the grid
for r in range(len(maze)):
    print(" ".join("S" if (r, c) == start else "G" if (r, c) == end else
                   "*" if (r, c) in path else "#" if maze[r][c] else "."
                   for c in range(len(maze[0]))))
