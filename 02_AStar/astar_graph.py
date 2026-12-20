# Lesson 2 - Exercise: A* on a weighted graph, printing the queue at each step
# f(n) = g(n) + h(n)
import heapq

graph = {
    'S': {'A': 6, 'B': 5, 'C': 10},
    'A': {'S': 6, 'E': 6},
    'B': {'S': 5, 'E': 6, 'D': 7},
    'C': {'S': 10, 'D': 6},
    'D': {'B': 7, 'C': 6, 'F': 6},
    'E': {'A': 6, 'B': 6, 'F': 4},
    'F': {'E': 4, 'D': 6, 'G': 3},
    'G': {'F': 3},
}
h = {'S': 17, 'A': 10, 'B': 13, 'C': 4, 'D': 2, 'E': 4, 'F': 1, 'G': 0}


def astar(start, goal):
    open_list = [(h[start], 0, start, [start])]     # (f, g, node, path)
    best_g = {start: 0}
    step = 0
    while open_list:
        step += 1
        print(f"Step {step}: Queue =", [(n, f"g={g}", f"h={h[n]}", f"f={f}") for f, g, n, _ in sorted(open_list)])
        f, g, node, path = heapq.heappop(open_list)
        print(f"        Expand {node} (f={f})")
        if node == goal:
            return path, g
        if g > best_g[node]:            # an older, costlier entry -> skip
            continue
        for nb, cost in graph[node].items():
            new_g = g + cost
            # re-open a node whenever a cheaper path to it is found
            if nb not in best_g or new_g < best_g[nb]:
                best_g[nb] = new_g
                heapq.heappush(open_list, (new_g + h[nb], new_g, nb, path + [nb]))
    return None, None


path, cost = astar('S', 'G')
print("\nOptimal Path:", " -> ".join(path))
print("Total Cost:", cost)
