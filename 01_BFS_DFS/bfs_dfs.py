# Lesson 1 - Uninformed Search: BFS and DFS
from collections import defaultdict


class Graph:
    def __init__(self):
        self.graph = defaultdict(list)      # adjacency list

    def addEdge(self, u, v):
        self.graph[u].append(v)

    # BFS -> uses a FIFO queue
    def BFS(self, s):
        visited = {s}
        queue = [s]
        while queue:
            node = queue.pop(0)             # dequeue from front
            print(node, end=" ")
            for nb in self.graph[node]:
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        print()

    # DFS -> recursive (uses the call stack, LIFO)
    def DFSUtil(self, v, visited):
        visited.add(v)
        print(v, end=" ")
        for nb in self.graph[v]:
            if nb not in visited:
                self.DFSUtil(nb, visited)

    def DFS(self, s):
        self.DFSUtil(s, set())
        print()


g = Graph()
edges = [(0, 1), (0, 3), (1, 2), (1, 3), (2, 1), (2, 3), (2, 4), (3, 3)]
for u, v in edges:
    g.addEdge(u, v)

print("Graph:", dict(g.graph))
print("Breadth First Traversal (starting from vertex 0):", end=" ")
g.BFS(0)
print("Depth First Traversal (starting from vertex 2):", end=" ")
g.DFS(2)
