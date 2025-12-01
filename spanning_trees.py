import networkx as nx 
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations

from utils_python import *

def compute_laplacian(G: nx.DiGraph):
    """
    Computes the L2 Laplacian matrix of a directed graph, as 
    shown in Tutte's Matrix-Tree Theorem.
    https://arxiv.org/pdf/1904.12221#page=0.90
    """

    out_degrees = [G.out_degree(n) for n in sorted(G.nodes())]
    out_degree_matrix = np.diag(out_degrees)

    adjacency_matrix = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    
    return out_degree_matrix - adjacency_matrix.T


def calculate_num_of_spanning_trees(G:nx.DiGraph, root):
    """
    Calculates the number of spanning trees in a directed graph using
    Tutte's Matrix-Tree Theorem.
    """
    L = compute_laplacian(G)
    # Remove the row and column corresponding to the root
    L_reduced = np.delete(np.delete(L, root, axis=0), root, axis=1)
    # Calculate the determinant of the reduced Laplacian
    num_trees = round(np.linalg.det(L_reduced))
    return num_trees



def is_rooted_spanning_tree(T: nx.DiGraph, root):
    """
    Checks if T is a directed spanning tree (arborescence) rooted at root.
    Edges point towards the root.
    """
    # Must be a DAG
    if not nx.is_directed_acyclic_graph(T):
        return False

    # Root must have out-degree 0
    if T.out_degree(root) != 0:
        return False
    
    # All other nodes must have out-degree 1
    for node in T.nodes():
        if node != root and T.out_degree(node) != 1:
            return False
    
    # Must be connected: all nodes reachable from root
    ancestors = set(nx.ancestors(T, root))
    ancestors.add(root)
    if ancestors != set(T.nodes()):
        return False
    
    return True


def generate_all_spanning_trees(G: nx.DiGraph, root):
    """
    Generates all possible directed graphs with the same nodes as G, 
    and checks if they are spanning trees rooted in the specified root.
    """
    num_nodes = G.number_of_nodes()
    edges = list(G.edges())

    all_tree_candidates = []

    for edge_subset in combinations(edges, num_nodes - 1):
        T = nx.DiGraph()
        T.add_nodes_from(G.nodes())
        T.add_edges_from(edge_subset)
        if is_rooted_spanning_tree(T, root):
            all_tree_candidates.append(T)

    return all_tree_candidates


import networkx as nx

def generate_spanning_trees_fast(G: nx.DiGraph, root):
    """
    Recursively builds spanning trees.
    Prunes branches immediately if a cycle is detected.
    """
    nodes = list(G.nodes())
    non_root_nodes = [n for n in nodes if n != root]
    n = len(non_root_nodes)
    
    # Pre-fetch valid neighbors to avoid repeated lookups
    # adj[u] = list of v where u->v exists
    adj = {u: list(G.successors(u)) for u in non_root_nodes}
    
    # Early exit if any non-root is a sink (cannot reach root)
    if any(len(neighbors) == 0 for neighbors in adj.values()):
        return


def generate_all_spanning_trees_backtrack(G: nx.DiGraph, root):
    """
    Recursively generates all spanning trees rooted at 'root' (edges pointing to root).
    Uses backtracking with cycle pruning for efficiency.
    """
    nodes = list(G.nodes())
    # We only determine edges for non-root nodes
    non_root_nodes = [n for n in nodes if n != root]
    n_targets = len(non_root_nodes)
    
    # Pre-fetch valid neighbors: u points to v
    # adj[u] = list of v where u->v exists in G
    adj = {u: list(G.successors(u)) for u in non_root_nodes}
    
    # Optimization: Early exit if any node is a sink (except root)
    if any(len(neighbors) == 0 for neighbors in adj.values()):
        return

    def backtrack(index, current_edges_dict):
        # Base Case: All non-root nodes have been assigned a parent
        if index == n_targets:
            # Reconstruct the graph from the dictionary
            T = nx.DiGraph()
            T.add_nodes_from(nodes)
            T.add_edges_from([(u, v) for u, v in current_edges_dict.items()])
            yield T
            return

        # The current node we need to assign an edge for
        u = non_root_nodes[index]
        
        for v in adj[u]:
            # --- Cycle Detection (Pruning) ---
            # We are proposing edge u -> v.
            # A cycle is created if v can already reach u through existing edges.
            
            creates_cycle = False
            curr = v
            
            # Traverse up the path from v to see if we hit u
            while True:
                if curr == u:
                    creates_cycle = True
                    break
                if curr == root:
                    # If we hit the root, we can't loop back to u (u is not root)
                    break
                
                # Move to the next node in the path (parent of curr)
                if curr in current_edges_dict:
                    curr = current_edges_dict[curr]
                else:
                    # 'curr' is a leaf in our partial tree or disconnected
                    break
            
            if not creates_cycle:
                # Add edge u->v to our partial tree state
                current_edges_dict[u] = v
                
                # Recurse for the next node
                yield from backtrack(index + 1, current_edges_dict)
                
                # Backtrack: remove the edge to try the next neighbor
                del current_edges_dict[u]

    # Start recursion
    yield from backtrack(0, {})


# nodes = range(8)
# G = nx.DiGraph()
# G.add_nodes_from(nodes)
# node_pairs = combinations(nodes, 2)
# for u, v in node_pairs:
#     G.add_edge(u, v)
#     G.add_edge(v, u)


# root = 0
# spanning_trees = generate_all_spanning_trees(G, root)
# for tree in spanning_trees:
#     print(tree.edges())

# energies, barriers, forces = initiate_params(8, 28, 1.0, 1.0, 1.0, seed=42)
# transition_mat = update_transition_matrix(8, list(G.to_undirected().edges()), energies, barriers, forces)
# stationary_vec = get_stationary_vector(transition_mat)
# print(f"Stationary vector by eigenvalue: {stationary_vec}")

# stationary_from_trees = np.zeros(8)
# for root in range(8):
#     spanning_trees_root = generate_all_spanning_trees_backtrack(G, root)
#     weights = []
#     for tree in spanning_trees_root:
#         tree_weight = 1
#         for i, j in tree.edges():
#             tree_weight *= transition_mat[j, i]
#         weights.append(tree_weight)
#     stationary_from_trees[root] = np.sum(weights)

# # Normalize
# stationary_from_trees /= np.sum(stationary_from_trees)
# print(f"Stationary vector from spanning trees: {stationary_from_trees}")
