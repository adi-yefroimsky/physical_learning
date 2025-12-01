import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import logging
from typing import List, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

# -------------- GRAPH UTILITIES -------------- #

def create_random_graph(num_nodes, num_edges, seed):
    """
    Creates a connected Erdos-Renyi graph.
    """
    
    while True:
        # Generate a random graph
        # NetworkX G(n, m) is equivalent to Erdos-Renyi
        g = nx.gnm_random_graph(num_nodes, num_edges, seed=seed)
        
        # Check if connected
        if nx.is_connected(g):
            return g

def plot_network(graph):
    """
    Simple visualization of the network structure.
    """
    pos = nx.spring_layout(graph)
    nx.draw(graph, pos, with_labels=True, node_color='lightblue', edge_color='gray')
    plt.show()

# -------------- LEARNING UTILITIES -------------- #

def initiate_params(num_nodes, num_edges, E_range, B_range, F_range, seed=None):
    if seed is not None:
        np.random.seed(seed)

    energies = np.random.uniform(-E_range, E_range, num_nodes)
    barriers = np.random.uniform(-B_range, B_range, num_edges)
    forces = np.random.uniform(-F_range, F_range, num_edges)
    
    return energies, barriers, forces

def update_transition_matrix(num_nodes, edges, energies, barriers, forces):
    
    # Fresh transition matrix
    transition_mat = np.zeros((num_nodes, num_nodes))
    
    for e_idx, (v_i, v_j) in enumerate(edges):
        
        B_ij = barriers[e_idx]
        F_ij = forces[e_idx]
        
        E_i = energies[v_i]
        E_j = energies[v_j]
        
        # Calculate rates
        transition_mat[v_i, v_j] = np.exp(-B_ij + E_j + F_ij / 2)
        transition_mat[v_j, v_i] = np.exp(-B_ij + E_i - F_ij / 2)
        
    # In a Master Equation dP/dt = QP, columns of Q must sum to 0.
    col_sums = np.sum(transition_mat, axis=0)
    
    for i in range(num_nodes):
        transition_mat[i, i] = -col_sums[i]
        
    return transition_mat

def get_stationary_vector(transition_mat):
    """
    Computes the stationary vector (eigenvector corresponding to 0 eigenvalue).
    """
    eigenvalues, eigenvectors = np.linalg.eig(transition_mat)
    
    # Find index of eigenvalue closest to 0
    zero_idx = np.argmin(np.abs(eigenvalues))
    
    # Extract eigenvector (columns in numpy)
    stationary_vec = eigenvectors[:, zero_idx]
    
    # Take real part and normalize
    stationary_vec = np.real(stationary_vec)
    stationary_vec = stationary_vec / np.sum(stationary_vec)
    
    return stationary_vec

def map_input_to_transition_mat(inputs, input_indices, signs, num_nodes,
                                edges, energies, barriers, forces):
    """
    Maps inputs to update forces, then creates the transition matrix.
    """
    # Use copy to avoid modifying the original array in memory
    new_barriers = np.copy(barriers)
    new_forces = np.copy(forces)
    
    for input_ind in range(len(input_indices)):
        edge_indices_for_input = input_indices[input_ind]
        
        for i, edge_ind in enumerate(edge_indices_for_input):
            # Apply force modification
            # Note: signs[i] corresponds to edge_ind
            new_forces[edge_ind] += signs[i] * inputs[input_ind]
            
    new_transition_mat = update_transition_matrix(
        num_nodes, edges, energies, new_barriers, new_forces
    )
    
    return new_transition_mat

def compute_energy_derivatives(transition_mat):
    """
    Computes dπ_i / dE_j according to Equation 11 logic.
    """

    stationary_vec = get_stationary_vector(transition_mat)
    derivatives = np.outer(stationary_vec, stationary_vec)

    # Adjust diagonal: -pi_i * (1 - pi_i)
    diagonal_adjust = stationary_vec * (1 - stationary_vec)
    np.fill_diagonal(derivatives, -diagonal_adjust)
    return derivatives

def compute_barrier_forces_derivatives(inputs, input_indices, signs,
                                       num_nodes, edges, energies, barriers,
                                       forces, delta):
    """
    Computes derivatives via Finite Differences.
    """
    F_derivatives = []
    B_derivatives = []
    
    # Pre-calculate base to avoid redundancy inside loop? 
    # The original code iterates per state, then per edge. 
    # We follow the original structure for fidelity.
    
    for state in range(num_nodes):
        pi_i_derivatives_F = np.zeros(forces.shape)
        pi_i_derivatives_B = np.zeros(barriers.shape)
        
        for edge_ind in range(len(forces)):
            
            # --- FORCES ---
            forces_up = np.copy(forces)
            forces_down = np.copy(forces)
            forces_up[edge_ind] += delta
            forces_down[edge_ind] -= delta
            
            pi_up_F = get_stationary_vector(map_input_to_transition_mat(
                inputs, input_indices, signs, num_nodes, edges, energies, barriers, forces_up
            ))
            pi_down_F = get_stationary_vector(map_input_to_transition_mat(
                inputs, input_indices, signs, num_nodes, edges, energies, barriers, forces_down
            ))
            
            pi_i_derivatives_F[edge_ind] = (pi_up_F[state] - pi_down_F[state]) / (2 * delta)
            
            # --- BARRIERS ---
            barriers_up = np.copy(barriers)
            barriers_down = np.copy(barriers)
            barriers_up[edge_ind] += delta
            barriers_down[edge_ind] -= delta
            
            pi_up_B = get_stationary_vector(map_input_to_transition_mat(
                inputs, input_indices, signs, num_nodes, edges, energies, barriers_up, forces
            ))
            pi_down_B = get_stationary_vector(map_input_to_transition_mat(
                inputs, input_indices, signs, num_nodes, edges, energies, barriers_down, forces
            ))
            
            pi_i_derivatives_B[edge_ind] = (pi_up_B[state] - pi_down_B[state]) / (2 * delta)
            
        F_derivatives.append(pi_i_derivatives_F)
        B_derivatives.append(pi_i_derivatives_B)
        
    return F_derivatives, B_derivatives

# -------------- MAIN TRAINING FUNCTION -------------- #

# ---------------- TRAINING ---------------- #

def train_network(num_nodes: int,
                  edges: List[Tuple[int, int]],
                  inputs: List[float],
                  input_indices: List[List[int]],
                  signs: List[float],
                  target_distribution: np.ndarray,
                  initial_energies: np.ndarray,
                  initial_barriers: np.ndarray,
                  initial_forces: np.ndarray,
                  num_iterations: int,
                  learning_rate: float,
                  finite_diff_delta: float, 
                  spanning_trees: List[nx.DiGraph]
                  ):
    """
    Train parameters (energies, barriers, forces) using the approximate gradient update:
    Δθ_m = Σ_k (π'_k / π_k) * (∂π_k / ∂θ_m)
    This returns (energies, barriers, forces, history_pi_free)
    """
    energies = initial_energies.copy()
    barriers = initial_barriers.copy()
    forces = initial_forces.copy()

    num_edges = len(edges)
    history_pi_free = []
    transition_matrices = []
    weight_distributions = []

    logging.info("Starting training for %d iterations...", num_iterations)

    for _ in range(1, num_iterations + 1):
        # free steady state
        T_free = map_input_to_transition_mat(inputs, input_indices, signs, num_nodes, edges, energies, barriers, forces)
        pi_free = get_stationary_vector(T_free)

        # calculate the distribution of tree weights
        current_weight_distribution = []
        for tree in spanning_trees:
            tree_weight = 1
            tree_edges = list(tree.edges())
            for i, j in tree_edges:
                tree_weight *= T_free[i, j]
            current_weight_distribution.append(tree_weight)
        weight_distributions.append(current_weight_distribution)

        # Add the current transition matrix to the history for analysis
        transition_matrices.append(T_free.copy())

        # derivatives
        dPi_dE = compute_energy_derivatives(T_free)  # shape (num_nodes, num_nodes)

        dPi_dF_list, dPi_dB_list = compute_barrier_forces_derivatives(
            inputs, input_indices, signs, num_nodes, edges, energies, barriers, forces, finite_diff_delta
        )

        # compute delta parameters
        delta_E = np.zeros(num_nodes, dtype=np.float64)
        delta_B = np.zeros(num_edges, dtype=np.float64)
        delta_F = np.zeros(num_edges, dtype=np.float64)

        for k in range(num_nodes):
            ratio_k = target_distribution[k] / (pi_free[k] + 1e-9)

            # energies
            for j in range(num_nodes):
                delta_E[j] += ratio_k * dPi_dE[k, j]

            # barriers & forces
            for e in range(num_edges):
                delta_F[e] += ratio_k * dPi_dF_list[k][e]
                delta_B[e] += ratio_k * dPi_dB_list[k][e]

        # update parameters
        energies += learning_rate * delta_E
        barriers += learning_rate * delta_B
        forces += learning_rate * delta_F

        # log
        history_pi_free.append(pi_free)
        # if (it % 50 == 0) or (it == 1):
            # loss = np.mean((pi_free - target_distribution) ** 2)
            # logging.info("Iteration %d / %d | Loss (MSE): %g", it, num_iterations, loss)

    logging.info("Training finished.")
    return energies, barriers, forces, history_pi_free, transition_matrices, weight_distributions





