import random
import time
from itertools import combinations
import math  # Needed for the combination fix

# k-SAT Solver: Comparative Analysis of Local Search Algorithms
# Algorithms Implemented:
#   1. Hill Climbing
#   2. Beam Search (width 3 and 4)
#   3. Variable Neighborhood Descent (VND)
#
# Each algorithm attempts to solve randomly generated k-SAT
# instances by maximizing the number of satisfied clauses.

# Function: generate_ksat
# Purpose: Generate a random k-SAT instance consisting of 'm' clauses
# Each clause contains 'k' literals, selected randomly from 'n' variables.
# Each literal has a 50% chance of being negated.

def generate_ksat(k, m, n):
    clauses = []
    
    for _ in range(m):
        # Randomly choose k distinct variables for each clause
        vars_in_clause = random.sample(range(1, n + 1), k)
        clause = []
        
        # Randomly decide the sign (positive/negative) of each literal
        for var in vars_in_clause:
            if random.random() < 0.5:
                clause.append(var)     # Positive literal
            else:
                clause.append(-var)    # Negated literal
                
        clauses.append(clause)
    
    return clauses


# Function: evaluate_assignment
# Purpose: Given a truth assignment, count how many clauses
# are satisfied in the k-SAT problem.
def evaluate_assignment(clauses, assignment):
    satisfied = 0
    
    for clause in clauses:
        clause_satisfied = False
        
        # A clause is satisfied if at least one literal is True
        for literal in clause:
            var = abs(literal)
            value = assignment[var - 1]
            
            # Check literal satisfaction based on its sign
            if (literal > 0 and value) or (literal < 0 and not value):
                clause_satisfied = True
                break
        
        if clause_satisfied:
            satisfied += 1
    
    return satisfied


# Function: random_assignment
# Purpose: Generate a random truth assignment for n variables
# Each variable is randomly set to True or False.
def random_assignment(n):
    return [random.choice([True, False]) for _ in range(n)]


# Algorithm 1: Hill Climbing
# The algorithm starts with a random assignment and iteratively
# flips one variable at a time if it leads to a higher satisfaction count.
# Terminates when a local optimum or maximum evaluation limit is reached.
def hill_climbing(clauses, n, max_evaluations=2000):
    start_time = time.time()
    
    # Start with a random solution
    current = random_assignment(n)
    current_score = evaluate_assignment(clauses, current)
    
    evaluations = 0
    
    while evaluations < max_evaluations:
        # If all clauses are satisfied, we found a solution
        if current_score == len(clauses):
            return {
                'success': True, 'assignment': current,
                'evaluations': evaluations, 'time': time.time() - start_time
            }
        
        best_neighbor = None
        best_score = current_score
        
        # Explore neighbors by flipping one variable at a time
        indices = list(range(n))
        random.shuffle(indices)  # Randomize order of exploration
        for i in indices:
            if evaluations >= max_evaluations:
                break
            
            neighbor = current.copy()
            neighbor[i] = not neighbor[i]  # Flip one variable
            score = evaluate_assignment(clauses, neighbor)
            evaluations += 1
            
            # Keep track of the best improvement
            if score > best_score:
                best_score = score
                best_neighbor = neighbor
        
        # If no better neighbor found, stop (local optimum)
        if best_neighbor is None:
            return {
                'success': False, 'assignment': current, 'score': current_score,
                'evaluations': evaluations, 'time': time.time() - start_time
            }
        
        # Move to the improved neighbor
        current = best_neighbor
        current_score = best_score
        
    # Reached evaluation limit without complete satisfaction
    return {
        'success': False, 'assignment': current, 'score': current_score,
        'evaluations': evaluations, 'time': time.time() - start_time
    }


# Algorithm 2: Beam Search
# Maintains a fixed-size "beam" of best candidates at each step.
# At every iteration, generates all possible single-variable flips
# for candidates in the beam and keeps only the top few.
def beam_search(clauses, n, beam_width=3, max_evaluations=2000):
    start_time = time.time()
    
    # Initialize with random beam candidates
    beam = [random_assignment(n) for _ in range(beam_width)]
    evaluations = 0
    
    while evaluations < max_evaluations:
        # Check if any current candidate satisfies all clauses
        for assignment in beam:
            if evaluate_assignment(clauses, assignment) == len(clauses):
                return {
                    'success': True, 'assignment': assignment,
                    'evaluations': evaluations, 'time': time.time() - start_time
                }

        # Generate all 1-flip neighbors for the entire beam
        candidates = []
        for assignment in beam:
            for i in range(n):
                if evaluations >= max_evaluations:
                    break
                
                neighbor = assignment.copy()
                neighbor[i] = not neighbor[i]
                score = evaluate_assignment(clauses, neighbor)
                evaluations += 1
                candidates.append((score, neighbor))
            if evaluations >= max_evaluations:
                break

        # Keep only top-scoring assignments for the next generation
        candidates.sort(reverse=True, key=lambda x: x[0])
        beam = [cand[1] for cand in candidates[:beam_width]]
        
        if not beam:
            break  # No valid candidates (should not usually happen)

    # Return best candidate if no full solution found
    best = max(beam, key=lambda x: evaluate_assignment(clauses, x)) if beam else []
    return {
        'success': False, 'assignment': best,
        'score': evaluate_assignment(clauses, best) if best else 0,
        'evaluations': evaluations, 'time': time.time() - start_time
    }


# Algorithm 3: Variable Neighborhood Descent (VND)

# VND explores neighborhoods of increasing size (k-flips).
# If an improvement is found in any neighborhood, it resets
# to k = 1 and restarts from the new best solution.
# If no improvements are found across all neighborhoods,
# the algorithm performs a random restart.

def variable_neighborhood_descent(clauses, n, max_evaluations=2000, max_k=5, max_neighbors_per_k=50):
    start_time = time.time()
    
    current = random_assignment(n)
    current_score = evaluate_assignment(clauses, current)
    
    evaluations = 0
    k = 1  # Start from 1-flip neighborhood
    
    while evaluations < max_evaluations:
        if current_score == len(clauses):
            return {
                'success': True, 'assignment': current,
                'evaluations': evaluations, 'time': time.time() - start_time
            }
        
        improved = False
        indices = list(range(n))
        
        # Determine number of neighbors to sample based on k
        num_neighbors_to_check = n if k == 1 else max_neighbors_per_k
        
        for _ in range(num_neighbors_to_check):
            if evaluations >= max_evaluations:
                break

            neighbor = current.copy()
            positions_to_flip = random.sample(indices, k)  # Flip k random bits
            for pos in positions_to_flip:
                neighbor[pos] = not neighbor[pos]

            neighbor_score = evaluate_assignment(clauses, neighbor)
            evaluations += 1
            
            # Move to better neighbor immediately (first improvement)
            if neighbor_score > current_score:
                current = neighbor
                current_score = neighbor_score
                k = 1  # Reset search to smaller neighborhood
                improved = True
                break
        
        # If no improvement found, expand neighborhood
        if not improved:
            k += 1
            if k > max_k or k > n:
                # Restart search with a new random point
                current = random_assignment(n)
                current_score = evaluate_assignment(clauses, current)
                k = 1

    return {
        'success': False, 'assignment': current, 'score': current_score,
        'evaluations': evaluations, 'time': time.time() - start_time
    }


# Main Experimentation and Comparison Section

# This section runs multiple trials of all algorithms on randomly
# generated k-SAT problems of varying difficulty (m values).
# It compares success rate and computational efficiency (penetrance).
if __name__ == "__main__":
    print("k-SAT Problem Solver - Comparative Analysis\n")
    
    k = 3  # Each clause has 3 literals
    n = 20 # Number of Boolean variables
    m_values = [50, 70, 90]  # Increasing constraint complexity
    num_trials = 10  # Number of repetitions for each problem size
    
    results = {
        'hill_climbing': [], 'beam_3': [], 'beam_4': [], 'vnd': []
    }
    success_rates = {
        'hill_climbing': [], 'beam_3': [], 'beam_4': [], 'vnd': []
    }
    penetrance_results = {
        'hill_climbing': [], 'beam_3': [], 'beam_4': [], 'vnd': []
    }

    # Run experiments for each problem size
    for m in m_values:
        print(f"\n{'='*70}")
        print(f"Testing with k={k}, n={n}, m={m} (Running {num_trials} trials)")
        print(f"{'='*70}")
        
        trial_results = {algo: [] for algo in results.keys()}
        trial_success = {algo: 0 for algo in results.keys()}
        trial_penetrance = {algo: [] for algo in results.keys()}
        
        for trial in range(num_trials):
            # Generate a new random k-SAT problem
            problem = generate_ksat(k, m, n)
            
            # Run each algorithm and record performance
            hc_result = hill_climbing(problem, n)
            if hc_result['success']:
                trial_success['hill_climbing'] += 1
                penetrance = 1.0 / max(hc_result['evaluations'], 1)
                trial_penetrance['hill_climbing'].append(penetrance)
            
            bs3_result = beam_search(problem, n, beam_width=3)
            if bs3_result['success']:
                trial_success['beam_3'] += 1
                penetrance = 1.0 / max(bs3_result['evaluations'], 1)
                trial_penetrance['beam_3'].append(penetrance)
            
            bs4_result = beam_search(problem, n, beam_width=4)
            if bs4_result['success']:
                trial_success['beam_4'] += 1
                penetrance = 1.0 / max(bs4_result['evaluations'], 1)
                trial_penetrance['beam_4'].append(penetrance)
            
            vnd_result = variable_neighborhood_descent(problem, n)
            if vnd_result['success']:
                trial_success['vnd'] += 1
                penetrance = 1.0 / max(vnd_result['evaluations'], 1)
                trial_penetrance['vnd'].append(penetrance)

        # Compute success rate and average penetrance per algorithm
        print(f"\nResults for m={m}:")
        for algo in results.keys():
            avg_penetrance = (
                sum(trial_penetrance[algo]) / len(trial_penetrance[algo])
                if trial_penetrance[algo] else 0.0
            )
            
            success_rate = (trial_success[algo] / num_trials) * 100
            success_rates[algo].append(success_rate)
            penetrance_results[algo].append(avg_penetrance)
            
            print(f"  {algo:20s}: Success: {success_rate:5.1f}% | Avg Penetrance: {avg_penetrance:.6f}")

    # Final aggregated comparison across all problem sets
    print(f"\n\n{'='*80}")
    print("OVERALL SUMMARY - Average Performance Across All Problem Sizes")
    print(f"{'='*80}")
    print(f"{'Algorithm':<20s} {'Avg Success Rate':<20s} {'Avg Penetrance'}")
    print(f"{'-'*80}")
    for algo in results.keys():
        avg_success = sum(success_rates[algo]) / len(success_rates[algo])
        avg_penetrance = sum(penetrance_results[algo]) / len(penetrance_results[algo])
        print(f"{algo:<20s} {avg_success:5.1f}%                 {avg_penetrance:.6f}")
    
    print(f"\n{'='*80}")
    print("Note: Penetrance = 1 / evaluations (Higher indicates greater efficiency)")
    print(f"{'='*80}")


"""# OUTPUT:======================================================================
# Testing with k=3, n=20, m=50 (Running 10 trials)
# ======================================================================

# Results for m=50:
#   hill_climbing       : Success:  10.0% | Avg Penetrance: 0.010000
#   beam_3              : Success:  90.0% | Avg Penetrance: 0.007407
#   beam_4              : Success:  90.0% | Avg Penetrance: 0.004861
#   vnd                 : Success: 100.0% | Avg Penetrance: 0.025235

# ======================================================================
# Testing with k=3, n=20, m=70 (Running 10 trials)
# ======================================================================

# Results for m=70:
#   hill_climbing       : Success:  20.0% | Avg Penetrance: 0.009167
#   beam_3              : Success:  50.0% | Avg Penetrance: 0.004556
#   beam_4              : Success:  50.0% | Avg Penetrance: 0.002958
#   vnd                 : Success: 100.0% | Avg Penetrance: 0.010195

# ======================================================================
# Testing with k=3, n=20, m=90 (Running 10 trials)
# ======================================================================

# Results for m=90:
#   hill_climbing       : Success:  10.0% | Avg Penetrance: 0.008333
#   beam_3              : Success:  40.0% | Avg Penetrance: 0.002718
#   beam_4              : Success:  20.0% | Avg Penetrance: 0.001674
#   vnd                 : Success:  40.0% | Avg Penetrance: 0.000913


# ================================================================================
# OVERALL SUMMARY - Average Performance Across All Problem Sizes
# ================================================================================
# Algorithm            Avg Success Rate     Avg Penetrance
# --------------------------------------------------------------------------------
# hill_climbing         13.3%                 0.009167
# beam_3                60.0%                 0.004894
# beam_4                53.3%                 0.003165
# vnd                   80.0%                 0.012114

# ================================================================================
# Note: Penetrance = 1/evaluations (Higher is better, indicates efficiency)
# ================================================================================
"""
