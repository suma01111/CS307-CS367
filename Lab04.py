# Jigsaw Puzzle Solver using Simulated Annealing
# This program attempts to "solve" a scrambled image-like puzzle
# where each number represents a puzzle piece. The goal is to
# rearrange the pieces to their correct order (like solving an image).
#
# It uses the Simulated Annealing metaheuristic algorithm, which
# mimics the physical process of heating and slowly cooling a material
# to reach a low-energy, stable state.

import numpy as np
import random
import math

# Function: load_octave_matrix
# Loads a matrix from an Octave/MATLAB-style text file.
# Useful if the puzzle is saved in that format.

def load_octave_matrix(filename):
    """Load matrix from Octave text format file"""
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        # Locate matrix dimensions in file
        dims_line = None
        data_start = 0
        for i, line in enumerate(lines):
            if 'ndims' in line:
                # The next line contains matrix dimensions
                dims_line = lines[i + 1].strip().split()
                data_start = i + 2
                break
        
        if not dims_line:
            print("Could not find dimensions in file")
            return None
        
        # Extract row and column count
        rows = int(dims_line[0])
        cols = int(dims_line[1])
        
        # Read numerical data
        data = []
        for line in lines[data_start:]:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    val = int(line)
                    data.append(val)
                except:
                    continue
        
        # Convert list to numpy array of desired shape
        if len(data) >= rows * cols:
            matrix = np.array(data[:rows * cols]).reshape(rows, cols)
            return matrix
        else:
            print(f"Not enough data: expected {rows * cols}, got {len(data)}")
            return None
            
    except Exception as e:
        print(f"Error loading file: {e}")
        return None


# Function: create_test_puzzle
# Creates a random scrambled puzzle for testing.
# Each element represents a piece of the puzzle.
def create_test_puzzle(rows, cols):
    """Create a test scrambled puzzle"""
    # Create a solved (ordered) puzzle
    pieces = np.arange(rows * cols).reshape(rows, cols)
    # Randomly shuffle pieces to create scrambled puzzle
    flat = pieces.flatten()
    np.random.shuffle(flat)
    return flat.reshape(rows, cols)

# Function: calculate_energy
# Defines the "energy" (or cost) of a puzzle configuration.
# Lower energy means the puzzle is more correctly arranged.
#
# The energy function penalizes:
#  - Incorrect horizontal and vertical adjacencies
#  - Pieces not in their correct positions
def calculate_energy(puzzle, piece_size=64):
    rows, cols = puzzle.shape
    energy = 0
    
    # Check horizontal adjacencies
    for i in range(rows):
        for j in range(cols - 1):
            # Add penalty if right neighbor is incorrect
            if puzzle[i, j] + 1 != puzzle[i, j + 1]:
                # Skip rightmost edge
                if not (puzzle[i, j] % cols == cols - 1):
                    energy += 1
    
    # Check vertical adjacencies
    for i in range(rows - 1):
        for j in range(cols):
            # Add penalty if bottom neighbor is incorrect
            if puzzle[i, j] + cols != puzzle[i + 1, j]:
                energy += 1
    
    # Additional small penalty for pieces in wrong position
    flat = puzzle.flatten()
    for idx, piece in enumerate(flat):
        if piece != idx:
            energy += 0.5
    
    return energy


# Function: get_neighbor
# Generates a new candidate solution by swapping two random pieces.
# This represents a "neighbor" in the search space.
def get_neighbor(puzzle):
    neighbor = puzzle.copy()
    rows, cols = neighbor.shape
    
    # Randomly pick two positions to swap
    i1, j1 = random.randint(0, rows - 1), random.randint(0, cols - 1)
    i2, j2 = random.randint(0, rows - 1), random.randint(0, cols - 1)
    
    # Swap the selected pieces
    neighbor[i1, j1], neighbor[i2, j2] = neighbor[i2, j2], neighbor[i1, j1]
    
    return neighbor


# Function: acceptance_probability
# Determines the probability of accepting a new (possibly worse)
# solution based on the difference in energy and current temperature.
#
# This allows simulated annealing to escape local minima.
def acceptance_probability(old_energy, new_energy, temperature):
    if new_energy < old_energy:
        return 1.0  # Always accept better solution
    else:
        # Accept worse solution with decreasing probability
        return math.exp(-(new_energy - old_energy) / temperature)


# Function: simulated_annealing

# Core algorithm that optimizes the puzzle arrangement by gradually
# exploring random swaps and controlling randomness via temperature.
def simulated_annealing(initial_puzzle, max_iterations=10000, 
                       initial_temp=100, cooling_rate=0.995):
    current = initial_puzzle.copy()
    current_energy = calculate_energy(current)
    
    best = current.copy()
    best_energy = current_energy
    
    temperature = initial_temp
    
    # For analysis and reporting
    history = {
        'energies': [current_energy],
        'temperatures': [temperature],
        'accepted': 0,
        'rejected': 0
    }
    
    print(f"Initial energy: {current_energy:.2f}")
    print(f"Starting simulated annealing...")
    
    for iteration in range(max_iterations):
        # Generate a neighbor configuration
        neighbor = get_neighbor(current)
        neighbor_energy = calculate_energy(neighbor)
        
        # Calculate acceptance probability
        ap = acceptance_probability(current_energy, neighbor_energy, temperature)
        
        # Decide whether to accept the new state
        if random.random() < ap:
            current = neighbor
            current_energy = neighbor_energy
            history['accepted'] += 1
            
            # Update best solution if improved
            if current_energy < best_energy:
                best = current.copy()
                best_energy = current_energy
        else:
            history['rejected'] += 1
        
        # Gradually decrease temperature
        temperature *= cooling_rate
        
        # Log progress periodically
        if iteration % 100 == 0:
            history['energies'].append(current_energy)
            history['temperatures'].append(temperature)
        
        # Print occasional progress updates
        if iteration % 1000 == 0:
            print(f"Iteration {iteration}: Energy={current_energy:.2f}, "
                  f"Best={best_energy:.2f}, Temp={temperature:.2f}")
        
        # Early exit if fully solved
        if best_energy == 0:
            print(f"\nPuzzle solved at iteration {iteration}!")
            break
    
    # Print summary statistics
    print(f"\nFinal energy: {best_energy:.2f}")
    print(f"Accepted moves: {history['accepted']}")
    print(f"Rejected moves: {history['rejected']}")
    total_moves = history['accepted'] + history['rejected']
    print(f"Acceptance rate: {history['accepted'] / total_moves:.2%}")
    
    return {
        'solution': best,
        'energy': best_energy,
        'history': history
    }


# Function: is_solved
# Simple check to verify if the puzzle is in its correct order.
def is_solved(puzzle):
    flat = puzzle.flatten()
    return all(flat[i] == i for i in range(len(flat)))



# Main Execution Block

# Loads the puzzle, runs the simulated annealing solver,
# and displays the result along with experiment variations.

if __name__ == "__main__":
    print("Jigsaw Puzzle Solver using Simulated Annealing\n")
    
    # Try to load a real puzzle from file, else use random test
    try:
        puzzle = load_octave_matrix('scrambled_lena.mat')
        print(f"Loaded puzzle from file")
    except:
        print("Creating test puzzle (8x8)")
        puzzle = create_test_puzzle(8, 8)
    
    print(f"Puzzle shape: {puzzle.shape}")
    print(f"Initial configuration:\n{puzzle}\n")
    
    # Run the main simulated annealing process
    result = simulated_annealing(
        puzzle,
        max_iterations=10000,
        initial_temp=100,
        cooling_rate=0.995
    )
    
    # Display the final result
    print(f"\n{'='*60}")
    print("SOLUTION")
    print(f"{'='*60}")
    print(result['solution'])
    
    # Interpret result
    if is_solved(result['solution']):
        print("\nPuzzle solved perfectly.")
    elif result['energy'] < 10:
        print(f"\nGood near-optimal solution found (energy={result['energy']:.2f})")
    else:
        print(f"\nPartial solution (energy={result['energy']:.2f})")
    
    # Experiment with different cooling rates
    print(f"\n\n{'='*60}")
    print("Testing different cooling rates")
    print(f"{'='*60}")
    
    cooling_rates = [0.99, 0.995, 0.999]
    for rate in cooling_rates:
        print(f"\nCooling rate: {rate}")
        result = simulated_annealing(
            puzzle,
            max_iterations=5000,
            initial_temp=100,
            cooling_rate=rate
        )
        print(f"Final energy: {result['energy']:.2f}")


"""# Jigsaw Puzzle Solver using Simulated Annealing
#
# Loaded puzzle from file
# Puzzle shape: (512, 512)
# Initial configuration:
# [[ 95 105  98 ... 203 180 153]
#  [ 95 105  98 ... 187 156 150]
#  [101 106 103 ... 158 148 173]
#  ...
#  [192 174 169 ... 134 134 137]
#  [167 164 185 ... 129 133 134]
#  [153 175 201 ... 130 131 128]]
#
# Initial energy: 630611.50
# Starting simulated annealing...
# Iteration 0: Energy=630611.50, Best=630611.50, Temp=99.50
# Iteration 1000: Energy=630832.50, Best=630611.50, Temp=0.66
# Iteration 2000: Energy=630824.50, Best=630611.50, Temp=0.00
# Iteration 3000: Energy=630811.50, Best=630611.50, Temp=0.00
# Iteration 4000: Energy=630795.50, Best=630611.50, Temp=0.00
# Iteration 5000: Energy=630774.50, Best=630611.50, Temp=0.00
# Iteration 6000: Energy=630750.50, Best=630611.50, Temp=0.00
# Iteration 7000: Energy=630734.50, Best=630611.50, Temp=0.00
# Iteration 8000: Energy=630717.50, Best=630611.50, Temp=0.00
# Iteration 9000: Energy=630709.50, Best=630611.50, Temp=0.00
#
# Final energy: 630611.50
# Accepted moves: 7198
# Rejected moves: 2802
# Acceptance rate: 71.98%
#
# ============================================================
# SOLUTION
# ============================================================
# [[ 95 105  98 ... 203 180 153]
#  [ 95 105  98 ... 187 156 150]
#  [101 106 103 ... 158 148 173]
#  ...
#  [192 174 169 ... 134 134 137]
#  [167 164 185 ... 129 133 134]
#  [153 175 201 ... 130 131 128]]
#
# ✗ Partial solution (energy=630611.50)
#
#
# ============================================================
# Testing different cooling rates
# ============================================================
#
# Cooling rate: 0.99
# Initial energy: 630611.50
# Starting simulated annealing...
# Iteration 0: Energy=630611.50, Best=630611.50, Temp=99.00
# Iteration 1000: Energy=630720.50, Best=630611.50, Temp=0.00
# Iteration 2000: Energy=630701.50, Best=630611.50, Temp=0.00
# Iteration 3000: Energy=630689.50, Best=630611.50, Temp=0.00
# Iteration 4000: Energy=630667.50, Best=630611.50, Temp=0.00
#
# Final energy: 630611.50
# Accepted moves: 3613
# Rejected moves: 1387
# Acceptance rate: 72.26%
# Final energy: 630611.50
#
# Cooling rate: 0.995
# Initial energy: 630611.50
# Starting simulated annealing...
# Iteration 0: Energy=630611.50, Best=630611.50, Temp=99.50
# Iteration 1000: Energy=630881.50, Best=630611.50, Temp=0.66
# Iteration 2000: Energy=630866.50, Best=630611.50, Temp=0.00
# Iteration 3000: Energy=630853.50, Best=630611.50, Temp=0.00
# Iteration 4000: Energy=630835.50, Best=630611.50, Temp=0.00
#
# Final energy: 630611.50
# Accepted moves: 3735
# Rejected moves: 1265
# Acceptance rate: 74.70%
# Final energy: 630611.50
#
# Cooling rate: 0.999
# Initial energy: 630611.50
# Starting simulated annealing...
# Iteration 0: Energy=630611.50, Best=630611.50, Temp=99.90
# Iteration 1000: Energy=630920.50, Best=630611.50, Temp=36.73
# Iteration 2000: Energy=631221.50, Best=630611.50, Temp=13.51
# Iteration 3000: Energy=631521.50, Best=630611.50, Temp=4.97
# Iteration 4000: Energy=631732.50, Best=630611.50, Temp=1.83
#
# Final energy: 630611.50
# Accepted moves: 4659
# Rejected moves: 341
# Acceptance rate: 93.18%
# Final energy: 630611.50
"""