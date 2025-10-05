#  Rabbit Leap Puzzle - BFS and DFS Implementation
# Imagine a line of rabbits! The East ones (E) want to swap
# places with the West ones (W). They can move or jump over
# each other following simple rules. Let’s help them out!

def get_next_states(current):
    """Find all the possible moves we can make from this arrangement."""
    next_states = []
    empty_index = current.index('_')  # find where the space is (the empty hole)
    
    # Try moving rabbits that are on the LEFT side of the empty spot
    if empty_index - 1 >= 0:
        rabbit = current[empty_index - 1]
        if rabbit == 'E':  # East rabbits can only move to the right
            new_state = current.copy()
            new_state[empty_index], new_state[empty_index - 1] = rabbit, '_'
            next_states.append(new_state)
    
    # Jump over one rabbit (two steps move)
    if empty_index - 2 >= 0:
        rabbit = current[empty_index - 2]
        if rabbit == 'E':  # East rabbit jumps right over one rabbit
            new_state = current.copy()
            new_state[empty_index], new_state[empty_index - 2] = rabbit, '_'
            next_states.append(new_state)
    
    # Now check rabbits on the RIGHT side of the empty space
    if empty_index + 1 < len(current):
        rabbit = current[empty_index + 1]
        if rabbit == 'W':  # West rabbits move left
            new_state = current.copy()
            new_state[empty_index], new_state[empty_index + 1] = rabbit, '_'
            next_states.append(new_state)
    
    # West rabbit jumps over one
    if empty_index + 2 < len(current):
        rabbit = current[empty_index + 2]
        if rabbit == 'W':
            new_state = current.copy()
            new_state[empty_index], new_state[empty_index + 2] = rabbit, '_'
            next_states.append(new_state)
    
    return next_states


def state_to_string(state):
    """Turn a list of rabbits into a simple string (for easy comparison)."""
    return ''.join(state)


def bfs_solve(start, goal):
    """Use Breadth-First Search — explore layer by layer to find the shortest way."""
    from collections import deque
    import time
    
    start_time = time.time()
    
    queue = deque([(start, [start])])  # each item keeps (state, path)
    visited = {state_to_string(start)}
    
    nodes_visited = 0
    max_frontier_size = 1
    
    while queue:
        max_frontier_size = max(max_frontier_size, len(queue))
        current, path = queue.popleft()
        nodes_visited += 1
        
        # If we’ve reached the goal, stop and celebrate 🎉
        if current == goal:
            end_time = time.time()
            return {
                'success': True,
                'path': path,
                'nodes': nodes_visited,
                'max_frontier': max_frontier_size,
                'time': (end_time - start_time) * 1000
            }
        
        # Otherwise, explore next possible moves
        for nxt in get_next_states(current):
            state_str = state_to_string(nxt)
            if state_str not in visited:
                visited.add(state_str)
                queue.append((nxt, path + [nxt]))
    
    end_time = time.time()
    return {'success': False, 'time': (end_time - start_time) * 1000}


def dfs_solve(start, goal):
    """Use Depth-First Search — go deep first, then backtrack if needed."""
    import time
    
    start_time = time.time()
    stack = [(start, [start])]
    visited = {state_to_string(start)}
    
    nodes_visited = 0
    max_stack_depth = 1
    
    while stack:
        max_stack_depth = max(max_stack_depth, len(stack))
        current, path = stack.pop()
        nodes_visited += 1
        
        # Found the final arrangement!
        if current == goal:
            end_time = time.time()
            return {
                'success': True,
                'path': path,
                'nodes': nodes_visited,
                'max_frontier': max_stack_depth,
                'time': (end_time - start_time) * 1000
            }
        
        # Explore deeper into next possible configurations
        for nxt in get_next_states(current):
            state_str = state_to_string(nxt)
            if state_str not in visited:
                visited.add(state_str)
                stack.append((nxt, path + [nxt]))
    
    end_time = time.time()
    return {'success': False, 'time': (end_time - start_time) * 1000}


def print_solution(result, algorithm):
    """Print the results in a nice and clear format."""
    print(f"\n{'='*50}")
    print(f"{algorithm} Results")
    print(f"{'='*50}")
    
    if result['success']:
        print("✅ Yay! We found a way!")
        print(f"Steps needed: {len(result['path']) - 1}")
        print(f"Nodes explored: {result['nodes']}")
        print(f"Largest frontier size: {result['max_frontier']}")
        print(f"Time taken: {result['time']:.2f} ms\n")
        
        print("👉 Here’s how the states changed step by step:")
        for i, state in enumerate(result['path']):
            print(f"Step {i}: {state}")
    else:
        print("❌ Couldn’t reach the goal.")
        print(f"Time taken: {result['time']:.2f} ms")


# MAIN EXECUTION SECTION
if __name__ == "__main__":
    # Our puzzle starts with East rabbits on the left, West on the right.
    start_state = ['E', 'E', 'E', '_', 'W', 'W', 'W']
    goal_state = ['W', 'W', 'W', '_', 'E', 'E', 'E']
    
    print("🐇 Rabbit Leap Puzzle Solver 🧠")
    print(f"Start: {start_state}")
    print(f"Goal:  {goal_state}")
    
    # First, we’ll try BFS — the safest way to find the shortest route
    bfs_result = bfs_solve(start_state, goal_state)
    print_solution(bfs_result, "BFS")
    
    # Next, we’ll try DFS — dives in fast but not always efficient
    dfs_result = dfs_solve(start_state, goal_state)
    print_solution(dfs_result, "DFS")
    
    # Compare both strategies to see how they performed
    if bfs_result['success'] and dfs_result['success']:
        print(f"\n{'='*50}")
        print("🔍 Comparison Summary")
        print(f"{'='*50}")
        print(f"BFS path length: {len(bfs_result['path']) - 1} (Optimal)")
        print(f"DFS path length: {len(dfs_result['path']) - 1}")
        print("🧩 BFS guarantees the shortest solution.")
        print("⚡ DFS may reach the goal quicker, but not always with the fewest moves.")


"""Rabbit Leap Problem Solver
Initial: ['E', 'E', 'E', '_', 'W', 'W', 'W']
Goal: ['W', 'W', 'W', '_', 'E', 'E', 'E']

==================================================
BFS Results
==================================================
Solution found!
Steps: 15
Nodes explored: 72
Max frontier size: 8
Time: 0.11 ms

Solution path:
Step 0: ['E', 'E', 'E', '_', 'W', 'W', 'W']
Step 1: ['E', 'E', '_', 'E', 'W', 'W', 'W']
Step 2: ['E', 'E', 'W', 'E', '_', 'W', 'W']
Step 3: ['E', 'E', 'W', 'E', 'W', '_', 'W']
Step 4: ['E', 'E', 'W', '_', 'W', 'E', 'W']
Step 5: ['E', '_', 'W', 'E', 'W', 'E', 'W']
Step 6: ['_', 'E', 'W', 'E', 'W', 'E', 'W']
Step 7: ['W', 'E', '_', 'E', 'W', 'E', 'W']
Step 8: ['W', 'E', 'W', 'E', '_', 'E', 'W']
Step 9: ['W', 'E', 'W', 'E', 'W', 'E', '_']
Step 10: ['W', 'E', 'W', 'E', 'W', '_', 'E']
Step 11: ['W', 'E', 'W', '_', 'W', 'E', 'E']
Step 12: ['W', '_', 'W', 'E', 'W', 'E', 'E']
Step 13: ['W', 'W', '_', 'E', 'W', 'E', 'E']
Step 14: ['W', 'W', 'W', 'E', '_', 'E', 'E']
Step 15: ['W', 'W', 'W', '_', 'E', 'E', 'E']

==================================================
DFS Results
==================================================
Solution found!
Steps: 15
Nodes explored: 36
Max frontier size: 7
Time: 0.05 ms

Solution path:
Step 0: ['E', 'E', 'E', '_', 'W', 'W', 'W']
Step 1: ['E', 'E', 'E', 'W', '_', 'W', 'W']
Step 2: ['E', 'E', '_', 'W', 'E', 'W', 'W']
Step 3: ['E', '_', 'E', 'W', 'E', 'W', 'W']
Step 4: ['E', 'W', 'E', '_', 'E', 'W', 'W']
Step 5: ['E', 'W', 'E', 'W', 'E', '_', 'W']
Step 6: ['E', 'W', 'E', 'W', 'E', 'W', '_']
Step 7: ['E', 'W', 'E', 'W', '_', 'W', 'E']
Step 8: ['E', 'W', '_', 'W', 'E', 'W', 'E']
Step 9: ['_', 'W', 'E', 'W', 'E', 'W', 'E']
Step 10: ['W', '_', 'E', 'W', 'E', 'W', 'E']
Step 11: ['W', 'W', 'E', '_', 'E', 'W', 'E']
Step 12: ['W', 'W', 'E', 'W', 'E', '_', 'E']
Step 13: ['W', 'W', 'E', 'W', '_', 'E', 'E']
Step 14: ['W', 'W', '_', 'W', 'E', 'E', 'E']
Step 15: ['W', 'W', 'W', '_', 'E', 'E', 'E']

==================================================
Comparison
==================================================
BFS found optimal solution: 15 steps
DFS solution length: 15 steps
BFS is optimal: Always finds shortest path
DFS may not be optimal: Found solution but may not be shortest"""