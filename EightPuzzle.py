import heapq
import math
import sys
from collections import deque
from enum import Enum
import numpy as np
import random


class Directions(Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


class Commands(Enum):
    SET = "setState"
    PRINT = "printState"
    MOVE = "move"
    SCRAMBLE = "scrambleState"
    SOLVE = "solve"
    HEURISTIC = "heuristic"
    EXIT = "exit"


class PuzzleState:
    def __init__(self, state):
        self.state = state.copy()
        self._update_blank()

    def _update_blank(self):
        blank_indices = np.where(self.state == 0)
        if len(blank_indices[0]) > 0:
            self.blank = (blank_indices[0][0], blank_indices[1][0])
        else:
            self.blank = None

    def set_state(self, state):
        if state.count('0') != 1:
            print("Error: invalid state")
            return False

        for i in range(len(state)):
            self.state[i // 3, i % 3] = int(state[i])

        self._update_blank()
        return True

    def print_state(self):
        if self.state[0, 0] == -1:
            print("Puzzle is empty")
        else:
            for row in self.state:
                print(' '.join(map(str, row)).replace("0", " "))
            print("------------")

    def is_valid_move(self, direction):
        if self.blank is None:
            return False

        (row, col) = self.blank

        if direction == Directions.LEFT.value and col == 0:
            return False
        elif direction == Directions.RIGHT.value and col == 2:
            return False
        elif direction == Directions.UP.value and row == 0:
            return False
        elif direction == Directions.DOWN.value and row == 2:
            return False

        return True

    def move(self, direction):
        if not self.is_valid_move(direction):
            print("Error: invalid move")
            return False

        (row, col) = self.blank
        if direction == Directions.LEFT.value:
            # Swap blank tile with tile to the left
            self.state[row, col - 1], self.state[row, col] = self.state[row, col], self.state[row, col - 1]
            self.blank = (row, col - 1)
        elif direction == Directions.RIGHT.value:
            # Swap blank tile with tile to the right
            self.state[row, col + 1], self.state[row, col] = self.state[row, col], self.state[row, col + 1]
            self.blank = (row, col + 1)
        elif direction == Directions.UP.value:
            # Swap blank tile with tile above
            self.state[row - 1, col], self.state[row, col] = self.state[row, col], self.state[row - 1, col]
            self.blank = (row - 1, col)
        elif direction == Directions.DOWN.value:
            # Swap blank tile with tile below
            self.state[row + 1, col], self.state[row, col] = self.state[row, col], self.state[row + 1, col]
            self.blank = (row + 1, col)
        else:
            print(f"Error: invalid direction: {direction}")
            return False

        return True

    def is_empty(self):
        return self.state[0, 0] == -1

    def copy(self):
        return PuzzleState(self.state)

    def is_goal_state(self):
        goal = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 0]])
        return np.array_equal(self.state, goal)

    # calls correct heuristic function
    def heuristic(self,type):
        if type == "h1":
            return self.h1_est()
            #print(f"There are {estimate} misplaced tiles. Estimated moves: {estimate}")
        elif type == "h2":
            return self.h2_est()
            #print(f"Tiles are {estimate} tiles away from the goal. Estimated moves: {estimate}")
        else:
            print(f"Error: invalid heuristic function:{type}")

    # counts number of misplaced tiles
    def h1_est(self):
        tiles = 0
        if self.is_goal_state():
            return tiles
        else:
            board = self.state.copy()
            rows, cols = len(board), len(board[0])  # Get dimensions of board

            for i in range(rows):
                for j in range(cols):
                    if board[i, j] != 0:  # Skip empty tile

                        # Calculate target position
                        target_val = board[i, j] - 1  # Convert to 0-indexed
                        target_i, target_j = divmod(target_val, cols)

                        # Check if tile is NOT in correct position
                        if i != target_i or j != target_j:
                            tiles += 1
            return tiles

    # manhattan distance
    def h2_est(self):
        distance = 0
        if self.is_goal_state():
            return distance
        else:
            board = self.state.copy()
            rows, cols = len(board), len(board[0])  # Get dimensions of board

            for i in range(rows):
                for j in range(cols):
                    if board[i,j] != 0:  # Skip empty tile
                        # Calculate target position
                        target_val = board[i,j] - 1  # Convert to 0-indexed
                        target_i, target_j = divmod(target_val, cols)

                        # Manhattan distance
                        distance += abs(i - target_i) + abs(j - target_j)

            return distance

    def get_successors(self):
        successors = []
        for direction in [Directions.LEFT.value, Directions.RIGHT.value,
                          Directions.UP.value, Directions.DOWN.value]:
            if self.is_valid_move(direction):
                new_state = self.copy()
                new_state.move(direction)
                successors.append((new_state, direction))
        return successors

    def to_tuple(self):
        return tuple(self.state.flatten())

    def __eq__(self, other):
        if not isinstance(other, PuzzleState):
            return False
        return np.array_equal(self.state, other.state)

    def __hash__(self):
        return hash(self.to_tuple())


class SearchNode:
    def __init__(self, state, path=None, depth=0, parent=None):
        self.state = state
        self.path = path if path is not None else []
        self.depth = depth
        self.parent = parent

    def get_solution_path(self):
        return self.path.copy()

class SearchResult:
    def __init__(self, success=False, nodes_created=0, depth=0, solution_path=None, error_message=None):
        self.success = success
        self.nodes_created = nodes_created
        self.depth = depth
        self.solution_path = solution_path if solution_path is not None else []
        self.error_message = error_message

    def print_result(self):
        if not self.success:
            if self.error_message:
                print(self.error_message)
            else:
                print("No solution found")
            return

        print(f"Nodes created during search: {self.nodes_created}")
        print(f"Solution length: {len(self.solution_path)}")
        print(f"Effective Branching Factor: {self.branch_factor(self.nodes_created,self.depth):.2f}")
        print("Move sequence:")
        for move in self.solution_path:
            print(f"move {move}")

    def branch_factor(self,nodes_created,depth,b=1.5,max_iter=100):
        print(depth)
        for i in range(max_iter):
            func_val = SearchResult.func(b,depth,nodes_created)
            deriv_val = SearchResult.deriv(b,depth,nodes_created)

            if abs(deriv_val) < 1e-10:
                break

            step = func_val/deriv_val
            b_new = b - step

            if b_new < 0:
                b_new = b / 2

            if abs(step) < 1e-6:
                return b_new

            b=b_new

        return b

    @staticmethod
    def func(b, d, nodes):
        return math.pow(b, d + 1) - ((nodes + 1)*b) + nodes
    @staticmethod
    def deriv(b, d, nodes):
        return ((d + 1) * math.pow(b, d)) - (nodes + 1)



class Puzzle:

    def __init__(self):
        self.current_state = PuzzleState(np.full((3, 3), -1, dtype=int))
        random.seed(67)  # Set seed for consistent scrambling

    def cmd(self, command_str):
        command_args = command_str.split()
        if not command_args:
            return

        command = command_args[0]

        if command == Commands.SET.value and len(command_args) == 10:
            self.current_state.set_state(command_args[1:])
        elif command == Commands.PRINT.value:
            self.current_state.print_state()
        elif command == Commands.MOVE.value and len(command_args) == 2:
            self.current_state.move(command_args[1])
        elif command == Commands.SCRAMBLE.value and len(command_args) == 2:
            self.scramble_state(int(command_args[1]))
        elif command == Commands.SOLVE.value:
            self.solve(command_args[1:])
        elif command == Commands.HEURISTIC.value and len(command_args) == 2:
            print(self.current_state.heuristic(command_args[1]))
        elif command == Commands.EXIT.value:
            print("Exiting...")
            sys.exit()
        else:
            print(f"Error: invalid command: {' '.join(command_args)}")

    def cmdfile(self, file_name):
        try:
            with open(file_name, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith(("#", "//")):
                        self.cmd(line)
        except FileNotFoundError:
            print(f"Error: File '{file_name}' not found")
        except Exception as e:
            print(f"Error reading file: {e}")

    def scramble_state(self, num_moves):
        print(f"Making {num_moves} random moves...")

        for i in range(num_moves):
            # Choose a random direction
            direction = random.choice(list(Directions)).value
            self.cmd(f"move {direction}")

    def run_puzzle(self):
        while True:
            try:
                user_input = input("Enter a command: ")
                self.cmd(user_input)
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except EOFError:
                print("\nExiting...")
                break

    def solve(self, args):
        if not args:
            print("Error: solve command requires DFS or BFS")
            return

        algorithm = args[0].upper()
        maxnodes = 1000
        depthlimit = 31
        result = ""
        # Parse optional arguments
        for arg in args[1:]:
            if arg.startswith("maxnodes="):
                try:
                    maxnodes = int(arg.split("=")[1])
                except ValueError:
                    print("Error: invalid maxnodes value")
                    return
            elif arg.startswith("depthlimit="):
                try:
                    depthlimit = int(arg.split("=")[1])
                except ValueError:
                    print("Error: invalid depthlimit value")
                    return

        if algorithm == "DFS":
            result = self.solve_dfs(maxnodes, depthlimit)
        elif algorithm == "BFS":
            result = self.solve_bfs(maxnodes)
        elif algorithm == "A*":
            result = self.a_star(arg, maxnodes)
            #print(self.a_star(arg, maxnodes))
        else:
            print(f"Error: invalid algorithm {algorithm}")
            return

        result.print_result()

    def solve_dfs(self, maxnodes=1000, depthlimit=31):
            if self.current_state.is_empty():
                return SearchResult(success=False, error_message="Error: puzzle state is empty")

            if self.current_state.is_goal_state():
                return SearchResult(success=True, nodes_created=1, solution_path=[])

            # Stack contains SearchNode objects
            initial_state = self.current_state.copy()
            visited = set()
            visited.add(initial_state.to_tuple())
            initial_node = SearchNode(initial_state, [], depth=0)
            stack = [initial_node]
            nodes_created = 1
            opposites = {"left": "right", "right": "left", "up": "down", "down": "up"}
            max_depth = depthlimit

            while stack:
                current_node = stack.pop()

                # Get successors in order: left, right, up, down
                for next_state, move in current_node.state.get_successors():
                    new_depth = current_node.depth + 1

                    if new_depth > max_depth:
                        continue

                    if current_node.path:
                        last_move = current_node.path[-1]
                        if move == opposites.get(last_move):
                            continue

                    state_tuple = next_state.to_tuple()
                    if state_tuple in visited:
                        continue

                    visited.add(state_tuple)
                    nodes_created += 1

                    # Check maxnodes limit
                    if nodes_created > maxnodes:
                        return SearchResult(success=False, nodes_created=nodes_created,depth=new_depth,
                                            error_message=f"Error: maxnodes limit ({maxnodes}) reached")

                    # Check if goal state
                    if next_state.is_goal_state():
                        solution_path = current_node.path + [move]
                        return SearchResult(success=True, nodes_created=nodes_created, depth=new_depth,
                                            solution_path=solution_path)

                    new_node = SearchNode(
                        next_state,
                        current_node.path + [move],
                        depth=new_depth,
                    )
                    stack.append(new_node)

            return SearchResult(success=False, nodes_created=nodes_created,depth=new_depth)

    def solve_bfs(self, maxnodes=1000):
        if self.current_state.is_empty():
            return SearchResult(success=False, error_message="Error: puzzle state is empty")

        if self.current_state.is_goal_state():
            return SearchResult(success=True, nodes_created=1, solution_path=[])

        # Queue contains SearchNode objects
        initial_node = SearchNode(self.current_state.copy(), [])
        queue = deque([initial_node])
        visited = {self.current_state.to_tuple()}
        nodes_created = 1
        # for effective branching factor
        max_depth = initial_node.depth

        while queue:
            current_node = queue.popleft()

            # Get successors in order: left, right, up, down
            for next_state, move in current_node.state.get_successors():
                nodes_created += 1

                # Check maxnodes limit
                if nodes_created > maxnodes:
                    return SearchResult(success=False, nodes_created=nodes_created,
                                        error_message=f"Error: maxnodes limit ({maxnodes}) reached")

                # Check if goal state
                if next_state.is_goal_state():
                    solution_path = current_node.path + [move]
                    return SearchResult(success=True, nodes_created=nodes_created,depth=max_depth,
                                        solution_path=solution_path,)

                # Add to queue if not visited
                state_tuple = next_state.to_tuple()
                if state_tuple not in visited:
                    visited.add(state_tuple)
                    new_node = SearchNode(next_state, current_node.path + [move],depth=current_node.depth+1)
                    if new_node.depth > max_depth:
                        max_depth = new_node.depth
                    queue.append(new_node)

        return SearchResult(success=False, nodes_created=nodes_created)

    def a_star(self, heuristic, maxnodes=1000):
        if self.current_state.is_empty():
            return SearchResult(success=False, error_message="Error: puzzle state is empty")

        if self.current_state.is_goal_state():
            return SearchResult(success=True, nodes_created=1, solution_path=[])

        #print(self.current_state.heuristic(heuristic))
        #priority queue with nodes to explore; open list
        open_list = []
        #nodes that have already been explored; closed list
        closed_list = set()
        nodes_created = 1
        # add initial search node
        heapq.heappush(open_list,(self.current_state.heuristic(heuristic),nodes_created,SearchNode(self.current_state.copy(), [])))
        max_depth = 0

        while open_list:
            cost,_,current_node = heapq.heappop(open_list)
            # smallest priority is goal state
            if current_node.state.is_goal_state():
                return SearchResult(success=True, nodes_created=nodes_created, depth=max_depth,solution_path=current_node.path)
            # add current node to closed
            closed_list.add(current_node.state)
            # Check each possible move from current
            for next_state, move in current_node.state.get_successors():
                # max nodes reached
                if nodes_created > maxnodes:
                    return SearchResult(success=False, nodes_created=nodes_created, error_message=f"Error: maxnodes limit ({maxnodes}) reached")

                new_depth = current_node.depth + 1
                # generate priority value
                new_cost = new_depth + next_state.heuristic(heuristic)
                if next_state not in closed_list or new_cost < cost:
                    nodes_created = nodes_created + 1
                    new_node = SearchNode(next_state, current_node.path + [move],depth=new_depth)
                    if new_depth > max_depth:
                        max_depth = new_depth
                    #add new node to open list
                    heapq.heappush(open_list,(new_cost,nodes_created,new_node))
        return SearchResult(success=False, nodes_created=nodes_created)

if __name__ == "__main__":
    puzzle = Puzzle()
    n = len(sys.argv)
    # if no parameters, run user text input
    if n == 1:
        puzzle.run_puzzle()
    # if one extra parameter, run cmdfile()
    elif n == 2:
        puzzle.cmdfile(sys.argv[1])
    # invalid number of arguments
    else:
        print("Error: invalid arguments")
        sys.exit()