8 Puzzle project

Solving the classic 8-Puzzle using AI search algorithms like BFS, DFS, and A*.
Includes heuristic-based approaches and performance analysis of each algorithm.

Requirements

Users will need to be able to run python on their machine.

- Python Interpreter
- Numpy library

Usage

To run the program, navigate to the directory containing the source files through the terminal.

If you would like to manually enter commands, run:

python EightPuzzle.py

If you would like to input a text file containing multiple commands, run:

python EightPuzzle.py <text file>

The text file should only contain one command per line. To add comments, start lines with "#" or "//".

Commands

- setState (puzzle state)

    - Should contain 9 integers separated by a space and contain only one zero
- printState

    - If state has not been set, "Puzzle is empty" will be printed
- move (direction)

    - Possible directions: left, right, up, down
- scrambleState <n>

    - Puzzle will be scrambled by making n random moves
- solve <algorithm>

    - Puzzle will be solved using either DFS, BFS or A*
    - Replace <algorithm> with the desired algorithm
    - For the A* algorithm you must include either h1 or h2
- heuristic <function>

    - Returns number calculated using heuristic function
    - The h1 argument returns the number of misplaced tiles
    - The h2 argument returns the manhattan distance, the total distance from the goal state

- exit

    - Terminates program
