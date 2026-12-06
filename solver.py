"""Greedy reconstruction: plain loops, no beam search or annealing."""
import numpy as np


def total_cost(layout, grid, right, down):
    cost = 0.0
    for position, state in enumerate(layout):
        if position % grid < grid-1:
            cost += right[state, layout[position+1]]
        if position // grid < grid-1:
            cost += down[state, layout[position+grid]]
    return float(cost)


def solve(states, grid, right, down):
    """Try every state as the first piece; retain the cheapest greedy solution.

    Input is only observed states and costs. Original positions are unavailable.
    Returns the winning layout, its cost and its growing placement sequence.
    """
    if grid < 2 or len({s["piece"] for s in states}) != grid*grid:
        raise ValueError("Piece count must match the grid.")
    best_layout = None
    best_cost = float("inf")

    for first in range(len(states)):
        layout = [first]
        used = {states[first]["piece"]}

        for position in range(1, grid*grid):
            cheapest_state = None
            cheapest_cost = float("inf")
            for candidate in range(len(states)):
                if states[candidate]["piece"] in used:
                    continue
                cost = 0.0
                if position % grid != 0:
                    cost += right[layout[position-1], candidate]
                if position >= grid:
                    cost += down[layout[position-grid], candidate]
                if cost < cheapest_cost:
                    cheapest_state = candidate
                    cheapest_cost = cost

            if cheapest_state is None:
                raise ValueError("No valid next piece. Check the cost matrices.")
            layout.append(cheapest_state)
            used.add(states[cheapest_state]["piece"])

        cost = total_cost(layout, grid, right, down)
        if cost < best_cost:
            best_layout = layout.copy()
            best_cost = cost

    # Useful for showing each placement in the demonstration.
    steps = [best_layout[:i] for i in range(1, len(best_layout)+1)]
    return best_layout, best_cost, steps
