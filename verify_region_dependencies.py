"""Whole-visit dependency DAG for rowwise speculative verification.

Consumes the native traversal trace (see tests/inkling/test_native_model_schedule.py).
Nodes are (token, visit); the final visit includes final depth and head.
Weights are unit costs: the resulting critical path is a structural bound,
not an estimate of device throughput.
"""
from collections import defaultdict


def dependencies(trace, tokens, *, accepted_only=False):
    """Build edges for same-row data and cross-row cache hazards.

    Cache resources distinguish convolution from KV even when their slot
    numbers coincide. A noncommitting visit reads the last-pass KV, so its
    read must precede the same-token commit and follow the previous commit.
    """
    graph = {}
    last_writer = {}
    readers = defaultdict(set)
    final = trace[-1][1]
    for token in range(tokens):
        def activation(hidden):
            return (token, hidden - 1)

        for event in trace:
            kind, visit = event[:2]
            node = (token, visit)
            if kind == "layer":
                _, _, _, conv, kv, commit, blocks, hidden, messages, _ = event
                sources = [*blocks, hidden]
                if messages is not None:
                    _, previous_blocks, previous_hidden = messages
                    sources.extend((*previous_blocks, previous_hidden))
                accesses = [(("conv", conv), True), (("kv", kv), commit)]
            else:
                _, _, blocks, hidden = event
                sources = [*blocks, hidden]
                accesses = []
            edges = {activation(source) for source in sources if source}
            if accepted_only and token:
                edges.add((token - 1, final))
            for resource, write in accesses:
                if resource in last_writer:
                    edges.add(last_writer[resource])
                if write:
                    edges.update(readers[resource])
                    readers[resource].clear()
                    last_writer[resource] = node
                else:
                    readers[resource].add(node)
            graph[node] = edges
    return graph


def earliest_levels(graph):
    """Level of each node under unlimited independent execution resources."""
    levels = {}
    for node, parents in graph.items():
        if not parents <= levels.keys():
            raise ValueError(f"non-topological dependency at {node}")
        levels[node] = 1 + max((levels[parent] for parent in parents), default=0)
    return levels


def ready_before(graph, boundary, token):
    """Visits of token that do not transitively depend on boundary."""
    blocked = set()
    for node, parents in graph.items():
        if node == boundary or parents & blocked:
            blocked.add(node)
    return [visit for row, visit in graph if row == token and (row, visit) not in blocked]
