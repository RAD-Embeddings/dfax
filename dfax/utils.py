import jax
from dfa import DFA
from dfax import DFAx
import networkx as nx
import jax.numpy as jnp
import matplotlib.pyplot as plt


def dfa2dfax(dfa: DFA) -> DFAx:
    states = dfa.states()
    inputs = dfa.inputs
    start = dfa.start
    transitions = jnp.array([[dfa._transition(s, a) for a in inputs] for s in states])
    labels = jnp.array([dfa._label(s) for s in states])
    tmp = DFAx(
        start=start,
        transitions=transitions,
        labels=labels
    )
    return tmp


def dfax2dfa(dfax: DFAx) -> DFA:
    inputs = set(range(dfax.transitions.shape[1]))

    def transition(s, a):
        return int(dfax.transitions[s, a])

    def label(s):
        return bool(dfax.labels[s])

    return DFA(
        start=int(dfax.start),
        inputs=inputs,
        transition=transition,
        label=label,
    )


@jax.jit
def batch2graph(batch):
    if batch["node_features"].ndim == 2 and batch["edge_features"].ndim == 2 and batch["edge_index"].ndim == 2 and batch["current_state"].ndim == 1:
        return batch

    batch_size, n_nodes, _ = batch["node_features"].shape
    node_features = jnp.concatenate(batch["node_features"])
    edge_features = jnp.concatenate(batch["edge_features"])
    offset = (jnp.arange(batch_size, dtype=jnp.int32) * n_nodes)
    edge_index = jnp.concatenate(batch["edge_index"] + offset[:, None, None], axis=1)
    current_state = (batch["current_state"].reshape(batch_size, -1) + offset[:, None]).flatten()
    n_states = jnp.concatenate(batch["n_states"])

    graph = {
        "node_features": node_features,
        "edge_features": edge_features,
        "edge_index": edge_index,
        "current_state": current_state,
        "n_states": n_states
    }

    return graph

@jax.jit
def list2batch(graphs):
        node_features_batch = jnp.stack([graph["node_features"] for graph in graphs], axis=0)
        node_features_batch = node_features_batch if node_features_batch.ndim == 3 else jnp.concatenate(node_features_batch, axis=0)

        edge_features_batch = jnp.stack([graph["edge_features"] for graph in graphs], axis=0)
        edge_features_batch = edge_features_batch if edge_features_batch.ndim == 3 else jnp.concatenate(edge_features_batch, axis=0)

        edge_index_batch = jnp.stack([graph["edge_index"] for graph in graphs], axis=0)
        edge_index_batch = edge_index_batch if edge_index_batch.ndim == 3 else jnp.concatenate(edge_index_batch, axis=0)

        current_state_batch = jnp.stack([graph["current_state"] for graph in graphs], axis=0)
        current_state_batch = current_state_batch if current_state_batch.ndim == 2 else jnp.concatenate(current_state_batch, axis=0)

        n_states_batch = jnp.stack(jnp.array([graph["n_states"] for graph in graphs]), axis=0)
        n_states_batch = n_states_batch if n_states_batch.ndim == 2 else jnp.concatenate(n_states_batch, axis=0)

        batch = {
            "node_features": node_features_batch,
            "edge_features": edge_features_batch,
            "edge_index": edge_index_batch,
            "current_state": current_state_batch,
            "n_states": n_states_batch,
        }

        return batch


def visualize(dfax):
    n_states, n_tokens = dfax.transitions.shape

    G = nx.DiGraph()
    for s in range(n_states):
        if dfax.is_reach[s]:
            G.add_node(s, label=str(s))

    edges = {}
    for s in range(n_states):
        s = int(s)
        for a in range(n_tokens):
            a = int(a)
            t = int(dfax.transitions[s, a])
            if s != t:
                if (s, t) not in edges:
                    edges[(s, t)] = f"{a}"
                else:
                    edges[(s, t)] += f" | {a}"

    for (s, t) in edges:
        G.add_edge(s, t, label=edges[(s, t)])

    pos = nx.shell_layout(G)

    accept_nodes = [s for s in G.nodes() if dfax.labels[s]]
    reject_nodes = [s for s in G.nodes() if not dfax.labels[s] and jnp.all(dfax.transitions[s] == s)]
    undecd_nodes = [s for s in G.nodes() if not dfax.labels[s]]

    nx.draw_networkx_nodes(G, pos, nodelist=undecd_nodes, node_size=1200,
                           node_color="white", edgecolors="black", linewidths=2)
    nx.draw_networkx_nodes(G, pos, nodelist=accept_nodes, node_size=1200,
                           node_color="green", edgecolors="black", linewidths=2)
    nx.draw_networkx_nodes(G, pos, nodelist=reject_nodes, node_size=1200,
                           node_color="red", edgecolors="black", linewidths=2)
    nx.draw_networkx_nodes(G, pos, nodelist=[int(dfax.start)], node_size=1200,
                           node_color="blue", edgecolors="black", linewidths=2)

    nx.draw_networkx_labels(G, pos, font_size=20, font_weight="bold")
    # draw edges
    # nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=20, node_size=1200)
    for (u, v) in G.edges():
        # if reverse edge exists, curve the edge
        if G.has_edge(v, u):
            rad = 0.25  # curve
        else:
            rad = 0.0   # straight
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], arrows=True, arrowsize=20,
                               connectionstyle=f"arc3,rad={rad}", node_size=1200)
    # draw edge labels
    edge_labels = nx.get_edge_attributes(G, "label")
    done = {(s, t): False for (s, t) in edge_labels}
    for (s, t) in edge_labels:
        if not done[(s, t)]:
            if (t, s) in edge_labels:
                nx.draw_networkx_edge_labels(G, pos, edge_labels={(s, t): edge_labels[(s, t)]}, font_size=16, verticalalignment="top", horizontalalignment="left")
                done[(s, t)] = True
                nx.draw_networkx_edge_labels(G, pos, edge_labels={(t, s): edge_labels[(t, s)]}, font_size=16, verticalalignment="bottom", horizontalalignment="right")
                done[(t, s)] = True
            else:
                nx.draw_networkx_edge_labels(G, pos, edge_labels={(s, t): edge_labels[(s, t)]}, font_size=16)
                done[(s, t)] = True

    plt.axis("off")
    plt.show()

