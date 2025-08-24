import jax
from dfa import DFA
from dfax import DFAx
import jax.numpy as jnp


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
def batch2graph(
    batch
):
    if batch["node_features"].ndim == 2 and batch["edge_index"].ndim == 2 and batch["current_state"].ndim == 1:
        return batch

    batch_size, n_nodes, _ = batch["node_features"].shape
    node_features = jnp.concatenate(batch["node_features"])
    offset = (jnp.arange(batch_size, dtype=jnp.int32) * n_nodes)
    edge_index = jnp.concatenate(batch["edge_index"] + offset[:, None, None], axis=1)
    current_state = (batch["current_state"].reshape(batch_size, -1) + offset[:, None]).flatten()
    n_states = jnp.concatenate(batch["n_states"])
    graph = {
        "node_features": node_features,
        "edge_index": edge_index,
        "current_state": current_state,
        "n_states": n_states
    }
    return graph

# @jax.jit
# def batch2graph(
#     batch
# ):
#     if batch["node_features"].ndim == 2 and batch["edge_features"].ndim == 2 and batch["edge_index"].ndim == 2 and batch["current_state"].ndim == 1:
#         return batch

#     batch_size, n_nodes, _ = batch["node_features"].shape
#     node_features = jnp.concatenate(batch["node_features"])
#     edge_features = jnp.concatenate(batch["edge_features"])
#     offset = (jnp.arange(batch_size, dtype=jnp.int32) * n_nodes)
#     edge_index = jnp.concatenate(batch["edge_index"] + offset[:, None, None], axis=1)
#     current_state = (batch["current_state"].reshape(batch_size, -1) + offset[:, None]).flatten()
#     n_states = jnp.concatenate(batch["n_states"])
#     graph = {
#         "node_features": node_features,
#         "edge_features": edge_features,
#         "edge_index": edge_index,
#         "current_state": current_state,
#         "n_states": n_states
#     }
#     return graph

