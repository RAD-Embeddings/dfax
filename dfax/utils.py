from dfa import DFA
from dfax import DFAx
import jax.numpy as jnp

def dfa2dfax(dfa: DFA) -> DFAx:
    states = dfa.states()
    inputs = dfa.inputs
    start = dfa.start
    transitions = jnp.array([[dfa._transition(s, a) for a in inputs] for s in states])
    labels = jnp.array([dfa._label(s) for s in states])
    return DFAx(
        start=start,
        transitions=transitions,
        labels=labels
    )

def dfax2dfa(dfax: DFAx) -> DFA:
    num_states = dfax.transitions.shape[0]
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
    ).minimize()

