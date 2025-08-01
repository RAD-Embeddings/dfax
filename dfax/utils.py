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