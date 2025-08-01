import jax
import random
import jax.numpy as jnp
from dfax import dfa2dfax, dfax2dfa
from dfa_samplers import RADSampler

sampler = RADSampler()

n = 100

# minimize_jit = jax.jit(lambda d: d.minimize())

for i in range(n):
	dfa = sampler.sample()
	dfax = dfa2dfax(dfa)

	inputs = list(dfa.inputs)

	w = dfa.find_word()

	for a in w:
		dfa = dfa.advance([a]).minimize()
		dfax = dfax.advance(a).minimize()
		# dfax = minimize_jit(dfax.advance(a))
		_dfa = dfax2dfa(dfax)
		assert dfa == _dfa

	print(f"Test completed for {i + 1} samples.", end="\r")

print(f"Test completed for {n} samples.")

