import jax
import random
import jax.numpy as jnp
from dfax import dfa2dfax, dfax2dfa
# from dfa_samplers import RADSampler
from dfax.samplers import ReachSampler, ReachAvoidSampler, RADSampler

sampler = RADSampler()
# sampler = ReachSampler()
# sampler = ReachAvoidSampler()

key = jax.random.PRNGKey(30)

n = 1_000

for i in range(n):
	key, subkey = jax.random.split(key)
	dfax = sampler.sample(subkey)
	dfa = dfax2dfa(dfax)

	inputs = list(dfa.inputs)

	w = dfa.find_word()

	for a in w:
		dfa = dfa.advance([a]).minimize()
		dfax = dfax.advance(a).minimize()
		assert dfax == dfa2dfax(dfa).canonicalize()
		assert dfax.reward() == dfa2dfax(dfa).reward()
		assert dfax2dfa(dfax) == dfa

	print(f"Test completed for {i + 1} samples.", end="\r")

print(f"Test completed for {n} samples.")

