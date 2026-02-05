import jax
import random
import operator
import time
import jax.numpy as jnp
from dfax import dfa2dfax, dfax2dfa
# from dfa_samplers import RADSampler
from dfax.samplers import ReachSampler, ReachAvoidSampler, RADSampler

BINARY_OPS = {
	"AND": operator.and_,
	"OR": operator.or_,
	"XOR": operator.xor,
}

DFA_SIZES = [10, 20, 50, 100]

sampler = RADSampler()
# sampler = ReachSampler()
# sampler = ReachAvoidSampler()

key = jax.random.PRNGKey(30)

n = 100

for size in DFA_SIZES:

	sampler = RADSampler(max_size=size)
	shrink_times = []
	for i in range(n):
		key, subkey1 = jax.random.split(key)
		key, subkey2 = jax.random.split(key)

		dfax1 = sampler.sample(subkey1)
		dfax2 = sampler.sample(subkey2)

		assert dfax1.transitions.shape[0] == size
		assert dfax2.transitions.shape[0] == size

		dfax_and = dfax1 & dfax2

		assert dfax_and.transitions.shape[0] == size * size

		start = time.perf_counter()
		dfax_and = dfax_and.shrink()
		end = time.perf_counter()

		if i > 0:
			shrink_times.append(end - start)

		assert dfax_and.transitions.shape[0] == sum(dfax_and.is_reach)

		print(f"Test completed for {i + 1} samples.", end="\r")

	avg_shrink_time = sum(shrink_times) / len(shrink_times)
	print(f"Finished running shrink tests for {sampler.max_size}-state DFAs "
	   	  f"with average shrink time of {avg_shrink_time:.4f} seconds.")

sampler = RADSampler()

for name, op in BINARY_OPS.items():

	for i in range(n):
		key, subkey1 = jax.random.split(key)
		key, subkey2 = jax.random.split(key)

		dfax1 = sampler.sample(subkey1)
		dfax2 = sampler.sample(subkey2)
		prod_dfax = op(dfax1, dfax2).minimize()

		dfa1 = dfax2dfa(dfax1)
		dfa2 = dfax2dfa(dfax2)
		prod_dfa = op(dfa1, dfa2).minimize()

		assert dfa2dfax(dfa1) == dfax1
		assert dfa2dfax(dfa2) == dfax2
		assert dfax2dfa(prod_dfax).minimize() == prod_dfa
		assert dfa2dfax(prod_dfa).canonicalize() == prod_dfax

		print(f"Test completed for {i + 1} samples.", end="\r")

	print(f"Finished running tests for {name} implementation.")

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

