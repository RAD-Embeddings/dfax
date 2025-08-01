import random
import jax.numpy as jnp
from dfax import dfa2dfax
from dfa_samplers import RADSampler

sampler = RADSampler()

while True:
	print("####")
	dfa = sampler.sample()
	dfax = dfa2dfax(dfa)

	print("DFA:", dfa)
	print("DFAx:", dfax)

	inputs = list(dfa.inputs)

	while len(dfa.states()) > 1:
		a = random.choice(inputs)
		# a = int(input())
		print("Symbol:", a)
		dfa = dfa.advance([a]).minimize()
		dfax = dfax.advance(a).minimize()
		_dfax = dfa2dfax(dfa)
		print("DFA:", dfa)
		print("DFAx:", dfax)
		print("Converted DFAx:", _dfax)
		assert dfax.start == _dfax.start
		assert jnp.all(dfax.transitions == _dfax.transitions)
		assert jnp.all(dfax.labels == _dfax.labels)