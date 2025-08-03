import jax
import chex
import jax.numpy as jnp
from flax import struct
from dfax import DFAx
from functools import partial
# from dfax_mutate import change_transition

# Base sampler: holds parameters
@struct.dataclass
class DFASampler:
    n_tokens: int = 10
    max_size: int = 10
    p: float | None = None

    @partial(jax.jit, static_argnums=(0,))
    def _sample_n_reach(self, key: chex.PRNGKey):
        if self.p is not None:
            values = jnp.arange(2, self.max_size-1)
            weights = self.p ** values
            weights = weights / jnp.sum(weights)
            idx = jax.random.choice(key, values, p=weights)
            return idx
        else:
            return jax.random.randint(key, (), 2, self.max_size-1)

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        raise NotImplementedError

# Reach-only sampler
@struct.dataclass
class ReachSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        k1, k2 = jax.random.split(key)
        n = self._sample_n_reach(k1)
        transitions = -jnp.ones((self.max_size, self.n_tokens), dtype=jnp.int32)
        labels = jnp.zeros(self.max_size, dtype=bool)
        success = n - 1
        labels = labels.at[success].set(True)
        transitions = transitions.at[success, :].set(success)

        def body_fn(i, carry):
            transitions, labels, key = carry
            k_perm, k_rand = jax.random.split(key)
            perm = jax.random.permutation(k_perm, jnp.arange(self.n_tokens))
            row = jnp.full(self.n_tokens, i, dtype=jnp.int32)
            row = row.at[perm[0]].set(i+1)
            rest = perm[1:]
            r = jax.random.uniform(k_rand, (self.n_tokens-1,))
            is_noop = r <= self.prob_stutter
            row = row.at[rest[is_noop]].set(i)
            row = row.at[rest[~is_noop]].set(i+1)
            transitions = transitions.at[i].set(row)
            return (transitions, labels, k_rand)

        transitions, labels, _ = jax.lax.fori_loop(0, n-1, body_fn, (transitions, labels, k2))
        return DFAx(start=0, transitions=transitions, labels=labels)

# Reach-Avoid sampler
@struct.dataclass
class ReachAvoidSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        k1, k2 = jax.random.split(key)
        n = self._sample_n_reach(k1) + 1
        success, fail = n-2, n-1
        transitions = -jnp.ones((self.max_size, self.n_tokens), dtype=jnp.int32)
        labels = jnp.zeros(self.max_size, dtype=bool)
        labels = labels.at[success].set(True)
        transitions = transitions.at[success, :].set(success)
        transitions = transitions.at[fail, :].set(fail)

        def body_fn(i, carry):
            transitions, labels, key = carry
            key, k1, k2, k3 = jax.random.split(key, 4)
            perm = jax.random.permutation(k1, jnp.arange(self.n_tokens))
            row = jnp.full(self.n_tokens, i, dtype=jnp.int32)
            row = row.at[perm[0]].set(i+1)
            row = row.at[perm[1]].set(fail)
            rest = perm[2:]
            r = jax.random.uniform(k2, (self.n_tokens-2,))
            choice = jax.random.bernoulli(k3, 0.5, (self.n_tokens-2,))
            dest = jnp.where(r <= self.prob_stutter, i, jnp.where(choice, i+1, fail))
            row = row.at[rest].set(dest)
            transitions = transitions.at[i].set(row)
            return (transitions, labels, key)

        transitions, labels, _ = jax.lax.fori_loop(0, n-2, body_fn, (transitions, labels, k2))
        return DFAx(start=0, transitions=transitions, labels=labels)

# Reach-Avoid with random mutations
@struct.dataclass
class RADSampler(DFASampler):
    max_mutations: int = 5
    prob_stutter: float = 0.9
    p: float | None = 0.5

    def __post_init__(self):
        object.__setattr__(self, 'inner', ReachAvoidSampler(
            n_tokens=self.n_tokens,
            max_size=self.max_size,
            prob_stutter=self.prob_stutter,
            p=self.p))

    # @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        sample = None
        while sample is None:
            tmp = self.inner.sample(key)
            key, subkey = jax.random.split(key)
            num = int(jax.random.randint(subkey, (), 0, self.max_mutations+1))
            for _ in range(num):
                key, subkey = jax.random.split(key)
                tmp = tmp.mutate(subkey)
                tmp = tmp.make_accept_sink()
                tmp = tmp.minimize()
                if tmp.n_states() > 1:
                    sample = tmp
        return sample
