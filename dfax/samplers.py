import jax
import chex
import jax.numpy as jnp
from flax import struct
from dfax import DFAx
from functools import partial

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

# Reach sampler
@struct.dataclass
class ReachSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        k1, k2 = jax.random.split(key)
        n = self._sample_n_reach(k1)
        success = n-1
        transitions = jnp.tile(jnp.arange(self.max_size).reshape(-1, 1), (1, self.n_tokens))
        labels = jnp.zeros(self.max_size, dtype=bool)
        labels = labels.at[success].set(True)
        transitions = transitions.at[success, :].set(success)

        def body_fn(i, carry):
            transitions, labels, key = carry
            key, k1, k2, k3 = jax.random.split(key, 4)
            perm = jax.random.permutation(k1, jnp.arange(self.n_tokens))
            row = jnp.full(self.n_tokens, i, dtype=jnp.int32)
            row = row.at[perm[0]].set(i+1)
            rest = perm[1:]
            r = jax.random.uniform(k2, (self.n_tokens-1,))
            choice = jax.random.bernoulli(k3, 0.5, (self.n_tokens-1,))
            dest = jnp.where(r <= self.prob_stutter, i, i+1)
            row = row.at[rest].set(dest)
            transitions = transitions.at[i].set(row)
            return (transitions, labels, key)

        transitions, labels, _ = jax.lax.fori_loop(0, n-1, body_fn, (transitions, labels, k2))
        return DFAx(start=0, transitions=transitions, labels=labels).minimize()

# Reach-Avoid sampler
@struct.dataclass
class ReachAvoidSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        k1, k2 = jax.random.split(key)
        n = self._sample_n_reach(k1) + 1
        success, fail = n-2, n-1
        transitions = jnp.tile(jnp.arange(self.max_size).reshape(-1, 1), (1, self.n_tokens))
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
        return DFAx(start=0, transitions=transitions, labels=labels).minimize()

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

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        key, subkey = jax.random.split(key)
        candidate = self.inner.sample(subkey)

        def cond_fun(state):
            _, cand = state
            return cand.n_states() <= 1

        def body_fun(state):
            key, cand = state
            key, subkey = jax.random.split(key)
            num = jax.random.randint(subkey, (), 0, self.max_mutations + 1)

            def step(i, carry):
                k, tmp = carry
                k, sk = jax.random.split(k)
                tmp = tmp.mutate(sk)
                tmp = tmp.make_accept_sink()
                tmp = tmp.minimize()
                return (k, tmp)

            (key, cand) = jax.lax.fori_loop(0, num, step, (key, cand))
            return (key, cand)

        key, final_cand = jax.lax.while_loop(cond_fun, body_fun, (key, candidate))

        return final_cand
