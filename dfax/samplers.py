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
    sample_accept: bool = False

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0, 2))
    def sample_n(self, key: chex.PRNGKey, lower_bound: int = 2):
        upper_bound = self.max_size + 1
        if self.sample_accept:
            upper_bound += 1
        if self.p is not None:
            values = jnp.arange(lower_bound, upper_bound) % (self.max_size + 1)
            weights = self.p ** values
            weights = weights / jnp.sum(weights)
            idx = jax.random.choice(key, values, p=weights)
            return idx
        else:
            return jax.random.randint(key, (), lower_bound, upper_bound) % (self.max_size + 1)

# Reach sampler
@struct.dataclass
class ReachSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        key, subkey = jax.random.split(key)
        n = self.sample_n(subkey, lower_bound=2)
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

        transitions, labels, _ = jax.lax.cond(
            n == 0,
            lambda _: (jnp.tile(jnp.arange(self.max_size).reshape(-1, 1), (1, self.n_tokens)), jnp.zeros(self.max_size, dtype=bool).at[0].set(True), key),
            lambda _: jax.lax.fori_loop(0, n-1, body_fn, (transitions, labels, key)),
            operand=None
        )
        return DFAx(start=0, transitions=transitions, labels=labels).minimize()

# Reach-Avoid sampler
@struct.dataclass
class ReachAvoidSampler(DFASampler):
    prob_stutter: float = 0.9

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        key, subkey = jax.random.split(key)
        n = self.sample_n(subkey, lower_bound=3)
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

        transitions, labels, _ = jax.lax.cond(
            n == 0,
            lambda _: (jnp.tile(jnp.arange(self.max_size).reshape(-1, 1), (1, self.n_tokens)), jnp.zeros(self.max_size, dtype=bool).at[0].set(True), key),
            lambda _: jax.lax.fori_loop(0, n-2, body_fn, (transitions, labels, key)),
            operand=None
        )
        return DFAx(start=0, transitions=transitions, labels=labels).minimize()

# Reach-Avoid with random mutations
@struct.dataclass
class RADSampler(DFASampler):
    p: float | None = 0.5
    prob_stutter: float = 0.9
    max_mutations: int = 5

    def __post_init__(self):
        object.__setattr__(self, "reach_avoid_sampler", ReachAvoidSampler(
            n_tokens=self.n_tokens,
            max_size=self.max_size,
            prob_stutter=self.prob_stutter,
            p=self.p,
            sample_accept=self.sample_accept))

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        key, k1, k2 = jax.random.split(key, 3)
        candidate = self.reach_avoid_sampler.sample(k1)
        n_mutations = jax.random.choice(k2, self.max_mutations + 1)

        def derive(i, carry):
            k, cand = carry
            k, sk = jax.random.split(k)
            new_cand = cand.mutate(sk).sink_accepts().minimize()
            cand = jax.lax.cond(
                new_cand.n_states <= 1,
                lambda _: cand,
                lambda _: new_cand,
                operand=None
            )
            return k, cand

        _, candidate = jax.lax.fori_loop(0, n_mutations, derive, (key, candidate))

        return candidate

# Conflicting task sampler for multi-agent envs
@struct.dataclass
class ConflictSampler(DFASampler):
    n_agents: int = 2
    prob_stutter: float = 1.0
    max_mutations: int = 5

    def __post_init__(self):
        object.__setattr__(self, "reach_sampler", ReachSampler(
            n_tokens=self.n_tokens,
            max_size=self.max_size,
            prob_stutter=self.prob_stutter,
            p=self.p))
        object.__setattr__(self, "agents", [f"agent_{i}" for i in range(self.n_agents)])

    @partial(jax.jit, static_argnums=(0,))
    def sample(self, key: chex.PRNGKey) -> DFAx:
        key, k1, k2 = jax.random.split(key, 3)
        candidate = self.reach_sampler.sample(k1)
        n_mutations = jax.random.choice(k2, self.max_mutations + 1)

        def derive(_, carry):
            k, cands = carry
            ks = jax.random.split(k, self.n_agents + 1)
            k, sks = ks[0], ks[1:]
            cands = {
                agent: cands[agent].mutate_reject_lang(sk).minimize()
                for agent, sk in zip(self.agents, sks)
            }
            return k, cands

        candidates = {
            agent: DFAx(
                start=candidate.start,
                transitions=candidate.transitions,
                labels=candidate.labels)
            for agent in self.agents
        }
        _, candidates = jax.lax.fori_loop(0, n_mutations, derive, (key, candidates))
        return candidates

