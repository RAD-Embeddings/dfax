import jax
import chex
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class DFAx:
    start: int
    transitions: jnp.ndarray
    labels: jnp.ndarray

    @jax.jit
    def advance(self, symbol: int) -> "DFAx":
        return DFAx(
            start=self.transitions[self.start, symbol],
            transitions=self.transitions,
            labels=self.labels)

    @jax.jit
    def n_states(self) -> int:
        return jnp.sum(self.is_reach())

    @jax.jit
    def mutate(self, key: chex.PRNGKey) -> "DFAx":

        n_states, n_tokens = self.transitions.shape
        key, k1, k2 = jax.random.split(key, 3)

        is_reach = self.is_reach()
        flat_is_reach_tile = self.is_reach_tile().flatten()

        scores, indices = jax.lax.top_k(jnp.where(flat_is_reach_tile, 1, 0), flat_is_reach_tile.size)
        num_valid = jnp.sum(scores > 0)
        valid_idx = jax.random.randint(k1, (), 0, num_valid)
        flat_idx = indices[valid_idx]
        s, a = jnp.divmod(flat_idx, n_tokens)

        scores, indices = jax.lax.top_k(jnp.where(is_reach, 1, 0), n_states)
        num_valid = jnp.sum(scores > 0)
        valid_idx = jax.random.randint(k2, (), 0, num_valid)
        t = indices[valid_idx]

        transitions = self.transitions.at[s, a].set(t)

        return DFAx(
            start=self.start,
            transitions=transitions,
            labels=self.labels
        )

    @jax.jit
    def make_accept_sink(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        accept_mask = jnp.tile(self.labels.reshape(-1, 1), (1, n_tokens))
        replace_mask = accept_mask & self.is_reach_tile()

        sink_indices = jnp.tile(jnp.arange(n_states).reshape(-1, 1), (1, n_tokens))
        transitions = jnp.where(replace_mask, sink_indices, self.transitions)

        return DFAx(
            start=self.start,
            transitions=transitions,
            labels=self.labels
        )

    @jax.jit
    def is_reach(self) -> jnp.ndarray:
        n_states, _ = self.transitions.shape

        def compute_reachable(start: int, transitions: jnp.ndarray) -> jnp.ndarray:
            init = jnp.zeros((n_states,), dtype=bool).at[start].set(True)

            def step(reach):
                def body(i, r):
                    return jax.lax.cond(
                        r[i],
                        lambda rr: rr.at[transitions[i]].set(True),
                        lambda rr: rr,
                        r)
                return jax.lax.fori_loop(0, n_states, body, reach)

            def cond(r): return jnp.any(step(r) != r)
            def body(r): return step(r)
            return jax.lax.while_loop(cond, body, init)

        return compute_reachable(self.start, self.transitions)

    @jax.jit
    def is_reach_tile(self) -> jnp.ndarray:
        _, n_tokens = self.transitions.shape
        return jnp.tile(self.is_reach().reshape(-1, 1), (1, n_tokens))


    @jax.jit
    def prune(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        is_reach_tile = self.is_reach_tile()
        pruned_transitions = jnp.where(is_reach_tile, self.transitions, jnp.arange(n_states)[:, None])

        return DFAx(start=self.start,
                    transitions=pruned_transitions,
                    labels=self.labels)

    @jax.jit
    def minimize(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        is_reach = self.is_reach()

        q_f = jnp.argmax(jnp.where(is_reach, self.labels, 0))
        q_n = jnp.argmin(jnp.where(is_reach, self.labels, 1))
        block = jnp.where(self.labels, q_f, q_n)
        block = jnp.where(is_reach, block, jnp.arange(n_states))

        def iteration(state):
            block, _ = state
            new_leader = jnp.full((n_states,), -1, dtype=jnp.int32)
            qs = jnp.arange(n_states)
            as_ = jnp.arange(n_tokens)
            qas = jnp.stack(jnp.meshgrid(qs, as_, indexing="ij"), axis=-1).reshape(-1, 2)

            def elect(i, nl):
                q, a = qas[i]
                return jax.lax.cond(is_reach[q],
                                    lambda nl: nl.at[block[q]].set(
                                        jnp.where(
                                            block[self.transitions[q, a]] !=
                                            block[self.transitions[block[q], a]],
                                            q,
                                            nl[block[q]]
                                        )
                                    ),
                                    lambda nl: nl,
                                    nl)

            new_leader = jax.lax.fori_loop(0, qas.shape[0], elect, new_leader)

            def reassign(i, b):
                q, a = qas[i]
                return jax.lax.cond(is_reach[q],
                                    lambda b: b.at[q].set(
                                        jnp.where(
                                            (new_leader[block[q]] != -1)
                                            & (b[self.transitions[q, a]] != b[self.transitions[block[q], a]]),
                                            new_leader[block[q]],
                                            b[q]
                                        )
                                    ),
                                    lambda b: b,
                                    b)

            new_block = jax.lax.fori_loop(0, qas.shape[0], reassign, block)
            return (new_block, jnp.any(new_block != block))

        block, _ = jax.lax.while_loop(
            lambda s: s[1],
            lambda s: iteration((s[0], False)),
            (block, True)
        )

        minimized_start       = block[self.start]
        minimized_labels      = jnp.where(is_reach,
                                     self.labels[block],
                                     self.labels)
        minimized_transitions = jnp.where(is_reach[:, None],
                                          block[self.transitions],
                                          self.transitions)

        min_dfax = DFAx(start=minimized_start,
                        transitions=minimized_transitions,
                        labels=minimized_labels).prune()

        return min_dfax

    @jax.jit
    def to_graph(self):
        n_states, n_tokens = self.transitions.shape

        source_states = jnp.arange(n_states)
        symbols = jnp.arange(n_tokens)

        srcs, toks = jnp.meshgrid(source_states, symbols, indexing="ij")
        srcs = srcs.flatten()
        toks = toks.flatten()
        tgts = self.transitions.flatten()

        edge_index = jnp.stack([srcs, tgts])
        edge_features = jax.nn.one_hot(toks, n_tokens)
        
        is_init = jnp.arange(n_states) == self.start
        is_accept = self.labels
        is_reject = jnp.all(
            jnp.logical_and(self.transitions == jnp.arange(n_states)[:, None], # has all loops
                            jnp.logical_not(self.labels[:, None])), # not accepting
            axis=1)

        node_features = jnp.stack([is_init, is_accept, is_reject], axis=1).astype(jnp.float32)

        current_state = self.start

        return node_features, edge_features, edge_index, current_state


