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
    def __eq__(self, other: "DFAx") -> jnp.ndarray:

        self_n_states, _ = self.transitions.shape
        other_n_states, _ = other.transitions.shape

        same_start = (self.start == other.start)

        def check(i, carry):
            current_check = jnp.logical_and(
                jnp.array_equal(self.transitions[i], other.transitions[i]),
                self.labels[i] == other.labels[i]
            )
            return jnp.logical_and(carry, current_check)
        same_transitions_and_labels = jax.lax.fori_loop(0, jnp.min(jnp.array([self_n_states, other_n_states])), check, True)

        return jnp.logical_and(same_start, same_transitions_and_labels)

    @jax.jit
    def advance(self, symbol: int) -> "DFAx":
        return DFAx(
            start=self.transitions[self.start, symbol],
            transitions=self.transitions,
            labels=self.labels)

    @property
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
    def sink_accepts(self) -> "DFAx":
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
        n_states, n_tokens = self.transitions.shape
        trans_flat = self.transitions.flatten()
        reach_init = jnp.zeros((n_states,), dtype=bool).at[self.start].set(True)

        def step(reach: jnp.ndarray) -> jnp.ndarray:
            reach_repeat = jnp.repeat(reach, n_tokens)
            dest_counts = jnp.zeros((n_states,), dtype=jnp.int32).at[trans_flat].add(reach_repeat)
            return dest_counts > 0

        def cond(pair):
            curr_reach, next_reach = pair
            return jnp.any(curr_reach != next_reach)

        def body(pair):
            curr_reach, next_reach = pair
            new_next_reach = step(next_reach)
            return (next_reach, new_next_reach)

        reach, _ = jax.lax.while_loop(cond, body, (reach_init, step(reach_init)))
        return reach

    @jax.jit
    def is_reach_tile(self) -> jnp.ndarray:
        _, n_tokens = self.transitions.shape
        return jnp.tile(self.is_reach().reshape(-1, 1), (1, n_tokens))

    @jax.jit
    def prune(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        is_reach_tile = self.is_reach_tile()
        pruned_transitions = jnp.where(is_reach_tile, self.transitions, jnp.arange(n_states)[:, None])

        is_reach = self.is_reach()
        pruned_labels = jnp.where(is_reach, self.labels, False)

        return DFAx(start=self.start,
                    transitions=pruned_transitions,
                    labels=pruned_labels)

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
        minimized_labels      = self.labels[block]
        minimized_transitions = block[self.transitions]

        min_dfax = DFAx(start=minimized_start,
                        transitions=minimized_transitions,
                        labels=minimized_labels)

        return min_dfax.prune().canonicalize()

    @jax.jit
    def canonicalize(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        old_to_new = -jnp.ones(n_states, dtype=jnp.int32)
        visited = jnp.zeros((n_states,), bool).at[self.start].set(True)
        queue = (-jnp.ones((n_states,), dtype=jnp.int32)).at[0].set(self.start)
        head = 0
        tail = (head + 1) % n_states
        count = 0

        def cond(carry):
            _, _, _, head, tail, _ = carry
            return head != tail

        def body(carry):
            visited, old_to_new, queue, head, tail, count = carry
            current_state = queue[head]
            head = (head + 1) % n_states
            old_to_new = old_to_new.at[current_state].set(count)
            count += 1

            next_states = self.transitions[current_state]

            def push(i, carry):
                visited, queue, tail, next_states = carry
                next_state = next_states[i]
                queue = jnp.where(visited[next_state], queue, queue.at[tail].set(next_state))
                tail = jnp.where(visited[next_state], tail, (tail + 1) % n_states)
                visited = visited.at[next_state].set(True)
                return visited, queue, tail, next_states

            visited, queue, tail, _ = jax.lax.fori_loop(0, n_tokens, push, (visited, queue, tail, next_states))

            return visited, old_to_new, queue, head, tail, count

        visited, old_to_new, queue, head, tail, count = jax.lax.while_loop(
            cond,
            body,
            (visited, old_to_new, queue, head, tail, count)
        )

        def fill(i, carry):
            old_to_new, count = carry
            cond = old_to_new[i] < 0
            old_to_new = old_to_new.at[i].set(jnp.where(cond, count, old_to_new[i]))
            count = jnp.where(cond, count + 1, count)
            return old_to_new, count

        old_to_new, _ = jax.lax.fori_loop(0, n_states, fill, (old_to_new, count))

        start = old_to_new[self.start]
        transitions = self.transitions.at[old_to_new].set(old_to_new[self.transitions])
        labels = self.labels.at[old_to_new].set(self.labels)

        return DFAx(
            start=start,
            transitions=transitions,
            labels=labels
        )

    @jax.jit
    def to_graph(self): # TODO: Note that this is a different dfa encoding. Consider comparing it to the original one.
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

        graph = {
            "node_features": node_features,
            "edge_features": edge_features,
            "edge_index": edge_index,
            "current_state": current_state
        }

        return graph

    @jax.jit
    def reward(self, three_valued_semantics: bool = True) -> int:
        _, n_tokens = self.transitions.shape

        is_accept = self.labels[self.start]

        start_row = self.transitions[self.start]
        start_vec = jnp.full((n_tokens,), self.start, dtype=start_row.dtype)
        is_sink = jnp.all(start_row == start_vec)

        return jnp.where(three_valued_semantics,
            jnp.where(is_accept,1, jnp.where(is_sink,-1,0)),
            jnp.where(is_accept, 1, 0)
        )

