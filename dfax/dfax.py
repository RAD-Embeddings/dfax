import jax
import chex
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class DFAx:
    start: int
    transitions: jnp.ndarray
    labels: jnp.ndarray

    def advance(self, symbol: int) -> "DFAx":
        new_state = self.transitions[self.start, symbol].item()
        if new_state != self.start:
            return DFAx(
                start=new_state,
                transitions=self.transitions,
                labels=self.labels)
        return self

    @jax.jit
    def n_states(self) -> int:
        return jnp.sum(jnp.logical_not(jnp.all(self.transitions == -1, axis=1)))

    @jax.jit
    def mutate(self, key: chex.PRNGKey) -> "DFAx":

        n_states, n_tokens = self.transitions.shape
        key, k1, k2 = jax.random.split(key, 3)

        flat_transitions = self.transitions.flatten()

        scores, indices = jax.lax.top_k(jnp.where(flat_transitions == -1, 0, 1), flat_transitions.size)
        num_valid = jnp.sum(scores > 0)
        valid_idx = jax.random.randint(k1, (), 0, num_valid)
        flat_idx = indices[valid_idx]
        s, a = jnp.divmod(flat_idx, n_tokens)

        scores, indices = jax.lax.top_k(jnp.where(jnp.all(self.transitions == -1, axis=1), 0, 1), self.transitions.shape[0])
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
        valid_mask = self.transitions != -1
        replace_mask = accept_mask & valid_mask

        sink_indices = jnp.tile(jnp.arange(n_states).reshape(-1, 1), (1, n_tokens))

        transitions = jnp.where(replace_mask,
                                sink_indices,
                                self.transitions)

        return DFAx(
            start=self.start,
            transitions=transitions,
            labels=self.labels
        )

    @jax.jit
    def minimize(self) -> "DFAx":
        n_states, n_tokens = self.transitions.shape

        # --- Identify sink/unreachable states once up front ---
        sink_mask = jnp.all(self.transitions == -1, axis=1)  # shape (n_states,)

        # --- Step 1: Partition refinement via naivePR --- 
        # initialize blocks only for non-sink states
        q_f = jnp.argmax(jnp.where(~sink_mask, self.labels, 0))
        q_n = jnp.argmin(jnp.where(~sink_mask, self.labels, 1))
        block = jnp.where(self.labels, q_f, q_n)
        # force sink states into their own “block” by using their own index
        block = jnp.where(sink_mask, jnp.arange(n_states), block)

        def iteration(state):
            block, _ = state
            new_leader = jnp.full((n_states,), -1, dtype=jnp.int32)
            qs = jnp.arange(n_states)
            as_ = jnp.arange(n_tokens)
            qas = jnp.stack(jnp.meshgrid(qs, as_, indexing="ij"), axis=-1).reshape(-1, 2)

            def elect(i, nl):
                q, a = qas[i]
                # skip sink rows entirely
                nl = jax.lax.cond(sink_mask[q],
                                  lambda nl: nl,
                                  lambda nl: nl.at[block[q]].set(
                                      jnp.where(
                                          block[self.transitions[q, a]] !=
                                          block[self.transitions[block[q], a]],
                                          q, nl[block[q]]
                                      )
                                  ),
                                  nl)
                return nl

            new_leader = jax.lax.fori_loop(0, qas.shape[0], elect, new_leader)

            def reassign(i, b):
                q, a = qas[i]
                # skip sink rows
                return jax.lax.cond(sink_mask[q],
                                    lambda b: b,
                                    lambda b: b.at[q].set(
                                        jnp.where(
                                            (new_leader[block[q]] != -1)
                                            & (b[self.transitions[q, a]] != b[self.transitions[block[q], a]]),
                                            new_leader[block[q]],
                                            b[q]
                                        )
                                    ),
                                    b)

            new_block = jax.lax.fori_loop(0, qas.shape[0], reassign, block)
            return (new_block, jnp.any(new_block != block))

        block, _ = jax.lax.while_loop(
            lambda s: s[1],
            lambda s: iteration((s[0], False)),
            (block, True)
        )

        # --- Step 2: Collapse transitions and labels ---
        minimized_transitions = block[self.transitions]
        minimized_labels      = self.labels[block]
        minimized_start       = block[self.start]

        # --- Finally, put all-–1 sink rows back to –1 ---
        minimized_transitions = jnp.where(sink_mask[:, None],
                                          -1,
                                          minimized_transitions)
        minimized_labels = jnp.where(sink_mask,
                                     self.labels,
                                     minimized_labels)

        # return DFAx(start=minimized_start,
        #             transitions=minimized_transitions,
        #             labels=minimized_labels)


        # Code below prunes unreachable states but it does so by changing the size of the transitions matrix, which is not Jit-compatible.

        # --- Step 3: Prune unreachable states ---
        def compute_reachable(start: int, transitions: jnp.ndarray) -> jnp.ndarray:
            n_s, _ = transitions.shape
            init = jnp.zeros((n_s,), dtype=bool).at[start].set(True)

            def step(reach):
                def body(i, r):
                    return jax.lax.cond(
                        r[i],
                        lambda rr: rr.at[transitions[i]].set(True),
                        lambda rr: rr,
                        r)
                return jax.lax.fori_loop(0, n_s, body, reach)

            def cond(r): return jnp.any(step(r) != r)
            def body(r): return step(r)
            return jax.lax.while_loop(cond, body, init)

        reachable = compute_reachable(minimized_start, minimized_transitions)

        reach_mask = jnp.tile(reachable.reshape(-1, 1), (1, n_tokens))

        transitions = jnp.where(reach_mask, minimized_transitions, -1)

        return DFAx(start=minimized_start,
                    transitions=transitions,
                    labels=minimized_labels)

        # print(transitions)
        # input()

        # # --- Step 4: Determine canonical block IDs ---
        # # Unique block representatives among reachable states
        # reps = jnp.unique(block[reachable])
        # # Ensure start block is first
        # others = reps[reps != minimized_start]
        # canonical_blocks = jnp.concatenate([jnp.array([minimized_start]), others])

        # # --- Step 5: Build final DFA with start=0 and blocks ordered as canonical_blocks ---
        # # Map each old block to new index
        # old_to_new = jnp.full((n_states,), -1, dtype=jnp.int32)
        # old_to_new = old_to_new.at[canonical_blocks].set(jnp.arange(canonical_blocks.shape[0], dtype=jnp.int32))

        # # Rows: for each canonical block, take its transitions
        # final_transitions = old_to_new[minimized_transitions[canonical_blocks]]
        # final_labels = minimized_labels[canonical_blocks]

        # return DFAx(start=0,
        #             transitions=final_transitions,
        #             labels=final_labels)

