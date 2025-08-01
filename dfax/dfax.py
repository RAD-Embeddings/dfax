from flax import struct
import jax
import jax.numpy as jnp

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

    def label(self, state: int) -> bool:
        return self.labels[state]

    def minimize(self) -> "DFAx":
        n_states, n_symbols = self.transitions.shape

        # --- Step 1: Partition refinement via naivePR ---
        q_f = jnp.where(self.labels)[0][0]
        q_n = jnp.where(~self.labels)[0][0]
        block = jnp.where(self.labels, q_f, q_n)

        def iteration(state):
            block, changed = state
            new_leader = jnp.full((n_states,), -1, dtype=jnp.int32)

            qs = jnp.arange(n_states)
            as_ = jnp.arange(n_symbols)
            qas = jnp.stack(jnp.meshgrid(qs, as_, indexing="ij"), axis=-1).reshape(-1, 2)

            def elect(i, nl):
                q, a = qas[i]
                q1 = self.transitions[q, a]
                leader = block[q]
                q2 = self.transitions[leader, a]
                mismatch = block[q1] != block[q2]
                return nl.at[leader].set(jnp.where(mismatch, q, nl[leader]))

            new_leader = jax.lax.fori_loop(0, qas.shape[0], elect, new_leader)

            def reassign(i, b):
                q, a = qas[i]
                q1 = self.transitions[q, a]
                leader = b[q]
                q2 = self.transitions[leader, a]
                mismatch = b[q1] != b[q2]
                new_block = jnp.where((new_leader[leader] != -1) & mismatch, new_leader[leader], b[q])
                return b.at[q].set(new_block)

            new_block = jax.lax.fori_loop(0, qas.shape[0], reassign, block)
            return (new_block, jnp.any(new_block != block))

        block, _ = jax.lax.while_loop(lambda s: s[1], lambda s: iteration((s[0], False)), (block, True))

        # --- Step 2: Collapse transitions through the block map ---
        minimized_transitions = block[self.transitions]
        minimized_labels = self.labels[block]
        minimized_start = block[self.start]

        # --- Step 3: Prune unreachable states ---
        def compute_reachable(start: int, transitions: jnp.ndarray) -> jnp.ndarray:
            n_states, n_symbols = transitions.shape
            # initialize reachable mask
            init = jnp.zeros((n_states,), dtype=bool).at[start].set(True)

            def step(reach):
                # for each state i, if reach[i] is True, mark all its successors reachable
                def body(i, reach):
                    return jax.lax.cond(
                        reach[i],
                        lambda r: r.at[transitions[i]].set(True),
                        lambda r: r,
                        reach
                    )
                return jax.lax.fori_loop(0, n_states, body, reach)

            def cond(reach):
                next_ = step(reach)
                return jnp.any(next_ != reach)

            def body(reach):
                return step(reach)

            return jax.lax.while_loop(cond, body, init)




        reachable_mask = compute_reachable(minimized_start, minimized_transitions)

        # --- Step 4: Relabel reachable states contiguously ---
        reachable_indices = jnp.where(reachable_mask)[0]
        old_to_new = jnp.full((n_states,), -1)
        old_to_new = old_to_new.at[reachable_indices].set(jnp.arange(reachable_indices.shape[0]))

        final_transitions = old_to_new[minimized_transitions[reachable_mask]]
        final_labels = minimized_labels[reachable_mask]
        final_start = old_to_new[minimized_start]

        return DFAx(
            start=final_start,
            transitions=final_transitions,
            labels=final_labels
        )

