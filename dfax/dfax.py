import jax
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

    def label(self, state: int) -> bool:
        return self.labels[state]

    @jax.jit
    def minimize(self) -> "DFAx":
        n_states, n_symbols = self.transitions.shape

        # --- Step 1: Partition refinement via naivePR ---
        q_f = jnp.argmax(self.labels)
        q_n = jnp.argmin(self.labels)
        block = jnp.where(self.labels, q_f, q_n)

        def iteration(state):
            block, _ = state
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
                new_block = jnp.where((new_leader[leader] != -1) & mismatch,
                                      new_leader[leader], b[q])
                return b.at[q].set(new_block)

            new_block = jax.lax.fori_loop(0, qas.shape[0], reassign, block)
            return (new_block, jnp.any(new_block != block))

        block, _ = jax.lax.while_loop(lambda s: s[1],
                                     lambda s: iteration((s[0], False)),
                                     (block, True))

        # --- Step 2: Collapse transitions and labels ---
        minimized_transitions = block[self.transitions]
        minimized_labels = self.labels[block]
        minimized_start = block[self.start]

        return DFAx(start=minimized_start,
                    transitions=minimized_transitions,
                    labels=minimized_labels)

        # Code below prunes unreachable states but it does so by changing the size of the transitions matrix, which is not Jit-compatible.

        # # --- Step 3: Prune unreachable states ---
        # def compute_reachable(start: int, transitions: jnp.ndarray) -> jnp.ndarray:
        #     n_s, _ = transitions.shape
        #     init = jnp.zeros((n_s,), dtype=bool).at[start].set(True)

        #     def step(reach):
        #         def body(i, r):
        #             return jax.lax.cond(
        #                 r[i],
        #                 lambda rr: rr.at[transitions[i]].set(True),
        #                 lambda rr: rr,
        #                 r)
        #         return jax.lax.fori_loop(0, n_s, body, reach)

        #     def cond(r): return jnp.any(step(r) != r)
        #     def body(r): return step(r)
        #     return jax.lax.while_loop(cond, body, init)

        # reachable = compute_reachable(minimized_start, minimized_transitions)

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

