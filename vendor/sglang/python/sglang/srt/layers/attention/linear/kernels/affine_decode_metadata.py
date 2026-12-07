"""One integer metadata producer, reusable across layers of one forward."""
import triton
import triton.language as tl


@triton.jit
def affine_metadata_kernel(slots, positions, forced, local, safe, natural, force,
                           N: tl.constexpr, HAS_FORCE: tl.constexpr,
                           BLOCK: tl.constexpr, ZERO_LOCAL: tl.constexpr = True):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(slots + i, i < N, other=-1).to(tl.int64)
    p = tl.load(positions + i, i < N, other=0)
    f = tl.load(forced + i, i < N, other=0) != 0 if HAS_FORCE else tl.full((BLOCK,), False, tl.int1)
    valid = s >= 0
    tl.store(local + i, tl.where(valid, 0 if ZERO_LOCAL else i, -1), i < N)
    tl.store(safe + i, tl.maximum(s, 0), i < N)
    tl.store(natural + i, valid & (p == 15) & ~f, i < N)
    tl.store(force + i, valid & f, i < N)


def prepare_affine_metadata(slots, positions, forced, local, safe, natural, force, *, zero_local=True):
    n = slots.numel()
    affine_metadata_kernel[(triton.cdiv(n, 128),)](slots, positions,
        positions if forced is None else forced, local, safe, natural, force,
        N=n, HAS_FORCE=forced is not None, BLOCK=128, ZERO_LOCAL=zero_local, num_warps=4)
