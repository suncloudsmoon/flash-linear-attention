# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


def all_gather_into_tensor(
    inp: torch.Tensor,
    out: torch.Tensor | None = None,
    group: ProcessGroup | None = None,
    async_op: bool = False
) -> tuple[torch.Tensor, dist.Work | None]:
    """
    All-gather a tensor across ranks.

    Args:
        inp: Input tensor to gather
        out: Optional output tensor of shape [world_size, *inp.shape]
        group: Process group
        async_op: Whether to perform async operation

    Returns:
        Tuple of (output tensor, handle if async_op else None)
    """
    world_size = dist.get_world_size(group=group)
    if out is None:
        out = torch.empty(world_size, *inp.shape, device=inp.device, dtype=inp.dtype)
    handle = dist.all_gather_into_tensor(out, inp, group=group, async_op=async_op)
    return out, handle


def all_reduce_sum(
    inp: torch.Tensor,
    group: ProcessGroup | None = None,
    async_op: bool = False
) -> tuple[torch.Tensor, dist.Work | None]:
    """
    All-reduce sum a tensor across ranks.

    Args:
        inp: Input tensor to reduce (modified in-place)
        group: Process group
        async_op: Whether to perform async operation

    Returns:
        Tuple of (reduced tensor, handle if async_op else None)
    """
    handle = dist.all_reduce(inp, op=dist.ReduceOp.SUM, group=group, async_op=async_op)
    return inp, handle


def _p2p_shift(
    send_tensor: torch.Tensor,
    group: ProcessGroup,
    recv_from_prev: bool,
) -> torch.Tensor:
    """Shift a boundary tensor by one neighbor along the process group via P2P."""
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return torch.zeros_like(send_tensor)

    rank = dist.get_rank(group)
    send_buf = send_tensor.contiguous()
    if recv_from_prev:
        send_peer = rank + 1 if rank < world_size - 1 else None
        recv_peer = rank - 1 if rank > 0 else None
    else:
        send_peer = rank - 1 if rank > 0 else None
        recv_peer = rank + 1 if rank < world_size - 1 else None

    recv_buf = torch.empty_like(send_buf) if recv_peer is not None else torch.zeros_like(send_buf)
    ops = []
    if send_peer is not None:
        ops.append(dist.P2POp(dist.isend, send_buf, dist.get_global_rank(group, send_peer), group=group))
    if recv_peer is not None:
        ops.append(dist.P2POp(dist.irecv, recv_buf, dist.get_global_rank(group, recv_peer), group=group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return recv_buf


def send_recv_fwd(
    send_tensor: torch.Tensor,
    group: ProcessGroup,
    recv_from_prev: bool = True,
) -> torch.Tensor:
    """
    Forward pass communication: send tensor to next rank, receive from previous rank.

    Args:
        send_tensor: Tensor to send (e.g., tails for conv1d)
        group: Process group
        recv_from_prev: If True, receive from previous rank; if False, receive from next rank

    Returns:
        Received tensor from the specified rank (zeros if no valid source)
    """
    return _p2p_shift(send_tensor, group, recv_from_prev=recv_from_prev)


def send_recv_bwd(
    send_tensor: torch.Tensor,
    group: ProcessGroup,
    recv_from_next: bool = True,
) -> torch.Tensor:
    """
    Backward pass communication: send gradient to previous rank, receive from next rank.

    Args:
        send_tensor: Gradient tensor to send
        group: Process group
        recv_from_next: If True, receive from next rank; if False, receive from previous rank

    Returns:
        Received gradient tensor from the specified rank (zeros if no valid source)
    """
    return _p2p_shift(send_tensor, group, recv_from_prev=not recv_from_next)


# ============ Convenience aliases for conv1d CP ============

def conv_cp_send_recv_fwd(tails: torch.Tensor, group: ProcessGroup) -> torch.Tensor:
    """
    Conv1d CP forward: each rank sends its tails, receives previous rank's tails as heads.

    Args:
        tails: [W-1, D] or [N, D, W-1] - tail tokens from current rank
        group: Process group

    Returns:
        heads: Same shape as tails - head tokens from previous rank (zeros for rank 0)
    """
    return send_recv_fwd(tails, group, recv_from_prev=True)


def conv_cp_send_recv_bwd(d_initial_state: torch.Tensor, group: ProcessGroup) -> torch.Tensor:
    """
    Conv1d CP backward: each rank sends d_initial_state, receives from next rank.

    The received gradient should be added to the last W-1 tokens' gradient.

    Args:
        d_initial_state: [W-1, D] or [N, D, W-1] - gradient w.r.t. initial state
        group: Process group

    Returns:
        recv_grad: Same shape - gradient from next rank (zeros for last rank)
    """
    return send_recv_bwd(d_initial_state, group, recv_from_next=True)


def conv_cp_zigzag_send_recv_fwd(
    front_tail: torch.Tensor,
    back_tail: torch.Tensor,
    group: ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange zigzag conv1d boundary tails with adjacent chain neighbors via P2P.

    Rank r holds chain slots r (front) and 2W-1-r (back): front shifts right (r -> r+1),
    back shifts left (r -> r-1), and rank W-1 copies its front tail locally into its back head.
    """
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    front_tail = front_tail.contiguous()
    back_tail = back_tail.contiguous()

    front_head = torch.empty_like(front_tail) if rank > 0 else torch.zeros_like(front_tail)
    back_head = front_tail.clone() if rank == world_size - 1 else torch.empty_like(back_tail)

    ops = []
    if rank < world_size - 1:
        next_global = dist.get_global_rank(group, rank + 1)
        ops.append(dist.P2POp(dist.isend, front_tail, next_global, group=group))
        ops.append(dist.P2POp(dist.irecv, back_head, next_global, group=group))
    if rank > 0:
        prev_global = dist.get_global_rank(group, rank - 1)
        ops.append(dist.P2POp(dist.isend, back_tail, prev_global, group=group))
        ops.append(dist.P2POp(dist.irecv, front_head, prev_global, group=group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return front_head, back_head


def conv_cp_zigzag_send_recv_bwd(
    d_front_head: torch.Tensor,
    d_back_head: torch.Tensor,
    group: ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange zigzag conv1d initial-state gradients back to the sending chain neighbors via P2P."""
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    d_front_head = d_front_head.contiguous()
    d_back_head = d_back_head.contiguous()

    d_front_tail = d_back_head.clone() if rank == world_size - 1 else torch.empty_like(d_front_head)
    d_back_tail = torch.empty_like(d_back_head) if rank > 0 else torch.zeros_like(d_back_head)

    ops = []
    if rank < world_size - 1:
        next_global = dist.get_global_rank(group, rank + 1)
        ops.append(dist.P2POp(dist.isend, d_back_head, next_global, group=group))
        ops.append(dist.P2POp(dist.irecv, d_front_tail, next_global, group=group))
    if rank > 0:
        prev_global = dist.get_global_rank(group, rank - 1)
        ops.append(dist.P2POp(dist.isend, d_front_head, prev_global, group=group))
        ops.append(dist.P2POp(dist.irecv, d_back_tail, prev_global, group=group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return d_front_tail, d_back_tail
