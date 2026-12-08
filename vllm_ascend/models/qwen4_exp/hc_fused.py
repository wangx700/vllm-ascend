# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


_HC_DECOMPOSED_MAX_ROWS = 256
_HC_COMPILED_DECODE_MAX_ROWS = 8


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
    injection = None
    if use_combine and fuse_down_activation:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    gate = F.linear(activated, up)
    mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
    mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


def _textgr_cann_mix(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        residual.unsqueeze(0), down, up, w_gate=gate, channels=hc_count, gamma=gamma, eps=eps, need_backward=False
    )
    return outputs[0].squeeze(0), outputs[1].squeeze(0) if gate is not None else None


def _textgr_compiled_mix(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
    block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Choose the kernel when the compiled model runs with a concrete batch.
    # The warmup also invokes this path before ACLGraph records the kernels.
    rows = residual.shape[0]
    use_nz = 0 < rows <= _HC_COMPILED_DECODE_MAX_ROWS and residual.stride(-1) == 1
    combined = residual
    normalized = None
    if block_output is not None:
        if use_nz and block_output.shape[0] == rows:
            combined, normalized = _hc_combine_final_norm(residual, block_output, prev_injection, gamma, eps, hc_count)
        else:
            # The standalone combiner already accounts for ACLGraph padding.
            combined = combine_final(residual, block_output, prev_injection, hc_count)
    if use_nz:
        if normalized is None:
            normalized = _grouped_gemma_rmsnorm(combined, gamma, eps, hc_count)
        mixed, injection = _textgr_decomposed_mix(
            normalized, nz_down, nz_up, down.shape[0], hc_count, gate is not None, fuse_down_activation=True
        )
    else:
        mixed, injection = _textgr_cann_mix(combined, down, up, gate, gamma, eps, hc_count)
    # This custom op has no aliasing outputs. The caller retains the original
    # residual when there is no previous block to inject.
    return (
        residual.new_empty((0,)) if block_output is None else combined,
        mixed,
        residual.new_empty((0,)) if injection is None else injection,
    )


def _textgr_compiled_mix_fake(
    residual: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor | None,
    nz_down: torch.Tensor,
    nz_up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int,
    block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        residual.new_empty((0,) if block_output is None else residual.shape),
        residual.new_empty((residual.shape[0], residual.shape[1] // hc_count)),
        residual.new_empty((0,) if gate is None else (residual.shape[0], hc_count)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_ascend_textgr_compiled_mix",
    op_func=_textgr_compiled_mix,
    fake_impl=_textgr_compiled_mix_fake,
    dispatch_key="PrivateUse1",
)


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None
    _textgr_nz_down: torch.Tensor | None
    _textgr_nz_up: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        self._textgr_nz_down = self._textgr_nz_up = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True

    def prepare_textgr_weights(self) -> None:
        """Prepare the derived norm affine after checkpoint loading."""
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def prepare_textgr_nz_weights(self) -> bool:
        """Build an immutable BF16 NZ pair for the A3 decomposed backend."""
        if not self._textgr_enabled or self._textgr_gamma is None:
            return False
        down, up = self._merged_textgr_down(), self.input_mix_weight_up.weight.detach()
        if any(
            weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
            or weight.ndim != 2
            or any(dim == 0 or dim % 16 for dim in weight.shape)
            for weight in (down, up)
        ) or not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_TEXTGR_DECOMPOSED_NZ):
            return False
        import torch_npu

        try:
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up.contiguous(), ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            if self._textgr_nz_down is not None:
                raise
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            if self._textgr_nz_down is not None:
                raise RuntimeError("TextGR NZ weight reload returned an unexpected layout")
            return False
        # The compiled backbone and ACLGraph retain these device addresses
        # across RL weight updates. Refresh compatible packed tensors in place.
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        return True

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        return (
            not torch.compiler.is_compiling()
            and self._textgr_gamma is not None
            and getattr(self, "_textgr_nz_down", None) is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and 0 < hidden_states.shape[0] <= _HC_DECOMPOSED_MAX_ROWS
            and hidden_states.stride(-1) == 1
            and _in_aclgraph_capture_or_warmup()
        )

    def _can_dispatch_compiled_textgr(self, hidden_states: torch.Tensor) -> bool:
        return (
            torch.compiler.is_compiling()
            and self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
        )

    def _textgr_cann_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        down = self._merged_textgr_down()
        up = self.input_mix_weight_up.weight.detach()
        if not self.use_combine:
            return down, up, None
        lowrank = self.config.hc_lowrank
        return down[:lowrank], up, down[lowrank : lowrank + self.hc_count]

    def _dispatch_compiled_textgr(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        down, up, gate = self._textgr_cann_weights()
        combined, mixed, injection = torch.ops.vllm.qwen4_exp_ascend_textgr_compiled_mix(
            hidden_states,
            down,
            up,
            gate,
            self._textgr_nz_down,
            self._textgr_nz_up,
            self._textgr_gamma,
            self.config.rms_norm_eps,
            self.hc_count,
            block_output,
            prev_injection,
        )
        return hidden_states if block_output is None else combined, mixed, injection if self.use_combine else None

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self.input_mix_weight_up.weight.detach().contiguous()
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_dispatch_compiled_textgr(hidden_states):
            return self._dispatch_compiled_textgr(hidden_states)
        if self._can_mix_textgr_nz(hidden_states):
            return self.mix_textgr_decomposed(hidden_states, use_nz=True, fuse_down_activation=True)
        down, up, gate = self._textgr_cann_weights()
        mixed, injection = _textgr_cann_mix(
            hidden_states, down, up, gate, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count
        )
        return hidden_states, mixed, injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if self._can_dispatch_compiled_textgr(hidden_states):
            return self._dispatch_compiled_textgr(hidden_states, prev_block_output, prev_injection)
        if self._can_mix_textgr_nz(hidden_states):
            combine_norm = _hc_combine_final_norm_segmented if hidden_states.shape[0] >= 80 else _hc_combine_final_norm
            combined, normalized = combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_textgr_nz_weights():
                nz_modules += 1
                nz_bytes += sum(
                    weight.untyped_storage().nbytes() for weight in (module._textgr_nz_down, module._textgr_nz_up)
                )
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)
