"""DRL-SCFO Policy: assembles DSAenc + PDSdec (DualDecoder)."""

from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

from rl4co.models.common.constructive.autoregressive.policy import AutoregressivePolicy

from .decoder import DualDecoder
from .encoder import DSAEncoder
from .pfim import PFIM


class SCFOPolicy(AutoregressivePolicy):
    """DRL-SCFO policy: DSA encoder + PDS dual-stage decoder.

    The encoder produces node embeddings; the decoder performs two-stage
    selection (planning node via Gumbel-Softmax, then execution node
    conditioned on the planning embedding).
    """

    def __init__(
        self,
        encoder: nn.Module = None,
        decoder: nn.Module = None,
        embed_dim: int = 128,
        num_encoder_layers: int = 2,
        num_heads: int = 8,
        normalization: str = "batch",
        feedforward_hidden: int = 512,
        env_name: str = "mfpdp",
        use_graph_context: bool = True,
        mask_inner: bool = True,
        sdpa_fn: Callable | None = None,
        sdpa_fn_decoder: Callable | None = None,
        temperature: float = 1.0,
        tanh_clipping: float = 10.0,
        mask_logits: bool = True,
        train_decode_type: str = "sampling",
        val_decode_type: str = "greedy",
        test_decode_type: str = "greedy",
        # PFIM params
        pfim_hidden: int = 32,
        # DSA encoder params
        fusion_mode: str = "adaptive",
        use_pfim_bias: bool = True,
        # PDS decoder params
        potential_select_type: str = "gumbel_softmax",
        eval_select_type: str = "argmax",
        gumbel_temperature: float = 1.0,
        gumbel_hard: bool = True,
        **unused_kwargs,
    ):
        _ = use_graph_context  # PDSdec uses h_G inside PlanningContext; kept for config compat
        pfim = PFIM(num_heads=num_heads, hidden_dim=pfim_hidden)

        if encoder is None:
            encoder = DSAEncoder(
                pfim=pfim,
                embed_dim=embed_dim,
                env_name=env_name,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                feedforward_hidden=feedforward_hidden,
                fusion_mode=fusion_mode,
                use_pfim_bias=use_pfim_bias,
            )

        if decoder is None:
            decoder = DualDecoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                env_name=env_name,
                mask_inner=mask_inner,
                sdpa_fn=sdpa_fn if sdpa_fn_decoder is None else sdpa_fn_decoder,
                potential_select_type=potential_select_type,
                eval_select_type=eval_select_type,
                temperature=gumbel_temperature,
                hard=gumbel_hard,
            )

        super().__init__(
            encoder=encoder,
            decoder=decoder,
            env_name=env_name,
            temperature=temperature,
            tanh_clipping=tanh_clipping,
            mask_logits=mask_logits,
            train_decode_type=train_decode_type,
            val_decode_type=val_decode_type,
            test_decode_type=test_decode_type,
            **unused_kwargs,
        )
