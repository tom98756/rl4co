"""Structure-Aware Partition Network (SAPN) — Policy and Model."""

from rl4co.models.common.constructive.autoregressive import AutoregressivePolicy
from rl4co.models.nn.env_embeddings import env_init_embedding
from rl4co.models.zoo.am.decoder import AttentionModelDecoder
from rl4co.models.zoo.pomo import POMO

from .dual_encoder import DualGranularityEncoder
from .inject_encoder import InterleavedDualEncoder
from .struct_encoder import StructRelationEncoder
from .hba_encoder import HBAEncoder
from .topo_encoder import TopoAttnEncoder
from .dscma_encoder import DSCMAEncoder
from .topolite_encoder import TopoLiteEncoder
from .topov2_encoder import TopoV2Encoder
from .data_encoder import DATAEncoder
from .sohra_encoder import SOHRAEncoder
from .hcaa_encoder import HCAAEncoder
from .eaha_encoder import EAHAEncoder
from .hrmp_encoder import HRMPEncoder
from .hrmpv2_encoder import HRMPv2Encoder
from .floormask_encoder import FloorMaskedEncoder
from .hrmptopo_encoder import HRMPTopoEncoder
from .hrmpv3_encoder import HRMPv3Encoder
from .hrmpv4_encoder import HRMPv4Encoder
from .hrmpv5_encoder import HRMPv5Encoder
from .hrmpv5nb_encoder import HRMPv5nbEncoder
from .hrmpv6_encoder import HRMPv6Encoder
from .tahr_encoder import TAHREncoder
from .tahrv2_encoder import TAHRv2Encoder
from .hga_encoder import HGAEncoder
from .srope_encoder import SRoPEEncoder
from .srope_hr_encoder import SRoPEHREncoder
from .srope_variants import SRoPEPureEncoder, SRoPEv2Encoder, SRoPEv3Encoder
from .ssd_encoder import SSDEncoder
from .ssd_lite_encoder import SSDLiteEncoder
from .ssdv2_encoder import SSDv2Encoder
from .v5nb_single_encoder import V5nbSingleEncoder


class SAPNPolicy(AutoregressivePolicy):
    """Structure-Aware Partition Network policy.

    encoder_type:
        "parallel" — DualGranularityEncoder
        "inject"   — InterleavedDualEncoder
        "struct"   — StructRelationEncoder
        "hba_a"    — HBAEncoder variant A (Node←Region)
        "hba_b"    — HBAEncoder variant B (Node←Transit)
        "topo"     — TopoAttnEncoder (dual-space: euclidean + topological)
        "dscma"    — DSCMAEncoder (dual-space cross-modal attention)
        "topo_lite" — TopoLiteEncoder (lightweight + auxiliary loss)
    """

    def __init__(
        self,
        embed_dim=128,
        num_heads=8,
        num_encoder_layers=6,
        env_name="mfpdp",
        normalization="instance",
        use_graph_context=False,
        ff_hidden=512,
        init_embedding=None,
        encoder_type="dscma",
        region_dim=64,
        topo_dim=64,
        **kwargs,
    ):
        if init_embedding is None:
            init_embedding = env_init_embedding(env_name, {"embed_dim": embed_dim})

        if encoder_type == "topo_lite":
            encoder = TopoLiteEncoder(
                embed_dim=embed_dim,
                topo_dim=topo_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "topo_v2":
            encoder = TopoV2Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=448,
                topo_rank=64,
                init_embedding=init_embedding,
            )
        elif encoder_type == "data":
            encoder = DATAEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "sohra":
            encoder = SOHRAEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hcaa":
            encoder = HCAAEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
                hub_rank=16,
            )
        elif encoder_type == "eaha":
            # Detect num_hubs from env config or use default
            encoder = EAHAEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
                edge_rank=16,
                num_hubs=kwargs.get("num_hubs", 3),
            )
        elif encoder_type == "hrmp":
            encoder = HRMPEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv2":
            encoder = HRMPv2Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "floormask":
            encoder = FloorMaskedEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmptopo":
            encoder = HRMPTopoEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv3":
            encoder = HRMPv3Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv4":
            encoder = HRMPv4Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv5":
            encoder = HRMPv5Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                topo_rank=32,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=384,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv5nb":
            encoder = HRMPv5nbEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                topo_rank=32,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=384,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hrmpv6":
            encoder = HRMPv6Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "tahr":
            encoder = TAHREncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "tahrv2":
            encoder = TAHRv2Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                rel_proj_dim=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "v5nb_single":
            encoder = V5nbSingleEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                topo_rank=32,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=384,
                init_embedding=init_embedding,
            )
        elif encoder_type == "hga":
            encoder = HGAEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "srope":
            encoder = SRoPEEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "srope_hr":
            encoder = SRoPEHREncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "srope_pure":
            encoder = SRoPEPureEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "srope_v2":
            encoder = SRoPEv2Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                freq_base=4.0,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "srope_v3":
            encoder = SRoPEv3Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                freq_base=4.0,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "ssd":
            encoder = SSDEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "ssd_v2":
            encoder = SSDv2Encoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "ssd_lite":
            encoder = SSDLiteEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                hub_dim=32,
                hub_heads=4,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "dscma":
            encoder = DSCMAEncoder(
                euc_dim=embed_dim,
                topo_dim=topo_dim,
                euc_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "topo":
            encoder = TopoAttnEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type.startswith("hba"):
            variant = "A" if encoder_type == "hba_a" else "B"
            encoder = HBAEncoder(
                embed_dim=embed_dim,
                region_dim=region_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
                variant=variant,
            )
        elif encoder_type == "struct":
            encoder = StructRelationEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        elif encoder_type == "inject":
            encoder = InterleavedDualEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )
        else:
            encoder = DualGranularityEncoder(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_encoder_layers,
                normalization=normalization,
                ff_hidden=ff_hidden,
                init_embedding=init_embedding,
            )

        decoder = AttentionModelDecoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            use_graph_context=use_graph_context,
        )

        super().__init__(
            encoder=encoder,
            decoder=decoder,
            env_name=env_name,
            **{k: v for k, v in kwargs.items() if k != "num_hubs"},
        )


class SAPN(POMO):
    """Structure-Aware Partition Network model (POMO training)."""

    def __init__(self, env, policy=None, **kwargs):
        if policy is None:
            policy = SAPNPolicy(env_name=env.name)
        super().__init__(env, policy=policy, **kwargs)
