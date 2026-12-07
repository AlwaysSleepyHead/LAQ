"""Opt-in native pool validation. No global monkeypatch unless B1_POOL_AUDIT is set."""
import os

if os.environ.get('B1_POOL_AUDIT'):
    try:
        import hashlib
        import json
        from pathlib import Path
        import torch
        from sglang.srt.mem_cache.memory_pool import MambaPool

        original = MambaPool.__init__

        def checked(self, *args, **kwargs):
            original(self, *args, **kwargs)
            packed = self.gdn_packed_state
            assert packed is not None and self.mamba_cache.temporal is None
            assert packed.qdata.dtype == torch.uint8
            assert tuple(packed.qdata.shape[2:]) == (32,128,64)
            assert packed.fused_dual_axis_writeback and packed.quant_symmetric
            artifact_path = Path(os.environ['REPLAYSSM_DUAL_SCALE_PATH'])
            digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            assert digest == os.environ['B1_SCALE_SHA']
            frozen = torch.load(artifact_path, map_location='cpu', weights_only=True)
            for key in ('scale_v','scale_k','zero_point_v'):
                assert torch.equal(getattr(packed,key).detach().cpu(), frozen[key]), key
            assert packed.scale_v.dtype == packed.scale_k.dtype == torch.float32
            assert not torch.count_nonzero(packed.zero_point_v)
            assert list(packed.layer_group_sizes) == frozen['layer_group_sizes']
            for i, group in enumerate(packed.layer_group_sizes):
                mapping = packed.replay_key_group_maps[i]
                assert mapping is None if group == 128 else torch.equal(mapping.cpu(), frozen['key_group_map'][i])
            c = self.mamba_cache
            assert c.replayssm_d.dtype == c.replayssm_k.dtype == torch.float16
            assert c.replayssm_g.dtype == torch.float32
            assert c.replayssm_d.shape[-2] == c.replayssm_k.shape[-2] == c.replayssm_g.shape[-1] == 16
            report = dict(status='PASS', scale_sha256=digest,
                          groups=list(packed.layer_group_sizes),
                          packed_shape=list(packed.qdata.shape),
                          packed_bytes=packed.qdata.numel(),
                          cuda_device=os.environ.get('CUDA_VISIBLE_DEVICES'))
            Path(os.environ['B1_POOL_AUDIT']).write_text(json.dumps(report, indent=2))

        MambaPool.__init__ = checked
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(91)
