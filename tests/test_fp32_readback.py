import numpy as np
from pathlib import Path
from replayssm_b1.codec import dequantize_reference,moments,bf16
def test_fp32_reconstruction_keeps_non_bf16_bits():
 v=np.full((1,1,1),.1234567,np.float32);k=np.ones((1,2),np.float32);q=np.array([[[3,-5]]],np.int8)
 expected=q.astype(np.float32)*v*k[:,None,:]
 actual=dequantize_reference(q,v,k,2)
 np.testing.assert_array_equal(actual,expected)
 assert actual.dtype==np.float32 and not np.array_equal(actual,bf16(actual))
 x=np.array([[[.13123,-.41873]]],np.float32)
 mu,var,_,step=moments(x,v,k,2)
 assert np.max(np.abs(mu))<1e-6
 assert np.all(var>=0)
def test_both_native_checkpoint_read_sites_do_not_downcast():
 root=Path(__file__).resolve().parents[1]
 for prefix in ("vendor/sglang/python","runtime/capture_overlay"):
  text=(root/prefix/"sglang/srt/layers/attention/fla/fused_recurrent_linear_replayssm.py").read_text(encoding="utf-8")
  assert '(code * b_scale_v * b_scale_k).to(p_o.dtype.element_ty)' not in text
  assert 'checkpoint.to(p_o.dtype.element_ty).to(tl.float32)' not in text
