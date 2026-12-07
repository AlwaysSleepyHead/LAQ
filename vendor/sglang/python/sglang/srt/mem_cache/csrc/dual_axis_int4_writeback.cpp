#include <torch/extension.h>

void masked_dual_axis_writeback_cuda(
    torch::Tensor rows,
    torch::Tensor slots,
    torch::Tensor flush_mask,
    torch::Tensor force_mask,
    torch::Tensor qdata,
    torch::Tensor scale_v,
    torch::Tensor scale_k,
    torch::Tensor graph_event_counter,
    torch::Tensor graph_event_count,
    torch::Tensor graph_writeback_count,
    torch::Tensor graph_last_reason,
    torch::Tensor graph_last_event_id,
    torch::Tensor graph_last_effective_seed,
    torch::Tensor graph_last_objective,
    int64_t layer,
    bool stochastic,
    int64_t rounding_seed,
    bool write_qdata,
    bool track_objective);

void masked_dual_axis_writeback(
    torch::Tensor rows,
    torch::Tensor slots,
    torch::Tensor flush_mask,
    torch::Tensor force_mask,
    torch::Tensor qdata,
    torch::Tensor scale_v,
    torch::Tensor scale_k,
    torch::Tensor graph_event_counter,
    torch::Tensor graph_event_count,
    torch::Tensor graph_writeback_count,
    torch::Tensor graph_last_reason,
    torch::Tensor graph_last_event_id,
    torch::Tensor graph_last_effective_seed,
    torch::Tensor graph_last_objective,
    int64_t layer,
    bool stochastic,
    int64_t rounding_seed,
    bool write_qdata,
    bool track_objective) {
  TORCH_CHECK(rows.is_cuda(), "rows must be CUDA");
  TORCH_CHECK(!write_qdata || rows.scalar_type() == torch::kFloat32 || rows.scalar_type() == torch::kBFloat16, "quantization rows must be FP32 or legacy BF16");
  TORCH_CHECK(rows.dim() == 4 && rows.is_contiguous(), "rows must be contiguous [B,H,V,K]");
  TORCH_CHECK(slots.is_cuda() && slots.scalar_type() == torch::kInt64, "slots must be CUDA int64");
  TORCH_CHECK(flush_mask.is_cuda() && flush_mask.scalar_type() == torch::kBool, "flush_mask must be CUDA bool");
  TORCH_CHECK(force_mask.is_cuda() && force_mask.scalar_type() == torch::kBool, "force_mask must be CUDA bool");
  TORCH_CHECK(slots.numel() == flush_mask.numel() && slots.numel() == force_mask.numel(),
              "slots/flush/force lengths must match");
  TORCH_CHECK(!write_qdata || rows.size(0) == slots.numel(),
              "dense writeback rows must match slots length");
  TORCH_CHECK(qdata.is_cuda() && qdata.scalar_type() == torch::kUInt8, "qdata must be CUDA uint8");
  TORCH_CHECK(scale_v.scalar_type() == torch::kFloat32 && scale_k.scalar_type() == torch::kFloat32, "scales must be FP32");
  TORCH_CHECK(scale_v.dim() == 2 && scale_k.dim() == 2, "frozen scales must be [H,V] and [H,K]");
  TORCH_CHECK(scale_v.size(0) == rows.size(1) && scale_v.size(1) == rows.size(2), "scale_v shape mismatch");
  TORCH_CHECK(scale_k.size(0) == rows.size(1) && scale_k.size(1) == rows.size(3), "scale_k shape mismatch");
  TORCH_CHECK(rows.size(2) <= 128 && rows.size(3) <= 128 && rows.size(3) % 2 == 0, "V/K must be <=128 and K even");
  masked_dual_axis_writeback_cuda(
      rows, slots, flush_mask, force_mask, qdata, scale_v, scale_k,
      graph_event_counter, graph_event_count, graph_writeback_count,
      graph_last_reason, graph_last_event_id, graph_last_effective_seed,
      graph_last_objective, layer, stochastic, rounding_seed, write_qdata,
      track_objective);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("masked_dual_axis_writeback", &masked_dual_axis_writeback,
        "Masked Dual-Axis INT4 checkpoint writeback (CUDA)");
}

