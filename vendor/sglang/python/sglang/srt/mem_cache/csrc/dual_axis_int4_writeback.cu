#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ uint32_t counter_hash_v1(
    int64_t seed, uint32_t code_index) {
  uint32_t seed32 = static_cast<uint32_t>(seed)
      ^ static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32);
  uint32_t x = code_index ^ (seed32 + 0x9E3779B9u);
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}

__device__ __forceinline__ float round_code(
    float value, int64_t seed, uint32_t code_index, bool stochastic) {
  if (!stochastic) {
    return nearbyintf(value);
  }
  const float lower = floorf(value);
  const uint32_t bits = counter_hash_v1(seed, code_index);
  const float random = static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
  return lower + static_cast<float>(random < (value - lower));
}

__device__ __forceinline__ float clamp_code(float value) {
  return fminf(7.0f, fmaxf(-8.0f, value));
}

__global__ void zero_objective_kernel(
    const int64_t* slots,
    const bool* flush,
    float* objective,
    int batch) {
  const int b = threadIdx.x;
  if (b < batch && flush[b]) {
    objective[slots[b]] = 0.0f;
  }
}

template <typename scalar_t>
__global__ void fixed_scale_pack_kernel(
    const scalar_t* rows,
    const int64_t* slots,
    const bool* flush,
    uint8_t* qdata,
    const float* scale_v,
    const float* scale_k,
    float* objective,
    const int64_t* event_counter,
    int batch,
    int heads,
    int v_dim,
    int k_dim,
    int num_slots,
    int layer,
    bool stochastic,
    int64_t rounding_seed,
    bool track_objective) {
  const int matrix = blockIdx.x;
  const int b = matrix / heads;
  const int h = matrix - b * heads;
  if (b >= batch || !flush[b]) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t slot = slots[b];
  const int64_t seed = rounding_seed + event_counter[0] + slot
      + static_cast<int64_t>(layer) * num_slots;
  const int64_t row_base = (static_cast<int64_t>(b) * heads + h) * v_dim * k_dim;
  const int64_t sv_base = static_cast<int64_t>(h) * v_dim;
  const int64_t sk_base = static_cast<int64_t>(h) * k_dim;
  const int64_t q_base = (slot * heads + h) * v_dim * (k_dim / 2);

  __shared__ float errors[64];
  float local_error = 0.0f;
  if (tid < k_dim / 2) {
    const int k0 = 2 * tid;
    const int k1 = k0 + 1;
    for (int v = 0; v < v_dim; ++v) {
      const float x0 = static_cast<float>(rows[row_base + v * k_dim + k0]);
      const float x1 = static_cast<float>(rows[row_base + v * k_dim + k1]);
      const float sv = scale_v[sv_base + v];
      const float sk0 = scale_k[sk_base + k0];
      const float sk1 = scale_k[sk_base + k1];
      const float q0 = clamp_code(round_code(
          x0 / (sv * sk0), seed, static_cast<uint32_t>(v * k_dim + k0), stochastic));
      const float q1 = clamp_code(round_code(
          x1 / (sv * sk1), seed, static_cast<uint32_t>(v * k_dim + k1), stochastic));
      const int q0i = static_cast<int>(q0) & 0xF;
      const int q1i = static_cast<int>(q1) & 0xF;
      qdata[q_base + static_cast<int64_t>(v) * (k_dim / 2) + tid]
          = static_cast<uint8_t>(q0i | (q1i << 4));
      if (track_objective) {
        const float e0 = x0 - q0 * sv * sk0;
        const float e1 = x1 - q1 * sv * sk1;
        local_error += e0 * e0 + e1 * e1;
      }
    }
  }
  if (!track_objective) {
    return;
  }
  errors[tid] = local_error;
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (tid < offset) {
      errors[tid] += errors[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(objective + slot, errors[0] / static_cast<float>(v_dim * k_dim * heads));
  }
}

__global__ void telemetry_kernel(
    const int64_t* slots,
    const bool* flush,
    const bool* force,
    int64_t* event_counter,
    int64_t* event_count,
    int64_t* writeback_count,
    uint8_t* last_reason,
    int64_t* last_event,
    int64_t* last_seed,
    int batch,
    int num_slots,
    int layer,
    bool stochastic,
    int64_t rounding_seed,
    float* objective,
    bool qdata_already_written) {
  const int b = threadIdx.x;
  __shared__ int64_t event_id;
  if (b == 0) {
    event_id = event_counter[0];
  }
  __syncthreads();
  if (b < batch && flush[b]) {
    const int64_t slot = slots[b];
    const int64_t out = static_cast<int64_t>(layer) * num_slots + slot;
    if (qdata_already_written) {
      // The recurrent kernel performed quantize+pack directly. The expensive
      // reconstruction objective is diagnostic-only and intentionally omitted
      // from the production path; -1 is an explicit unavailable sentinel and
      // prevents a stale value from looking like a fresh measurement.
      objective[slot] = -1.0f;
    }
    last_reason[out] = force[b] ? 2 : 1;
    last_event[out] = event_id;
    last_seed[out] = stochastic
        ? rounding_seed + event_id + slot + static_cast<int64_t>(layer) * num_slots
        : -1;
    atomicAdd(reinterpret_cast<unsigned long long*>(event_count), 1ULL);
    atomicAdd(reinterpret_cast<unsigned long long*>(writeback_count), 1ULL);
  }
  __syncthreads();
  if (b == 0) {
    event_counter[0] = event_id + 1;
  }
}

}  // namespace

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
    bool track_objective) {
  const c10::cuda::CUDAGuard device_guard(rows.device());
  const auto stream = at::cuda::getCurrentCUDAStream(rows.get_device());
  // Direct recurrent writeback passes one ABI-only row (not read by telemetry); telemetry still
  // covers every logical request row described by slots/flush_mask.
  const int batch = write_qdata ? rows.size(0) : slots.numel();
  const int heads = rows.size(1);
  const int v_dim = rows.size(2);
  const int k_dim = rows.size(3);
  const int num_slots = qdata.size(0);
  int telemetry_threads = 32;
  while (telemetry_threads < batch) {
    telemetry_threads <<= 1;
  }
  TORCH_CHECK(telemetry_threads <= 1024, "batch is too large for telemetry kernel");

  if (write_qdata) {
    if (track_objective) {
      zero_objective_kernel<<<1, telemetry_threads, 0, stream>>>(
          slots.data_ptr<int64_t>(), flush_mask.data_ptr<bool>(),
          graph_last_objective.data_ptr<float>(), batch);
    }
    if (rows.scalar_type() == torch::kFloat32) {
    fixed_scale_pack_kernel<float><<<batch * heads, 64, 0, stream>>>(
        rows.data_ptr<float>(),
        slots.data_ptr<int64_t>(), flush_mask.data_ptr<bool>(), qdata.data_ptr<uint8_t>(),
        scale_v.data_ptr<float>(), scale_k.data_ptr<float>(),
        graph_last_objective.data_ptr<float>(), graph_event_counter.data_ptr<int64_t>(),
        batch, heads, v_dim, k_dim, num_slots, static_cast<int>(layer), stochastic,
        rounding_seed, track_objective);
    } else {
    fixed_scale_pack_kernel<__nv_bfloat16><<<batch * heads, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(rows.data_ptr<at::BFloat16>()),
        slots.data_ptr<int64_t>(), flush_mask.data_ptr<bool>(), qdata.data_ptr<uint8_t>(),
        scale_v.data_ptr<float>(), scale_k.data_ptr<float>(),
        graph_last_objective.data_ptr<float>(), graph_event_counter.data_ptr<int64_t>(),
        batch, heads, v_dim, k_dim, num_slots, static_cast<int>(layer), stochastic,
        rounding_seed, track_objective);
    }
  }
  telemetry_kernel<<<1, telemetry_threads, 0, stream>>>(
      slots.data_ptr<int64_t>(), flush_mask.data_ptr<bool>(), force_mask.data_ptr<bool>(),
      graph_event_counter.data_ptr<int64_t>(), graph_event_count.data_ptr<int64_t>(),
      graph_writeback_count.data_ptr<int64_t>(), graph_last_reason.data_ptr<uint8_t>(),
      graph_last_event_id.data_ptr<int64_t>(), graph_last_effective_seed.data_ptr<int64_t>(),
      batch, num_slots, static_cast<int>(layer), stochastic, rounding_seed,
      graph_last_objective.data_ptr<float>(), !write_qdata || !track_objective);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

