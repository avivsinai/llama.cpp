#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>
#include <cstdlib>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

static inline bool ggml_cuda_sm52_gdn_f4_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SM52_GDN_F4");
        if (!v || v[0] == '\0') {
            return true;
        }
        return std::atoi(v) != 0;
    }();
    return enabled;
}

static inline bool ggml_cuda_sm52_gdn_chunk_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_CUDA_SM52_GDN_CHUNK");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

// Maxwell (sm_52) coalesced float4 16-lane Gated DeltaNet kernel (S_v = 128, !KDA):
// - 2 columns per warp, 16 lanes per column, 2 x float4 (LDG.E.128 / STG.E.128) = 256B coalesced per instruction
// - 1 KB shared-memory k/q cache per CTA (Warp 0 loads/norms k + computes scalar g/beta, Warp 1 loads/norms q)
// - __launch_bounds__(256, 4) keeps register count <= 64 even for replay=true (50% occupancy on GM200)
template <bool keep_rs_t, bool replay = false, bool prologue = false>
__global__ void __launch_bounds__(256, 4)
gated_delta_net_cuda_sm52_f4(const float * __restrict__ q,
                             const float * __restrict__ k,
                             const float * __restrict__ v,
                             const float * __restrict__ g,
                             const float * __restrict__ beta,
                             const float * __restrict__ curr_state,
                             float * __restrict__       dst,
                             float * __restrict__       state,
                             int64_t                    H,
                             int64_t                    n_tokens,
                             int64_t                    n_seqs,
                             int64_t                    sq1,
                             int64_t                    sq2,
                             int64_t                    sq3,
                             int64_t                    sv1,
                             int64_t                    sv2,
                             int64_t                    sv3,
                             int64_t                    sb1,
                             int64_t                    sb2,
                             int64_t                    sb3,
                             const uint3                neqk1_magic,
                             const uint3                rq3_magic,
                             float                      scale,
                             int64_t                    state_slot_stride,
                             int                        K,
                             const gdn_replay_args      rep) {
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 2;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x; // 0..31
    const int warp_id     = threadIdx.y; // 0..blockDim.y-1
    const int col_in_warp = lane >> 4;   // 0 or 1
    const int l           = lane & 15;   // 0..15
    const int col         = (blockIdx.z * blockDim.y + warp_id) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state      += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    __shared__ float4 smem_k[32];
    __shared__ float4 smem_q[32];
    __shared__ float  smem_meta[4]; // [0]=g_val, [1]=beta_val, [2]=g_log

    const float4 * cs4 = (const float4 *) curr_state;
    float4 s0 = cs4[l];
    float4 s1 = cs4[16 + l];

    if constexpr (replay) {
        const int n_r = rep.n_rep[sequence];
        if (n_r > 0) {
            const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
            const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
            const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

            for (int t = 0; t < n_r; t++) {
                if (warp_id == 0) {
                    const float * k_t = pk + t * rep.sk2;
                    smem_k[lane] = ((const float4 *) k_t)[lane];
                    if (lane == 0) {
                        smem_meta[0] = expf(pgb[t * rep.sg2]);
                        smem_meta[1] = pgb[(rep.n_pend + t) * rep.sg2];
                    }
                }
                __syncthreads();

                const float4 k0       = smem_k[l];
                const float4 k1       = smem_k[16 + l];
                const float  g_val    = smem_meta[0];
                const float  beta_val = smem_meta[1];
                const float  v_col    = pv[t * rep.sv2 + col];

                float kv_shard = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                               + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
                const float kv_col    = warp_reduce_sum<16>(kv_shard);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;

                s0.x = g_val * s0.x + k0.x * delta_col;
                s0.y = g_val * s0.y + k0.y * delta_col;
                s0.z = g_val * s0.z + k0.z * delta_col;
                s0.w = g_val * s0.w + k0.w * delta_col;
                s1.x = g_val * s1.x + k1.x * delta_col;
                s1.y = g_val * s1.y + k1.y * delta_col;
                s1.z = g_val * s1.z + k1.z * delta_col;
                s1.w = g_val * s1.w + k1.w * delta_col;

                if (t + 1 < n_r || n_tokens > 0) {
                    __syncthreads();
                }
            }
        }

        if (rep.keep) {
            float4 * st4 = (float4 *) (state + col * S_v);
            st4[l]      = s0;
            st4[16 + l] = s1;
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        if (warp_id == 0) {
            const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
            float4 kv = ((const float4 *) k_t)[lane];
            if constexpr (prologue) {
                float ss = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
                ss = warp_reduce_sum<32>(ss);
                const float sk = rsqrtf(ss / 128.0f + rep.eps);
                kv.x = (sk * kv.x) * rep.qk_scale;
                kv.y = (sk * kv.y) * rep.qk_scale;
                kv.z = (sk * kv.z) * rep.qk_scale;
                kv.w = (sk * kv.w) * rep.qk_scale;
            }
            smem_k[lane] = kv;
            if (lane == 0) {
                const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
                float b_val = beta[gb_offset];
                float g_l   = g[gb_offset];
                if constexpr (prologue) {
                    b_val = 1.0f / (1.0f + expf(-b_val));
                    const float alpha = g_l + rep.dt[h_idx];
                    g_l = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
                }
                smem_meta[0] = expf(g_l);
                smem_meta[1] = b_val;
                smem_meta[2] = g_l;
            }
        }
        if (warp_id == 1 || (blockDim.y == 1 && warp_id == 0)) {
            const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
            float4 qv = ((const float4 *) q_t)[lane];
            if constexpr (prologue) {
                float ss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                ss = warp_reduce_sum<32>(ss);
                const float sq = rsqrtf(ss / 128.0f + rep.eps);
                qv.x = (sq * qv.x) * rep.qk_scale;
                qv.y = (sq * qv.y) * rep.qk_scale;
                qv.z = (sq * qv.z) * rep.qk_scale;
                qv.w = (sq * qv.w) * rep.qk_scale;
            }
            smem_q[lane] = qv;
        }
        __syncthreads();

        const float4 k0       = smem_k[l];
        const float4 k1       = smem_k[16 + l];
        const float4 q0       = smem_q[l];
        const float4 q1       = smem_q[16 + l];
        const float  g_val    = smem_meta[0];
        const float  beta_val = smem_meta[1];
        const float  v_col    = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col];

        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                const bool first_warp = (blockIdx.z == 0 && warp_id == 0);
                if (first_warp && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                    const float4 kv = smem_k[lane];
                    dk[lane * 4 + 0] = kv.x;
                    dk[lane * 4 + 1] = kv.y;
                    dk[lane * 4 + 2] = kv.z;
                    dk[lane * 4 + 3] = kv.w;
                }
                if (l == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_col;
                }
                if (first_warp && col_in_warp == 0 && l == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = smem_meta[2];
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        float kv_shard = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                       + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
        const float kv_col    = warp_reduce_sum<16>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        s0.x = g_val * s0.x + k0.x * delta_col;
        s0.y = g_val * s0.y + k0.y * delta_col;
        s0.z = g_val * s0.z + k0.z * delta_col;
        s0.w = g_val * s0.w + k0.w * delta_col;
        s1.x = g_val * s1.x + k1.x * delta_col;
        s1.y = g_val * s1.y + k1.y * delta_col;
        s1.z = g_val * s1.z + k1.z * delta_col;
        s1.w = g_val * s1.w + k1.w * delta_col;

        float attn_partial = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                           + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w;
        const float attn_col = warp_reduce_sum<16, true>(attn_partial);

        if (l == 0) {
            attn_data[col] = attn_col * scale;
        }
        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float4 * dst4 = (float4 *) (state + target_slot * state_slot_stride + col * S_v);
                dst4[l]      = s0;
                dst4[16 + l] = s1;
            }
        }

        if (t + 1 < n_tokens) {
            __syncthreads();
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float4 * st4 = (float4 *) (state + col * S_v);
        st4[l]      = s0;
        st4[16 + l] = s1;
    }
}

// Maxwell (sm_52) multi-warp chunk-staged Gated DeltaNet prefill kernel (S_v = 128, !KDA, CHUNK = 16, 8 warps = 256 threads):
// - All 8 warps collaboratively prefetch & RMS-normalize 16 tokens of k and q in parallel (2 tokens/warp, 32 LDG.E.128 in flight).
// - 16 lanes of Warp 0 compute all 16 g/beta transcendentals (sigmoid, softplus, expf) in SIMD parallel instead of 1 serial lane.
// - Lanes 0..15 of all 8 warps stage 16 columns of v in coalesced 64B loads (smem_v[16][17]) and flush dst in coalesced 64B stores (smem_out[16][17]).
// - Reduces CTA barriers by 16x (2 __syncthreads() per 16 tokens = 0.125 barriers/token vs 2.0 barriers/token in sm52_f4)
//   while preserving the exact per-token FP32 summation & warp_reduce_sum<16> order of sm52_f4 (0-ULP bit-exact).
// - __launch_bounds__(256, 4) keeps registers <= 64 and smem = 18.75 KB -> 4 CTAs/SM (50% occupancy) on GM200.
template <bool keep_rs_t, bool replay = false, bool prologue = false, int CHUNK = 16>
__global__ void __launch_bounds__(256, 4)
gated_delta_net_cuda_sm52_chunk(const float * __restrict__ q,
                                const float * __restrict__ k,
                                const float * __restrict__ v,
                                const float * __restrict__ g,
                                const float * __restrict__ beta,
                                const float * __restrict__ curr_state,
                                float * __restrict__       dst,
                                float * __restrict__       state,
                                int64_t                    H,
                                int64_t                    n_tokens,
                                int64_t                    n_seqs,
                                int64_t                    sq1,
                                int64_t                    sq2,
                                int64_t                    sq3,
                                int64_t                    sv1,
                                int64_t                    sv2,
                                int64_t                    sv3,
                                int64_t                    sb1,
                                int64_t                    sb2,
                                int64_t                    sb3,
                                const uint3                neqk1_magic,
                                const uint3                rq3_magic,
                                float                      scale,
                                int64_t                    state_slot_stride,
                                int                        K,
                                const gdn_replay_args      rep) {
    static_assert(CHUNK == 16, "sm52_chunk is specialized for 16-token chunks across 8 warps");
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 2;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x; // 0..31
    const int warp_id     = threadIdx.y; // 0..7
    const int col_in_warp = lane >> 4;   // 0 or 1
    const int l           = lane & 15;   // 0..15
    const int col_base    = (int) (blockIdx.z * 16);
    const int col_local   = warp_id * cols_per_warp + col_in_warp; // 0..15
    const int col         = col_base + col_local;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    state      += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    float * attn_base = dst + (sequence * n_tokens * H + h_idx) * S_v;

    __shared__ float4 smem_k[CHUNK][32];
    __shared__ float4 smem_q[CHUNK][32];
    __shared__ float  smem_v[CHUNK][17];
    __shared__ float  smem_out[CHUNK][17];
    __shared__ float  smem_g[CHUNK];
    __shared__ float  smem_b[CHUNK];

    const float4 * cs4 = (const float4 *) curr_state;
    float4 s0 = cs4[l];
    float4 s1 = cs4[16 + l];

    if constexpr (replay) {
        const int n_r = rep.n_rep[sequence];
        if (n_r > 0) {
            const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
            const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
            const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

            for (int t0 = 0; t0 < n_r; t0 += CHUNK) {
                const int valid_r = (t0 + CHUNK <= n_r) ? CHUNK : (n_r - t0);
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int tc = warp_id + pass * 8;
                    if (tc < valid_r) {
                        const float * k_t = pk + (t0 + tc) * rep.sk2;
                        smem_k[tc][lane] = ((const float4 *) k_t)[lane];
                    }
                }
                if (warp_id == 0 && lane < valid_r) {
                    const int t = t0 + lane;
                    smem_g[lane] = expf(pgb[t * rep.sg2]);
                    smem_b[lane] = pgb[(rep.n_pend + t) * rep.sg2];
                }
                if (lane < 16) {
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int tc = warp_id + pass * 8;
                        if (tc < valid_r) {
                            smem_v[tc][lane] = pv[(t0 + tc) * rep.sv2 + col_base + lane];
                        }
                    }
                }
                __syncthreads();

                for (int tc = 0; tc < valid_r; ++tc) {
                    const float4 k0       = smem_k[tc][l];
                    const float4 k1       = smem_k[tc][16 + l];
                    const float  g_val    = smem_g[tc];
                    const float  beta_val = smem_b[tc];
                    const float  v_col    = smem_v[tc][col_local];

                    float kv_shard = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                                   + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
                    const float kv_col    = warp_reduce_sum<16>(kv_shard);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;

                    s0.x = g_val * s0.x + k0.x * delta_col;
                    s0.y = g_val * s0.y + k0.y * delta_col;
                    s0.z = g_val * s0.z + k0.z * delta_col;
                    s0.w = g_val * s0.w + k0.w * delta_col;
                    s1.x = g_val * s1.x + k1.x * delta_col;
                    s1.y = g_val * s1.y + k1.y * delta_col;
                    s1.z = g_val * s1.z + k1.z * delta_col;
                    s1.w = g_val * s1.w + k1.w * delta_col;
                }

                if (t0 + CHUNK < n_r || n_tokens > 0) {
                    __syncthreads();
                }
            }
        }

        if (rep.keep) {
            float4 * st4 = (float4 *) (state + col * S_v);
            st4[l]      = s0;
            st4[16 + l] = s1;
        }
    }

    for (int64_t t0 = 0; t0 < n_tokens; t0 += CHUNK) {
        const int valid = (t0 + CHUNK <= n_tokens) ? CHUNK : (int) (n_tokens - t0);

        // Phase 1: 8-warp parallel prefetch & prologue normalization for up to 16 tokens
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tc = warp_id + pass * 8;
            if (tc < valid) {
                const int64_t t   = t0 + tc;
                const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
                const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
                float4 kv = ((const float4 *) k_t)[lane];
                float4 qv = ((const float4 *) q_t)[lane];
                if constexpr (prologue) {
                    float ssk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
                    ssk = warp_reduce_sum<32>(ssk);
                    const float sk = rsqrtf(ssk / 128.0f + rep.eps);
                    kv.x = (sk * kv.x) * rep.qk_scale;
                    kv.y = (sk * kv.y) * rep.qk_scale;
                    kv.z = (sk * kv.z) * rep.qk_scale;
                    kv.w = (sk * kv.w) * rep.qk_scale;

                    float ssq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                    ssq = warp_reduce_sum<32>(ssq);
                    const float sq = rsqrtf(ssq / 128.0f + rep.eps);
                    qv.x = (sq * qv.x) * rep.qk_scale;
                    qv.y = (sq * qv.y) * rep.qk_scale;
                    qv.z = (sq * qv.z) * rep.qk_scale;
                    qv.w = (sq * qv.w) * rep.qk_scale;
                }
                smem_k[tc][lane] = kv;
                smem_q[tc][lane] = qv;

                if constexpr (replay) {
                    if (rep.st[0] != nullptr && blockIdx.z == 0 && h_idx < neqk1_magic.z) {
                        float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
                        dk[lane * 4 + 0] = kv.x;
                        dk[lane * 4 + 1] = kv.y;
                        dk[lane * 4 + 2] = kv.z;
                        dk[lane * 4 + 3] = kv.w;
                    }
                }
            }
        }

        if (warp_id == 0 && lane < valid) {
            const int64_t t = t0 + lane;
            const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
            float b_val = beta[gb_offset];
            float g_l   = g[gb_offset];
            if constexpr (prologue) {
                b_val = 1.0f / (1.0f + expf(-b_val));
                const float alpha = g_l + rep.dt[h_idx];
                g_l = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
            }
            smem_g[lane] = expf(g_l);
            smem_b[lane] = b_val;
            if constexpr (replay) {
                if (rep.st[0] != nullptr && blockIdx.z == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_l;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = b_val;
                }
            }
        }

        if (lane < 16) {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int tc = warp_id + pass * 8;
                if (tc < valid) {
                    const int64_t t  = t0 + tc;
                    const float   vc = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col_base + lane];
                    smem_v[tc][lane] = vc;
                    if constexpr (replay) {
                        if (rep.st[0] != nullptr) {
                            rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col_base + lane] = vc;
                        }
                    }
                }
            }
        }

        __syncthreads();

        // Phase 2: Barrier-free register state recurrence across the staged chunk
        if (valid == CHUNK) {
#pragma unroll 4
            for (int tc = 0; tc < CHUNK; ++tc) {
                const float4 k0       = smem_k[tc][l];
                const float4 k1       = smem_k[tc][16 + l];
                const float4 q0       = smem_q[tc][l];
                const float4 q1       = smem_q[tc][16 + l];
                const float  g_val    = smem_g[tc];
                const float  beta_val = smem_b[tc];
                const float  v_col    = smem_v[tc][col_local];

                float kv_shard = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                               + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
                const float kv_col    = warp_reduce_sum<16>(kv_shard);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;

                s0.x = g_val * s0.x + k0.x * delta_col;
                s0.y = g_val * s0.y + k0.y * delta_col;
                s0.z = g_val * s0.z + k0.z * delta_col;
                s0.w = g_val * s0.w + k0.w * delta_col;
                s1.x = g_val * s1.x + k1.x * delta_col;
                s1.y = g_val * s1.y + k1.y * delta_col;
                s1.z = g_val * s1.z + k1.z * delta_col;
                s1.w = g_val * s1.w + k1.w * delta_col;

                float attn_partial = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                                   + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w;
                const float attn_col = warp_reduce_sum<16, true>(attn_partial);

                if (l == 0) {
                    smem_out[tc][col_local] = attn_col * scale;
                }

                if constexpr (keep_rs_t) {
                    const int target_slot = (int) (n_tokens - 1 - (t0 + tc));
                    if (target_slot >= 0 && target_slot < K) {
                        float4 * dst4 = (float4 *) (state + target_slot * state_slot_stride + col * S_v);
                        dst4[l]      = s0;
                        dst4[16 + l] = s1;
                    }
                }
            }
        } else {
            for (int tc = 0; tc < valid; ++tc) {
                const float4 k0       = smem_k[tc][l];
                const float4 k1       = smem_k[tc][16 + l];
                const float4 q0       = smem_q[tc][l];
                const float4 q1       = smem_q[tc][16 + l];
                const float  g_val    = smem_g[tc];
                const float  beta_val = smem_b[tc];
                const float  v_col    = smem_v[tc][col_local];

                float kv_shard = s0.x * k0.x + s0.y * k0.y + s0.z * k0.z + s0.w * k0.w
                               + s1.x * k1.x + s1.y * k1.y + s1.z * k1.z + s1.w * k1.w;
                const float kv_col    = warp_reduce_sum<16>(kv_shard);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;

                s0.x = g_val * s0.x + k0.x * delta_col;
                s0.y = g_val * s0.y + k0.y * delta_col;
                s0.z = g_val * s0.z + k0.z * delta_col;
                s0.w = g_val * s0.w + k0.w * delta_col;
                s1.x = g_val * s1.x + k1.x * delta_col;
                s1.y = g_val * s1.y + k1.y * delta_col;
                s1.z = g_val * s1.z + k1.z * delta_col;
                s1.w = g_val * s1.w + k1.w * delta_col;

                float attn_partial = s0.x * q0.x + s0.y * q0.y + s0.z * q0.z + s0.w * q0.w
                                   + s1.x * q1.x + s1.y * q1.y + s1.z * q1.z + s1.w * q1.w;
                const float attn_col = warp_reduce_sum<16, true>(attn_partial);

                if (l == 0) {
                    smem_out[tc][col_local] = attn_col * scale;
                }

                if constexpr (keep_rs_t) {
                    const int target_slot = (int) (n_tokens - 1 - (t0 + tc));
                    if (target_slot >= 0 && target_slot < K) {
                        float4 * dst4 = (float4 *) (state + target_slot * state_slot_stride + col * S_v);
                        dst4[l]      = s0;
                        dst4[16 + l] = s1;
                    }
                }
            }
        }

        __syncthreads();

        // Coalesced 16-column global output flush (64B transaction per token)
        if (lane < 16) {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int tc = warp_id + pass * 8;
                if (tc < valid) {
                    attn_base[(t0 + tc) * (S_v * H) + col_base + lane] = smem_out[tc][lane];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float4 * st4 = (float4 *) (state + col * S_v);
        st4[l]      = s0;
        st4[16 + l] = s1;
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int dev       = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;
    const int nsm       = ggml_cuda_info().devices[dev].nsm;

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    if constexpr (!KDA) {
        const bool sm52_f4_ok =
            S_v == 128 && warp_size == 32 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA &&
            ggml_cuda_sm52_gdn_f4_enabled() &&
            ((uintptr_t) s_d & 15u) == 0u && ((uintptr_t) state_d & 15u) == 0u &&
            ((uintptr_t) q_d & 15u) == 0u && ((uintptr_t) k_d & 15u) == 0u &&
            (sq1 & 3) == 0 && (sq2 & 3) == 0 && (sq3 & 3) == 0 &&
            (!keep_rs_t || (state_slot_stride & 3) == 0) &&
            (!replay || (((uintptr_t) rep.pk & 15u) == 0u && (rep.sk1 & 3) == 0 && (rep.sk2 & 3) == 0 && (rep.sk3 & 3) == 0));
        if (sm52_f4_ok) {
            constexpr int cols_per_warp_f4 = 2;
            int num_warps_f4 = 8;
            while (num_warps_f4 > 2 && H * n_seqs * (S_v / (cols_per_warp_f4 * num_warps_f4)) < nsm * 4) {
                num_warps_f4 /= 2;
            }
            dim3 grid_f4(H, n_seqs, S_v / (cols_per_warp_f4 * num_warps_f4));
            dim3 block_f4(32, num_warps_f4, 1);
            const ggml_cuda_kernel_launch_params lp_f4(grid_f4, block_f4, 0, stream);
            const bool use_chunk = num_warps_f4 == 8 && n_tokens >= 8 && ggml_cuda_sm52_gdn_chunk_enabled();
            if constexpr (!keep_rs_t) {
                if (prologue) {
                    if (use_chunk) {
                        ggml_cuda_kernel_launch(gated_delta_net_cuda_sm52_chunk<false, replay, true>, lp_f4,
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                        return;
                    }
                    ggml_cuda_kernel_launch(gated_delta_net_cuda_sm52_f4<false, replay, true>, lp_f4,
                        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                    return;
                }
            }
            GGML_ASSERT(!prologue);
            if (use_chunk) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda_sm52_chunk<keep_rs_t, replay, false>, lp_f4,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                    n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                return;
            }
            ggml_cuda_kernel_launch(gated_delta_net_cuda_sm52_f4<keep_rs_t, replay, false>, lp_f4,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }

    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
