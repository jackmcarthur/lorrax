// lg_project_kernel.h -- fused shard-local little-group Reynolds projector + fixed-q TRS average,
// compiled at run time by the leg's RTC (common/rtc_build.h: NVRTC on CUDA, hipRTC on ROCM).
// No include, no vendor spelling: the same text builds on both legs.
//
// Computes (W_out, Wt_out) in ONE kernel launch per tau node on local shard (B, ml, nl):
//   For each parent p in [0, B) with stabilizers S_p and scale = 1 / |S_p|:
//     mode 0 (general):
//       W_out[p,i,j]  = scale * (sum_{u} Phi * plus[lx,ly] + sum_{a} conj(Phi) * partner[lx,ly])
//       Wt_out[p,i,j] = scale * (sum_{u} conj(Phi) * partner[lx,ly] + sum_{a} Phi * plus[lx,ly])
//       where Phi = exp(2*pi*i * q_p . (L_x[s, x*ml+i] - L_y[s, y*nl+j])).
//     mode 1 (paired-TRIM signed +/-1; CSR lists unitary ops only):
//       W_out = Wt_out = scale * sum_{u} (sx * sy) * (plus[lx,ly] + partner[lx,ly]).
//     mode 2 (paired-TRIM trivial +1, e.g. Gamma; CSR lists unitary ops only):
//       W_out = Wt_out = scale * sum_{u} (plus[lx,ly] + partner[lx,ly]).
//     mode 3 (identity copy):
//       W_out = plus, Wt_out = partner.
//     mode 4 (general + fixed_q_trs): mode 0 followed by avg = 0.5*(W_out + Wt_out) to both.
//     mode 5 (identity + fixed_q_trs): avg = 0.5*(plus + partner) to both.
//
// partner_transposed == 1 (square shards ml == nl only):
//   partner holds the raw un-transposed tile received from rank (y, x) (and on diagonal ranks
//   x == y, plus itself is read), so partner[p, lx, ly] is read at (ly, lx) — fusing both
//   transpose_xy's swapaxes and diagonal-rank select into the projector with zero extra buffers.
//
// Tiling: 32x32 output tile per block of 256 threads (tx = 0..31 along j, ty = 0..7, 4 rows per
// thread), staging KO = 4 ops of 1D (lx, ly, phx, phy) in ~5 KiB of static SMEM (warps 0..3 prep
// x and warps 4..7 prep y concurrently) plus bank-conflict-free XOR-swizzled 32x32 partner staging
// (double-buffered cp.async.ca on sm_80+ to overlap op ko+1 partner loads with op ko plus loads+FMAs
// at 4 blocks/SM = 50% occupancy and <= 64 regs/thread, 0 spills; single-buffered f64 on ROCm LDS).
// Grid: (ceil(nl / 32), ceil(ml / 32), B).

#define LRX_LG_BM 32
#define LRX_LG_BN 32
#define LRX_LG_KO 4
#define LRX_LG_NT 256

#if defined(__CUDA_ARCH__)
#define LRX_LG_BOUNDS __launch_bounds__(LRX_LG_NT, 3)
#define LRX_LG_NOINLINE __noinline__
#else
#define LRX_LG_BOUNDS __launch_bounds__(LRX_LG_NT)
#define LRX_LG_NOINLINE
#endif

struct alignas(16) lrx_z64 { double re, im; };
struct alignas(8)  lrx_z32 { float  re, im; };

template <typename U>
__device__ __forceinline__ U lrx_ldg(const U* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ lrx_z64 lrx_load_z(const lrx_z64* p, long long idx) {
#if defined(__CUDA_ARCH__)
    const double2 v = __ldg(reinterpret_cast<const double2*>(p + idx));
    return lrx_z64{v.x, v.y};
#else
    return p[idx];
#endif
}
__device__ __forceinline__ lrx_z64 lrx_load_z(const lrx_z32* p, long long idx) {
#if defined(__CUDA_ARCH__)
    const float2 v = __ldg(reinterpret_cast<const float2*>(p + idx));
    return lrx_z64{static_cast<double>(v.x), static_cast<double>(v.y)};
#else
    const lrx_z32 v = p[idx];
    return lrx_z64{static_cast<double>(v.re), static_cast<double>(v.im)};
#endif
}
__device__ __forceinline__ lrx_z64 lrx_to_z64(lrx_z64 v) { return v; }
__device__ __forceinline__ lrx_z64 lrx_to_z64(lrx_z32 v) {
    return lrx_z64{static_cast<double>(v.re), static_cast<double>(v.im)};
}
__device__ __forceinline__ lrx_z64 lrx_from_z64(lrx_z64 v, const lrx_z64*) { return v; }
__device__ __forceinline__ lrx_z32 lrx_from_z64(lrx_z64 v, const lrx_z32*) {
    return lrx_z32{static_cast<float>(v.re), static_cast<float>(v.im)};
}
__device__ __forceinline__ void lrx_store_z(lrx_z64* p, long long idx, lrx_z64 v) {
    p[idx] = v;
}
__device__ __forceinline__ void lrx_store_z(lrx_z32* p, long long idx, lrx_z64 v) {
    lrx_z32 out;
    out.re = static_cast<float>(v.re);
    out.im = static_cast<float>(v.im);
    p[idx] = out;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define LRX_LG_HAS_CP_ASYNC 1
__device__ __forceinline__ unsigned lrx_lg_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void lrx_lg_cp_async(lrx_z64* dst, const lrx_z64* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(lrx_lg_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void lrx_lg_cp_async(lrx_z32* dst, const lrx_z32* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(lrx_lg_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void lrx_lg_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void lrx_lg_cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#else
#define LRX_LG_HAS_CP_ASYNC 0
#endif

__device__ __forceinline__ void lrx_cmac(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma(-pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma( pi, v.re, acc.im));
}

__device__ __forceinline__ void lrx_cmac_conj_phi(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma( pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma(-pi, v.re, acc.im));
}

template <typename T>
__device__ __forceinline__ void lrx_lg_issue_part(
    T (&dst)[LRX_LG_BN][LRX_LG_BM], const T* __restrict__ p_part,
    const int (&sm_lx)[LRX_LG_KO][LRX_LG_BM], const int (&sm_ly)[LRX_LG_KO][LRX_LG_BN],
    int ko, int j0, int ml, int nl, int tx, int ty, bool i_l_ok) {
    if (i_l_ok) {
        const int lx_l = sm_lx[ko][tx];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int dj = ty + 8 * r;
            if (j0 + dj < nl) {
                const int ly_l = sm_ly[ko][dj];
                const long long off = static_cast<long long>(ly_l) * ml + lx_l;
#if LRX_LG_HAS_CP_ASYNC
                lrx_lg_cp_async(&dst[dj][tx ^ dj], p_part + off);
#else
                dst[dj][tx ^ dj] = lrx_from_z64(lrx_load_z(p_part, off), p_part);
#endif
            }
        }
    }
#if LRX_LG_HAS_CP_ASYNC
    lrx_lg_cp_commit();
#endif
}

// Compute 1D (lx, ly, phx, phy, anti) for k_cnt ops into SMEM.
// Keeping this out-of-line on CUDA prevents nvcc/NVRTC from intertwining sincospi temporaries
// with the mode 0/4 register accumulators (eliminating local-memory spills at 80 regs = 3 CTAs/SM).
static __device__ LRX_LG_NOINLINE void lrx_lg_prep_general(
    int (&sm_lx)[LRX_LG_KO][LRX_LG_BM], int (&sm_ly)[LRX_LG_KO][LRX_LG_BN],
    lrx_z64 (&sm_phx)[LRX_LG_KO][LRX_LG_BM], lrx_z64 (&sm_phy)[LRX_LG_KO][LRX_LG_BN],
    int (&sm_anti)[LRX_LG_KO],
    const int* __restrict__ local_x, const int* __restrict__ local_y,
    const int* __restrict__ wraps, const int* __restrict__ op_ids,
    const int* __restrict__ op_anti, const double* __restrict__ q_frac,
    int p, int k0, int k_cnt, int i0, int j0, int x_rank, int y_rank,
    int ml, int nl, int m_global) {
    const int t = static_cast<int>(threadIdx.x);
    if (t < k_cnt) {
        sm_anti[t] = lrx_ldg(op_anti + k0 + t);
    }
    const int ko_load = (t >> 5) & (LRX_LG_KO - 1);
    const bool prep_y = (t >= LRX_LG_KO * 32);
    const int d_load = t & 31;
    if (ko_load < k_cnt) {
        const int s = lrx_ldg(op_ids + k0 + ko_load);
        const long long row_s = static_cast<long long>(s) * static_cast<long long>(m_global);
        const bool inb = !prep_y ? (i0 + d_load < ml) : (j0 + d_load < nl);
        int loc = 0;
        lrx_z64 ph{1.0, 0.0};
        if (inb) {
            const long long g = row_s + (!prep_y ? (x_rank * ml + i0) : (y_rank * nl + j0)) + d_load;
            loc = lrx_ldg((!prep_y ? local_x : local_y) + g);
            const int w0 = lrx_ldg(wraps + 3 * g + 0);
            const int w1 = lrx_ldg(wraps + 3 * g + 1);
            const int w2 = lrx_ldg(wraps + 3 * g + 2);
            if ((w0 | w1 | w2) != 0) {
                const double dot = lrx_ldg(q_frac + 3 * p + 0) * static_cast<double>(w0)
                                 + lrx_ldg(q_frac + 3 * p + 1) * static_cast<double>(w1)
                                 + lrx_ldg(q_frac + 3 * p + 2) * static_cast<double>(w2);
                if (dot != 0.0) sincospi((prep_y ? -2.0 : 2.0) * dot, &ph.im, &ph.re);
            }
        }
        if (!prep_y) {
            sm_lx[ko_load][d_load] = loc;
            sm_phx[ko_load][d_load] = ph;
        } else {
            sm_ly[ko_load][d_load] = loc;
            sm_phy[ko_load][d_load] = ph;
        }
    }
}

template <typename T>
__device__ __forceinline__ void lrx_lg_project_impl(
    const T* __restrict__ plus,
    const T* __restrict__ partner,
    const int* __restrict__ x_idx_ptr,
    const int* __restrict__ y_idx_ptr,
    const int* __restrict__ local_x,
    const int* __restrict__ local_y,
    const int* __restrict__ wraps,
    const int* __restrict__ op_offsets,
    const int* __restrict__ op_ids,
    const int* __restrict__ op_anti,
    const int* __restrict__ parent_mode,
    const double* __restrict__ parent_scale,
    const double* __restrict__ q_frac,
    const int* __restrict__ q2_int,
    T* __restrict__ w_out,
    T* __restrict__ wt_out,
    int ml, int nl, int m_global, int partner_transposed) {

    const int p = static_cast<int>(blockIdx.z);
    const int i0 = static_cast<int>(blockIdx.y) * LRX_LG_BM;
    const int j0 = static_cast<int>(blockIdx.x) * LRX_LG_BN;
    const int t = static_cast<int>(threadIdx.x);
    const int tx = t & 31;
    const int ty = t >> 5;
    const int j = j0 + tx;
    const bool j_ok = (j < nl);

    const int x_rank = lrx_ldg(x_idx_ptr);
    const int y_rank = lrx_ldg(y_idx_ptr);
    const int mode = lrx_ldg(parent_mode + p);
    const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
    const T* __restrict__ p_plus = plus + p_off;
    const T* __restrict__ p_part = (partner_transposed && (x_rank == y_rank)) ? p_plus : (partner + p_off);

    // Bank-conflict-free XOR-swizzled 32x32 transpose staging tile(s) for partner_transposed == 1:
    // element (dj, di) lives at sm_part[b][dj][di ^ dj], giving 0 bank conflicts on both 64-bit
    // (lrx_z32) and 128-bit (lrx_z64) row-write / col-read transactions.
    // On CUDA sm_80+, 2 ping-pong buffers (37.0 KiB total for f64) enable 4 CTAs/SM (50% Occ)
    // with cp.async overlap; on ROCm LDS (64 KiB/CU), f64 keeps 1 buffer (21.5 KiB) for 2+ CTAs/CU.
#if LRX_LG_HAS_CP_ASYNC
    constexpr int kPartBufs = 2;
#else
    constexpr int kPartBufs = (sizeof(T) == 8) ? 2 : 1;
#endif
    __shared__ T sm_part[kPartBufs][LRX_LG_BN][LRX_LG_BM];

    // Fast uniform paths for identity-only parents (mode 3: copy, mode 5: fixed-q average).
    if (mode == 3 || mode == 5) {
        if (partner_transposed) {
            const int i_l = i0 + tx;
            if (i_l < ml) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int dj = ty + 8 * r;
                    const int j_l = j0 + dj;
                    if (j_l < nl) {
                        const long long off = static_cast<long long>(j_l) * ml + i_l;
#if LRX_LG_HAS_CP_ASYNC
                        lrx_lg_cp_async(&sm_part[0][dj][tx ^ dj], p_part + off);
#else
                        sm_part[0][dj][tx ^ dj] = lrx_from_z64(lrx_load_z(p_part, off), p_part);
#endif
                    }
                }
            }
#if LRX_LG_HAS_CP_ASYNC
            lrx_lg_cp_commit();
            lrx_lg_cp_wait_all();
#endif
            __syncthreads();
        }
        if (j_ok) {
            lrx_z64 vp[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                vp[r] = (i < ml) ? lrx_load_z(p_plus, static_cast<long long>(i) * nl + j) : lrx_z64{0.0, 0.0};
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int di = ty + 8 * r;
                const int i = i0 + di;
                if (i < ml) {
                    const long long dst = static_cast<long long>(i) * nl + j;
                    const lrx_z64 vt = partner_transposed ? lrx_to_z64(sm_part[0][tx][di ^ tx])
                                                          : lrx_load_z(p_part, dst);
                    if (mode == 3) {
                        lrx_store_z(w_out + p_off, dst, vp[r]);
                        lrx_store_z(wt_out + p_off, dst, vt);
                    } else {
                        const lrx_z64 avg{0.5 * (vp[r].re + vt.re), 0.5 * (vp[r].im + vt.im)};
                        lrx_store_z(w_out + p_off, dst, avg);
                        lrx_store_z(wt_out + p_off, dst, avg);
                    }
                }
            }
        }
        return;
    }

    __shared__ int sm_lx[LRX_LG_KO][LRX_LG_BM];
    __shared__ int sm_ly[LRX_LG_KO][LRX_LG_BN];
    __shared__ lrx_z64 sm_phx[LRX_LG_KO][LRX_LG_BM];
    __shared__ lrx_z64 sm_phy[LRX_LG_KO][LRX_LG_BN];
    __shared__ int sm_anti[LRX_LG_KO];

    const int k_begin = lrx_ldg(op_offsets + p);
    const int k_end = lrx_ldg(op_offsets + p + 1);
    const int x_base = x_rank * ml + i0;
    const int y_base = y_rank * nl + j0;
    const long long m_g = static_cast<long long>(m_global);

    // KO = 4: warps 0..3 prep x (ko = 0..3, d = 0..31), warps 4..7 prep y concurrently!
    const bool i_l_ok = (i0 + tx < ml);

    if (mode == 2) {
        // Paired-TRIM with trivial +1 phases (e.g. Gamma / even 2*q): zero trig, zero wraps reads.
        lrx_z64 acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[r].re = 0.0; acc[r].im = 0.0; }

        for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
            const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
            const int ko_load = (t >> 5) & (LRX_LG_KO - 1);
            const bool prep_y = (t >= LRX_LG_KO * 32);
            const int d_load = t & 31;
            if (ko_load < k_cnt) {
                const int s = lrx_ldg(op_ids + k0 + ko_load);
                const long long row_s = static_cast<long long>(s) * m_g;
                if (!prep_y) {
                    sm_lx[ko_load][d_load] = (i0 + d_load < ml) ? lrx_ldg(local_x + row_s + x_base + d_load) : 0;
                } else {
                    sm_ly[ko_load][d_load] = (j0 + d_load < nl) ? lrx_ldg(local_y + row_s + y_base + d_load) : 0;
                }
            }
            __syncthreads();

            if (partner_transposed) {
                if constexpr (kPartBufs == 2) {
                    lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, 0, j0, ml, nl, tx, ty, i_l_ok);
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int cur = ko & 1;
#if LRX_LG_HAS_CP_ASYNC
                        lrx_lg_cp_wait_all();
#endif
                        __syncthreads();
                        if (ko + 1 < k_cnt)
                            lrx_lg_issue_part(sm_part[cur ^ 1], p_part, sm_lx, sm_ly, ko + 1, j0, ml, nl, tx, ty, i_l_ok);
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            lrx_z64 vp[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                vp[r] = (i0 + di < ml)
                                    ? lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly)
                                    : lrx_z64{0.0, 0.0};
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const lrx_z64 vt = lrx_to_z64((&sm_part[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM)[di ^ tx]);
                                    acc[r].re += vp[r].re + vt.re;
                                    acc[r].im += vp[r].im + vt.im;
                                }
                            }
                        }
                    }
                    if (k0 + LRX_LG_KO < k_end) __syncthreads();
                } else {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, ko, j0, ml, nl, tx, ty, i_l_ok);
                        __syncthreads();
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            lrx_z64 vp[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                vp[r] = (i0 + di < ml)
                                    ? lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly)
                                    : lrx_z64{0.0, 0.0};
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const lrx_z64 vt = lrx_to_z64(sm_part[0][tx][di ^ tx]);
                                    acc[r].re += vp[r].re + vt.re;
                                    acc[r].im += vp[r].im + vt.im;
                                }
                            }
                        }
                        if (ko + 1 < k_cnt || k0 + LRX_LG_KO < k_end) __syncthreads();
                    }
                }
            } else {
                if (j_ok) {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int ly = sm_ly[ko][tx];
#pragma unroll
                        for (int r0 = 0; r0 < 4; r0 += 2) {
                            const int di0 = ty + 8 * r0, di1 = ty + 8 * (r0 + 1);
                            const bool ok0 = (i0 + di0 < ml), ok1 = (i0 + di1 < ml);
                            const long long id0 = ok0 ? (static_cast<long long>(sm_lx[ko][di0]) * nl + ly) : 0;
                            const long long id1 = ok1 ? (static_cast<long long>(sm_lx[ko][di1]) * nl + ly) : 0;
                            const lrx_z64 vp0 = ok0 ? lrx_load_z(p_plus, id0) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vt0 = ok0 ? lrx_load_z(p_part, id0) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vp1 = ok1 ? lrx_load_z(p_plus, id1) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vt1 = ok1 ? lrx_load_z(p_part, id1) : lrx_z64{0.0, 0.0};
                            if (ok0) { acc[r0].re += vp0.re + vt0.re; acc[r0].im += vp0.im + vt0.im; }
                            if (ok1) { acc[r0 + 1].re += vp1.re + vt1.re; acc[r0 + 1].im += vp1.im + vt1.im; }
                        }
                    }
                }
                if (k0 + LRX_LG_KO < k_end) __syncthreads();
            }
        }

        if (j_ok) {
            const double scale = lrx_ldg(parent_scale + p);
            T* __restrict__ o_w = w_out + p_off;
            T* __restrict__ o_wt = wt_out + p_off;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                if (i < ml) {
                    const lrx_z64 out{acc[r].re * scale, acc[r].im * scale};
                    const long long dst = static_cast<long long>(i) * nl + j;
                    lrx_store_z(o_w, dst, out);
                    lrx_store_z(o_wt, dst, out);
                }
            }
        }
        return;
    }

    if (mode == 1) {
        // Paired-TRIM with signed +/-1 phases: pure integer parity, zero trig.
        const long long q2_0 = static_cast<long long>(lrx_ldg(q2_int + 3 * p + 0));
        const long long q2_1 = static_cast<long long>(lrx_ldg(q2_int + 3 * p + 1));
        const long long q2_2 = static_cast<long long>(lrx_ldg(q2_int + 3 * p + 2));
        lrx_z64 acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[r].re = 0.0; acc[r].im = 0.0; }

        for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
            const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
            const int ko_load = (t >> 5) & (LRX_LG_KO - 1);
            const bool prep_y = (t >= LRX_LG_KO * 32);
            const int d_load = t & 31;
            if (ko_load < k_cnt) {
                const int s = lrx_ldg(op_ids + k0 + ko_load);
                const long long row_s = static_cast<long long>(s) * m_g;
                if (!prep_y) {
                    if (i0 + d_load < ml) {
                        const long long gx = row_s + x_base + d_load;
                        sm_lx[ko_load][d_load] = lrx_ldg(local_x + gx);
                        const long long par = (static_cast<long long>(lrx_ldg(wraps + 3 * gx + 0)) * q2_0
                                             + static_cast<long long>(lrx_ldg(wraps + 3 * gx + 1)) * q2_1
                                             + static_cast<long long>(lrx_ldg(wraps + 3 * gx + 2)) * q2_2) & 1LL;
                        sm_phx[ko_load][d_load].re = par ? -1.0 : 1.0;
                    } else {
                        sm_lx[ko_load][d_load] = 0;
                        sm_phx[ko_load][d_load].re = 1.0;
                    }
                } else {
                    if (j0 + d_load < nl) {
                        const long long gy = row_s + y_base + d_load;
                        sm_ly[ko_load][d_load] = lrx_ldg(local_y + gy);
                        const long long par = (static_cast<long long>(lrx_ldg(wraps + 3 * gy + 0)) * q2_0
                                             + static_cast<long long>(lrx_ldg(wraps + 3 * gy + 1)) * q2_1
                                             + static_cast<long long>(lrx_ldg(wraps + 3 * gy + 2)) * q2_2) & 1LL;
                        sm_phy[ko_load][d_load].re = par ? -1.0 : 1.0;
                    } else {
                        sm_ly[ko_load][d_load] = 0;
                        sm_phy[ko_load][d_load].re = 1.0;
                    }
                }
            }
            __syncthreads();

            if (partner_transposed) {
                if constexpr (kPartBufs == 2) {
                    lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, 0, j0, ml, nl, tx, ty, i_l_ok);
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int cur = ko & 1;
#if LRX_LG_HAS_CP_ASYNC
                        lrx_lg_cp_wait_all();
#endif
                        __syncthreads();
                        if (ko + 1 < k_cnt)
                            lrx_lg_issue_part(sm_part[cur ^ 1], p_part, sm_lx, sm_ly, ko + 1, j0, ml, nl, tx, ty, i_l_ok);
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            const double sy = sm_phy[ko][tx].re;
                            lrx_z64 vp[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                vp[r] = (i0 + di < ml)
                                    ? lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly)
                                    : lrx_z64{0.0, 0.0};
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const double sgn = sm_phx[ko][di].re * sy;
                                    const lrx_z64 vt = lrx_to_z64((&sm_part[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM)[di ^ tx]);
                                    acc[r].re = fma(sgn, vp[r].re + vt.re, acc[r].re);
                                    acc[r].im = fma(sgn, vp[r].im + vt.im, acc[r].im);
                                }
                            }
                        }
                    }
                    if (k0 + LRX_LG_KO < k_end) __syncthreads();
                } else {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, ko, j0, ml, nl, tx, ty, i_l_ok);
                        __syncthreads();
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            const double sy = sm_phy[ko][tx].re;
                            lrx_z64 vp[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                vp[r] = (i0 + di < ml)
                                    ? lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly)
                                    : lrx_z64{0.0, 0.0};
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const double sgn = sm_phx[ko][di].re * sy;
                                    const lrx_z64 vt = lrx_to_z64(sm_part[0][tx][di ^ tx]);
                                    acc[r].re = fma(sgn, vp[r].re + vt.re, acc[r].re);
                                    acc[r].im = fma(sgn, vp[r].im + vt.im, acc[r].im);
                                }
                            }
                        }
                        if (ko + 1 < k_cnt || k0 + LRX_LG_KO < k_end) __syncthreads();
                    }
                }
            } else {
                if (j_ok) {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int ly = sm_ly[ko][tx];
                        const double sy = sm_phy[ko][tx].re;
#pragma unroll
                        for (int r0 = 0; r0 < 4; r0 += 2) {
                            const int di0 = ty + 8 * r0, di1 = ty + 8 * (r0 + 1);
                            const bool ok0 = (i0 + di0 < ml), ok1 = (i0 + di1 < ml);
                            const long long id0 = ok0 ? (static_cast<long long>(sm_lx[ko][di0]) * nl + ly) : 0;
                            const long long id1 = ok1 ? (static_cast<long long>(sm_lx[ko][di1]) * nl + ly) : 0;
                            const lrx_z64 vp0 = ok0 ? lrx_load_z(p_plus, id0) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vt0 = ok0 ? lrx_load_z(p_part, id0) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vp1 = ok1 ? lrx_load_z(p_plus, id1) : lrx_z64{0.0, 0.0};
                            const lrx_z64 vt1 = ok1 ? lrx_load_z(p_part, id1) : lrx_z64{0.0, 0.0};
                            if (ok0) {
                                const double sgn = sm_phx[ko][di0].re * sy;
                                acc[r0].re = fma(sgn, vp0.re + vt0.re, acc[r0].re);
                                acc[r0].im = fma(sgn, vp0.im + vt0.im, acc[r0].im);
                            }
                            if (ok1) {
                                const double sgn = sm_phx[ko][di1].re * sy;
                                acc[r0 + 1].re = fma(sgn, vp1.re + vt1.re, acc[r0 + 1].re);
                                acc[r0 + 1].im = fma(sgn, vp1.im + vt1.im, acc[r0 + 1].im);
                            }
                        }
                    }
                }
                if (k0 + LRX_LG_KO < k_end) __syncthreads();
            }
        }

        if (j_ok) {
            const double scale = lrx_ldg(parent_scale + p);
            T* __restrict__ o_w = w_out + p_off;
            T* __restrict__ o_wt = wt_out + p_off;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                if (i < ml) {
                    const lrx_z64 out{acc[r].re * scale, acc[r].im * scale};
                    const long long dst = static_cast<long long>(i) * nl + j;
                    lrx_store_z(o_w, dst, out);
                    lrx_store_z(o_wt, dst, out);
                }
            }
        }
        return;
    }

    // Separate mode == 4 (general + fixed_q_trs: single accumulator acc[4], 16 regs) from mode == 0
    // (general: dual accumulators acc_w[4], acc_wt[4], 32 regs) so mode 4 never holds dead regs
    // and mode 0 avoids an inner fixed_trs branch.
    if (mode == 4) {
        lrx_z64 acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[r].re = 0.0; acc[r].im = 0.0; }

        for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
            const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
            lrx_lg_prep_general(sm_lx, sm_ly, sm_phx, sm_phy, sm_anti,
                                local_x, local_y, wraps, op_ids, op_anti, q_frac,
                                p, k0, k_cnt, i0, j0, x_rank, y_rank, ml, nl, m_global);
            __syncthreads();

            if (partner_transposed) {
                if constexpr (kPartBufs == 2) {
                    lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, 0, j0, ml, nl, tx, ty, i_l_ok);
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int cur = ko & 1;
#if LRX_LG_HAS_CP_ASYNC
                        lrx_lg_cp_wait_all();
#endif
                        __syncthreads();
                        if (ko + 1 < k_cnt)
                            lrx_lg_issue_part(sm_part[cur ^ 1], p_part, sm_lx, sm_ly, ko + 1, j0, ml, nl, tx, ty, i_l_ok);
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            const lrx_z64 phy = sm_phy[ko][tx];
                            const T* const sp_row = &sm_part[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM;
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const lrx_z64 vp = lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly);
                                    const lrx_z64 phx = sm_phx[ko][di];
                                    const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                                    const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                                    const lrx_z64 vt = lrx_to_z64(sp_row[di ^ tx]);
                                    lrx_cmac(acc[r], pr, pi, vp);
                                    lrx_cmac_conj_phi(acc[r], pr, pi, vt);
                                }
                            }
                        }
                    }
                    if (k0 + LRX_LG_KO < k_end) __syncthreads();
                } else {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, ko, j0, ml, nl, tx, ty, i_l_ok);
                        __syncthreads();
                        if (j_ok) {
                            const int ly = sm_ly[ko][tx];
                            const lrx_z64 phy = sm_phy[ko][tx];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int di = ty + 8 * r;
                                if (i0 + di < ml) {
                                    const lrx_z64 vp = lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly);
                                    const lrx_z64 phx = sm_phx[ko][di];
                                    const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                                    const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                                    const lrx_z64 vt = lrx_to_z64(sm_part[0][tx][di ^ tx]);
                                    lrx_cmac(acc[r], pr, pi, vp);
                                    lrx_cmac_conj_phi(acc[r], pr, pi, vt);
                                }
                            }
                        }
                        if (ko + 1 < k_cnt || k0 + LRX_LG_KO < k_end) __syncthreads();
                    }
                }
            } else {
                if (j_ok) {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int ly = sm_ly[ko][tx];
                        const lrx_z64 phy = sm_phy[ko][tx];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const long long idx_p = static_cast<long long>(sm_lx[ko][di]) * nl + ly;
                                const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                                const lrx_z64 vt = lrx_load_z(p_part, idx_p);
                                const lrx_z64 phx = sm_phx[ko][di];
                                const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                                const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                                lrx_cmac(acc[r], pr, pi, vp);
                                lrx_cmac_conj_phi(acc[r], pr, pi, vt);
                            }
                        }
                    }
                }
                if (k0 + LRX_LG_KO < k_end) __syncthreads();
            }
        }

        if (j_ok) {
            const double out_scale = 0.5 * lrx_ldg(parent_scale + p);
            T* __restrict__ o_w = w_out + p_off;
            T* __restrict__ o_wt = wt_out + p_off;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                if (i < ml) {
                    const lrx_z64 ow{acc[r].re * out_scale, acc[r].im * out_scale};
                    const long long dst = static_cast<long long>(i) * nl + j;
                    lrx_store_z(o_w, dst, ow);
                    lrx_store_z(o_wt, dst, ow);
                }
            }
        }
        return;
    }

    // General path: mode 0 (W_out and Wt_out distinct).
    lrx_z64 acc_w[4], acc_wt[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc_w[r].re = 0.0; acc_w[r].im = 0.0;
        acc_wt[r].re = 0.0; acc_wt[r].im = 0.0;
    }

    for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
        const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
        lrx_lg_prep_general(sm_lx, sm_ly, sm_phx, sm_phy, sm_anti,
                            local_x, local_y, wraps, op_ids, op_anti, q_frac,
                            p, k0, k_cnt, i0, j0, x_rank, y_rank, ml, nl, m_global);
        __syncthreads();

        if (partner_transposed) {
            if constexpr (kPartBufs == 2) {
                lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, 0, j0, ml, nl, tx, ty, i_l_ok);
                for (int ko = 0; ko < k_cnt; ++ko) {
                    const int cur = ko & 1;
#if LRX_LG_HAS_CP_ASYNC
                    lrx_lg_cp_wait_all();
#endif
                    __syncthreads();
                    if (ko + 1 < k_cnt)
                        lrx_lg_issue_part(sm_part[cur ^ 1], p_part, sm_lx, sm_ly, ko + 1, j0, ml, nl, tx, ty, i_l_ok);
                    if (j_ok) {
                        const int ly = sm_ly[ko][tx];
                        const lrx_z64 phy = sm_phy[ko][tx];
                        const int anti = sm_anti[ko];
                        const T* const sp_row = &sm_part[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const lrx_z64 vp = lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly);
                                const lrx_z64 phx = sm_phx[ko][di];
                                const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                                const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                                const lrx_z64 vt = lrx_to_z64(sp_row[di ^ tx]);
                                if (!anti) {
                                    lrx_cmac(acc_w[r], pr, pi, vp);
                                    lrx_cmac_conj_phi(acc_wt[r], pr, pi, vt);
                                } else {
                                    lrx_cmac_conj_phi(acc_w[r], pr, pi, vt);
                                    lrx_cmac(acc_wt[r], pr, pi, vp);
                                }
                            }
                        }
                    }
                }
                if (k0 + LRX_LG_KO < k_end) __syncthreads();
            } else {
                for (int ko = 0; ko < k_cnt; ++ko) {
                    lrx_lg_issue_part(sm_part[0], p_part, sm_lx, sm_ly, ko, j0, ml, nl, tx, ty, i_l_ok);
                    __syncthreads();
                    if (j_ok) {
                        const int ly = sm_ly[ko][tx];
                        const lrx_z64 phy = sm_phy[ko][tx];
                        const int anti = sm_anti[ko];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const lrx_z64 vp = lrx_load_z(p_plus, static_cast<long long>(sm_lx[ko][di]) * nl + ly);
                                const lrx_z64 phx = sm_phx[ko][di];
                                const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                                const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                                const lrx_z64 vt = lrx_to_z64(sm_part[0][tx][di ^ tx]);
                                if (!anti) {
                                    lrx_cmac(acc_w[r], pr, pi, vp);
                                    lrx_cmac_conj_phi(acc_wt[r], pr, pi, vt);
                                } else {
                                    lrx_cmac_conj_phi(acc_w[r], pr, pi, vt);
                                    lrx_cmac(acc_wt[r], pr, pi, vp);
                                }
                            }
                        }
                    }
                    if (ko + 1 < k_cnt || k0 + LRX_LG_KO < k_end) __syncthreads();
                }
            }
        } else {
            if (j_ok) {
                for (int ko = 0; ko < k_cnt; ++ko) {
                    const int ly = sm_ly[ko][tx];
                    const lrx_z64 phy = sm_phy[ko][tx];
                    const int anti = sm_anti[ko];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int di = ty + 8 * r;
                        if (i0 + di < ml) {
                            const long long idx_p = static_cast<long long>(sm_lx[ko][di]) * nl + ly;
                            const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                            const lrx_z64 vt = lrx_load_z(p_part, idx_p);
                            const lrx_z64 phx = sm_phx[ko][di];
                            const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                            const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                            if (!anti) {
                                lrx_cmac(acc_w[r], pr, pi, vp);
                                lrx_cmac_conj_phi(acc_wt[r], pr, pi, vt);
                            } else {
                                lrx_cmac_conj_phi(acc_w[r], pr, pi, vt);
                                lrx_cmac(acc_wt[r], pr, pi, vp);
                            }
                        }
                    }
                }
            }
            if (k0 + LRX_LG_KO < k_end) __syncthreads();
        }
    }

    if (j_ok) {
        const double scale = lrx_ldg(parent_scale + p);
        T* __restrict__ o_w = w_out + p_off;
        T* __restrict__ o_wt = wt_out + p_off;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = i0 + ty + 8 * r;
            if (i < ml) {
                const lrx_z64 ow{acc_w[r].re * scale, acc_w[r].im * scale};
                const lrx_z64 owt{acc_wt[r].re * scale, acc_wt[r].im * scale};
                const long long dst = static_cast<long long>(i) * nl + j;
                lrx_store_z(o_w, dst, ow);
                lrx_store_z(o_wt, dst, owt);
            }
        }
    }
}

extern "C" __global__ void LRX_LG_BOUNDS lrx_lg_project_z(
    const lrx_z64* __restrict__ plus, const lrx_z64* __restrict__ partner,
    const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,
    const int* __restrict__ local_x, const int* __restrict__ local_y,
    const int* __restrict__ wraps, const int* __restrict__ op_offsets,
    const int* __restrict__ op_ids, const int* __restrict__ op_anti,
    const int* __restrict__ parent_mode, const double* __restrict__ parent_scale,
    const double* __restrict__ q_frac, const int* __restrict__ q2_int,
    lrx_z64* __restrict__ w_out, lrx_z64* __restrict__ wt_out,
    int ml, int nl, int m_global, int partner_transposed) {
    lrx_lg_project_impl<lrx_z64>(
        plus, partner, x_idx_ptr, y_idx_ptr, local_x, local_y, wraps,
        op_offsets, op_ids, op_anti, parent_mode, parent_scale, q_frac, q2_int,
        w_out, wt_out, ml, nl, m_global, partner_transposed);
}

extern "C" __global__ void LRX_LG_BOUNDS lrx_lg_project_c(
    const lrx_z32* __restrict__ plus, const lrx_z32* __restrict__ partner,
    const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,
    const int* __restrict__ local_x, const int* __restrict__ local_y,
    const int* __restrict__ wraps, const int* __restrict__ op_offsets,
    const int* __restrict__ op_ids, const int* __restrict__ op_anti,
    const int* __restrict__ parent_mode, const double* __restrict__ parent_scale,
    const double* __restrict__ q_frac, const int* __restrict__ q2_int,
    lrx_z32* __restrict__ w_out, lrx_z32* __restrict__ wt_out,
    int ml, int nl, int m_global, int partner_transposed) {
    lrx_lg_project_impl<lrx_z32>(
        plus, partner, x_idx_ptr, y_idx_ptr, local_x, local_y, wraps,
        op_offsets, op_ids, op_anti, parent_mode, parent_scale, q_frac, q2_int,
        w_out, wt_out, ml, nl, m_global, partner_transposed);
}
