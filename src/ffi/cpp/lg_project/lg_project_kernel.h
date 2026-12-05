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
// thread), staging KO = 8 ops of 1D (lx, ly, phx, phy) in ~10 KiB of static shared memory.
// Grid: (ceil(nl / 32), ceil(ml / 32), B).

#define LRX_LG_BM 32
#define LRX_LG_BN 32
#define LRX_LG_KO 8
#define LRX_LG_NT 256

struct alignas(16) lrx_z64 { double re, im; };
struct alignas(8)  lrx_z32 { float  re, im; };

__device__ __forceinline__ lrx_z64 lrx_load_z(const lrx_z64* p, long long idx) {
    return p[idx];
}
__device__ __forceinline__ lrx_z64 lrx_load_z(const lrx_z32* p, long long idx) {
    const lrx_z32 v = p[idx];
    lrx_z64 out;
    out.re = static_cast<double>(v.re);
    out.im = static_cast<double>(v.im);
    return out;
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

__device__ __forceinline__ void lrx_cmac(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma(-pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma( pi, v.re, acc.im));
}

__device__ __forceinline__ void lrx_cmac_conj_phi(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma( pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma(-pi, v.re, acc.im));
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

    const int x_rank = *x_idx_ptr;
    const int y_rank = *y_idx_ptr;
    const int mode = parent_mode[p];
    const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
    const T* __restrict__ p_plus = plus + p_off;
    const T* __restrict__ p_part = (partner_transposed && (x_rank == y_rank)) ? p_plus : (partner + p_off);
    T* __restrict__ o_w = w_out + p_off;
    T* __restrict__ o_wt = wt_out + p_off;

    // Bank-conflict-free 32x32 transpose staging tile for partner_transposed == 1:
    // stride-1 along di (write) and odd stride-33 along dj (read) give 0 bank
    // conflicts for 64-bit double loads/stores on both sm_80 (A100), sm_90 (H100),
    // and ROCm LDS, while keeping total static SMEM ~26.5 KiB (well below 48 KiB).
    __shared__ double sm_part_re[LRX_LG_BN][LRX_LG_BM + 1];
    __shared__ double sm_part_im[LRX_LG_BN][LRX_LG_BM + 1];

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
                        const lrx_z64 vt = lrx_load_z(p_part, static_cast<long long>(j_l) * ml + i_l);
                        sm_part_re[dj][tx] = vt.re;
                        sm_part_im[dj][tx] = vt.im;
                    }
                }
            }
            __syncthreads();
        }
        if (j_ok) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int di = ty + 8 * r;
                const int i = i0 + di;
                if (i < ml) {
                    const long long dst = static_cast<long long>(i) * nl + j;
                    const lrx_z64 vp = lrx_load_z(p_plus, dst);
                    lrx_z64 vt;
                    if (partner_transposed) {
                        vt.re = sm_part_re[tx][di];
                        vt.im = sm_part_im[tx][di];
                    } else {
                        vt = lrx_load_z(p_part, dst);
                    }
                    if (mode == 3) {
                        lrx_store_z(o_w, dst, vp);
                        lrx_store_z(o_wt, dst, vt);
                    } else {
                        lrx_z64 avg;
                        avg.re = 0.5 * (vp.re + vt.re);
                        avg.im = 0.5 * (vp.im + vt.im);
                        lrx_store_z(o_w, dst, avg);
                        lrx_store_z(o_wt, dst, avg);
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

    const int k_begin = op_offsets[p];
    const int k_end = op_offsets[p + 1];
    const double scale = parent_scale[p];
    const int x_base = x_rank * ml + i0;
    const int y_base = y_rank * nl + j0;
    const long long m_g = static_cast<long long>(m_global);

    const int ko_load = t >> 5;   // 0..7
    const int d_load = t & 31;    // 0..31

    if (mode == 2) {
        // Paired-TRIM with trivial +1 phases (e.g. Gamma / even 2*q): zero trig, zero wraps reads.
        lrx_z64 acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[r].re = 0.0; acc[r].im = 0.0; }

        for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
            const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
            if (ko_load < k_cnt) {
                const int s = op_ids[k0 + ko_load];
                const long long row_s = static_cast<long long>(s) * m_g;
                sm_lx[ko_load][d_load] = (i0 + d_load < ml) ? local_x[row_s + x_base + d_load] : 0;
                sm_ly[ko_load][d_load] = (j0 + d_load < nl) ? local_y[row_s + y_base + d_load] : 0;
            }
            __syncthreads();

            if (partner_transposed) {
                const bool i_l_ok = (i0 + tx < ml);
                for (int ko = 0; ko < k_cnt; ++ko) {
                    if (i_l_ok) {
                        const int lx_l = sm_lx[ko][tx];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int dj = ty + 8 * r;
                            if (j0 + dj < nl) {
                                const int ly_l = sm_ly[ko][dj];
                                const lrx_z64 vt = lrx_load_z(
                                    p_part, static_cast<long long>(ly_l) * ml + lx_l);
                                sm_part_re[dj][tx] = vt.re;
                                sm_part_im[dj][tx] = vt.im;
                            }
                        }
                    }
                    __syncthreads();

                    if (j_ok) {
                        const int ly = sm_ly[ko][tx];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const int lx = sm_lx[ko][di];
                                const long long idx_p = static_cast<long long>(lx) * nl + ly;
                                const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                                acc[r].re += vp.re + sm_part_re[tx][di];
                                acc[r].im += vp.im + sm_part_im[tx][di];
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (j_ok) {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int ly = sm_ly[ko][tx];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const int lx = sm_lx[ko][di];
                                const long long idx_p = static_cast<long long>(lx) * nl + ly;
                                const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                                const lrx_z64 vt = lrx_load_z(p_part, idx_p);
                                acc[r].re += vp.re + vt.re;
                                acc[r].im += vp.im + vt.im;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (j_ok) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                if (i < ml) {
                    lrx_z64 out;
                    out.re = acc[r].re * scale;
                    out.im = acc[r].im * scale;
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
        const long long q2_0 = static_cast<long long>(q2_int[3 * p + 0]);
        const long long q2_1 = static_cast<long long>(q2_int[3 * p + 1]);
        const long long q2_2 = static_cast<long long>(q2_int[3 * p + 2]);
        lrx_z64 acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) { acc[r].re = 0.0; acc[r].im = 0.0; }

        for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
            const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
            if (ko_load < k_cnt) {
                const int s = op_ids[k0 + ko_load];
                const long long row_s = static_cast<long long>(s) * m_g;
                if (i0 + d_load < ml) {
                    const long long gx = row_s + x_base + d_load;
                    sm_lx[ko_load][d_load] = local_x[gx];
                    const long long wx0 = static_cast<long long>(wraps[3 * gx + 0]);
                    const long long wx1 = static_cast<long long>(wraps[3 * gx + 1]);
                    const long long wx2 = static_cast<long long>(wraps[3 * gx + 2]);
                    const long long par = (wx0 * q2_0 + wx1 * q2_1 + wx2 * q2_2) & 1LL;
                    sm_phx[ko_load][d_load].re = par ? -1.0 : 1.0;
                } else {
                    sm_lx[ko_load][d_load] = 0;
                    sm_phx[ko_load][d_load].re = 1.0;
                }
                if (j0 + d_load < nl) {
                    const long long gy = row_s + y_base + d_load;
                    sm_ly[ko_load][d_load] = local_y[gy];
                    const long long wy0 = static_cast<long long>(wraps[3 * gy + 0]);
                    const long long wy1 = static_cast<long long>(wraps[3 * gy + 1]);
                    const long long wy2 = static_cast<long long>(wraps[3 * gy + 2]);
                    const long long par = (wy0 * q2_0 + wy1 * q2_1 + wy2 * q2_2) & 1LL;
                    sm_phy[ko_load][d_load].re = par ? -1.0 : 1.0;
                } else {
                    sm_ly[ko_load][d_load] = 0;
                    sm_phy[ko_load][d_load].re = 1.0;
                }
            }
            __syncthreads();

            if (partner_transposed) {
                const bool i_l_ok = (i0 + tx < ml);
                for (int ko = 0; ko < k_cnt; ++ko) {
                    if (i_l_ok) {
                        const int lx_l = sm_lx[ko][tx];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int dj = ty + 8 * r;
                            if (j0 + dj < nl) {
                                const int ly_l = sm_ly[ko][dj];
                                const lrx_z64 vt = lrx_load_z(
                                    p_part, static_cast<long long>(ly_l) * ml + lx_l);
                                sm_part_re[dj][tx] = vt.re;
                                sm_part_im[dj][tx] = vt.im;
                            }
                        }
                    }
                    __syncthreads();

                    if (j_ok) {
                        const int ly = sm_ly[ko][tx];
                        const double sy = sm_phy[ko][tx].re;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const int lx = sm_lx[ko][di];
                                const double sgn = sm_phx[ko][di].re * sy;
                                const long long idx_p = static_cast<long long>(lx) * nl + ly;
                                const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                                acc[r].re = fma(sgn, vp.re + sm_part_re[tx][di], acc[r].re);
                                acc[r].im = fma(sgn, vp.im + sm_part_im[tx][di], acc[r].im);
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (j_ok) {
                    for (int ko = 0; ko < k_cnt; ++ko) {
                        const int ly = sm_ly[ko][tx];
                        const double sy = sm_phy[ko][tx].re;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int di = ty + 8 * r;
                            if (i0 + di < ml) {
                                const int lx = sm_lx[ko][di];
                                const double sgn = sm_phx[ko][di].re * sy;
                                const long long idx_p = static_cast<long long>(lx) * nl + ly;
                                const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                                const lrx_z64 vt = lrx_load_z(p_part, idx_p);
                                acc[r].re = fma(sgn, vp.re + vt.re, acc[r].re);
                                acc[r].im = fma(sgn, vp.im + vt.im, acc[r].im);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (j_ok) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = i0 + ty + 8 * r;
                if (i < ml) {
                    lrx_z64 out;
                    out.re = acc[r].re * scale;
                    out.im = acc[r].im * scale;
                    const long long dst = static_cast<long long>(i) * nl + j;
                    lrx_store_z(o_w, dst, out);
                    lrx_store_z(o_wt, dst, out);
                }
            }
        }
        return;
    }

    // General path: mode 0 (general) and mode 4 (general + fixed_q_trs).
    const double q0 = q_frac[3 * p + 0];
    const double q1 = q_frac[3 * p + 1];
    const double q2 = q_frac[3 * p + 2];
    lrx_z64 acc_w[4], acc_wt[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc_w[r].re = 0.0; acc_w[r].im = 0.0;
        acc_wt[r].re = 0.0; acc_wt[r].im = 0.0;
    }

    for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
        const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
        if (t < k_cnt) {
            sm_anti[t] = op_anti[k0 + t];
        }
        if (ko_load < k_cnt) {
            const int s = op_ids[k0 + ko_load];
            const long long row_s = static_cast<long long>(s) * m_g;
            if (i0 + d_load < ml) {
                const long long gx = row_s + x_base + d_load;
                sm_lx[ko_load][d_load] = local_x[gx];
                const double dot_x = q0 * static_cast<double>(wraps[3 * gx + 0])
                                   + q1 * static_cast<double>(wraps[3 * gx + 1])
                                   + q2 * static_cast<double>(wraps[3 * gx + 2]);
                lrx_z64 ph;
                sincospi(2.0 * dot_x, &ph.im, &ph.re);
                sm_phx[ko_load][d_load] = ph;
            } else {
                sm_lx[ko_load][d_load] = 0;
                sm_phx[ko_load][d_load] = {1.0, 0.0};
            }
            if (j0 + d_load < nl) {
                const long long gy = row_s + y_base + d_load;
                sm_ly[ko_load][d_load] = local_y[gy];
                const double dot_y = q0 * static_cast<double>(wraps[3 * gy + 0])
                                   + q1 * static_cast<double>(wraps[3 * gy + 1])
                                   + q2 * static_cast<double>(wraps[3 * gy + 2]);
                lrx_z64 ph;
                sincospi(-2.0 * dot_y, &ph.im, &ph.re);
                sm_phy[ko_load][d_load] = ph;
            } else {
                sm_ly[ko_load][d_load] = 0;
                sm_phy[ko_load][d_load] = {1.0, 0.0};
            }
        }
        __syncthreads();

        if (partner_transposed) {
            const bool i_l_ok = (i0 + tx < ml);
            for (int ko = 0; ko < k_cnt; ++ko) {
                if (i_l_ok) {
                    const int lx_l = sm_lx[ko][tx];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int dj = ty + 8 * r;
                        if (j0 + dj < nl) {
                            const int ly_l = sm_ly[ko][dj];
                            const lrx_z64 vt = lrx_load_z(
                                p_part, static_cast<long long>(ly_l) * ml + lx_l);
                            sm_part_re[dj][tx] = vt.re;
                            sm_part_im[dj][tx] = vt.im;
                        }
                    }
                }
                __syncthreads();

                if (j_ok) {
                    const int ly = sm_ly[ko][tx];
                    const lrx_z64 phy = sm_phy[ko][tx];
                    const int anti = sm_anti[ko];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int di = ty + 8 * r;
                        if (i0 + di < ml) {
                            const int lx = sm_lx[ko][di];
                            const lrx_z64 phx = sm_phx[ko][di];
                            const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                            const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                            const long long idx_p = static_cast<long long>(lx) * nl + ly;
                            const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                            lrx_z64 vt;
                            vt.re = sm_part_re[tx][di];
                            vt.im = sm_part_im[tx][di];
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
                __syncthreads();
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
                            const int lx = sm_lx[ko][di];
                            const lrx_z64 phx = sm_phx[ko][di];
                            const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                            const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                            const long long idx_p = static_cast<long long>(lx) * nl + ly;
                            const lrx_z64 vp = lrx_load_z(p_plus, idx_p);
                            const lrx_z64 vt = lrx_load_z(p_part, idx_p);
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
            __syncthreads();
        }
    }

    if (j_ok) {
        const bool fixed_trs = (mode == 4);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = i0 + ty + 8 * r;
            if (i < ml) {
                lrx_z64 ow, owt;
                ow.re = acc_w[r].re * scale;
                ow.im = acc_w[r].im * scale;
                owt.re = acc_wt[r].re * scale;
                owt.im = acc_wt[r].im * scale;
                if (fixed_trs) {
                    lrx_z64 avg;
                    avg.re = 0.5 * (ow.re + owt.re);
                    avg.im = 0.5 * (ow.im + owt.im);
                    ow = avg;
                    owt = avg;
                }
                const long long dst = static_cast<long long>(i) * nl + j;
                lrx_store_z(o_w, dst, ow);
                lrx_store_z(o_wt, dst, owt);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(LRX_LG_NT) lrx_lg_project_z(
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

extern "C" __global__ void __launch_bounds__(LRX_LG_NT) lrx_lg_project_c(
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
