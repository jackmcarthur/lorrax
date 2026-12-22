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
//       With pre-sum active (use_presum == 1), S = plus + partner is formed once in wt_out
//       before projection, halving gather HBM traffic and eliminating PART_T SMEM/barriers.
//     mode 2 (paired-TRIM trivial +1, e.g. Gamma; CSR lists unitary ops only):
//       W_out = Wt_out = scale * sum_{u} (plus[lx,ly] + partner[lx,ly]).
//       Uses the same pre-sum S = plus + partner fast path when use_presum == 1.
//     mode 3 (identity copy):
//       W_out = plus, Wt_out = partner.
//     mode 4 (general + fixed_q_trs): mode 0 followed by avg = 0.5*(W_out + Wt_out) to both.
//     mode 5 (identity + fixed_q_trs): avg = 0.5*(plus + partner) to both.
//   Bit 3 (LRX_LG_SKIP_WT_BIT = 8) in parent_mode[p] marks wt_out as unused by downstream
//   kconv (needs_wt == false), skipping wt_out stores (and the post-project TRIM copy).
//
// PART_T == true (partner_transposed == 1, square shards ml == nl only):
//   partner holds the raw un-transposed tile received from rank (y, x) (and on diagonal ranks
//   x == y, plus itself is read), so partner[p, lx, ly] is read at (ly, lx) through a
//   bank-conflict-free XOR-swizzled 32x16 SMEM transpose tile (double-buffered cp.async on sm_80+).
// PART_T == false allocates zero transpose SMEM (~7.5 KiB total metadata SMEM).
//
// Tiling: 16x32 output tile per block of 256 threads (tx = 0..31 along j, ty = 0..7, 2 rows per
// thread -> <= 16 acc regs), KO = 8 ops staged per batch, <= 64 regs, 0 stack/spills, 4+ CTAs/SM.
// Grid: (ceil(nl / 32), ceil(ml / 16), B).

#define LRX_LG_BM 16
#define LRX_LG_BN 32
#define LRX_LG_KO 8
#define LRX_LG_NT 256
#define LRX_LG_MODE_MASK 7
#define LRX_LG_SKIP_WT_BIT 8

#if defined(__CUDA_ARCH__)
#define LRX_LG_BOUNDS __launch_bounds__(LRX_LG_NT, 4)
#define LRX_LG_BOUNDS_PT0 __launch_bounds__(LRX_LG_NT, 4)
#define LRX_LG_BOUNDS_PT1 __launch_bounds__(LRX_LG_NT, 4)
#else
#define LRX_LG_BOUNDS __launch_bounds__(LRX_LG_NT, 2)
#if defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC_RTC__)
// 4 waves/SIMD (128 VGPR cap -> 0 B scratch spill on gfx90a; 6 waves/SIMD spilled 76 B/thr).
#define LRX_LG_BOUNDS_PT0 __launch_bounds__(LRX_LG_NT, 4)
#else
#define LRX_LG_BOUNDS_PT0 __launch_bounds__(LRX_LG_NT, 2)
#endif
#define LRX_LG_BOUNDS_PT1 __launch_bounds__(LRX_LG_NT, 2)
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
__device__ __forceinline__ void lrx_store_z(lrx_z64* p, long long idx, lrx_z64 v) { p[idx] = v; }
__device__ __forceinline__ void lrx_store_z(lrx_z32* p, long long idx, lrx_z64 v) {
    p[idx] = lrx_z32{static_cast<float>(v.re), static_cast<float>(v.im)};
}

#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
typedef double lrx_nt_v2f64 __attribute__((ext_vector_type(2), __may_alias__));
typedef float  lrx_nt_v2f32 __attribute__((ext_vector_type(2), __may_alias__));
static_assert(sizeof(lrx_nt_v2f64) == sizeof(lrx_z64) && alignof(lrx_nt_v2f64) == alignof(lrx_z64),
              "lrx_nt_v2f64 must match lrx_z64 size and 16B alignment");
static_assert(sizeof(lrx_nt_v2f32) == sizeof(lrx_z32) && alignof(lrx_nt_v2f32) == alignof(lrx_z32),
              "lrx_nt_v2f32 must match lrx_z32 size and 8B alignment");
#endif

// Non-temporal (SLC) complex stores for write-only w_out/wt_out in lrx_lg_project_impl ONLY
// (never in lrx_lg_presum_impl, whose sum_out is immediately read by project).
__device__ __forceinline__ void lrx_store_z_nt(lrx_z64* p, long long idx, lrx_z64 v) {
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    const lrx_nt_v2f64 vec = {v.re, v.im};
    __builtin_nontemporal_store(vec, reinterpret_cast<lrx_nt_v2f64*>(p + idx));
#else
    p[idx] = v;
#endif
}
__device__ __forceinline__ void lrx_store_z_nt(lrx_z32* p, long long idx, lrx_z64 v) {
#if defined(__AMDGCN__) && defined(__HIP_DEVICE_COMPILE__)
    const lrx_nt_v2f32 vec = {static_cast<float>(v.re), static_cast<float>(v.im)};
    __builtin_nontemporal_store(vec, reinterpret_cast<lrx_nt_v2f32*>(p + idx));
#else
    p[idx] = lrx_z32{static_cast<float>(v.re), static_cast<float>(v.im)};
#endif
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

// Tight inline (sin(2*pi*dot), cos(2*pi*dot)) via exact quadrant reduction 4*dot = q + v
// (v in [-0.5, 0.5], |a| <= pi/4) + degree-17/16 Taylor with Cody-Waite (pi/2)_hi + (pi/2)_lo:
// |err| < 1.2e-16 (< 0.54 ULP) across [-1e4, 1e4], exact at quarter turns, ~8 regs, 0 stack/calls.
__device__ __forceinline__ void lrx_sincospi2(double dot, double* s_out, double* c_out) {
    const double t = 4.0 * dot;
    const double qd = rint(t);
    const double v = t - qd;
    const double v2 = v * v;
    const long long q = static_cast<long long>(qd);
    double ps = 6.06693573110619553e-12;
    ps = fma(ps, v2, -6.68803510981146768e-10);
    ps = fma(ps, v2,  5.69217292196792668e-08);
    ps = fma(ps, v2, -3.59884323521208518e-06);
    ps = fma(ps, v2,  1.60441184787359829e-04);
    ps = fma(ps, v2, -4.68175413531868832e-03);
    ps = fma(ps, v2,  7.96926262461670476e-02);
    ps = fma(ps, v2, -6.45964097506246282e-01);
    const double s = fma(v, 1.57079632679489656e+00, fma(v, 6.12323399573676604e-17, v * v2 * ps));
    double pc = 6.56596311497947280e-11;
    pc = fma(pc, v2, -6.38660308379185209e-09);
    pc = fma(pc, v2,  4.71087477881817174e-07);
    pc = fma(pc, v2, -2.52020423730606066e-05);
    pc = fma(pc, v2,  9.19260274839426585e-04);
    pc = fma(pc, v2, -2.08634807633529609e-02);
    pc = fma(pc, v2,  2.53669507901048030e-01);
    pc = fma(pc, v2, -1.23370055013616975e+00);
    const double c = fma(pc, v2, 1.0);
    const double r0 = (q & 1LL) ? -s : c;
    const double i0 = (q & 1LL) ?  c : s;
    const double neg = (q & 2LL) ? -1.0 : 1.0;
    *c_out = r0 * neg;
    *s_out = i0 * neg;
}

__device__ __forceinline__ void lrx_cmac(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma(-pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma( pi, v.re, acc.im));
}
__device__ __forceinline__ void lrx_cmac_conj_phi(lrx_z64& acc, double pr, double pi, lrx_z64 v) {
    acc.re = fma(pr, v.re, fma( pi, v.im, acc.re));
    acc.im = fma(pr, v.im, fma(-pi, v.re, acc.im));
}

constexpr int kLgPartBufs = 2;

template <typename T, bool PART_T>
struct lrx_lg_part_buf {
    T buf[kLgPartBufs][LRX_LG_BN][LRX_LG_BM];
};
template <typename T>
struct lrx_lg_part_buf<T, false> {
    unsigned char unused;
};

template <typename T, bool PART_T>
struct lrx_lg_single_buf {
    T buf[LRX_LG_BN][LRX_LG_BM];
};
template <typename T>
struct lrx_lg_single_buf<T, false> {
    unsigned char unused;
};

#if !LRX_LG_HAS_CP_ASYNC
// Software-pipelined ping-pong global prefetch -> register -> disjoint LDS store for ROCm
// (where cp.async is unavailable): overlaps ko+1 global loads with ko LDS reads + phase/CMAC.
template <typename T>
__device__ __forceinline__ void lrx_lg_prefetch_part(
    T (&pref)[2], const T* __restrict__ p_part,
    const int (&sm_lx)[LRX_LG_KO][LRX_LG_BM], const int (&sm_ly)[LRX_LG_KO][LRX_LG_BN],
    int ko, int i0, int j0, int ml, int nl, int t) {
    const int di_l = t & 15;
    const int dj_base = t >> 4;
    if (i0 + di_l < ml) {
        const int lx_l = sm_lx[ko][di_l];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dj = dj_base + 16 * r;
            if (j0 + dj < nl) {
                const int ly_l = sm_ly[ko][dj];
                const long long off = static_cast<long long>(ly_l) * ml + lx_l;
                pref[r] = lrx_from_z64(lrx_load_z(p_part, off), p_part);
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ void lrx_lg_store_part(
    T (&dst)[LRX_LG_BN][LRX_LG_BM], const T (&pref)[2],
    int i0, int j0, int ml, int nl, int t) {
    const int di_l = t & 15;
    const int dj_base = t >> 4;
    if (i0 + di_l < ml) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dj = dj_base + 16 * r;
            if (j0 + dj < nl) dst[dj][di_l ^ (dj & 15)] = pref[r];
        }
    }
}
#else
// Stage 32x16 transposed partner tile for op `ko` into XOR-swizzled SMEM:
// element (dj, di) lives at dst[dj][di ^ (dj & 15)] -> 0 bank conflicts on both c64 & c128.
// Each half-warp (16 lanes, di = t & 15) reads 16 adjacent lx elements of one ly row (coalesced).
template <typename T>
__device__ __forceinline__ void lrx_lg_issue_part(
    T (&dst)[LRX_LG_BN][LRX_LG_BM], const T* __restrict__ p_part,
    const int (&sm_lx)[LRX_LG_KO][LRX_LG_BM], const int (&sm_ly)[LRX_LG_KO][LRX_LG_BN],
    int ko, int i0, int j0, int ml, int nl, int t) {
    const int di_l = t & 15;
    const int dj_base = t >> 4;
    if (i0 + di_l < ml) {
        const int lx_l = sm_lx[ko][di_l];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dj = dj_base + 16 * r;
            if (j0 + dj < nl) {
                const int ly_l = sm_ly[ko][dj];
                const long long off = static_cast<long long>(ly_l) * ml + lx_l;
                lrx_lg_cp_async(&dst[dj][di_l ^ (dj & 15)], p_part + off);
            }
        }
    }
    lrx_lg_cp_commit();
}
#endif

struct lrx_lg_meta {
    int lx[LRX_LG_KO][LRX_LG_BM];
    int ly[LRX_LG_KO][LRX_LG_BN];
    lrx_z64 phx[LRX_LG_KO][LRX_LG_BM];
    lrx_z64 phy[LRX_LG_KO][LRX_LG_BN];
    int anti[LRX_LG_KO];
    union { double qf[3]; int q2[3]; };
};

template <typename T, int MODE, bool PART_T, bool PRESUM, typename PartBuf>
__device__ __forceinline__ void lrx_lg_run_ops(
    PartBuf& sm_part, lrx_lg_meta& sm,
    const T* __restrict__ p_plus, const T* __restrict__ p_part,
    const int* __restrict__ local_x, const int* __restrict__ local_y,
    const int* __restrict__ wraps, const int* __restrict__ op_offsets,
    const int* __restrict__ op_ids, const int* __restrict__ op_anti,
    const double* __restrict__ parent_scale, const double* __restrict__ q_frac,
    const int* __restrict__ q2_int,
    T* __restrict__ w_out, T* __restrict__ wt_out,
    int p, int i0, int j0, int x_rank, int y_rank, int ml, int nl, int m_global,
    bool skip_wt) {

    const int t = static_cast<int>(threadIdx.x);
    const int tx = t & 31, ty = t >> 5;
    const int j = j0 + tx;
    const bool j_ok = (j < nl);
    const int k_begin = lrx_ldg(op_offsets + p);
    const int k_end = lrx_ldg(op_offsets + p + 1);

    if constexpr (MODE == 1) {
        if (t < 3) sm.q2[t] = lrx_ldg(q2_int + 3 * p + t);
    } else if constexpr (MODE == 0 || MODE == 4) {
        if (t < 3) sm.qf[t] = lrx_ldg(q_frac + 3 * p + t);
    }
    if constexpr (MODE != 2) __syncthreads();

    lrx_z64 acc_w[2]  = {{0.0, 0.0}, {0.0, 0.0}};
    lrx_z64 acc_wt[2] = {{0.0, 0.0}, {0.0, 0.0}};

    auto accum_op = [&](int ko, const T* sp_row) {
        if (!j_ok) return;
        const int ly = sm.ly[ko][tx];
        const int di0 = ty, di1 = ty + 8;
        const bool ok0 = (i0 + di0 < ml), ok1 = (i0 + di1 < ml);
        const long long id0 = ok0 ? (static_cast<long long>(sm.lx[ko][di0]) * nl + ly) : 0;
        const long long id1 = ok1 ? (static_cast<long long>(sm.lx[ko][di1]) * nl + ly) : 0;
        if constexpr (PRESUM) {
            (void)p_part;
            (void)sp_row;
            const lrx_z64 vs0 = ok0 ? lrx_load_z(p_plus, id0) : lrx_z64{0.0, 0.0};
            const lrx_z64 vs1 = ok1 ? lrx_load_z(p_plus, id1) : lrx_z64{0.0, 0.0};
            if constexpr (MODE == 2) {
                if (ok0) { acc_w[0].re += vs0.re; acc_w[0].im += vs0.im; }
                if (ok1) { acc_w[1].re += vs1.re; acc_w[1].im += vs1.im; }
            } else {
                const double sy = sm.phy[ko][tx].re;
                if (ok0) {
                    const double sgn = sm.phx[ko][di0].re * sy;
                    acc_w[0].re = fma(sgn, vs0.re, acc_w[0].re);
                    acc_w[0].im = fma(sgn, vs0.im, acc_w[0].im);
                }
                if (ok1) {
                    const double sgn = sm.phx[ko][di1].re * sy;
                    acc_w[1].re = fma(sgn, vs1.re, acc_w[1].re);
                    acc_w[1].im = fma(sgn, vs1.im, acc_w[1].im);
                }
            }
            return;
        }
        // Prefetch both rows' global loads upfront BEFORE dependent phase/MAC arithmetic.
        const int anti_op = (MODE == 0) ? sm.anti[ko] : 0;
        const bool need_vp = (MODE != 0) || (!skip_wt) || (!anti_op);
        const bool need_vt = (MODE != 0) || (!skip_wt) || (anti_op != 0);
        const lrx_z64 vp0 = (ok0 && need_vp) ? lrx_load_z(p_plus, id0) : lrx_z64{0.0, 0.0};
        lrx_z64 vt0_g{0.0, 0.0};
        if constexpr (!PART_T) vt0_g = (ok0 && need_vt) ? lrx_load_z(p_part, id0) : lrx_z64{0.0, 0.0};
        const lrx_z64 vp1 = (ok1 && need_vp) ? lrx_load_z(p_plus, id1) : lrx_z64{0.0, 0.0};
        lrx_z64 vt1_g{0.0, 0.0};
        if constexpr (!PART_T) {
            (void)sp_row;
            vt1_g = (ok1 && need_vt) ? lrx_load_z(p_part, id1) : lrx_z64{0.0, 0.0};
        }
        auto get_vt = [&](int di, lrx_z64 vg) -> lrx_z64 {
            if constexpr (PART_T) return lrx_to_z64(sp_row[di ^ (tx & 15)]);
            else return vg;
        };
        if constexpr (MODE == 2) {
            if (ok0) { const lrx_z64 vt = get_vt(di0, vt0_g); acc_w[0].re += vp0.re + vt.re; acc_w[0].im += vp0.im + vt.im; }
            if (ok1) { const lrx_z64 vt = get_vt(di1, vt1_g); acc_w[1].re += vp1.re + vt.re; acc_w[1].im += vp1.im + vt.im; }
        } else if constexpr (MODE == 1) {
            const double sy = sm.phy[ko][tx].re;
            if (ok0) {
                const double sgn = sm.phx[ko][di0].re * sy;
                const lrx_z64 vt = get_vt(di0, vt0_g);
                acc_w[0].re = fma(sgn, vp0.re + vt.re, acc_w[0].re);
                acc_w[0].im = fma(sgn, vp0.im + vt.im, acc_w[0].im);
            }
            if (ok1) {
                const double sgn = sm.phx[ko][di1].re * sy;
                const lrx_z64 vt = get_vt(di1, vt1_g);
                acc_w[1].re = fma(sgn, vp1.re + vt.re, acc_w[1].re);
                acc_w[1].im = fma(sgn, vp1.im + vt.im, acc_w[1].im);
            }
        } else {
            const lrx_z64 phy = sm.phy[ko][tx];
            auto step_row = [&](int r, int di, bool ok, lrx_z64 vp, lrx_z64 vg) {
                if (!ok) return;
                const lrx_z64 phx = sm.phx[ko][di];
                const double pr = fma(phx.re, phy.re, -(phx.im * phy.im));
                const double pi = fma(phx.re, phy.im,   phx.im * phy.re);
                if constexpr (MODE == 4) {
                    const lrx_z64 vt = get_vt(di, vg);
                    lrx_cmac(acc_w[r], pr, pi, vp);
                    lrx_cmac_conj_phi(acc_w[r], pr, pi, vt);
                } else {
                    if (!anti_op) {
                        lrx_cmac(acc_w[r], pr, pi, vp);
                        if (!skip_wt) {
                            const lrx_z64 vt = get_vt(di, vg);
                            lrx_cmac_conj_phi(acc_wt[r], pr, pi, vt);
                        }
                    } else {
                        const lrx_z64 vt = get_vt(di, vg);
                        lrx_cmac_conj_phi(acc_w[r], pr, pi, vt);
                        if (!skip_wt) lrx_cmac(acc_wt[r], pr, pi, vp);
                    }
                }
            };
            step_row(0, di0, ok0, vp0, vt0_g);
            step_row(1, di1, ok1, vp1, vt1_g);
        }
    };

    for (int k0 = k_begin; k0 < k_end; k0 += LRX_LG_KO) {
        const int k_cnt = (k_end - k0 < LRX_LG_KO) ? (k_end - k0) : LRX_LG_KO;
        if constexpr (MODE == 0) {
            if (t < k_cnt) sm.anti[t] = lrx_ldg(op_anti + k0 + t);
        }
        // side 0: Y prep (256 threads -> KO=8 x BN=32); side 1: X prep (128 threads -> KO=8 x BM=16).
#pragma unroll 1
        for (int side = 0; side < 2; ++side) {
            const bool is_y = (side == 0);
            if (is_y || t < LRX_LG_KO * LRX_LG_BM) {
                const int ko_s = is_y ? (t >> 5) : (t >> 4);
                const int d_l  = is_y ? (t & 31) : (t & 15);
                if (ko_s < k_cnt) {
                    const int s = lrx_ldg(op_ids + k0 + ko_s);
                    const bool inb = is_y ? (j0 + d_l < nl) : (i0 + d_l < ml);
                    int loc = 0;
                    lrx_z64 ph{1.0, 0.0};
                    if (inb) {
                        const long long g = static_cast<long long>(s) * static_cast<long long>(m_global)
                                          + (is_y ? (y_rank * nl + j0) : (x_rank * ml + i0)) + d_l;
                        loc = lrx_ldg((is_y ? local_y : local_x) + g);
                        if constexpr (MODE != 2) {
                            const int w0 = lrx_ldg(wraps + 3 * g + 0);
                            const int w1 = lrx_ldg(wraps + 3 * g + 1);
                            const int w2 = lrx_ldg(wraps + 3 * g + 2);
                            if constexpr (MODE == 1) {
                                const int par = ((w0 & sm.q2[0]) ^ (w1 & sm.q2[1]) ^ (w2 & sm.q2[2])) & 1;
                                ph.re = par ? -1.0 : 1.0;
                            } else if ((w0 | w1 | w2) != 0) {
                                const double dot = sm.qf[0] * static_cast<double>(w0)
                                                 + sm.qf[1] * static_cast<double>(w1)
                                                 + sm.qf[2] * static_cast<double>(w2);
                                if (dot != 0.0) lrx_sincospi2(is_y ? -dot : dot, &ph.im, &ph.re);
                            }
                        }
                    }
                    if (is_y) {
                        sm.ly[ko_s][d_l] = loc;
                        if constexpr (MODE != 2) sm.phy[ko_s][d_l] = ph;
                    } else {
                        sm.lx[ko_s][d_l] = loc;
                        if constexpr (MODE != 2) sm.phx[ko_s][d_l] = ph;
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (PART_T) {
#if LRX_LG_HAS_CP_ASYNC
            lrx_lg_issue_part(sm_part.buf[0], p_part, sm.lx, sm.ly, 0, i0, j0, ml, nl, t);
            for (int ko = 0; ko < k_cnt; ++ko) {
                const int cur = ko & 1;
                lrx_lg_cp_wait_all();
                __syncthreads();
                if (ko + 1 < k_cnt)
                    lrx_lg_issue_part(sm_part.buf[cur ^ 1], p_part, sm.lx, sm.ly, ko + 1, i0, j0, ml, nl, t);
                const T* const sp_row = &sm_part.buf[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM;
                accum_op(ko, sp_row);
            }
            if (k0 + LRX_LG_KO < k_end) __syncthreads();
#else
            // Ping-pong software-pipelined LDS staging on ROCm (23.6 KiB <= 32 KiB -> 2 blocks/CU):
            // issue ko+1 global loads into registers BEFORE accum_op(ko), then store into disjoint
            // buf[cur ^ 1] right before the next iteration's single __syncthreads().
            T pref[2];
            lrx_lg_prefetch_part(pref, p_part, sm.lx, sm.ly, 0, i0, j0, ml, nl, t);
            lrx_lg_store_part(sm_part.buf[0], pref, i0, j0, ml, nl, t);
            for (int ko = 0; ko < k_cnt; ++ko) {
                const int cur = ko & 1;
                __syncthreads();
                if (ko + 1 < k_cnt)
                    lrx_lg_prefetch_part(pref, p_part, sm.lx, sm.ly, ko + 1, i0, j0, ml, nl, t);
                const T* const sp_row = &sm_part.buf[0][0][0] + cur * (LRX_LG_BN * LRX_LG_BM) + tx * LRX_LG_BM;
                accum_op(ko, sp_row);
                if (ko + 1 < k_cnt)
                    lrx_lg_store_part(sm_part.buf[cur ^ 1], pref, i0, j0, ml, nl, t);
            }
            if (k0 + LRX_LG_KO < k_end) __syncthreads();
#endif
        } else {
            (void)sm_part;
#pragma unroll 1
            for (int ko = 0; ko < k_cnt; ++ko) accum_op(ko, nullptr);
            if (k0 + LRX_LG_KO < k_end) __syncthreads();
        }
    }

    if (j_ok) {
        const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
        T* __restrict__ o_w = w_out + p_off;
        T* __restrict__ o_wt = PRESUM ? static_cast<T*>(nullptr) : (wt_out + p_off);
        const double scale = (MODE == 4 ? 0.5 : 1.0) * lrx_ldg(parent_scale + p);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = i0 + ty + 8 * r;
            if (i < ml) {
                const long long dst = static_cast<long long>(i) * nl + j;
                const lrx_z64 ow{acc_w[r].re * scale, acc_w[r].im * scale};
                lrx_store_z_nt(o_w, dst, ow);
                if constexpr (!PRESUM) {
                    if (!skip_wt) {
                        if constexpr (MODE == 0) {
                            const lrx_z64 owt{acc_wt[r].re * scale, acc_wt[r].im * scale};
                            lrx_store_z_nt(o_wt, dst, owt);
                        } else {
                            lrx_store_z_nt(o_wt, dst, ow);
                        }
                    }
                }
            }
        }
    }
}

template <typename T, bool PART_T>
__device__ __forceinline__ void lrx_lg_presum_impl(
    const T* __restrict__ plus, const T* __restrict__ partner,
    const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,
    const int* __restrict__ parent_mode, T* __restrict__ sum_out,
    int ml, int nl) {

    const int p = static_cast<int>(blockIdx.z);
    const int mode = lrx_ldg(parent_mode + p) & LRX_LG_MODE_MASK;
    if (mode != 1 && mode != 2) return;

    const int i0 = static_cast<int>(blockIdx.y) * LRX_LG_BM;
    const int j0 = static_cast<int>(blockIdx.x) * LRX_LG_BN;
    const int t = static_cast<int>(threadIdx.x);
    const int tx = t & 31, ty = t >> 5;
    const int j = j0 + tx;
    const bool j_ok = (j < nl);

    const int x_rank = lrx_ldg(x_idx_ptr);
    const int y_rank = lrx_ldg(y_idx_ptr);
    const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
    const T* __restrict__ p_plus = plus + p_off;
    const T* __restrict__ p_part = (PART_T && (x_rank == y_rank)) ? p_plus : (partner + p_off);
    T* __restrict__ p_sum = sum_out + p_off;

    __shared__ lrx_lg_single_buf<T, PART_T> sm_t;
    if constexpr (PART_T) {
        const int di_l = t & 15, dj_base = t >> 4;
        const int i_l = i0 + di_l;
        if (i_l < ml) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int dj = dj_base + 16 * r;
                const int j_l = j0 + dj;
                if (j_l < nl) {
                    const long long off = static_cast<long long>(j_l) * ml + i_l;
#if LRX_LG_HAS_CP_ASYNC
                    lrx_lg_cp_async(&sm_t.buf[dj][di_l ^ (dj & 15)], p_part + off);
#else
                    sm_t.buf[dj][di_l ^ (dj & 15)] = lrx_from_z64(lrx_load_z(p_part, off), p_part);
#endif
                }
            }
        }
#if LRX_LG_HAS_CP_ASYNC
        lrx_lg_cp_commit();
        lrx_lg_cp_wait_all();
#endif
        __syncthreads();
    } else {
        (void)sm_t;
    }

    if (j_ok) {
        const int di0 = ty, di1 = ty + 8;
        const bool ok0 = (i0 + di0 < ml), ok1 = (i0 + di1 < ml);
        const long long d0 = ok0 ? (static_cast<long long>(i0 + di0) * nl + j) : 0;
        const long long d1 = ok1 ? (static_cast<long long>(i0 + di1) * nl + j) : 0;
        const lrx_z64 vp0 = ok0 ? lrx_load_z(p_plus, d0) : lrx_z64{0.0, 0.0};
        const lrx_z64 vp1 = ok1 ? lrx_load_z(p_plus, d1) : lrx_z64{0.0, 0.0};
        lrx_z64 vt0{0.0, 0.0}, vt1{0.0, 0.0};
        if constexpr (PART_T) {
            const int sw = tx & 15;
            if (ok0) vt0 = lrx_to_z64(sm_t.buf[tx][di0 ^ sw]);
            if (ok1) vt1 = lrx_to_z64(sm_t.buf[tx][di1 ^ sw]);
        } else {
            vt0 = ok0 ? lrx_load_z(p_part, d0) : lrx_z64{0.0, 0.0};
            vt1 = ok1 ? lrx_load_z(p_part, d1) : lrx_z64{0.0, 0.0};
        }
        if (ok0) lrx_store_z(p_sum, d0, lrx_z64{vp0.re + vt0.re, vp0.im + vt0.im});
        if (ok1) lrx_store_z(p_sum, d1, lrx_z64{vp1.re + vt1.re, vp1.im + vt1.im});
    }
}

template <typename T>
__device__ __forceinline__ void lrx_lg_copy_trim_impl(
    const int* __restrict__ parent_mode, const T* __restrict__ w_out,
    T* __restrict__ wt_out, int ml, int nl) {

    const int p = static_cast<int>(blockIdx.z);
    const int raw_mode = lrx_ldg(parent_mode + p);
    const int mode = raw_mode & LRX_LG_MODE_MASK;
    const bool skip_wt = (raw_mode & LRX_LG_SKIP_WT_BIT) != 0;
    if (skip_wt || (mode != 1 && mode != 2)) return;

    const int i0 = static_cast<int>(blockIdx.y) * LRX_LG_BM;
    const int j0 = static_cast<int>(blockIdx.x) * LRX_LG_BN;
    const int t = static_cast<int>(threadIdx.x);
    const int tx = t & 31, ty = t >> 5;
    const int j = j0 + tx;
    if (j < nl) {
        const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
        const T* __restrict__ o_w = w_out + p_off;
        T* __restrict__ o_wt = wt_out + p_off;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = i0 + ty + 8 * r;
            if (i < ml) {
                const long long dst = static_cast<long long>(i) * nl + j;
                o_wt[dst] = o_w[dst];
            }
        }
    }
}

template <typename T, bool PART_T>
__device__ __forceinline__ void lrx_lg_project_impl(
    const T* __restrict__ plus, const T* __restrict__ partner,
    const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,
    const int* __restrict__ local_x, const int* __restrict__ local_y,
    const int* __restrict__ wraps, const int* __restrict__ op_offsets,
    const int* __restrict__ op_ids, const int* __restrict__ op_anti,
    const int* __restrict__ parent_mode, const double* __restrict__ parent_scale,
    const double* __restrict__ q_frac, const int* __restrict__ q2_int,
    T* __restrict__ w_out, T* __restrict__ wt_out,
    int ml, int nl, int m_global, int use_presum) {

    const int p = static_cast<int>(blockIdx.z);
    const int i0 = static_cast<int>(blockIdx.y) * LRX_LG_BM;
    const int j0 = static_cast<int>(blockIdx.x) * LRX_LG_BN;
    const int t = static_cast<int>(threadIdx.x);
    const int tx = t & 31, ty = t >> 5;
    const int j = j0 + tx;
    const bool j_ok = (j < nl);

    const int x_rank = lrx_ldg(x_idx_ptr);
    const int y_rank = lrx_ldg(y_idx_ptr);
    const int raw_mode = lrx_ldg(parent_mode + p);
    const int mode = raw_mode & LRX_LG_MODE_MASK;
    const bool skip_wt = (raw_mode & LRX_LG_SKIP_WT_BIT) != 0;
    const long long p_off = static_cast<long long>(p) * static_cast<long long>(ml) * static_cast<long long>(nl);
    const T* __restrict__ p_plus = plus + p_off;
    const T* __restrict__ p_part = (PART_T && (x_rank == y_rank)) ? p_plus : (partner + p_off);

    __shared__ lrx_lg_part_buf<T, PART_T> sm_part;

    // Fast uniform paths for identity-only parents (mode 3: copy, mode 5: fixed-q average).
    if (mode == 3 || mode == 5) {
        const bool need_part = (mode == 5) || (!skip_wt);
        if constexpr (PART_T) {
            if (need_part) {
                const int di_l = t & 15, dj_base = t >> 4;
                const int i_l = i0 + di_l;
                if (i_l < ml) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int dj = dj_base + 16 * r;
                        const int j_l = j0 + dj;
                        if (j_l < nl) {
                            const long long off = static_cast<long long>(j_l) * ml + i_l;
#if LRX_LG_HAS_CP_ASYNC
                            lrx_lg_cp_async(&sm_part.buf[0][dj][di_l ^ (dj & 15)], p_part + off);
#else
                            sm_part.buf[0][dj][di_l ^ (dj & 15)] = lrx_from_z64(lrx_load_z(p_part, off), p_part);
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
        }
        if (j_ok) {
            T* __restrict__ o_w = w_out + p_off;
            T* __restrict__ o_wt = wt_out + p_off;
            const int di0 = ty, di1 = ty + 8;
            const bool ok0 = (i0 + di0 < ml), ok1 = (i0 + di1 < ml);
            const long long d0 = ok0 ? (static_cast<long long>(i0 + di0) * nl + j) : 0;
            const long long d1 = ok1 ? (static_cast<long long>(i0 + di1) * nl + j) : 0;
            const lrx_z64 vp0 = ok0 ? lrx_load_z(p_plus, d0) : lrx_z64{0.0, 0.0};
            const lrx_z64 vp1 = ok1 ? lrx_load_z(p_plus, d1) : lrx_z64{0.0, 0.0};
            lrx_z64 vt0{0.0, 0.0}, vt1{0.0, 0.0};
            if (need_part) {
                if constexpr (PART_T) {
                    const int sw = tx & 15;
                    if (ok0) vt0 = lrx_to_z64(sm_part.buf[0][tx][di0 ^ sw]);
                    if (ok1) vt1 = lrx_to_z64(sm_part.buf[0][tx][di1 ^ sw]);
                } else {
                    vt0 = ok0 ? lrx_load_z(p_part, d0) : lrx_z64{0.0, 0.0};
                    vt1 = ok1 ? lrx_load_z(p_part, d1) : lrx_z64{0.0, 0.0};
                }
            }
            auto emit = [&](bool ok, long long dst, lrx_z64 vp, lrx_z64 vt) {
                if (!ok) return;
                if (mode == 3) {
                    lrx_store_z_nt(o_w, dst, vp);
                    if (!skip_wt) lrx_store_z_nt(o_wt, dst, vt);
                } else {
                    const lrx_z64 avg{0.5 * (vp.re + vt.re), 0.5 * (vp.im + vt.im)};
                    lrx_store_z_nt(o_w, dst, avg);
                    if (!skip_wt) lrx_store_z_nt(o_wt, dst, avg);
                }
            };
            emit(ok0, d0, vp0, vt0);
            emit(ok1, d1, vp1, vt1);
        }
        return;
    }

    __shared__ lrx_lg_meta sm;

#define LRX_LG_DISPATCH(M)                                                                     \
    lrx_lg_run_ops<T, M, PART_T, false>(                                                       \
        sm_part, sm, p_plus, p_part, local_x, local_y, wraps, op_offsets, op_ids, op_anti,     \
        parent_scale, q_frac, q2_int, w_out, wt_out, p, i0, j0, x_rank, y_rank, ml, nl,        \
        m_global, skip_wt)

#define LRX_LG_DISPATCH_PRESUM(M)                                                              \
    lrx_lg_run_ops<T, M, false, true>(                                                         \
        sm_part, sm, static_cast<const T*>(wt_out) + p_off, static_cast<const T*>(nullptr),    \
        local_x, local_y, wraps, op_offsets, op_ids, op_anti,                                  \
        parent_scale, q_frac, q2_int, w_out, static_cast<T*>(nullptr), p, i0, j0, x_rank,      \
        y_rank, ml, nl, m_global, true)

    if (mode == 2) {
        if (use_presum) { LRX_LG_DISPATCH_PRESUM(2); return; }
        LRX_LG_DISPATCH(2);
        return;
    }
    if (mode == 1) {
        if (use_presum) { LRX_LG_DISPATCH_PRESUM(1); return; }
        LRX_LG_DISPATCH(1);
        return;
    }
    if (mode == 4) { LRX_LG_DISPATCH(4); return; }
    LRX_LG_DISPATCH(0);
#undef LRX_LG_DISPATCH_PRESUM
#undef LRX_LG_DISPATCH
}

#define LRX_LG_ENTRY(NAME, T, PART_T, BOUNDS)                                                  \
    extern "C" __global__ void BOUNDS NAME(                                                    \
        const T* __restrict__ plus, const T* __restrict__ partner,                             \
        const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,                  \
        const int* __restrict__ local_x, const int* __restrict__ local_y,                      \
        const int* __restrict__ wraps, const int* __restrict__ op_offsets,                     \
        const int* __restrict__ op_ids, const int* __restrict__ op_anti,                       \
        const int* __restrict__ parent_mode, const double* __restrict__ parent_scale,          \
        const double* __restrict__ q_frac, const int* __restrict__ q2_int,                     \
        T* __restrict__ w_out, T* __restrict__ wt_out,                                         \
        int ml, int nl, int m_global, int use_presum) {                                        \
        lrx_lg_project_impl<T, PART_T>(                                                        \
            plus, partner, x_idx_ptr, y_idx_ptr, local_x, local_y, wraps,                      \
            op_offsets, op_ids, op_anti, parent_mode, parent_scale, q_frac, q2_int,            \
            w_out, wt_out, ml, nl, m_global, use_presum);                                      \
    }

#define LRX_LG_PRESUM_ENTRY(NAME, T, PART_T, BOUNDS)                                           \
    extern "C" __global__ void BOUNDS NAME(                                                    \
        const T* __restrict__ plus, const T* __restrict__ partner,                             \
        const int* __restrict__ x_idx_ptr, const int* __restrict__ y_idx_ptr,                  \
        const int* __restrict__ parent_mode, T* __restrict__ sum_out,                          \
        int ml, int nl) {                                                                      \
        lrx_lg_presum_impl<T, PART_T>(                                                         \
            plus, partner, x_idx_ptr, y_idx_ptr, parent_mode, sum_out, ml, nl);                \
    }

#define LRX_LG_COPY_ENTRY(NAME, T)                                                             \
    extern "C" __global__ void LRX_LG_BOUNDS_PT0 NAME(                                         \
        const int* __restrict__ parent_mode, const T* __restrict__ w_out,                      \
        T* __restrict__ wt_out, int ml, int nl) {                                              \
        lrx_lg_copy_trim_impl<T>(parent_mode, w_out, wt_out, ml, nl);                          \
    }

LRX_LG_ENTRY(lrx_lg_project_z_pt0, lrx_z64, false, LRX_LG_BOUNDS_PT0)
LRX_LG_ENTRY(lrx_lg_project_z_pt1, lrx_z64, true,  LRX_LG_BOUNDS_PT1)
LRX_LG_ENTRY(lrx_lg_project_c_pt0, lrx_z32, false, LRX_LG_BOUNDS_PT0)
LRX_LG_ENTRY(lrx_lg_project_c_pt1, lrx_z32, true,  LRX_LG_BOUNDS_PT1)
LRX_LG_PRESUM_ENTRY(lrx_lg_presum_z_pt0, lrx_z64, false, LRX_LG_BOUNDS_PT0)
LRX_LG_PRESUM_ENTRY(lrx_lg_presum_z_pt1, lrx_z64, true,  LRX_LG_BOUNDS_PT1)
LRX_LG_PRESUM_ENTRY(lrx_lg_presum_c_pt0, lrx_z32, false, LRX_LG_BOUNDS_PT0)
LRX_LG_PRESUM_ENTRY(lrx_lg_presum_c_pt1, lrx_z32, true,  LRX_LG_BOUNDS_PT1)
LRX_LG_COPY_ENTRY(lrx_lg_copy_trim_z, lrx_z64)
LRX_LG_COPY_ENTRY(lrx_lg_copy_trim_c, lrx_z32)
#undef LRX_LG_COPY_ENTRY
#undef LRX_LG_PRESUM_ENTRY
#undef LRX_LG_ENTRY
