// kconv_abi.h -- Pure-POD ABI structs shared between CUDA/ROCm FFI host code and NVRTC/hipRTC
// device kernels (kconv_mathdx, kconv_outer, plane_gather).
//
// ZERO vendor headers, ZERO STL headers, ZERO exported symbols: only C/C++17 primitives and
// optional `LRX_KCONV_ABI_C2_TYPE` (defaults to `void` on host, defined to `lrx_c2` by RTC
// device sources before `#include "kconv_abi.h"`).  Host and device layouts are verified by
// `static_assert(sizeof(...))` on LP64/device targets.
#pragma once

#ifndef LRX_KCONV_ABI_C2_TYPE
#define LRX_KCONV_ABI_C2_TYPE void
#endif

namespace lorrax_ffi::kconv_abi {

using c2_ptr = LRX_KCONV_ABI_C2_TYPE*;
using const_c2_ptr = const LRX_KCONV_ABI_C2_TYPE*;

// Mode 1 (typed parent load + pair tail) tables.
struct ParentTables {
    const int *irr, *sym, *left, *right, *trs;
    const double *L, *R, *q, *coef_l, *coef_r;
    int mu, nu, centroid_major;
};

// Mode 6 operand geometry & Mode 1/6 options.
struct PlaneTab {
    const double* phase;      // F (nk, g, p) complex128
    long long g, p, c;        // planes per group, points per plane, L/R slots
    const int* qsel;          // (n_q,) s32 output q indices; null = all NK
    int n_q, flags, n_vtx;    // output q count; bit0=close_conj, bit1=equal_windows; vertex count [1,4]
};

// Modes 7/8/9/11 typed-unfold tables.
struct UnfoldTab {
    const int *row = nullptr, *trs = nullptr, *lsrc = nullptr, *rsrc = nullptr;   // (nk) (nk) (nk,ml) (nk,nl)
    const double *mph = nullptr, *nph = nullptr, *spin = nullptr;                 // (nk,ml) (nk,nl) (nk,ns,ns) c128
    long long ml = 0, nl = 0;                    // merged local endpoints mx*ns, my*ns
    const int* kout = nullptr;                   // (nk) output row of full k, -1 = none; null = identity
    int conj_trs = 0;                            // antiunitary: 0 partner tile, 1 conj(prod), 2 conj(G)
    const double* spin_r = nullptr;              // (nk,nr_s,nr_s) right action; null = spin
    int a0 = 0, b0 = 0;                          // mode 7: first rows of the output spin block
    long long x0 = 0, bx = 0, xs = 0, xn = 0;    // mode 7: stored x block (bx = 0: all)
    const int *lkf = nullptr, *rkf = nullptr;    // k-fastest lsrc/rsrc (ml/ns, nk, ns) & (nl/ns, nk, ns)
};

// Mode 7 optional fused scalar-W and multi-bracket descriptor.
struct M7Extra {
    const_c2_ptr wp = nullptr, wt = nullptr;     // LRX_M7W: scalar W parent tile (nq_w, mx, my) and partner
    c2_ptr yw = nullptr;                         // LRX_M7W split arm: chunk W_R scratch
    UnfoldTab tw{};                              // LRX_M7W: scalar W unfold tables (ns_w = 1)
    long long g_stride = 0;                      // multi-bracket stride of Gp/Gt (np * ml * nl)
    long long u_stride = 0;                      // multi-bracket stride of U (n_out * d * nx * d * my)
    int n_br = 1;                                // number of brackets >= 1
    int w_tr = 0;                                // LRX_M7W split arm: plane tile width for scalar W
};

// Mode 8 vertex tables and scales.
struct LorentzTab {
    unsigned long long perm_l, phase_l, perm_r, phase_r;
    int na, nb;
    double s_g, s_f, mult;
};

// Modes 2-5 row geometry.
struct RowGeo {
    long long rows;           // independent k-rows in the tile
    long long m0, m1, m2;     // mode 2: my, b*my, mx     mode 4: d1*d2, d3*d4, -
    long long d1, d2, d3, d4; // mode 4 out_layout 1 store permutation
    double scale;
    int forward;              // modes 3/5: 1 forward (exp -i), 0 inverse
    int out_layout;           // mode 4
};

// Mode 11 (chi0) launch descriptor.
struct ChiArgs {
    const_c2_ptr gv, gvt, gc, gct;               // parent Greens and partners (unread for conj_trs 1, 2)
    c2_ptr acc;                                  // (n_out, nk, mx, my), accumulated in place
    const_c2_ptr alpha;                          // (n_out,)
    c2_ptr y;                                    // split arm: (nk, ncols) intermediate
    long long p0, npairs, pairs, my;             // this launch's pairs [p0, p0 + npairs) of pairs
    int n_out;
    double si;                                   // inverse transform's scale
    unsigned long long vperm_l, vphase_l, vperm_r, vphase_r;
    int vna, vnb, vch0;
    const double* sgn_c;                         // LRX_VTX: (nk) real +-1 on Gc load; null = none
    const int* live;                             // window rows [live[0], live[1]) of padded pass; null = all
    int overwrite;                               // LRX_M11F: acc = 0 + alpha v (no read), dead pairs zeroed
    const int* qsel;                             // LRX_M11Q: output q indices
    int nsel;
    double sf;
    c2_ptr yq;                                   // split-arm LRX_M11Q: (nk, npairs) forward-x scratch
};

// Mode 10 (route-G plane FFT gather) descriptor.
struct PlaneGather {
    const int* gidx;       // (rows, n_c): cylinder column of each cell of an occupied row, -1 = empty
    const int* row_of;     // (rows,): the plane row b of occupied row r
    const int* start;      // () slab start on F's axis 1
    long long rows, n_col, planes, s_len, n_pg, inner;
};

// kconv_outer (fused outer-product k-convolution) descriptor.
struct OuterGeo {
    long long na, mx, nb, my;              // U (nk, na, mx, nb, my)
    long long nxb, nyb;                    // x blocks, y blocks
    long long ngrp, per;                   // (x block, a) groups per (y block, b), pairs per group
    long long items;                       // nyb * nb * ngrp
    double scale;
    int conj_r;                            // 1: load reads conj(R) (BSE right leg is conj(psi))
};

// kconv_outer fused outer-decode descriptor.
struct DecodeGeo {
    long long na, nxb, nb, nyb, mx, my, nc;
    long long items, per, combos;
    long long bt, t_groups, work, ngrp, n_chunks, chunk_xb;
    long long l_stride, r_stride, a_stride;
    long long n_cblk, mb_total;
    double scale;
};

// Exact LP64 / 64-bit device ABI size checks (catches host/device padding drift at compile time).
static_assert(sizeof(void*) == 8 && sizeof(long long) == 8 && sizeof(double) == 8 && sizeof(int) == 4,
              "kconv_abi requires 64-bit pointers, 8-byte long long/double, and 4-byte int");
static_assert(sizeof(ParentTables) == 96,  "ParentTables ABI size mismatch");
static_assert(sizeof(PlaneTab)     == 56,  "PlaneTab ABI size mismatch");
static_assert(sizeof(UnfoldTab)    == 152, "UnfoldTab ABI size mismatch");
static_assert(sizeof(M7Extra)      == 200, "M7Extra ABI size mismatch");
static_assert(sizeof(LorentzTab)   == 64,  "LorentzTab ABI size mismatch");
static_assert(sizeof(RowGeo)       == 80,  "RowGeo ABI size mismatch");
static_assert(sizeof(ChiArgs)      == 208, "ChiArgs ABI size mismatch");
static_assert(sizeof(PlaneGather)  == 72,  "PlaneGather ABI size mismatch");
static_assert(sizeof(OuterGeo)     == 88,  "OuterGeo ABI size mismatch");
static_assert(sizeof(DecodeGeo)    == 176, "DecodeGeo ABI size mismatch");

}  // namespace lorrax_ffi::kconv_abi
